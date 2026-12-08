import json
import os
import pickle
from collections import defaultdict
from typing import Dict, List

import omegaconf

import onnx

import torch
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
from lightning_fabric.utilities.throughput import measure_flops

from speechlightning.utils import GraphModule, onnx_exporter

CKPT_HANDLE = 'gets_saved'
LIST_TYPE = (omegaconf.listconfig.ListConfig, list)
RECURRENT_LAYER_TYPES = (torch.nn.LSTM, torch.nn.GRU)

OPV = 17 #compatible opset version with demonstrator


def read_state_dict(path: str) -> Dict[str, torch.Tensor]:
    """Read a state dict from a Lightning checkpoint, a SaveModular checkpoint, or a plain state dict file."""
    try:
        obj = torch.load(path, map_location='cpu', weights_only=True)
    except pickle.UnpicklingError:
        # Lightning checkpoints can contain non-tensor objects (e.g. hyperparameters); only load files you trust
        obj = torch.load(path, map_location='cpu', weights_only=False)

    state_dict = obj.get('state_dict', obj) if isinstance(obj, dict) else obj
    if not isinstance(state_dict, dict):
        raise TypeError(f'{path} does not contain a state dict.')
    return state_dict


def _match_by_prefix(own_keys: List[str], state_dict: Dict[str, torch.Tensor], name: str = 'module') -> Dict[str, torch.Tensor]:
    """Find the key prefix under which most of own_keys occur in state_dict and return those weights."""
    coverage = defaultdict(set)
    for key in state_dict:
        for own in own_keys:
            if key == own:
                coverage[''].add(own)
            elif key.endswith('.' + own):
                coverage[key[:-len(own)]].add(own)

    if not coverage:
        return {}

    best = max(len(c) for c in coverage.values())
    candidates = sorted(p for p, c in coverage.items() if len(c) == best)
    if len(candidates) > 1:
        raise ValueError(f'Ambiguous weights for {name}: {best} matching weights under each of the prefixes {candidates}. '
                         'Specify the prefix explicitly.')

    prefix = candidates[0]
    return {own: state_dict[prefix + own] for own in own_keys if own in coverage[prefix]}

class SaveModular(ModelCheckpoint):
    """
    Extended ModelCheckpoint class that also saves individual processing graph modules of class ModularModel.
    """

    def __init__(self, *args, net_modules: List[str], **kwargs):
        """
        Args:
            net_modules: Names of the processing graph modules (model.net_modules); ModularModels among them are
                         additionally stored as <dirpath>/modular/<name>.ckpt whenever a (non-'last') checkpoint is saved.
        """
        super().__init__(*args, **kwargs)

        self.net_modules = list(net_modules)

    def _save_checkpoint(self, trainer: "pl.Trainer", filepath: str) -> None:  # noqa: F821
        super()._save_checkpoint(trainer, filepath)

        modular_path = filepath[:-len(self.FILE_EXTENSION)]

        # only on best model (with save_top_k > 1: the most recently saved one)
        if modular_path[-len(self.CHECKPOINT_NAME_LAST):] != self.CHECKPOINT_NAME_LAST and trainer.is_global_zero:

            modular_path = os.path.join(self.dirpath, 'modular')

            full_model = trainer.lightning_module.model

            # only for modular model class with saving enabled (CKPT_HANDLE==True)
            for module_name in self.net_modules:
                module = getattr(full_model, module_name, None)
                if module is not None and hasattr(module, CKPT_HANDLE):
                    os.makedirs(modular_path, exist_ok=True)
                    torch.save(module.state_dict(), os.path.join(modular_path, module_name + self.FILE_EXTENSION))


class StoreONNX(Callback):
    """
    Callback to store ModularModel as ONNX after training/testing.
    """

    def __init__(self, path, cfg, store_on: str|None = None):
        super().__init__()

        self.path = path
        self.cfg = cfg

        self.store_on = store_on

        assert self.store_on in [None, 'train', 'test'], "store_on must be None, 'train', or 'test'"

    def _store_onnx(self, trainer, pl_module):

        full_model = trainer.lightning_module.model

        for module_name in pl_module.net_modules:
            if hasattr(full_model, module_name):
                module = getattr(full_model, module_name)
                if isinstance(module, ModularModel):
                    # if module.export_onnx:
                    if not os.path.exists(self.path):
                        os.makedirs(self.path)
                    module.store_onnx(self.path, self.cfg)

    def on_train_end(self, trainer, pl_module):

        if self.store_on is None or self.store_on == 'train':
            self._store_onnx(trainer, pl_module)

    def on_test_epoch_end(self, trainer, pl_module):
        if self.store_on is None or self.store_on == 'test':
            self._store_onnx(trainer, pl_module)


class ModularModel(GraphModule):
    """
    ModularModel base class. Allows individual saving and loading of module weights with this framework.
    """

    def __init__(self, *args, inference_mode=False, export_onnx=False, pretrained_weights: str|list|None = None, **kwargs) -> None:
        super().__init__()

        self.is_in_inference_mode = inference_mode
        self.export_onnx = export_onnx

        self.is_in_inference_mode = inference_mode

        self.pretrained_weights = pretrained_weights
        setattr(self, CKPT_HANDLE, True)

        if self.is_in_inference_mode:
            setattr(self, 'forward', ModularModel._decorate_forward_with_inference_mode(self.forward))

        if self.export_onnx: #TODO: fix for normal cases
            setattr(self, 'forward', self._grab_input_shape(self.forward))

        self.dummy_input = None
        self.input_shape = None
        self.recurrent_input_shapes = []

    @staticmethod
    def _decorate_forward_with_inference_mode(func):
        def wrapper(*args, **kwargs):
            with torch.inference_mode():
                return func(*args, **kwargs)
        return wrapper

    @staticmethod
    def _decorate_forward_with_merger(func):
        def wrapper(*args, meta_data=None):
            if isinstance(args[-1], torch.Tensor):
                return func(args, meta_data=meta_data) #[:-1], meta_data=args[-1])
            else:
                return func(args[:-1], meta_data=args[-1])
        return wrapper

    def _grab_input_shape(self, func):
        def wrapper(input_batch, *args, **kwargs):
            if self.input_shape is None:
                if isinstance(input_batch, torch.Tensor):
                    self.device = input_batch.device
                    self.dummy_input = input_batch[0:1]
                    self.input_shape = [1, *input_batch.shape[1:]] # batch dim should be 1 for dummy input
                elif isinstance(input_batch, (list, tuple)):
                    self.device = input_batch[0].device
                    self.dummy_input = [inp[0:1] for inp in input_batch]
                    self.input_shape = [[1, *inp.shape[1:]] for inp in input_batch]
                else:
                    raise ValueError("Input batch must be a torch.Tensor or a list/tuple of torch.Tensors.")
            return func(input_batch, *args, **kwargs)
        return wrapper
    
    def calculate_flops(self):
        
        model_fwd = lambda: self(self.dummy_input) # noqa: E731
        fwd_flops = measure_flops(self, model_fwd)

        return fwd_flops

    def forward(self, input_batch, meta_data=None):
        pass

    def get_recurrent_input_shapes(self, module: torch.nn.Module):
        #iterate through layers of the module and find LSTM/GRU
        shapes = []
        for layer in module.modules():
            if isinstance(layer, RECURRENT_LAYER_TYPES):
                #input shape: (seq_len, batch, input_size)
                shapes.append([1, 1, layer.input_size])
                
        return shapes

    def load_pretrained(self, pretrained_weights: str|list|None = None, prefix: str|None = None, allow_partial: bool = False):
        """
        Load weights for this module from one or more checkpoint files.

        Accepted files: Lightning checkpoints ('state_dict' with 'model.<module name>.' prefixes), per-module
        checkpoints written by SaveModular, or plain state dicts. The key prefix of this module inside the file is
        detected automatically. Composite models (e.g. a full model built from encoder/bottleneck/decoder parts) can
        also be loaded from the checkpoints of their parts and vice versa.

        Args:
            pretrained_weights: Checkpoint path or list of paths. Defaults to the path given at construction.
            prefix:             Explicit key prefix of this module in the checkpoint(s), e.g. 'model.CGGN_Enc.'.
                                Required if the checkpoint contains several matching modules.
            allow_partial:      Accept checkpoints that do not cover all parameters of this module.
        """
        pretrained_weights = pretrained_weights or self.pretrained_weights
        if pretrained_weights is None:
            return

        paths = list(pretrained_weights) if isinstance(pretrained_weights, LIST_TYPE) else [pretrained_weights]

        loaded = {}
        for path in paths:
            print(f'Loading weights for {self.__class__.__name__} from {path}...')
            loaded.update(self.match_state_dict(read_state_dict(path), prefix))

        missing = [k for k in self.state_dict() if k not in loaded]
        if missing and not allow_partial:
            raise RuntimeError(f'{len(missing)} of {len(self.state_dict())} weights of {self.__class__.__name__} not found in {paths}, '
                               f'e.g. {missing[:5]}. Pass allow_partial=True to load anyway.')
        if missing:
            print(f'Partial loading: {len(missing)} weights of {self.__class__.__name__} keep their initialization, e.g. {missing[:5]}.')

        self.load_state_dict(loaded, strict=not allow_partial)

    def match_state_dict(self, state_dict: Dict[str, torch.Tensor], prefix: str|None = None) -> Dict[str, torch.Tensor]:
        """
        Extract the weights of this module from a (larger) state dict, keyed like self.state_dict().

        Matches either this module as a whole (under the most complete key prefix) or, for composite models,
        each ModularModel child separately. The more complete of both is returned.
        """
        own_keys = list(self.state_dict())

        if prefix is not None:
            return {k: state_dict[prefix + k] for k in own_keys if prefix + k in state_dict}

        whole = _match_by_prefix(own_keys, state_dict, self.__class__.__name__)

        if len(whole) < len(own_keys):
            parts = {}
            for name, child in self.named_children():
                if isinstance(child, ModularModel):
                    parts.update({f'{name}.{k}': v for k, v in child.match_state_dict(state_dict).items()})
            if len(parts) > len(whole):
                return parts

        return whole

    def reset_state(self):
        """Reset the streaming state of all stateful submodules (see rt_mode of the AEC models)."""
        for module in self.modules():
            if module is not self and hasattr(module, 'reset_state'):
                module.reset_state()

    def store_onnx(self, path, cfg):
        os.makedirs(path, exist_ok=True)
        file_path = os.path.join(path, self.__class__.__name__)

        if True: #self.export_onnx:

            assert self.dummy_input is not None, "Dummy input must be set for ONNX export."

            device = next(self.parameters()).device
            dummy_input = self.dummy_input.to(device) if isinstance(self.dummy_input, torch.Tensor) else [s.to(device) for s in self.dummy_input]

            # recurrent states become explicit graph inputs/outputs (onnx_exporter), none may be traced as constants
            self.reset_state()

            dummy_input = [(s.transpose(0,-1)[0:1]).transpose(0,-1) for s in dummy_input]

            # setattr(self, 'forward', ModularModel._decorate_forward_with_merger(self.forward))

            torch.onnx.export(self, dummy_input, file_path+'.onnx',
                                opset_version=OPV, save_as_external_data=False
                            ) #torch.stack(dummy_input)
            print(f'Exported ONNX model to {file_path}.onnx')

            onnx_model = onnx.load(file_path+'.onnx')

            origInputs = len(onnx_model.graph.input)
            modified_nodes = onnx_exporter.node_builder(onnx_model, self.recurrent_input_shapes)
            new_graph = onnx_exporter.graph_builder(onnx_model, modified_nodes)
            mod_model = onnx.helper.make_model(new_graph, opset_imports=onnx_model.opset_import)
            mod_model.ir_version = onnx_model.ir_version
            onnx.checker.check_model(mod_model)
            onnx_exporter.save_model(mod_model, file_path)

            #write config
            inputs = []
            outputs = []
            for inp in mod_model.graph.input:
                inputs.append(inp.name)
            for out in mod_model.graph.output:
                outputs.append(out.name)

            conf = {
                "input_shape": dummy_input.shape if isinstance(dummy_input, torch.Tensor) else dummy_input[0].shape, # [s.shape for s in dummy_input],
                "inputs": origInputs,
                "outputs": 1, #TODO
                "new_input_shape": self.recurrent_input_shapes if isinstance(dummy_input, torch.Tensor) else self.recurrent_input_shapes[0],
                "n_fft": cfg.n_fft,
                "hop_size": cfg.hop_size,
                "win_size": cfg.win_size,
                "pad_size": 0, #TODO: remove from js?
                "name_of_inputs": inputs,
                "name_of_outputs": outputs

            }

            with open(file_path+'.json', 'w') as f:
                json.dump(conf, f, indent=4)

    @property
    def input_shape(self):
        return self._input_shape

    @input_shape.setter
    def input_shape(self, shape):
        self._input_shape = shape
        if shape is not None:
            # if isinstance(shape, list) and all(isinstance(s, int) for s in shape):
            #     self.dummy_input = torch.randn(shape).to(self.device)
            # elif isinstance(shape, list) and all(isinstance(s, list) for s in shape):
            #     self.dummy_input = [torch.randn(s).to(self.device) for s in shape]
            # else:
            #     raise ValueError("Input shape must be a list of integers or a list of lists of integers.")

            # if self.export_onnx:
            #get recurrent input shapes
            self.recurrent_input_shapes = self.get_recurrent_input_shapes(self)

            fwd_flops = self.calculate_flops()

            print('--------------------------------')
            print('FLOPS (G): ' + str(fwd_flops/1e9))
            print('--------------------------------')