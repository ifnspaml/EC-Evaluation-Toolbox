import os
import logging
from pathlib import Path
from typing import Dict, Optional, List, Any, Union, Iterator
from collections import namedtuple, defaultdict

import numpy as np
import pandas as pd
import omegaconf

import pytorch_lightning as pl
import torch
from pytorch_lightning.utilities.types import STEP_OUTPUT
from torch.optim.lr_scheduler import ReduceLROnPlateau

from speechlightning.dataloader.transforms.transforms import Transform
from speechlightning.models.modular_model import ModularModel, read_state_dict

LIST_TYPE = (omegaconf.listconfig.ListConfig, list)
DICT_TYPE = (omegaconf.dictconfig.DictConfig, dict)
CSV_SEPARATOR = ';'
CSV_DECIMAL = ','

logger = logging.getLogger("pytorch_lightning")


class LitModel(pl.LightningModule):
    """
    Main framework function. Initializes optimizers and loads/runs processing, loss, and metrics graph.
    Also handles logging and result visualization.
    """
    #TODO: best way to include (modular) visualization?

    def __init__(
            self,
            net_modules: Optional[Dict[str, torch.nn.Module]],
            processing_graph: Optional[Dict[str, Optional[Dict[str, Dict]]]],
            losses: Optional[Dict[str, torch.nn.Module]],
            loss_list: Optional[Dict[str, Optional[Dict[str, Dict]]]],
            metrics: Optional[Dict[str, Union[torch.nn.Module, Transform]]],
            metric_list: Optional[Dict[str, Optional[Dict[str, Dict]]]],
            framework_config: Optional[Dict], #TODO: figure out correct designation
            tracked_losses: Optional[List[str]] = None,
            tracked_metrics: Optional[List[str]] = None,
            tracked_signals: Optional[List[str]] = None,
            # **kwargs
    ):
        """
        Build processing graph.

        Args:
            net_modules:        Module dict of the processing graph.
            processing_graph:   Processing graph.
            losses:             Loss dict.
            loss_list:          Graph for loss calculation.
            metrics:            Metric dict.
            metric_list:        Graph for metric calculation.
            framework_config:   Miscellaneous configs.
            tracked_losses:     Losses to track on prog bar (apart optimizer losses).
            tracked_metrics:    Metrics to log in tensorboard.
            tracked_signals:    Signals of which audio will be stored in Tensorboard.
        """
        #TODO: visualization

        super().__init__()

        # try:
        #     assert bool(processing_graph['train'])
        #     assert bool(loss_list['train'])
        #     assert bool(loss_list['val'])
        # except:
        #     raise AssertionError('Model processing graph must be defined for training, and losses for training and validation.') #TODO: change for inference only models

        self.processing_graph, self.net_modules = self._build_graph(processing_graph,net_modules,anchor='train')

        self.tracked_losses = tracked_losses or []
        self.tracked_metrics = tracked_metrics or [] #if tracked_signals is not None else []
        self.tracked_signals = tracked_signals or []

        self.loss_list, self.losses = self._build_graph(loss_list,losses)
        self.metric_list, self.metrics = self._build_graph(metric_list,metrics)

        batch_tuple = namedtuple('batch_tuple', framework_config)
        self.framework_config = batch_tuple(**framework_config)

        self.model = ModularModel()

        # load model checkpoints
        for module_name, nn_module in self.net_modules.items():
            assert isinstance(nn_module, torch.nn.Module)

            module_parameters = sum(p.numel() for p in nn_module.parameters())

            # modules with parameters (trainable or not) are part of the checkpoint; ignore auxiliary functions
            if module_parameters != 0:
                if isinstance(nn_module, ModularModel):
                    # per-module weights given as 'pretrained_weights' argument of the module
                    nn_module.load_pretrained()

                setattr(self.model, module_name, nn_module)

        # load pretrained
        if hasattr(self.framework_config, 'pretrained_weights'):
            allow_partial = getattr(self.framework_config, 'allow_partial_weights', False)
            if isinstance(self.framework_config.pretrained_weights, str):
                print(f'Loading weights from {self.framework_config.pretrained_weights}...')
                result = self.load_state_dict(read_state_dict(self.framework_config.pretrained_weights), strict=False)
                if result.missing_keys or result.unexpected_keys:
                    msg = (f'Checkpoint does not match the model: {len(result.missing_keys)} missing weights (e.g. {result.missing_keys[:5]}), '
                           f'{len(result.unexpected_keys)} unexpected weights (e.g. {result.unexpected_keys[:5]}).')
                    if not allow_partial:
                        raise RuntimeError(msg + ' Set framework_config.allow_partial_weights=True to load anyway.')
                    print('Partial loading: ' + msg)
            elif isinstance(self.framework_config.pretrained_weights, DICT_TYPE):
                for module_name, weight_path in self.framework_config.pretrained_weights.items():
                    print(f'Loading weights from {weight_path}...')
                    try:
                        assert hasattr(self.model, module_name)
                    except:
                        raise AttributeError(f'Model {module_name} referenced by pretrained weights not found.')
                    getattr(self.model, module_name).load_pretrained(weight_path, allow_partial=allow_partial)

    def _build_graph(self, graph_info: Dict, module_list: Dict, anchor=None) -> List[Dict]:
        """
        Build processing graph.

        Args:
            graph_info:     Dict with processing steps.
            module_list:    Dict of available processing modules.
        """
        used_modules = {}

        for stage in ['train', 'val', 'test']:
            if bool(graph_info[stage]):
                ref = stage
                for transform_key, io_keys in graph_info[ref].items():

                    if 'output_keys' not in io_keys.keys():
                        # catch empty output lists
                        io_keys['output_keys'] = []

                    used_modules[transform_key] = module_list[transform_key]

                    if not len(io_keys['input_keys']) == len(io_keys['output_keys']) and not len(io_keys['input_keys'])*len(io_keys['output_keys']) == 0:
                        if len(io_keys['input_keys']) == 1 or not isinstance(io_keys['input_keys'], LIST_TYPE):
                            io_keys['output_keys'] = [io_keys['output_keys']]
                        elif len(io_keys['output_keys']) == 1 or not isinstance(io_keys['output_keys'], LIST_TYPE):
                            io_keys['input_keys'] = [io_keys['input_keys']]
                        else:
                            raise ValueError(f"Unresolvable input/target key combination for {io_keys['input_keys']} and {io_keys['output_keys']}.")

                    for key_list in ['input_keys', 'output_keys']:
                        if len(io_keys[key_list]) != 0:
                            if isinstance(io_keys[key_list], str):
                                io_keys[key_list] = [io_keys[key_list]]
                            if not isinstance(io_keys[key_list], LIST_TYPE):
                                io_keys[key_list] = [io_keys[key_list]]
                            else:
                                for i, val in enumerate(io_keys[key_list]):
                                    if not isinstance(val, LIST_TYPE):
                                        io_keys[key_list][i] = [io_keys[key_list][i]]

                        graph_info[stage][transform_key][key_list] = io_keys[key_list]

            elif anchor is not None:
                graph_info[stage] = graph_info[anchor]

        return graph_info, used_modules

    def _process_input(self, graph, modules, batch: Dict, recursive=False):  # TODO: turn into batch pointer (output_dict=batch) and check
        """
        Run processing graph.

        Args:
            graph:      Processing graph.
            modules:    Required processing modules.
            batch:      Data batch dict, including meta data.
            recursive:  Whether to add new processed data to existing batch dict or creat new one.
        """
        output_dict = dict()

        if graph is not None:
            for transform_key, io_keys in graph.items():
                for targets, output_key in zip(io_keys['input_keys'], io_keys['output_keys']):
                    batches = [batch[x] for x in targets]

                    output = modules[transform_key](batches, batch['meta'])

                    if isinstance(output, torch.Tensor):
                        output = [output]

                    if output_key is not None:
                        if not recursive:
                            tmp_out = {o_key: o for o_key, o in zip(output_key, output)}

                            output_dict = output_dict | tmp_out
                            batch = batch | tmp_out  # also pass updated batch (e.g., for loss processing)

                        else:
                            batch = batch | {o_key: o for o_key, o in zip(output_key, output)}

        if recursive:
            return batch
        else:
            return output_dict

    def _common_step(self, batch: Dict, batch_idx: int, stage: str):
        """
        Build processing graph.

        Args:
            batch:  Data batch dict, including meta data.
            stage:  train/val/test.
        """
        batch = self._process_input(self.processing_graph[stage], self.net_modules, batch, recursive=True)

        loss_dict = self._process_input(self.loss_list[stage], self.losses, batch)

        metric_dict = self._process_input(self.metric_list[stage], self.metrics, batch)

        for loss, loss_value in loss_dict.items():
            self.log(stage + "/" + loss, loss_value,
                    on_epoch=True if stage != 'train' else False, on_step=True if stage == 'train' else False,
                    add_dataloader_idx=False,
                    prog_bar=True if loss in self.tracked_losses else False)

        for metric, result in metric_dict.items():
            if metric in self.tracked_metrics:
                self.log(stage + "/" + metric, float(np.mean(result)) if isinstance(result, list) else result.detach().float().mean(),
                        on_epoch=True if stage != 'train' else False, on_step=True if stage == 'train' else False,
                         add_dataloader_idx=False)

        return batch, loss_dict, metric_dict

    def training_step(self, batch: Dict, batch_idx: int) -> STEP_OUTPUT:
        _, loss_dict, _, = self._common_step(batch, batch_idx, 'train')

        lr_schedulers = self.lr_schedulers()
        if hasattr(lr_schedulers, "__len__"):
            for i, lr_scheduler in enumerate(lr_schedulers):
                self.log(f"train/lr_{i}", lr_scheduler.get_last_lr()[0], on_epoch=True, add_dataloader_idx=False)
        elif lr_schedulers is not None:
            self.log("train/lr", lr_schedulers.get_last_lr()[0], on_epoch=True, add_dataloader_idx=False)

        if not self.automatic_optimization:
            self._manual_optimization_step(loss_dict)
        else:
            return loss_dict[self.opt_losses[0]]

    def _manual_optimization_step(self, loss_dict: Dict):
        """
        Update every optimizer with the gradient of its own target loss (several optimizers, manual optimization).

        All gradients are computed before any parameter is updated. Each optimizer only receives the gradient of its
        target loss, also if that loss depends on parameters of other optimizers.
        """
        optimizers = self.optimizers()
        optimizers = optimizers if isinstance(optimizers, list) else [optimizers]

        def parameters(opt):
            return [p for group in opt.optimizer.param_groups for p in group['params']]

        gradients = []
        for i, opt in enumerate(optimizers):
            for o in optimizers:
                o.zero_grad(set_to_none=True)
            self.manual_backward(loss_dict[opt.optimizer.target_loss], retain_graph=i < len(optimizers) - 1)
            gradients.append([p.grad for p in parameters(opt)])

        for opt, opt_gradients in zip(optimizers, gradients):
            for p, grad in zip(parameters(opt), opt_gradients):
                p.grad = grad
            opt.step()

    def on_train_epoch_end(self):
        # with manual optimization, Lightning does not step the LR schedulers
        if self.automatic_optimization:
            return
        schedulers = self.lr_schedulers()
        if schedulers is None:
            return
        schedulers = schedulers if isinstance(schedulers, list) else [schedulers]
        for scheduler, monitor in zip(schedulers, self._scheduler_monitors):
            if isinstance(scheduler, ReduceLROnPlateau):
                if monitor in self.trainer.callback_metrics:  # only in epochs with validation
                    scheduler.step(self.trainer.callback_metrics[monitor])
            else:
                scheduler.step()

    def validation_step(self, batch: Dict, batch_idx: int) -> Optional[STEP_OUTPUT]:
        batch, _ , _ = self._common_step(batch, batch_idx, 'val')

        if batch_idx == 0 and self.logger is not None and hasattr(self.logger.experiment, 'add_audio'):
            self.visualize_batch(batch, self.logger.experiment)

    def visualize_batch(self, batch: Dict, logger):

        sampling_rate = getattr(self.framework_config, 'sampling_rate', 16000)
        for signal in self.tracked_signals:
            logger.add_audio(signal, batch[signal][0], sample_rate=sampling_rate,
                                global_step=self.current_epoch)

    def on_test_epoch_start(self):
        self.test_results = defaultdict(list)  # {}

    def test_step(self, batch: Dict, batch_idx: int) -> Optional[STEP_OUTPUT]:
        batch, _, metric_dict = self._common_step(batch, batch_idx, 'test')

        for k,i in metric_dict.items():
            self.test_results[k].extend(i) if isinstance(i, list) else self.test_results[k].append(i)

        # save file name from meta data for later reference (e.g., for listening to processed audio)
        if 'utterance' in batch['meta'].keys():
            self.test_results['file_name'].extend(batch['meta']['utterance'])

    def on_test_epoch_end(self) -> None:
        df = pd.DataFrame(self.test_results)

        if not os.path.isdir(self.framework_config.audio_path):
            os.makedirs(self.framework_config.audio_path)

        path = Path(
            self.framework_config.audio_path
        ) / "test_metrics.csv"
        df.to_csv(path, sep=CSV_SEPARATOR, decimal=CSV_DECIMAL)
        logger.info(f"written metric measurements to {path}")

    #### MISC ####

    def train(self, mode: bool = True):
        """Set train/eval mode; frozen modules (e.g. distillation teachers) always stay in eval mode."""
        super().train(mode)
        for module_name in getattr(self, '_frozen_modules', []):
            self.net_modules[module_name].train(False)
        return self

    def configure_optimizers(self) -> Any:
        """
        Optimizers from framework_config.optimizer_list, each optimizing the modules in its module_list (default: all)
        w.r.t. its target_loss (default: 'loss'). Optional LR schedulers from framework_config.scheduler_list (one per
        optimizer); ReduceLROnPlateau monitors 'val/<target_loss>'. Modules not covered by any optimizer are frozen.
        Several optimizers switch to manual optimization (see _manual_optimization_step).
        """
        optimizer_list: Dict = self.framework_config.optimizer_list
        scheduler_list: Dict = getattr(self.framework_config, 'scheduler_list', None) or {}

        if scheduler_list and len(scheduler_list) != len(optimizer_list):
            raise ValueError(f'scheduler_list must be empty or contain one scheduler per optimizer '
                             f'({len(scheduler_list)} schedulers for {len(optimizer_list)} optimizers).')
        schedulers = list(scheduler_list.values()) or [None] * len(optimizer_list)

        optimizer_rules = list()
        self.opt_losses = list()
        self._scheduler_monitors = list()

        used_modules = []

        def yield_params(module_or_list) -> Iterator:
            if isinstance(module_or_list, LIST_TYPE):
                for module in module_or_list:
                    yield from self.net_modules[module].parameters()
            else:
                yield from self.net_modules[module_or_list].parameters()

        for curr_optimizer, curr_scheduler in zip(optimizer_list.values(), schedulers):

            if isinstance(curr_optimizer, DICT_TYPE):
                try:
                    # if module list is defined, draw specified modules' params
                    mod_list = curr_optimizer.module_list if isinstance(curr_optimizer.module_list, LIST_TYPE) else [curr_optimizer.module_list]
                    param_access = yield_params(mod_list)
                    used_modules.extend(mod_list)
                except AttributeError:
                    # default fallback
                    param_access = self.parameters()
                    used_modules.extend(self.net_modules)
                optimizer = curr_optimizer.opt(param_access)
                optimizer.target_loss = curr_optimizer.target_loss
            else:
                optimizer = curr_optimizer(self.parameters())
                optimizer.target_loss = 'loss'

            self.opt_losses.append(optimizer.target_loss)
            if optimizer.target_loss not in self.tracked_losses:
                self.tracked_losses.append(optimizer.target_loss)

            if curr_scheduler is None:
                optimizer_rules.append({"optimizer": optimizer})
            else:
                monitor = "val/" + optimizer.target_loss
                self._scheduler_monitors.append(monitor)
                optimizer_rules.append({"optimizer": optimizer, "lr_scheduler": {"scheduler": curr_scheduler(optimizer), "monitor": monitor}})

        # freeze modules not covered by any optimizer; they are also kept in eval mode (see train())
        self._frozen_modules = [name for name in self.net_modules if name not in used_modules]
        for module_name in self._frozen_modules:
            for param in self.net_modules[module_name].parameters():
                param.requires_grad = False
        self.train(self.training)

        if len(optimizer_rules) > 1:
            self.automatic_optimization = False

        return optimizer_rules

