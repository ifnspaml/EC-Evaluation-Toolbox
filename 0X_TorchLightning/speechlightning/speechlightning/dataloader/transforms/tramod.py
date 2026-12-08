import torch
from torch.nn import Module

from .transforms import Transform


class Transform2Module(Module):
    """
    Wrapper function to convert transform into a module for use in processing graph.
    """

    def __init__(self, transform: Transform, *args, **kwargs) -> None:
        """
        Args:
            transform:  Instantiated transform to be wrapped.
        """
        super().__init__(*args, **kwargs)

        self.transform = transform

    def forward(self, signals, meta):

        B = signals[0].shape[0]

        output = []

        for i in range(B):
            c_signals = [s[i] for s in signals]

            try:
                c_meta = {k:v[i] for k,v in meta.items()}
            except:
                c_meta = meta
            # TODO: find a better solution (merging data of multiple datasets)

            tmp_out = self.transform.apply_transform(c_signals, c_meta)[0]
            output.append(tmp_out)

        # stack components for batch entries; TODO: improve
        out_sigs = list()
        for i in range(len(tmp_out)):
            out_sigs.append(torch.stack([s[i] for s in output]))

        #TODO: meta_data, batched?, multi-output / squeeze
        return out_sigs


class Module2Transform(Transform):
    """
    Wrapper function to convert module into a transform for use in dataloader.
    """

    def __init__(self, module: Module, *args, **kwargs) -> None:
        """
        Args:
            transform:  Instantiated transform to be wrapped.
        """
        super().__init__(*args, **kwargs)

        self.mod = module

    def apply_transform(self, signals, meta=None):
        c_meta = {k:[v] for k,v in meta.items()} if meta is not None else dict()
        c_sig = [s.unsqueeze(0) for s in signals]

        return [sig.squeeze(0) for sig in self.mod(c_sig, c_meta)], dict()