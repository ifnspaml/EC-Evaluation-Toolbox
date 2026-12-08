import torch


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self


class GraphModule(torch.nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def forward(self, batch: torch.tensor, meta: torch.tensor) -> torch.tensor:
        """
        Args:
            batch:  (List of) input signal batches.
            meta:   Optional meta data.
        """
