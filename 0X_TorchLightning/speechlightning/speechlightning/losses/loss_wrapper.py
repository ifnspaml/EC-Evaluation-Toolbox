import torch

from speechlightning.utils import GraphModule

class LossWrapper(GraphModule):
    """
    Wrapper for (standard torch) loss functions to be used with this framework.
    """
    def __init__(self, loss: torch.nn.Module, *args, **kwargs) -> None:
        """
        Args:
            loss:  Loss to wrap.
        """
        super().__init__()

        self.loss = loss

    def forward(self, batch: torch.tensor, meta: torch.tensor) -> torch.tensor:

        return self.loss(*batch)


class LossWrapperLog(LossWrapper):
    """
    Wrapper designed for not yet averaged loss functions.
    Applies log10 before batch mean.
    """
    #TODO: automatic collapse for variable number of dimensions (except batch)

    def __init__(self, *args, **kwargs) -> None:

        super().__init__(*args, **kwargs)

    def forward(self, batch: torch.tensor, meta: torch.tensor) -> torch.tensor:

        #flatten everything but batch
        return 10*torch.nanmean(torch.log10(torch.nanmean(self.loss(*batch).flatten(1), dim=-1)+torch.finfo(torch.float32).eps))


class ComplexToRealWrapper(LossWrapper):
    """
    Wrapper converts complex tensors to real-valued tensors
    """

    def __init__(self, *args, **kwargs) -> None:

        super().__init__(*args, **kwargs)

    def forward(self, batch: torch.tensor, meta: torch.tensor) -> torch.tensor:

        return self.loss(*[torch.view_as_real(complex) for complex in batch]) if torch.is_complex(batch[0]) else self.loss(*batch)