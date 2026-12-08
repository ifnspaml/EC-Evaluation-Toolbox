import torch

from speechlightning.utils import GraphModule
from .quality_measure import QualityMeasure


class Metric_Wrapper(GraphModule):
    """
    Base metric wrapper for framework.
    """
    #TODO: collapse with quality_measure and convert metrics to torch.

    def __init__(self, Metric:QualityMeasure) -> None:
        """
        Args:
            Metric:  Metric to wrap.
        """
        super().__init__()

        self.metric = Metric

    def build(self, cfg):
        self.cfg = cfg

    def forward(self, batch: torch.Tensor, meta=None):

        batch = [item.detach().cpu().numpy() for item in batch]

        aux = batch[2:]

        return self.metric.batch_measure(batch[0], batch[1], aux=aux).values()
