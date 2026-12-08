# torchmetrics, numpy and random are available to the task expressions evaluated by EvalModule
import torch, torchmetrics  # noqa: F401
import numpy as np  # noqa: F401
import random  # noqa: F401

class EvalModule(torch.nn.Module):
    """
    Wrapper for predefined operations applied during processing, e.g., lambda function.
    """

    def __init__(self, task, *args, **kwargs) -> None:
        """
        Args:
            task:  Task to evaluate.
        """
        super().__init__()

        self.task = eval(task)

    def forward(self, batch: torch.tensor, meta: torch.tensor) -> torch.tensor:

        output = self.task(*batch)

        return output if isinstance(output, list) else [output]