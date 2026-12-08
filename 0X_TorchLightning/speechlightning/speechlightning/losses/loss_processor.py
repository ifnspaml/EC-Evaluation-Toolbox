import torch
from torch import nn

import omegaconf

LIST_TYPE = (omegaconf.listconfig.ListConfig, list)


class LossProcessor(nn.Module):
    """
    Wrapper for (series of) simple torch operations applied during loss calculation.
    """
    #TODO: refactor - not only applicable in loss; lambda format?

    def __init__(self, tasks, *args, **kwargs) -> None:
        """
        Args:
            tasks:  List of torch functions to apply sequentially, e.g., mul/add/abs
        """
        super().__init__()

        tasks = tasks if type(tasks) in LIST_TYPE else [tasks]

        if not isinstance(tasks[0], str):
            raise TypeError('Argument "tasks" should be a string or list of strings. Received ' + str(type(self.tasks[0])) + '.')

        self.tasks = list()

        for i, task in enumerate(tasks):
            self.tasks.append(eval('torch.'+task))

            # match task:
            #     case 'add' | 'sub' | 'mul' | 'div' as cur_task:
            #         self.tasks.append(eval('torch.'+cur_task))
            #         if self.collapse == -1:
            #             self.collapse = i
            #     case :
            #         torch.abs(*batch)
            #     case :
            #         torch.mul(*batch)
            #     case :
            #         torch.div(*batch)

    def forward(self, batch: torch.tensor, meta: torch.tensor) -> torch.tensor:

        for i, task in enumerate(self.tasks):
            batch = task(*batch) if isinstance(batch, list) else task(batch)

        return batch