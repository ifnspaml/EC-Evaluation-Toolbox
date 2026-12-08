import torch.nn
from torch import nn


class Complex2RealDecorator(nn.Module):
    # TODO: write test
    """
    This decorator converts complex feature map input (N x H x W) to tensor input (N x 2 x H x W).
    """

    def __init__(self, target_module: nn.Module):
        super().__init__()
        self.target_module = target_module

    def forward(self, input_tensors: torch.Tensor, meta: torch.tensor):
        converted_tensors = [
            torch.view_as_real(t).permute(0, 3, 1, 2).contiguous()
            for t in input_tensors
        ]
        return self.target_module.forward(converted_tensors, meta)


@DeprecationWarning
class ComplexLossDecorator(nn.Module):
    # TODO: write test
    """
    This decorator converts feature map input (N x 2 x H x W) to complex tensor input (N x H x W).
    """

    def __init__(self, target_module: nn.Module):
        super().__init__()
        self.target_module = target_module

    def forward(self, input_tensors: torch.Tensor, meta: torch.tensor):
        converted_tensors = [
            torch.view_as_complex(torch.permute(t, (0, 2, 3, 1)).contiguous())
            for t in input_tensors
        ]
        return self.target_module.forward(converted_tensors, meta)


class BraunLoss(nn.Module):
    """
    This module implements the Braun-loss as described by Braund and Tashev in

    S. Braun and I. Tashev. “A Consolidated View of Loss Functions for Supervised Deep Learning-Based
    Speech Enhancement”. In: Proc. of TSP. Brno, Czech Republic, July 2021, pp. 72–76.
    """

    def __init__(self, loss_function: torch.nn.Module = torch.nn.MSELoss(), c=0.3, alpha=0.3):
        super().__init__()
        self.loss_function = loss_function
        self.c = c
        self.alpha = alpha

    def forward(self, batch: torch.tensor, meta: torch.tensor) -> torch.tensor:
        """
        calculated loss
        :param prediction: complex torch tensor Batch_index x Frequency_bin x Frame_index
        :param target: complex torch tensor Batch_index x Frequency_bin x Frame_index
        :return: Braun loss of output and reference
        """
        target = batch[1]
        prediction = batch[0]

        magnitude_loss = torch.nanmean(torch.pow(torch.abs(
            torch.pow(torch.abs(prediction) + torch.finfo(prediction.dtype).eps, self.c)
            - torch.pow(torch.abs(target) + torch.finfo(prediction.dtype).eps, self.c)
        ), 2))

        complex_loss = torch.nanmean(torch.pow(torch.abs(
            #torch.mul(prediction, torch.pow(torch.abs(prediction) + torch.finfo(prediction.dtype).eps, self.c - 1))
            #- torch.mul(target, torch.pow(torch.abs(target) + torch.finfo(prediction.dtype).eps, self.c - 1))
            torch.polar(torch.pow(torch.abs(target) + torch.finfo(target.dtype).eps, self.c), torch.angle(target))
            - torch.polar(torch.pow(torch.abs(prediction) + torch.finfo(prediction.dtype).eps, self.c), torch.angle(prediction))
        ), 2))

        braun_loss = (1 - self.alpha) * magnitude_loss + self.alpha * complex_loss
        return braun_loss


class LogBraunLoss(nn.Module):
    """
    This module implements the Braun-loss as described by Braund and Tashev in

    S. Braun and I. Tashev. “A Consolidated View of Loss Functions for Supervised Deep Learning-Based
    Speech Enhancement”. In: Proc. of TSP. Brno, Czech Republic, July 2021, pp. 72–76.
    """

    def __init__(self, loss_function: torch.nn.Module = torch.nn.MSELoss(), c=0.3, alpha=0.3):
        super().__init__()
        self.loss_function = loss_function
        self.c = c
        self.alpha = alpha

    def forward(self, batch: torch.tensor, meta: torch.tensor) -> torch.tensor:
        """
        calculated loss
        :param prediction: complex torch tensor Batch_index x Frequency_bin x Frame_index
        :param target: complex torch tensor Batch_index x Frequency_bin x Frame_index
        :return: Braun loss of output and reference
        """
        target = batch[1]
        prediction = batch[0]

        magnitude_loss = torch.nanmean(torch.log10(torch.nanmean(torch.flatten(torch.pow(torch.abs(
            torch.pow(torch.abs(prediction) + torch.finfo(prediction.dtype).eps, self.c)
            - torch.pow(torch.abs(target) + torch.finfo(prediction.dtype).eps, self.c)
        ), 2), 1), dim=1) + torch.finfo(prediction.dtype).eps))

        complex_loss = torch.nanmean(torch.log10(torch.nanmean(torch.flatten(torch.pow(torch.abs(
            torch.polar(torch.pow(torch.abs(target) + torch.finfo(target.dtype).eps, self.c), torch.angle(target))
            - torch.polar(torch.pow(torch.abs(prediction) + torch.finfo(prediction.dtype).eps, self.c), torch.angle(prediction))
        ), 2), 1), dim=1) + torch.finfo(prediction.dtype).eps))

        braun_loss = (1 - self.alpha) * magnitude_loss + self.alpha * complex_loss
        return 10 * braun_loss