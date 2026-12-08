from typing_extensions import deprecated

import torch


@deprecated('Deprecated class RestoreLength. Check if necessary.')
class RestoreLength(torch.nn.Module):
    """
    Function to restore signal to length of 2nd signal. Deprecated.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def forward(self, batch: torch.Tensor, meta=None):

        reference = batch[0]
        B, ref_len = reference.shape

        out = []

        for signal in batch[1:]:
            diff = ref_len - signal.shape[1]
            if diff < 0:
                signal = signal[:,:ref_len]
            elif diff > 0:
                signal = torch.concatenate((signal, torch.zeros(B, diff, device=signal.device)), dim=1)

            out.append(signal)

        return out
