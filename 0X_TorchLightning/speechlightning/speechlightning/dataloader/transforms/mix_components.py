from typing import Union, List

import torch

from .transforms import Transform


class MixCompTransform(Transform):
    """
    Mixes multiple components into one signal with optional clipping.
    """

    NAME = 'MixCompTransform'

    def __init__(self,
                 clipping: Union[List[int], None],
                 strict: bool = True,
                 seed: int = 1234
                 ) -> None:
        """
        Args:
            clipping:   (optional) min/max clipping values.
            seed:       RNG seed.
        """
        super().__init__(seed=seed)

        self.clipping = clipping
        self.strict = strict

    def apply_transform(self, signals, meta=None):

        # idea: provoke error when using strict mode with different signal lengths
        if not self.strict:
            min_len = min(len(signal) for signal in signals)

            for i in range(len(signals)):
                signals[i] = signals[i][:min_len]

        mixed_signal = torch.zeros_like(signals[0])

        for signal in signals:
            mixed_signal += signal

        if self.clipping is not None:
            mixed_signal = torch.clip(mixed_signal, min=self.clipping[0], max=self.clipping[1])

        return [mixed_signal], dict()