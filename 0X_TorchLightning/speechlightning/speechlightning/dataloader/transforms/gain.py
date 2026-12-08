from typing import Union, List

import torch

from .transforms import Transform


class GainTransform(Transform):
    """
    Apply gains to multiple components while maintaining a global maximum audio level increase.
    Best used with normalized audio signals.
    """

    NAME = 'GainTransform'

    def __init__(self,
                 gain_range: Union[List[int], List[List[int]]],
                 max_lvl: Union[None, float] = None,
                 seed=1234
                 ) -> None:
        """
        Args:
            gain_range: Range(s) in dB to pick gain from. One per signal.
            max_lvl:    (optional) maximum audio level increase (neg. dB value!). If surpassed, all levels are lowered accordingly.
            seed:       RNG seed.
        """
        #TODO: max_lvl currently min (since SNR/SER); more clear definition?

        super().__init__(seed=seed)

        if not isinstance(gain_range[0], self.LIST_TYPE):
            self.gain_range = [gain_range]
        else:
            self.gain_range = gain_range
        self.gains = torch.zeros(len(self.gain_range))
        self.max_lvl = max_lvl

    def apply_transform(self, signals, meta=None):

        i = 0
        for range in self.gain_range:
            assert len(range) == 2
            self.gains[i] = self.rng.uniform(range[0],range[1]) #random.uniform
            i += 1

        if self.max_lvl is not None:
            buffer = self.max_lvl - min(self.gains)
            if buffer > 0:
                self.gains += buffer

        for i, sig in enumerate(signals):
            signals[i] = signals[i] * (10 ** (-self.gains[i] / 20))

        return signals, dict()