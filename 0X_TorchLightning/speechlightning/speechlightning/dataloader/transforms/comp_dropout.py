from typing import Union, List

import torch

from .transforms import Transform


class CompDropTransform(Transform):
    """
    Defines probability of replacing entire input signal with zeros.
    """
    #TODO: add more replacement options (e.g., spec. values, random, ...).

    NAME = "CompDropTransform"

    def __init__(self,
                 drop_chance: Union[float, List[float]],
                 seed=1234
                 ) -> None:
        """
        Args:
            drop_chance:    Chance to apply dropout.
            seed:           RNG seed.
        """
        super().__init__(seed=seed)

        if not isinstance(drop_chance, self.LIST_TYPE):
            self.drop_chance = [drop_chance]
        else:
            self.drop_chance = drop_chance

    def apply_transform(self, signals, meta=None):

        for i, chance in enumerate(self.drop_chance):
            if self.rng.uniform() < chance:
                signals[i] = torch.zeros_like(signals[i])

        return signals, dict()