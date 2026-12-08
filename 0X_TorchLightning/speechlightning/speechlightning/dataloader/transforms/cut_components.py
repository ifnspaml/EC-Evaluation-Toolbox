from typing import Tuple, Optional

import torch.nn.functional as F

from .transforms import Transform


class CutCompTransform(Transform):
    """
    Cut a sequence of length of shorter first signal from second signal or cut a fixed sequence length from both.
    In any case, both output signals have the same length.
    """

    NAME = "CutCompTransform"

    def __init__(
            self,
            segment_length: Optional[int] = None,
            fixed: bool = False,
            seed=1234
    ):
        """
        Args:
            segment_length: (Optional) length of output segment. If None, compare input signals.
            fixed:          Whether to extract segment from file start (or at random position).
            seed:           RNG seed.
        """
        super().__init__(seed=seed)

        self.segment_length = segment_length
        self.fixed = fixed

    def apply_transform(self, signals, meta=None) -> Optional[Tuple]:

        sig_lens = [len(component) for component in signals]

        min_len = min(sig_lens)
        max_len = max(sig_lens)

        if self.segment_length is not None:

            if min_len < self.segment_length:
                try:
                    raise ValueError("Signals shorter than sequence length!")
                except ValueError as err:
                    print(err)
                signals = [F.pad(signal,(0,self.segment_length - max_len), mode='constant', value=0) for signal in signals]

            if self.fixed:
                start_index = 0
            else:
                max_start_index = min_len - self.segment_length
                start_index = self.rng.integers(0, max_start_index+1)

        else:
            start_index = 0

        curr_seglen = self.segment_length or min_len

        out = [signal[start_index:start_index+curr_seglen] for signal in signals]

        return out, dict()