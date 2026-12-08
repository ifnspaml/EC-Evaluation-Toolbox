import webrtcvad

import torch

from .transforms import Transform
from speechlightning.utils.signal_processing import get_VAD


class VADTransform(Transform):
    """
    Apply gains to multiple components while maintaining a global maximum audio level increase.
    Best used with normalized audio signals.
    """

    NAME = 'VADTransform'

    def __init__(self,
                 mode: int|None = None,
                 seed=1234
                 ) -> None:
        """
        Args:
            cfg:    Audio config.
            mode:   VAD aggressiveness.
            seed:   RNG seed.
        """
        self.vad = webrtcvad.Vad(mode)

        super().__init__(seed=seed)

    def apply_transform(self, signals, meta=None):

        out_sigs = list()
        for signal in signals:
            vad_scores = []
            for i in range(signal.shape[1]):
                vad_scores.append(signal.abs().sum(0)[i] > 0)
            out_sigs.append(torch.Tensor(vad_scores))

        return out_sigs, dict()


class TimeVADTransform(Transform):
    """
    Apply gains to multiple components while maintaining a global maximum audio level increase.
    Best used with normalized audio signals.
    """

    NAME = 'VADTransform'

    def __init__(self,
                 cfg,
                 mode: int|None = None,
                 seed=1234
                 ) -> None:
        """
        Args:
            cfg:    Audio config.
            mode:   VAD aggressiveness.
            seed:   RNG seed.
        """
        self.samplingrate = cfg['sampling_rate']

        self.vad = webrtcvad.Vad(mode)

        super().__init__(seed=seed)

    def apply_transform(self, signals, meta=None):

        out_sigs = list()
        for signal in signals:
            vad_scores = get_VAD(signal.cpu().numpy(), 10, self.samplingrate, self.vad)
            out_sigs.append(torch.Tensor(vad_scores).repeat_interleave(self.samplingrate//100))

        return out_sigs, dict()