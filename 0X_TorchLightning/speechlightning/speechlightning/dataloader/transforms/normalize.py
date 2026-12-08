import torch

from .transforms import Transform
from speechlightning.dataloader.level_meter import LevelMeter


class NormalizeTransform(Transform):
    """
    Normalizes audio level of input signals.
    """

    NAME = 'NormalizeTransform'

    def __init__(self,
                 fs: int,
                 level: float,
                 rms_flag: bool,
                 seed: int = 1234,
                 ) -> None:
        """
        Args:
            fs:         Sampling rate of input signal.
            level:      Desired audio level.
            rms_flag:   RMS flag.
            seed:       RNG seed.
        """
        #TODO: align sr, fs

        super().__init__(seed=seed)

        self.fs = fs
        self.level = level
        self.rms_flag = rms_flag
        self.level_meter = LevelMeter()

    def apply_transform(self, signals, meta=None):

        out_sigs = list()
        for signal in signals:

            _, gain = self.level_meter.get_level_and_gain(signal=signal.cpu().detach().numpy() if isinstance(signal, torch.Tensor) else signal,
                                                        fs=self.fs, level=self.level, rms_flag=self.rms_flag)

            t_signal = signal * gain

            out_sigs.append(t_signal)

        return out_sigs, dict()