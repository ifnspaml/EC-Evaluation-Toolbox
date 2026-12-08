import numpy as np

from .quality_measure import QualityMeasure
from speechlightning.dataloader.utils import get_level_and_gain


class DELTA_SNR(QualityMeasure):
    """
    Calculation of deltaSNR between to signal pairs (unprocessed and processed).
    Intended for use with Black-Box components.
    """
    #TODO: write test

    NAME = "DELTA_SNR"

    def __init__(self, sampling_rate=16000):
        """
        Args:
            sampling_rate:  Audio sampling rate.
        """
        super().__init__(DELTA_SNR.NAME)

        self.sampling_rate = sampling_rate

    def measure(self, sample:np.ndarray, reference=None, aux:any = None):

        s = reference
        n = aux[0]
        s_tilde = aux[1]
        n_tilde = aux[2]

        act_lev3, _ = get_level_and_gain(s_tilde, self.sampling_rate, rms_flag=False)
        act_lev4, _ = get_level_and_gain(n_tilde, self.sampling_rate, rms_flag=True)

        snr_out = act_lev3 - act_lev4

        act_lev1, _ = get_level_and_gain(s, self.sampling_rate, rms_flag=False)
        act_lev2, _ = get_level_and_gain(n, self.sampling_rate, rms_flag=True)# Noise

        snr_in = act_lev1 - act_lev2

        return ({"delta_snr" : snr_out - snr_in})
