import numpy as np
from scipy.signal import lfilter

from .quality_measure import QualityMeasure
from speechlightning.utils.signal_processing import get_VAD, get_VAD_frames


class TUBS_ERLE(QualityMeasure):
    """
    Calculation of ERLE the "TUBS" way. compatible with Black-Box components.
    """
    #TODO: write test

    NAME = "TUBS_ERLE"

    def __init__(self, sampling_rate=16000, return_EoT=False, vad: bool = False, alpha=0.99, floor_val=np.spacing(np.float64(1))):
        """
        Args:
            sampling_rate:  Audio sampling rate.
            return_EoT:     Whether to return ERLE over time.
            vad:            Whether to employ voice activity detection.
            floor_val:      Floor value to avoid DIV by small numbers.
        """
        super().__init__(TUBS_ERLE.NAME)

        self.return_EoT = return_EoT

        self.floor_val = floor_val #np.spacing(np.float32(1))
        self.vad = vad
        self.sampling_rate = sampling_rate
        self.alpha = alpha

    def measure(self, sample:np.ndarray, reference:np.ndarray, aux:any=None):
        """
        TODO
        """
        s_hat   = sample
        y       = reference
        d       = aux[0]
        e       = aux[1] if len(aux) > 1 else None

        if self.vad:
            vad_scores = get_VAD(d, 10, self.sampling_rate)

            s_hat   = get_VAD_frames(s_hat, vad_scores, 10, self.sampling_rate)
            y       = get_VAD_frames(y, vad_scores, 10, self.sampling_rate)
            d       = get_VAD_frames(d, vad_scores, 10, self.sampling_rate)
            e       = get_VAD_frames(e, vad_scores, 10, self.sampling_rate) if len(aux) > 1 else None

        if e is not None:
            ePow = e**2
        else:
            d_est = y - s_hat# estimated echo
            ePow = (d-d_est)**2

        n_len = y.size
        eot = np.zeros((n_len,))
        dPow = d**2

        b = np.array([1-self.alpha])
        a = np.array([1,-self.alpha])
        dPow = lfilter(b, a, dPow)
        ePow = lfilter(b, a, ePow)

        ePow = np.maximum(np.spacing(np.float64(1)), ePow)
        div = np.divide(dPow, ePow)
        eot = 10 * np.log10(np.maximum(div, np.spacing(np.float64(1))))
        eot[ePow <= self.floor_val] = 0
        mean_erle = np.maximum(0, np.mean(eot))

        output = {"ERLE": mean_erle}
        if self.return_EoT:
            output["EoT"] = np.maximum(0, eot)

        return output
