import ctypes

import numpy as np

from speechlightning.utils import get_root


class returnValues(ctypes.Structure):
    _fields_ = [
        ("level", ctypes.c_float),
        ("gain", ctypes.c_float),
    ]


class LevelMeter():
    """
    Measures audio level using the actlev function.
    """
    def __init__(self) -> None:
        self.clibrary = ctypes.CDLL(get_root()/"executables"/"actlev_source_code"/"actlev.so")
        self.actlev = self.clibrary.actlev
        self.actlev.argtypes = [ctypes.POINTER((ctypes.c_short)),    # 1D int16 array: signal
                                ctypes.c_long,                       # length of signal
                                ctypes.c_double,                     # target level
                                ctypes.c_long,                       # bits of signal
                                ctypes.c_char,                       # rms flag: 0 or 1
                                ctypes.c_double                      # sampling_rate
                                ]
        self.actlev.restype = returnValues

    def get_level_and_gain(self, signal: np.ndarray, fs: float = 16000, level: float = -26, rms_flag: bool = 0, bits: int = 16) -> tuple[float, float]:
        """
            Run actlev ITU-T tool via ctypes
            :param signal: speech sample
            :param fs: sampling frequency
            :param level: target level for signal
            :param rms_flag: disables active speech level calculation and measures rms level
            :param bits: bit depth of signal
            :return: (float level, float gain) level of signal and gain to achieve target level
        """
        signal = (signal*32768).astype('int16')
        ret = self.actlev((signal).ctypes.data_as(ctypes.POINTER((ctypes.c_short))), signal.shape[0], level, bits, rms_flag, fs)

        return ret.level, ret.gain