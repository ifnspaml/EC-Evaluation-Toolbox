import ctypes, copy

import numpy as np

from speechlightning.utils import get_root


class returnArray(ctypes.Structure):
    _fields_ = [
        ("array_size", ctypes.c_long),
        ("array_pointer", ctypes.POINTER(ctypes.c_short)),
    ]


class resampler():
    """
    SR resampler.
    """

    def __init__(self) -> None:
        self.clibrary = ctypes.CDLL(get_root()/"executables"/"resampling_source_code"/"resample.so")
        self.resampl = self.clibrary.resample
        self.resampl.argtypes = [ctypes.POINTER((ctypes.c_short)),   # 1D int16 array: signal
                                ctypes.c_long,                       # signal_length
                                ctypes.c_short,                      # downsampling flag
                                ctypes.c_short,                      # rate change factor
                                ]
        self.resampl.restype = returnArray

    def resample_helper(self, signal: np.ndarray, downsampling_flag: int = 0, factor: int = 2):
        ret = self.resampl((signal).ctypes.data_as(ctypes.POINTER((ctypes.c_short))), signal.shape[0], downsampling_flag, factor)
        signal = copy.copy(np.ctypeslib.as_array(ret.array_pointer, shape=(ret.array_size,)))
        return signal

    def resample(self, signal: np.ndarray, source_sr: int = 48000, target_sr: int = 16000) -> np.ndarray:
        """
            Run resampling ITU-T tool via ctypes
            :param signal: audio sample
            :param source_sr: source sampling frequency
            :param target_sr: target sampling frequency
            :return: (np.ndarray) resampled signal
        """
        signal = (signal*32768).astype('int16')

        def switch(signal, srates):
            if srates == [48, 8]:
                signal = self.resample_helper(signal, 1, 3)
                signal = self.resample_helper(signal, 1, 2)
                return signal
            elif srates == [48, 16]:
                signal = self.resample_helper(signal, 1, 3)
                return signal
            elif srates == [48, 32]:
                signal = self.resample_helper(signal, 0, 2)
                signal = self.resample_helper(signal, 1, 3)
                return signal
            elif srates == [8, 48]:
                signal = self.resample_helper(signal, 0, 2)
                signal = self.resample_helper(signal, 0, 3)
                return signal
            elif srates == [16, 48]:
                signal = self.resample_helper(signal, 0, 3)
                return signal
            elif srates == [32, 48]:
                signal = self.resample_helper(signal, 0, 3)
                signal = self.resample_helper(signal, 1, 2)
                return signal
            elif srates == [32, 8]:
                signal = self.resample_helper(signal, 1, 2)
                signal = self.resample_helper(signal, 1, 2)
                return signal
            elif srates == [16, 32]:
                signal = self.resample_helper(signal, 0, 2)
                return signal
            elif srates == [8, 32]:
                signal = self.resample_helper(signal, 0, 2)
                signal = self.resample_helper(signal, 0, 2)
                return signal
            elif srates == [16, 8] or srates == [32,16]:
                signal = self.resample_helper(signal, 1, 2)
                return signal
            elif srates[0] / srates[1] == 1/2:
                # generically implement rate changes unaccounted by the standard
                signal = self.resample_helper(signal, 0, 2)
                return signal
            elif srates[0] / srates[1] == 2:
                signal = self.resample_helper(signal, 1, 2)
                return signal
            elif srates[0] / srates[1] == 1/3:
                signal = self.resample_helper(signal, 0, 3)
                return signal
            elif srates[0] / srates[1] == 3:
                signal = self.resample_helper(signal, 1, 3)
                return signal
            elif srates[0] / srates[1] == 3/2:
                signal = self.resample_helper(signal, 0, 2)
                signal = self.resample_helper(signal, 1, 3)
                return signal
            else:
                print('not implemented')
                return None

        ret = switch(signal, [source_sr//1000, target_sr//1000])
        ret = ret.astype('float32')/32768
        return ret