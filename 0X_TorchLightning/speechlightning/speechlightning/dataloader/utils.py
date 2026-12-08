import os, re
import tempfile
import subprocess
import shutil, stat
import ctypes, copy
from typing_extensions import deprecated

import numpy as np
import soundfile as sf

from speechlightning.utils import get_root


# TODO: this should better be a singleton
ACTLEV_PATH = str(get_root() / "executables" / "actlev")
TMPDIR = str(tempfile.mkdtemp())
checked_tmp_actlev = False
tmp_actlev_path = ""


def get_gain(signal, fs, level, rms_flag):
    level = str(level)
    global checked_tmp_actlev
    if not checked_tmp_actlev:
        actlev_path = ACTLEV_PATH

        os.makedirs(TMPDIR, exist_ok=True)
        global tmp_actlev_path
        tmp_actlev_path = TMPDIR + "executables"
        shutil.copyfile(actlev_path, tmp_actlev_path)
        st = os.stat(tmp_actlev_path)
        os.chmod(tmp_actlev_path, st.st_mode | stat.S_IEXEC)
        checked_tmp_actlev = True
    os.makedirs(TMPDIR, exist_ok=True)
    sf.write(TMPDIR + 'temp.raw', signal, samplerate=fs, subtype='PCM_16')

    # calculate input SNR
    if rms_flag:
        out = subprocess.Popen([tmp_actlev_path, '-q', '-sf', str(fs), '-rms', '-lev', level, TMPDIR + 'temp.raw'],
                               stdout=subprocess.PIPE).communicate()[0]
    else:
        out = subprocess.Popen([tmp_actlev_path, '-q', '-sf', str(fs), '-lev', level, TMPDIR + 'temp.raw'],
                               stdout=subprocess.PIPE).communicate()[0]
    out_string = out.decode('utf-8')
    # print(out_string)
    out_string = out_string.replace("\t" + TMPDIR + "temp.raw\n", "")
    out_string = out_string.replace("\t\r\n", "")
    out_string = out_string.replace("Gain[]", "Gain[noUnit]")
    out_string = out_string + '  %End:'

    gain = re.search('Gain\[noUnit\]: (.*) %End:', out_string)
    gain = float(gain.group(1))

    os.remove(TMPDIR + 'temp.raw')

    return gain


class returnValues(ctypes.Structure):
    _fields_ = [
        ("level", ctypes.c_float),
        ("gain", ctypes.c_float),
    ]


@deprecated('Replaced by level_meter function.')
def get_level_and_gain(signal: np.ndarray, fs: float = 16000, level: float = -26, rms_flag: bool = 0, bits: int = 16) -> tuple[float, float]:
    """
        Run actlev ITU-T tool via ctypes.
        :param signal: speech sample
        :param fs: sampling frequency
        :param level: target level for signal
        :param rms_flag: disables active speech level calculation and measures rms level
        :param bits: bit depth of signal
        :return: (float level, float gain) level of signal and gain to achieve target level
    """
    clibrary = ctypes.CDLL(get_root()/"executables"/"actlev_source_code"/"actlev.so")
    actlev = clibrary.actlev

    actlev.argtypes = [ctypes.POINTER((ctypes.c_short)),    # 1D int16 array: signal
                       ctypes.c_long,                       # length of signal
                       ctypes.c_double,                     # target level
                       ctypes.c_long,                       # bits of signal
                       ctypes.c_char,                       # rms flag: 0 or 1
                       ctypes.c_double                      # sampling_rate
                      ]
    actlev.restype = returnValues

    signal = (signal*32768).astype('int16')
    ret = actlev((signal).ctypes.data_as(ctypes.POINTER((ctypes.c_short))), signal.shape[0], level, bits, rms_flag, fs)

    return ret.level, ret.gain


def gain_to_noise(signals, snr):
    # assert len(signals)-1==len(snr)

    for i in range(len(signals) - 1):
        signals[i + 1] = signals[i + 1] * (1 / (10 ** (snr / 20)))

    return signals


class returnArray(ctypes.Structure):
    _fields_ = [
        ("array_size", ctypes.c_long),
        ("array_pointer", ctypes.POINTER(ctypes.c_short)),
    ]


def resample_helper(clibrary: ctypes.CDLL, signal: np.ndarray, downsampling_flag: int = 0, factor: int = 2) -> np.ndarray:
    resampl = clibrary.resample
    resampl.argtypes = [ctypes.POINTER((ctypes.c_short)),   # 1D int16 array: signal
                       ctypes.c_long,                       # signal_length
                       ctypes.c_short,                      # downsampling flag
                       ctypes.c_short,                      # rate change factor
                      ]
    resampl.restype = returnArray

    ret = resampl((signal).ctypes.data_as(ctypes.POINTER((ctypes.c_short))), signal.shape[0], downsampling_flag, factor)
    signal = copy.copy(np.ctypeslib.as_array(ret.array_pointer, shape=(ret.array_size,)))
    return signal


def resample(signal: np.ndarray, source_sr: int = 48000, target_sr: int = 16000) -> np.ndarray:
    """
        Run resampling ITU-T tool via ctypes.
        :param signal: audio sample
        :param source_sr: source sampling frequency
        :param target_sr: target sampling frequency
        :return: (np.ndarray) resampled signal
    """
    clibrary = ctypes.CDLL(get_root()/"executables"/"resampling_source_code"/"resample.so")

    signal = (signal*32768).astype('int16')

    def switch(signal, srates):
        if srates == [48, 8]:
            signal = resample_helper(clibrary, signal, 1, 3)
            signal = resample_helper(clibrary, signal, 1, 2)
            return signal
        elif srates == [48, 16]:
            signal = resample_helper(clibrary, signal, 1, 3)
            return signal
        elif srates == [48, 32]:
            signal = resample_helper(clibrary, signal, 0, 2)
            signal = resample_helper(clibrary, signal, 1, 3)
            return signal
        elif srates == [8, 48]:
            signal = resample_helper(clibrary, signal, 0, 2)
            signal = resample_helper(clibrary, signal, 0, 3)
            return signal
        elif srates == [16, 48]:
            signal = resample_helper(clibrary, signal, 0, 3)
            return signal
        elif srates == [32, 48]:
            signal = resample_helper(clibrary, signal, 0, 3)
            signal = resample_helper(clibrary, signal, 1, 2)
            return signal
        elif srates == [32, 8]:
            signal = resample_helper(clibrary, signal, 1, 2)
            signal = resample_helper(clibrary, signal, 1, 2)
            return signal
        elif srates == [16, 32]:
            signal = resample_helper(clibrary, signal, 0, 2)
            return signal
        elif srates == [8, 32]:
            signal = resample_helper(clibrary, signal, 0, 2)
            signal = resample_helper(clibrary, signal, 0, 2)
            return signal
        elif srates == [16, 8] or srates == [32,16]:
            signal = resample_helper(clibrary, signal, 1, 2)
            return signal
        elif srates[0] / srates[1] == 1/2:
            # generically implement rate changes unaccounted by the standard
            signal = resample_helper(clibrary, signal, 0, 2)
            return signal
        elif srates[0] / srates[1] == 2:
            signal = resample_helper(clibrary, signal, 1, 2)
            return signal
        elif srates[0] / srates[1] == 1/3:
            signal = resample_helper(clibrary, signal, 0, 3)
            return signal
        elif srates[0] / srates[1] == 3:
            signal = resample_helper(clibrary, signal, 1, 3)
            return signal
        elif srates[0] / srates[1] == 3/2:
            signal = resample_helper(clibrary, signal, 0, 2)
            signal = resample_helper(clibrary, signal, 1, 3)
            return signal
        else:
            print('not implemented')
            return None

    ret = switch(signal, [source_sr//1000, target_sr//1000])
    ret = ret.astype('float32')/32768
    return ret