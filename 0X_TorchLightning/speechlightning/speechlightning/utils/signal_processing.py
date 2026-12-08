import webrtcvad
import numpy as np

import torch


def apply_complex_mask(signal: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Multily a complex signal with a complex mask. Operates on the shapes (Real/Complex x Frequency x Time)
    :param signal: Signal to mask of shape (CxFxT)
    :param mask: Mast to apply on signal of shape (CxFxT)
    :return: Signal with applied mask of shape (CxFxT)
    """
    mask_complex_permuted = torch.view_as_complex(mask.permute((0, 2, 3, 1)).contiguous())
    input_complex_permuted = torch.view_as_complex(signal.permute((0, 2, 3, 1)).contiguous())
    masked = mask_complex_permuted * input_complex_permuted
    output = torch.permute(torch.view_as_real(masked), (0, 3, 1, 2)).contiguous()
    return output


def float2pcm(sig, dtype='int16'):
    """Convert floating point signal with a range from -1 to 1 to PCM.
    Any signal values outside the interval [-1.0, 1.0) are clipped.
    No dithering is used.
    Note that there are different possibilities for scaling floating
    point numbers to PCM numbers, this function implements just one of
    them.  For an overview of alternatives see
    http://blog.bjornroche.com/2009/12/int-float-int-its-jungle-out-there.html
    Parameters
    ----------
    sig : array_like
        Input array, must have floating point type.
    dtype : data type, optional
        Desired (integer) data type.
    Returns
    -------
    numpy.ndarray
        Integer data, scaled and clipped to the range of the given
        *dtype*.
    See Also
    --------
    pcm2float, dtype
    """
    sig = np.asarray(sig)
    if sig.dtype.kind != 'f':
        raise TypeError("'sig' must be a float array")
    dtype = np.dtype(dtype)
    if dtype.kind not in 'iu':
        raise TypeError("'dtype' must be an integer type")

    i = np.iinfo(dtype)
    abs_max = 2 ** (i.bits - 1)
    offset = i.min + abs_max
    return (sig * abs_max + offset).clip(i.min, i.max).astype(dtype)


def float_to_byte(sig):
    return float2pcm(sig, dtype='int16').tobytes()


def get_VAD(sig, frame_size, Fs_Hz, vad=None, mode=None):
    if vad is None:
        vad = webrtcvad.Vad(mode)
    num_samples = int(frame_size*Fs_Hz/1000)
    scores = list()
    for i in range(len(sig)//num_samples):
        buf = float_to_byte(sig[i*num_samples:(i+1)*num_samples])
        score = vad.is_speech(buf,Fs_Hz)
        scores.append(score)

    return scores


def get_VAD_frames(sig, VAD_scores, frame_size, Fs_Hz):
    num_samples = int(frame_size*Fs_Hz/1000)
    short_sig = list()
    for i in range(len(VAD_scores)):
        if VAD_scores[i]:
            short_sig.append(sig[i*num_samples:(i+1)*num_samples])

    return np.array(short_sig)