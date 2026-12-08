from typing import Optional

import numpy as np
from scipy.fftpack import fft, ifft

import torch

from .transforms import Transform


class DelayCompensationTransform(Transform):
    """
    Compensate delay between two signals by shifting the one forward. By default,
    assume causal compensation (add delay to second signal to match first signal).
    """

    NAME = "DelayCompTransform"

    def __init__(
            self,
            active: bool = True,
            causal: bool = True, #whether to apply only causal delay compensation
            sampling_rate: Optional[int] = 16000,
            max_delay: Optional[float] = 1.5, #maximum delay to be compensated (in seconds)
            stepsize: Optional[float] = 0.25, #frame step size for GCC-PHAT (in seconds)
            alpha: Optional[float] = 0.70, #smoothing factor for GCC-PHAT
            buffer: Optional[float] = 0.005, #buffer to be added to the estimated delay (in seconds)
            margin_change: Optional[float] = 0.01, #minimum change in delay to update the estimated delay (in seconds)
            margin_update: Optional[float] = 0.01, #maximum change in delay to consider the update stable (in seconds)
            activity_thresh: Optional[float] = 0.001, #minimum signal activity to consider for delay estimation
            fixed_signal: int = 0, #signal index to be kept fixed (0 or 1)
            seed=1234
    ):
        """
        Args:
            segment_length: (Optional) length of output segment. If None, compare input signals.
            fixed:          Whether to extract segment from file start (or at random position).
            seed:           RNG seed.
        """
        super().__init__(seed=seed)

        assert fixed_signal in [0, 1], f"fixed_signal must be 0 or 1, got {fixed_signal}"
        self.fixed_signal = fixed_signal

        self.active = active
        self.causal = causal

        c_i = 1 if causal else 2

        self.gcc_flen = int(max_delay*sampling_rate*c_i)
        self.gcc_fshift = int(stepsize*sampling_rate)

        self.overhang = int(np.ceil((self.gcc_flen/c_i)/self.gcc_fshift))

        self.alpha = alpha
        self.margin_change = margin_change * sampling_rate
        self.margin_update = margin_update * sampling_rate

        self.buffer = sampling_rate*buffer
        self.activity_thresh = activity_thresh

    def apply_transform(self, signals, meta=None):

        fixed_signal = signals[self.fixed_signal].numpy()
        moving_signal = signals[1 - self.fixed_signal].numpy()

        # pad shorter signal
        if len(fixed_signal) < len(moving_signal):
            pad_width = len(moving_signal) - len(fixed_signal)
            fixed_signal = np.pad(fixed_signal, (0, pad_width), mode='constant')
        elif len(moving_signal) < len(fixed_signal):
            pad_width = len(fixed_signal) - len(moving_signal)
            moving_signal = np.pad(moving_signal, (0, pad_width), mode='constant')

        if self.active:
            T_D = 0
            T_D_pre = 0
            start_frame = True
            last_frame_ditched = False
            f_s = np.zeros((2*self.gcc_flen)//3, dtype='complex128')

            m_aligned = moving_signal.copy() #np.zeros((len(fixed_signal),))
            m_aligned[:self.gcc_fshift + self.gcc_flen] = moving_signal[:self.gcc_fshift + self.gcc_flen]

            gcc_item_num = (len(moving_signal) // self.gcc_fshift)
            if not self.causal:
                gcc_item_num += self.gcc_flen // (2*self.gcc_fshift)
            gcc_items = np.zeros((gcc_item_num,))
            gcc_items_smoothed = np.zeros((gcc_item_num,))

            for gcc_idx in range(self.overhang, gcc_item_num):
                start_idx = gcc_idx * self.gcc_fshift - self.gcc_flen
                del_start = start_idx + self.gcc_flen + self.gcc_fshift if self.causal else start_idx + self.gcc_flen//2
                del_end = min(del_start + self.gcc_fshift, len(moving_signal))

                start_idx = max(start_idx, 0)
                end_idx = start_idx + self.gcc_flen

                signal_dist = min((np.amax(abs(moving_signal[start_idx:end_idx])), np.amax(abs(fixed_signal[start_idx:end_idx]))))

                if (gcc_idx <= gcc_item_num-self.overhang) and (signal_dist > self.activity_thresh):
                    s1 = fixed_signal[start_idx:end_idx]
                    s2 = moving_signal[start_idx:end_idx]
                    pad1 = np.zeros(end_idx-start_idx)
                    pad2 = np.zeros(end_idx-start_idx)
                    s1 = np.hstack([s1,pad1])
                    s2 = np.hstack([pad2,s2])
                    f_s1 = fft(s1)
                    start_Hz = len(f_s1)//240
                    stop_Hz = len(f_s1)//3
                    f_s1 = f_s1[start_Hz:stop_Hz]
                    f_s2 = fft(s2)
                    f_s2 = f_s2[start_Hz:stop_Hz]
                    f_s2c = np.conj(f_s2)
                    f_s[start_Hz:stop_Hz] = f_s1 * f_s2c

                    if start_frame:
                        start_frame = False
                        corr_F = f_s*(1-self.alpha)
                    else:
                        corr_F = corr_F*self.alpha + f_s*(1-self.alpha)
                    denom = abs(corr_F)
                    denom[denom < 1e-6] = 1e-6
                    corr_F = corr_F / denom
                    corr = np.abs(ifft(corr_F))[1:]

                    #point of no delay
                    pond = len(corr)//2

                    #highest peak
                    T_D_pre1 = np.argmax(corr)
                    pre_val = corr[T_D_pre1]

                    #remove peak to find next best
                    corr[max(0,T_D_pre1-500):min(len(corr),T_D_pre1+500)] *= 0

                    #align/relax:meaningful first peak?
                    if np.amax(corr) < pre_val*0.85:
                        T_D_pre = int(3*(T_D_pre1 - pond) - self.buffer)

                    if self.causal:
                        T_D_pre = max(T_D_pre, 0)

                    if abs(T_D_pre - T_D) >= self.margin_change:
                        if abs(T_D_pre - gcc_items[gcc_idx-1]) <= self.margin_update:
                            #stable change
                            T_D = T_D_pre
                        elif T_D > T_D_pre and T_D > gcc_items[gcc_idx-1]:
                            #cautious estimation: drop to lower delay compensation to avoid non-causality
                            T_D = T_D_pre
                        elif last_frame_ditched and T_D > T_D_pre:
                            #reset after silence
                            T_D = T_D_pre
                    elif abs(T_D_pre - T_D) >= self.buffer:
                        if T_D > T_D_pre and T_D > gcc_items[gcc_idx-1]:
                            #cautious estimation: drop to lower delay compensation to avoid non-causality
                            T_D = T_D_pre

                    last_frame_ditched = False
                else:
                    # if last_frame_ditched:
                    #     T_D = 0
                    # else:
                    last_frame_ditched = True

                gcc_items[gcc_idx] = T_D_pre
                gcc_items_smoothed[gcc_idx] = T_D

                if del_end-T_D < 0:
                    pass
                elif del_start-T_D < 0:
                    buffered_start = T_D-del_start
                    m_aligned[buffered_start:del_end] = moving_signal[0:del_end-buffered_start]
                elif del_end-T_D > len(moving_signal):
                    buffered_end = T_D - del_end + len(moving_signal)
                    m_aligned[del_start:buffered_end] = moving_signal[del_start-buffered_end:len(moving_signal)]
                    # len(moving_signal) + T_D - del_end + len(moving_signal) - del_start -> len(moving_signal) - (del_end + del_start - T_D)
                else:
                    m_aligned[del_start:del_end] = moving_signal[del_start-T_D:del_end-T_D]

                #TODO: smooth out frame boundaries

            try:
                assert torch.Tensor(m_aligned).shape == torch.Tensor(fixed_signal).shape
            except:
                raise ValueError(f"Aligned signal shape {torch.Tensor(m_aligned).shape} does not match original signal shape {fixed_signal.shape}")
        else:
            m_aligned = moving_signal

        if self.fixed_signal:
            return [torch.Tensor(m_aligned), torch.Tensor(fixed_signal)], dict()
        return [torch.Tensor(fixed_signal), torch.Tensor(m_aligned)], dict()
