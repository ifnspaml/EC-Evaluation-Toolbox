from typing import List

import torch

import numpy as np


def get_fft_frame(signal, offset, window, framing_params):

    start_idx = offset
    end_idx = offset + framing_params['win_size']

    signal_windowed = signal[:,start_idx:end_idx] * window.to(signal.device)
    signal_fft_full = torch.fft.rfft(signal_windowed, n=framing_params['n_fft'])
    signal_fft = signal_fft_full[:, 0: framing_params['K_mask']]

    return signal_fft


class BB_Separation(torch.nn.Module):
    """
    Black-Box separation function after Fingscheidt, 2008. https://ieeexplore.ieee.org/document/4517599.
    """

    def __init__(self, audio_params:dict, *args, **kwargs) -> None:
        """
        Args:
            audio_params:  Dict with audio config (win size/hop size).
        """
        super().__init__(*args, **kwargs)

        self.audio_params = audio_params

        self.win_size   = audio_params['win_size']
        self.hop_size   = audio_params['hop_size']
        self.window     = torch.windows.blackman(self.win_size)

        win_temp = np.hstack((self.window, np.zeros(self.window.shape)))
        end_ind = int(self.win_size / self.hop_size) * self.hop_size
        start_ind = int(self.hop_size)
        self.window_norm = np.sum(win_temp[start_ind:end_ind:self.hop_size])

    def forward(self, batch: List[torch.Tensor], meta=None):

        mic, enh = batch[0].detach(), batch[1].detach()

        # self.window = self.window.to(mic.device)

        components = batch[2:]

        B = enh.size(dim=0)
        signal_length = min(mic.size(dim=1), enh.size(dim=1))

        BB_components = list()
        for comp in components:
            BB_components.append(torch.zeros(B,signal_length).to(mic.device))

        s_hat_spec = torch.stft(enh, self.win_size, hop_length=self.hop_size, win_length=self.win_size, window=self.window.to(mic.device),
                                return_complex=True, onesided=True)
        y_spec = torch.stft(mic, self.win_size, hop_length=self.hop_size, win_length=self.win_size, window=self.window.to(mic.device),
                                return_complex=True, onesided=True)

        gain_bb = torch.clip(torch.abs(s_hat_spec) / (torch.abs(y_spec) + torch.finfo(y_spec.dtype).eps), None, 1) * (torch.exp(1j * torch.angle(s_hat_spec)) / torch.exp(1j * torch.angle(y_spec)))

        for i, comp in enumerate(components):
            c_spec = torch.stft(comp.detach(), self.win_size, hop_length=self.hop_size, win_length=self.win_size, window=self.window.to(mic.device),
                                    return_complex=True, onesided=True)

            c_spec = c_spec * gain_bb

            BB_components[i] = torch.istft(c_spec, self.win_size, hop_length=self.hop_size, win_length=self.win_size, window=self.window.to(mic.device),
                                           length=signal_length)

        return BB_components

        # signal_length = mic.size()[1]
        # num_frames = math.floor((signal_length -  self.win_size) /  self.hop_size)
        # offset = 0

        # for frame_idx in range(num_frames):
        #     # compute non-redundant fft bins for current frame
        #     s_hat_fft = get_fft_frame(enh, offset, self.window, self.audio_params)

        #     #get BB components
        #     y_fft = get_fft_frame(mic, offset, self.window, self.audio_params)
        #     gain_bb = torch.clip(torch.abs(s_hat_fft) / torch.abs(y_fft), None, 1) * (torch.exp(1j * torch.angle(s_hat_fft)) / torch.exp(1j * torch.angle(y_fft)))

        #     for i, comp in enumerate(components):

        #         # compute non-redundant fft bins for current frame
        #         c_fft = get_fft_frame(comp.detach(), offset, self.window, self.audio_params)

        #         c_fft_tilde_bb = gain_bb * c_fft

        #         c_ifft_tilde_temp_bb = torch.fft.irfft(c_fft_tilde_bb)

        #         if self.window is not None:
        #             c_ifft_tilde_bb = c_ifft_tilde_temp_bb[:self.win_size] * self.window.to(c_ifft_tilde_temp_bb.device) / self.window_norm
        #         else:
        #             c_ifft_tilde_bb = c_ifft_tilde_temp_bb[:self.win_size]

        #         BB_components[i][:,offset:(offset + self.win_size)] = BB_components[i][:,offset:(offset + self.win_size)] + c_ifft_tilde_bb

        #     # increment offset by value of hop_size
        #     offset = offset + self.hop_size

        # return BB_components
