"""
EchoFree neural post-filter, cf. X. Li, B. Kang, Z. Wang, Z. Zhang, M. Liu, Z. Fu, L. Xie, "EchoFree: Towards Ultra
Lightweight and Efficient Neural Acoustic Echo Cancellation", arXiv:2508.06271, 2025.
"""
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from speechlightning.models.modular_model import ModularModel


class BandFilterBank():
    """
    Triangular band filterbank (RNNoise style, overlapping neighbouring bands) for band energies and band gains.
    For 100 and 64 bands, a fixed perceptually motivated (Bark-like) partition of the 257 bins (n_fft=512) is used;
    otherwise the band edges are spaced uniformly on the Mel scale.
    """

    def __init__(self, nfilter=32, nfft=512, sr=16000,
                 lowfreq=0, highfreq=None):
        """
        :param nfilter: Number of filters in the filterbank
        :param nfft: FFT size
        :param sr: Sample rate
        :param lowfreq: Lowest frequency band edge (Mel spacing only)
        :param highfreq: Highest frequency band edge (Mel spacing only), defaults to samplerate/2
        """
        self.nfilter = nfilter
        self.freq_bins = int(nfft / 2 + 1)
        highfreq = highfreq or sr / 2

        # Calculate points with uniform spacing on Mel scale
        lowmel, highmel = self.hz2mel(lowfreq), self.hz2mel(highfreq)
        melpoints = np.linspace(lowmel, highmel, nfilter)
        hz_points = self.mel2hz(melpoints)  # Convert Mel frequency back to Hz frequency

        self.bins_list = np.floor(hz_points * nfft / sr).astype(np.int32)
        if nfilter == 100:
            self.bins_list = np.array([0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16,
                                        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
                                        34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 48,  50,  52,  54,  56,  58,  60,  62,  64,  66,  68,  70,  72,
                                        74,  76,  78,  80,  82,  84,  86,  88,  90,  92,  94,  96,  98,
                                        102, 104, 108, 112, 116, 120, 124, 128, 132, 136, 140, 146, 152,
                                        158, 164, 170, 176, 182, 188, 194, 200, 208, 216, 224, 232, 240, 257])
        elif nfilter == 64:
            self.bins_list = np.array([0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16,
                                        18, 19, 20, 21, 22, 24, 26, 28, 30, 32, 34,
                                        36, 40, 44, 48, 52, 56, 60, 64, 68, 72,
                                        76, 80, 84, 88, 92, 96, 100,
                                        104, 112, 120, 128, 136, 146, 152,
                                        158, 164, 170, 176, 182, 188, 194, 201, 208, 224, 240, 257])

    def hz2mel(self, hz, approach="Oshaghnessy"):
        """ Hz to Mels """
        return {
            "Oshaghnessy": 2595 * np.log10(1 + hz / 700.0),
            "Lindsay": 2410 * np.log10(1 + hz / 625),
        }[approach]

    def mel2hz(self, mel, approach="Oshaghnessy"):
        """ Mels to HZ """
        return {
            "Oshaghnessy": 700 * (10 ** (mel / 2595.0) - 1),
            "Lindsay": 625 * (10 ** (mel / 2410) - 1),
        }[approach]

    def get_filter_bank(self):
        # RNNoise triangular filter, cross-hatching method
        fbank = np.zeros((self.nfilter, self.freq_bins))  # (M,F)
        for i in range(self.nfilter - 1):
            band_size = (self.bins_list[i + 1] - self.bins_list[i])
            for j in range(band_size):
                frac = j / band_size
                fbank[i, self.bins_list[i] + j] = 1 - frac  # Descending
                fbank[i + 1, self.bins_list[i] + j] = frac  # Ascending
        # The first and last band windows are only half, so multiply energy by 2
        fbank[0] *= 2
        fbank[-1] *= 2
        return torch.from_numpy(fbank.astype(np.float32))

    def interp_band_gain(self, gain):
        # gain (M,T)
        gain_interp = np.zeros((self.freq_bins, gain.shape[-1]))  # (F,T)
        for i in range(self.nfilter - 1):
            band_size = (self.bins_list[i + 1] - self.bins_list[i])
            for j in range(band_size):
                frac = j / band_size
                gain_interp[self.bins_list[i] + j] = (1 - frac) * gain[i] + \
                                                     frac * gain[i + 1]

        return gain_interp


class DepthwiseConv2d(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: tuple,
                 stride: int,
                 padding: tuple,
                ):
        super().__init__()
        self.depth_conv = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels)
        self.point_conv = nn.Conv2d(in_channels, out_channels, 1)
    
    def forward(self, x):
        x = self.depth_conv(x)
        x = self.point_conv(x)
        return x


class ResidualBlock(nn.Module):
    def __init__(self,
                hidden_channels: int,
                kernel_size: tuple = (4, 3),
                stride: int = 1,
                causal: bool = True):
        super().__init__()
        self.causal = causal
        if self.causal:
            p_time = (kernel_size[0] - 1) 
        else:
            p_time = (kernel_size[0] - 1) // 2
        self.p_time = p_time
        p_freq = (kernel_size[1] - 1) // 2
        self.conv2d = nn.Conv2d(hidden_channels, hidden_channels, kernel_size, stride, (p_time, p_freq))
        self.bn = nn.BatchNorm2d(hidden_channels)
        self.act = nn.ELU()
    
    def forward(self, x):
        # x in shape of [Batch, Channel, Time, Frequency] 
        z = self.conv2d(x)
        if self.causal:
            z = z[:,:,:-self.p_time,:]
        z = self.bn(z)
        z = self.act(z)
        y = z + x
        return y


class SkipBlock(nn.Module):
    def __init__(self,
                 hidden_channels: int,
                 kernel_size: int = 1,
                 stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(hidden_channels, hidden_channels, kernel_size, stride)
    
    def forward(self, encoder_feats, decoder_feats):
        proj_feats = self.conv(encoder_feats)
        f_en, f_de = proj_feats.shape[-1], decoder_feats.shape[-1]
        if f_en > f_de:
            decoder_feats = F.pad(decoder_feats, [0, f_en-f_de])    
        out = proj_feats + decoder_feats
        return out


class SubPixelConv(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 upscale_factor: int = 2):
        super().__init__()
        self.upscale_factor = upscale_factor
        self.conv = nn.Conv2d(in_channels, out_channels * upscale_factor, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        # Apply convolution
        x = self.conv(x)  # (N, out_channels * upscale_factor, t, f)

        # Reshape for pixel shuffle on frequency axis
        N, C, T, F = x.shape
        x = x.view(N, C // self.upscale_factor, self.upscale_factor, T, F)  # (N, out_channels, upscale_factor, t, f)
        x = x.permute(0, 1, 3, 4, 2)  # (N, out_channels, t, f, upscale_factor)
        x = x.contiguous().view(N, C // self.upscale_factor, T, F * self.upscale_factor)  # (N, out_channels, t, f * upscale_factor)

        return x


class EncoderBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: tuple = (4, 3),
                 stride: tuple = (1, 2),
                 causal: bool = True,
                 use_res: bool = True
                 ):
        super().__init__()
        self.causal = causal
        if self.causal:
            p_time = (kernel_size[0] - 1)  # (K-1)*D, in this case Dilaion=1
        else:
            p_time = (kernel_size[0] - 1) // 2
        self.p_time = p_time
        self.conv2d = DepthwiseConv2d(in_channels, out_channels, kernel_size, stride, (p_time, 0))
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ELU()
        self.use_res = use_res
        if self.use_res:
            self.resblock = ResidualBlock(out_channels, causal=causal)
        
    def forward(self, x):
        z = self.conv2d(x)
        if self.causal:
            z = z[:,:,:-self.p_time,:]
        z = self.bn(z)
        z = self.act(z)
        if self.use_res:
            z = self.resblock(z)
        return z 


class BottleNeck(nn.Module):
    def __init__(self,
                 hidden_dim: int,
                 bidirectional: bool):
        super().__init__()
        self.bidirectional = bidirectional
        if bidirectional: 
            self.rnn = nn.GRU(hidden_dim, hidden_dim//2, batch_first=True, bidirectional=bidirectional)
        else:
            self.rnn = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, hidden_dim)
    
    
    def forward(self, x):
        # x in shape of [Batch, Channel, Time, Frequency]
        x = x.permute(0, 2, 1, 3)
        B, T, C, _ = x.shape 
        x = x.reshape(B, T, -1).contiguous()
        x, _ = self.rnn(x)
        x = self.fc(x)
        x = x.reshape(B, T, C, -1).permute(0, 2, 1, 3)
        return x


class DecoderBlock(nn.Module):
    def __init__(self, 
                 in_channels: int,
                 out_channels: int,
                 upscale_factor: int = 2,
                 is_last: bool = False,
                 causal: bool = True,
                 use_res: bool = True):
        super().__init__()        
        self.skip = SkipBlock(in_channels)
        self.use_res = use_res
        if self.use_res:
            self.resblock = ResidualBlock(in_channels, causal=causal)        
        self.subpixconv = SubPixelConv(in_channels, out_channels, upscale_factor)
        self.is_last = is_last
        if not is_last:
            self.bn = nn.BatchNorm2d(out_channels)
            self.act = nn.ELU()
    
    def forward(self, en, de):
        x = self.skip(en, de)
        if self.use_res:
            x = self.resblock(x)
        x = self.subpixconv(x)
        if not self.is_last:
            x = self.bn(x)
            x = self.act(x)
        return x 


class EchoFree(ModularModel):
    """
    Bark-scale U-Net post-filter: log band energies (+ first/second time derivatives of the first six bands) of two
    inputs, depthwise-separable conv encoder (microphone branch, reference branch fused after the first layer),
    GRU bottleneck, sub-pixel decoder with skip blocks, sigmoid band gains -> magnitude mask on the first input.

    Inputs: [signal to enhance, reference] STFTs [B, F, T] (paper: microphone and linear echo estimate).
    Output: [enhanced STFT [B, F, T]] (mask applied to the first input, its phase is kept).
    """

    def __init__(self,
                 n_fft=512,
                 nfilter=100,
                 in_dim: int = 112,
                 out_dim: int = 100,
                 causal: bool = True,
                 bidirectional: bool = False,
                 **kwargs):
        super().__init__(**kwargs)
        self.causal = causal

        num_layers = 4
        
        encoder_mic_channels = [1, 8, 16, 24, 32]
        encoder_ref_channels = [1, 8]
        bottleneck_channels = 32 * 6
        decoder_channels = [32, 24, 16, 8, 1]

        self.in_dim = in_dim
        self.out_dim = out_dim 
        self.num_layers = num_layers
        
        self.mic_encoders = nn.ModuleList()
        self.ref_encoders = nn.ModuleList()

        for idx in range(num_layers):
            if idx < 1:
                self.mic_encoders.append(
                    EncoderBlock(encoder_mic_channels[idx], encoder_mic_channels[idx+1], causal=causal, use_res=False)
                )
                self.ref_encoders.append(
                    EncoderBlock(encoder_ref_channels[idx], encoder_ref_channels[idx+1], causal=causal, use_res=False) 
                )
            elif idx == 1:
                self.mic_encoders.append(
                    EncoderBlock(encoder_mic_channels[idx]+encoder_ref_channels[idx], encoder_mic_channels[idx+1], causal=causal, use_res=False)
                )
            else:
                self.mic_encoders.append(
                    EncoderBlock(encoder_mic_channels[idx], encoder_mic_channels[idx+1], causal=causal, use_res=False)
                )
                                    
        self.bottleneck = BottleNeck(bottleneck_channels, bidirectional=bidirectional)
        
        self.decoders = nn.ModuleList()
        for idx in range(num_layers):
            if idx != num_layers - 1:
                self.decoders.append(
                    DecoderBlock(decoder_channels[idx], decoder_channels[idx+1], upscale_factor=2, is_last=False, causal=causal, use_res=False)
                )
            else:  # residual block only in the last decoder module
                self.decoders.append(
                    DecoderBlock(decoder_channels[idx], decoder_channels[idx+1], upscale_factor=2, is_last=True, causal=causal)
                )

        self.fc = nn.Linear(self.in_dim - 2, self.out_dim)
        self.sigmoid = nn.Sigmoid()

        # band filterbank [nfilter, n_fft//2+1] (non-persistent buffer: follows .to(device), not in the state dict)
        self.register_buffer('Fbank', BandFilterBank(nfilter=nfilter, nfft=n_fft, sr=16000).get_filter_bank(), persistent=False)

    def transform_inputs(self, X):
        """Log band energies and their time derivatives. X: [B, T, F] complex -> [B, T, 3 * nfilter]."""
        mag_square_X = torch.abs(X) ** 2

        Ex = torch.matmul(mag_square_X, self.Fbank.T)

        out_features = torch.log10(1e-2 + Ex)

        # fixed offsets of the two lowest bands (as RNNoise applies to its first two cepstral coefficients)
        out_features[:, :, 0] -= 12
        out_features[:, :, 1] -= 4

        padded_out_features = F.pad(out_features, (0, 0, 2, 0, 0, 0))
        ceps_1 = padded_out_features[:, 2:, :] - padded_out_features[:, :-2, :]
        ceps_2 = padded_out_features[:, 2:, :] - 2*padded_out_features[:, 1:-1, :] + padded_out_features[:, :-2, :]
        out_features = torch.cat([out_features, ceps_1, ceps_2], dim=-1)
        
        return out_features
    
    def forward(self,input_batch, meta_data=None):

        mic = input_batch[0].transpose(1,2)
        far = input_batch[1].transpose(1,2)

        # [B, T, F]
        out_mic = self.transform_inputs(mic).unsqueeze(1)
        out_ref = self.transform_inputs(far).unsqueeze(1)
        
        out_mic_cat = None

        mic_bfcc = out_mic[..., :100]
        mic_diff_1 = out_mic[:, :, :, 100:106]
        mic_diff_2 = out_mic[..., 200:206]
        ref_bfcc = out_ref[..., :100]
        ref_diff_1 = out_ref[..., 100:106]
        ref_diff_2 = out_ref[..., 200:206]

        out_mic = torch.concat([mic_bfcc, mic_diff_1, mic_diff_2], dim=-1)
        out_ref = torch.concat([ref_bfcc, ref_diff_1, ref_diff_2], dim=-1)
        
        encoder_out = []
        
        for i in range(self.num_layers):
            if i < 1:
                out_mic = self.mic_encoders[i](out_mic)
                out_ref = self.ref_encoders[i](out_ref)
                encoder_out.append(out_mic)
            elif i == 1:
                out_mic_cat = torch.cat([out_ref, out_mic], dim=1)
                out_mic_cat = self.mic_encoders[i](out_mic_cat)
                encoder_out.append(out_mic_cat)
            else:
                out_mic_cat = self.mic_encoders[i](out_mic_cat)
                encoder_out.append(out_mic_cat)
        
        feats = self.bottleneck(out_mic_cat)
        
        for i in range(self.num_layers):
            encoder_feat = encoder_out[self.num_layers-i-1]
            feats = self.decoders[i](encoder_feat, feats)

        gains = self.fc(feats)
        gains = torch.squeeze(gains, 1)
        gains = self.sigmoid(gains)

        mask = torch.matmul(gains, self.Fbank)

        enhanced = mask * mic

        return [enhanced.transpose(1,2)]

