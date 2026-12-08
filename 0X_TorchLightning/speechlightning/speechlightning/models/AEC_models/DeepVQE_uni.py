"""
Implementation of the DeepVQE model for AEC, based on the paper
"DeepVQE: Real Time Deep Voice Quality Enhancement for Joint Acoustic Echo Cancellation, Noise Suppression and Dereverberation"
https://www.isca-archive.org/interspeech_2023/ristea23_interspeech.html
"""

from typing import List, Optional

import omegaconf
import numpy as np

import torch
import torch.nn as nn

from speechlightning.models.modular_model import ModularModel

LIST_TYPE = (omegaconf.listconfig.ListConfig, list, tuple)


# Causal convolution shift
# Copied from TCN paper
class Chomp1d(nn.Module):
    def __init__(self, chomp_size, chomp_axis):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size
        self.chomp_axis = chomp_axis

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        if self.chomp_axis == -1:
            return x[:, :, :, :-self.chomp_size].contiguous()
        elif self.chomp_axis == -2:
            return x[:, :, :-self.chomp_size,:].contiguous()


class Attention_Align_Block(nn.Module):
    def __init__(self, out_chann=64, max_delay_blocks=32):
        super(Attention_Align_Block, self).__init__()
        self.p_dim = out_chann
        self.max_delay_blocks = max_delay_blocks

        # FIX: LazyConv2d requires a kernel_size; projections are 1x1
        self.q_proj = nn.LazyConv2d(self.p_dim, 1)
        self.k_proj = nn.LazyConv2d(self.p_dim, 1)

        # single filter combining the p_dim similarity channels into one attention head
        # FIX: causal in time -> no left/right padding on T, pad manually in forward
        self.att_head = nn.Conv2d(self.p_dim, 1, (5,3), padding=(0,1))
        self.att_pad = (0, 0, 5-1, 0)

        self.neg_inf = -10e12

    def forward(self, xm: torch.Tensor, xf: torch.Tensor):
        '''

        :param xm:  B, C, F, T
        :param xf:  B, C, F, T
        :return: result: (B, C, F, T),  corr: (B, T, max_delay_blocks)
        '''
        b, c, f, t = xf.shape
        d = self.max_delay_blocks

        # -> b, p, f, t
        q = self.q_proj(xm)
        k = self.k_proj(xf)

        # FIX: delay padding/unfold on the time axis (was applied to dim 1 with an unset p_dim)
        k = torch.nn.functional.pad(k, (d - 1, 0))
        # b, p, f, t -> b, p, f, t, d
        k = k.unfold(-1, d, step=1)
        # FIX: dot product on the frequency axis, keeping the p similarity channels -> b, p, t, d
        corr_2D = (q.unsqueeze(-1) * k).sum(2)

        corr = self.att_head(torch.nn.functional.pad(corr_2D, self.att_pad)).squeeze(1)

        # mask for previous padd
        pos = torch.arange(t, device=k.device).unsqueeze(-1)
        delay = torch.arange(d, device=k.device).unsqueeze(0)
        corr = corr.masked_fill((delay < (d - 1 - pos)).unsqueeze(0), self.neg_inf)
        corr = torch.softmax(corr, dim=-1)

        # weighted sum on Xf
        xf = torch.nn.functional.pad(xf, (d - 1, 0))
        xf = xf.unfold(-1, d, step=1)

        # b, t, d -> b, 1, 1, t, d
        corr_ = corr.unsqueeze(1).unsqueeze(1)

        out = (corr_ * xf).sum(-1)

        return out, corr


class Encoder(nn.Module):
    """
    Class of upsample block
    """

    def __init__(self, kernel_size=(7, 5), stride_size=(2, 2), in_channels=1, out_channels=45, padding=(0, 0), add_residual=None):
        super().__init__()

        self.kernel_size = kernel_size
        self.stride_size = stride_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.padding = padding

        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                             kernel_size=self.kernel_size, stride=self.stride_size, padding=self.padding)

        self.bn = nn.BatchNorm2d(num_features=self.out_channels)

        self.leaky_relu = nn.ELU()

        if add_residual is not None:
            self.residual = True
            self.res_block = Residual_Block(**add_residual)
        else:
            self.residual = False

    def forward(self, x):
        conved = self.conv(x)
        normed = self.bn(conved)
        acted = self.leaky_relu(normed)

        if self.residual:
            res_out = self.res_block(acted)
            return res_out
        else:
            return acted


class Residual_Block(Encoder):
    """
    Class of upsample block
    """

    def __init__(self, kernel_size=(4, 3), stride_size=(1, 1), in_channels=1, out_channels=45, padding=(3, 1)):
        super().__init__(kernel_size, stride_size, out_channels, out_channels, padding)
        self.chomp = Chomp1d(self.padding[0], -2)

    def forward(self, x):
        conved = self.conv(x)
        chomped = self.chomp(conved)
        normed = self.bn(chomped)
        acted = self.leaky_relu(normed)

        return x + acted  # FIX: skip connection was missing


class PixelShuffle1D(nn.Module):
    def __init__(self, upsample_value=2):
        super().__init__()
        self.upsample = upsample_value

    def forward(self, x):
        batch_size = x.shape[0]
        short_channel_len = x.shape[1]
        frames = x.shape[2]
        short_width = x.shape[3]

        long_channel_len = short_channel_len // self.upsample
        long_width = self.upsample * short_width

        x = x.contiguous().view([batch_size, self.upsample, long_channel_len, frames, short_width])
        x = x.permute(0, 2, 3, 4, 1).contiguous()
        x = x.view(batch_size, long_channel_len, frames, long_width)

        # B x T x C x F x 2 -> B x C x T x 2F
        return x


class Subpixel_Convolution(nn.Module):
    def __init__(self, kernel_size=(4,3), in_channels=1, out_channels=None, upsample_value=2, stride_size=(1,1), padding=(3,1)) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride_size = stride_size
        self.in_channels = in_channels
        # FIX: the sub-pixel block is where the filter count changes: ci -> upsample*co -> co, 2f
        self.out_channels = (out_channels or in_channels) * upsample_value
        self.padding = padding

        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=self.out_channels,
                             kernel_size=self.kernel_size, stride=self.stride_size, padding=self.padding)
        self.chomp = Chomp1d(self.padding[0], -2)
        self.shuffle = PixelShuffle1D(upsample_value=upsample_value)

    def forward(self, x):
        upscaled = self.conv(x)
        chomped = self.chomp(upscaled)

        shuffled = self.shuffle(chomped)

        return shuffled


class VQE_Decoder(Encoder):
    """
    Class of downsample block
    """

    def __init__(self, kernel_size=(7, 5), stride_size=(2, 2), in_channels=1, in_skip=1, out_channels=45,
                 output_padding=(0, 0), padding=(0, 0), last_layer=False, add_residual=None):
        super().__init__(kernel_size, stride_size, in_channels, out_channels, padding, add_residual)

        self.last_layer = last_layer
        self.skip_connection = nn.Conv2d(in_channels=in_skip, out_channels=in_channels, kernel_size=(1, 1))
        self.upsample = Subpixel_Convolution(kernel_size=kernel_size, in_channels=in_channels,
                                             out_channels=out_channels, padding=padding)

        del self.conv  # FIX: filters change in the sub-pixel block, no extra conv afterwards

    def forward(self, x, skip):

        sc      = self.skip_connection(skip)
        c_in    = x[:,:,:,:sc.shape[3]] + sc

        if self.residual:
            c_in = self.res_block(c_in)

        upsampled = self.upsample(c_in)

        if not self.last_layer:
            normed = self.bn(upsampled)
            output = self.leaky_relu(normed)
        else:
            m_phase = upsampled / (torch.abs(upsampled) + 1e-8)
            m_mag = torch.tanh(torch.abs(upsampled))
            output = m_phase * m_mag

        return output


class CCM_block(nn.Module):
    """
    Complex convolving mask, causal in time. Layout: x [B, 2, T, F], mask [B, split*k0*k1, T, F].
    """

    def __init__(self, split=3, kernel_size=(3,3)):
        super().__init__()

        self.split = split
        self.kernel_size = kernel_size
        self.angles = [i*2*np.pi/self.split for i in range(self.split)]
        # non-persistent buffer: follows .to(device), not part of the state dict
        self.register_buffer('v', torch.polar(torch.Tensor([1]), torch.Tensor(self.angles)).contiguous().view(1,self.split,1,1,1), persistent=False)
        self.pad = ((self.kernel_size[1]-1)//2, self.kernel_size[1]//2, self.kernel_size[0]-1, 0)
        self.throw = (self.kernel_size[0]-1, self.kernel_size[1]-1)

    def forward(self, x, mask):
        mask = mask[:,:,:,:x.shape[-1]]

        b, c, t, f = mask.shape

        mask = mask.view(b, self.split, c//self.split, t, f).to(torch.complex64)

        c_mask = (self.v * mask).sum(axis=1)

        c_mask = c_mask.contiguous().view(b, self.kernel_size[0], self.kernel_size[1], t, f)

        c_x = torch.complex(x[:,0,:,:], x[:,1,:,:])

        y = torch.zeros_like(c_x)
        for i in range(self.kernel_size[0]):
            for j in range(self.kernel_size[1]):
                x_tmp = torch.nn.functional.pad(c_x, self.pad, "constant", 0)
                x_tmp = torch.roll(x_tmp, (i,j), (1,2))
                y = y + x_tmp[:,self.throw[0]:,self.throw[1]:] * c_mask[:,i,j]

        return y


######################################
class VQEBase(ModularModel):
    """
    Shared config handling for the DeepVQE modules. Tensor layout is [B, C, T, F].

    Depth is set purely by the length of the channel lists: pass c1..cN/d1..dN (or featuremap_C/featuremap_D),
    e.g. 5 blocks for DeepVQE, 4 blocks for DeepVQE-S. The far-end branch (c1_x, c2_x or featuremap_X) is merged into
    the microphone branch before encoder block merge_block (default: len(featuremap_X)).

    Only the network input is compressed (in_compo_fac); the mask is applied to the uncompressed microphone signal.
    """

    def __init__(self, cfg, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.n_fft          = cfg['n_fft']
        self.n_feature      = self.n_fft // 2 + 1
        self.sr             = getattr(cfg, 'sampling_rate', None)
        self.hop_length     = getattr(cfg, 'hop_size', None)
        self.in_compo_fac   = getattr(cfg, 'in_compo_fac', 1.0)

        self.stride_enc     = cfg['stride_enc']
        self.stride_dec     = cfg['stride_dec']
        self.kernel_enc     = cfg['kernel_enc']
        self.kernel_dec     = cfg['kernel_dec']

        self.featuremap_C   = self._channels(cfg, 'c')
        self.featuremap_D   = self._channels(cfg, 'd')
        self.featuremap_X   = getattr(cfg, 'featuremap_X', None) or [cfg['c1_x'], cfg['c2_x']]

        self.number_ed_blocks = len(self.featuremap_C)
        if len(self.featuremap_D) != self.number_ed_blocks:
            raise ValueError(f'Encoder/decoder depth mismatch: {self.number_ed_blocks} vs {len(self.featuremap_D)}.')

        # encoder block that consumes the far-end branch (concatenated on the channel axis)
        self.merge_block    = getattr(cfg, 'merge_block', len(self.featuremap_X))

        self.enc_residual   = self._per_block(getattr(cfg, 'enc_residual', False))
        self.dec_residual   = self._per_block(getattr(cfg, 'dec_residual', False))

        self.align          = getattr(cfg, 'use_align', False)

        self.causal_shift_A = self.kernel_enc[0]-1
        self.chomp_A = Chomp1d(self.causal_shift_A, -2)

        n_bott = self.n_feature
        for _ in range(self.number_ed_blocks):
            n_bott = (n_bott + 2*(self.kernel_enc[1]//2) - self.kernel_enc[1])//self.stride_enc[1] + 1
        self.n_bott = n_bott

    @staticmethod
    def _channels(cfg, prefix):
        val = getattr(cfg, f'featuremap_{prefix.upper()}', None)
        if val is not None:
            return list(val)
        out, i = [], 1
        while f'{prefix}{i}' in cfg:
            out.append(cfg[f'{prefix}{i}'])
            i += 1
        return out

    def _per_block(self, val):
        val = list(val) if isinstance(val, LIST_TYPE) else [val] * self.number_ed_blocks
        if len(val) != self.number_ed_blocks:
            raise ValueError(f'Expected {self.number_ed_blocks} per-block values, got {val}.')
        return val


class VQEEncoder(VQEBase):
    def __init__(self, cfg, *args, **kwargs) -> None:
        super().__init__(cfg, *args, **kwargs)

        self.num_in = getattr(cfg, 'num_in', 2)

        padding = (self.kernel_enc[0]-1, self.kernel_enc[1]//2)

        self.encoder_blocks = nn.ModuleList()
        for i in range(self.number_ed_blocks):
            in_channels = 2*(self.num_in-1) if i == 0 else self.featuremap_C[i-1]
            if i == self.merge_block:
                in_channels = in_channels + self.featuremap_X[-1]
            self.encoder_blocks.append(Encoder(kernel_size=self.kernel_enc, stride_size=self.stride_enc,
                                               in_channels=in_channels, out_channels=self.featuremap_C[i], padding=padding,
                                               add_residual={'out_channels': self.featuremap_C[i]} if self.enc_residual[i] else None))

        self.encoder_blocks_X = nn.ModuleList()
        for i in range(len(self.featuremap_X)):
            self.encoder_blocks_X.append(Encoder(kernel_size=self.kernel_enc, stride_size=self.stride_enc,
                                                 in_channels=2 if i == 0 else self.featuremap_X[i-1],
                                                 out_channels=self.featuremap_X[i], padding=padding))

        if self.align:
            self.att_align = Attention_Align_Block(out_chann=getattr(cfg, 'align_dim', 64),
                                                   max_delay_blocks=getattr(cfg, 'max_delay_blocks', 100))

    def forward(self, signals, meta=None):
        """
        :param signals: [mic STFT, far-end STFT], each [B, F, T] complex
        :return: [encoder outputs per block, skip connections per block]
        """
        if self.in_compo_fac != 1.0:
            #apply compression to complex
            signals = [torch.polar(torch.pow(torch.abs(sig), self.in_compo_fac), torch.angle(sig)) for sig in signals]

        mic_stft    = torch.view_as_real(signals[0]).permute(0,3,2,1)
        farend_stft = torch.view_as_real(signals[1]).permute(0,3,2,1)

        d_X = farend_stft
        for encoder_block in self.encoder_blocks_X:
            d_X = self.chomp_A(encoder_block(d_X))

        encoder_outputs: List[Optional[torch.Tensor]] = [None] * self.number_ed_blocks
        d = mic_stft
        for n, encoder_block in enumerate(self.encoder_blocks):
            if n == self.merge_block:
                if self.align:
                    d_X = self.att_align(d.transpose(2,3), d_X.transpose(2,3))[0].transpose(2,3)
                d = torch.cat((d, d_X), dim=1)
            d = self.chomp_A(encoder_block(d))
            encoder_outputs[n] = d

        # skip connections are the encoder outputs themselves
        return [encoder_outputs, encoder_outputs]


class VQEBottleneck(VQEBase):
    """
    GRU over the flattened (C x F) bottleneck features. With n_GRU_split > 1, n_GRU_split parallel GRUs of
    equal size replace the single GRU + linear projection.
    """

    def __init__(self, cfg, *args, **kwargs) -> None:
        super().__init__(cfg, *args, **kwargs)

        self.n_GRU_split = getattr(cfg, 'n_GRU_split', 1)
        n_nodes = self.featuremap_C[-1] * self.n_bott
        self.n_nodes = getattr(cfg, 'n_nodes', None) or n_nodes
        if self.n_nodes != n_nodes:
            raise ValueError(f'n_nodes={self.n_nodes} does not match the bottleneck size {self.featuremap_C[-1]}x{self.n_bott}={n_nodes}. '
                             'Remove n_nodes from the config to derive it.')

        if self.n_GRU_split > 1:
            if self.n_nodes % self.n_GRU_split:
                raise ValueError(f'Bottleneck size {self.n_nodes} is not divisible by n_GRU_split={self.n_GRU_split}.')
            node_count = self.n_nodes // self.n_GRU_split
            self.rnn1 = nn.ModuleList([nn.GRU(input_size=node_count, hidden_size=node_count, num_layers=1, batch_first=True)
                                       for _ in range(self.n_GRU_split)])
        else:
            self.rnn1 = nn.GRU(input_size=self.n_nodes, hidden_size=cfg['rnn_nodes'], num_layers=1, batch_first=True)
            self.fcBN = nn.Linear(in_features=cfg['rnn_nodes'], out_features=self.n_nodes)

    def forward(self, signals, meta=None):

        encoder_outputs = signals[0]
        encoder_outputs = encoder_outputs[-1] if isinstance(encoder_outputs, list) else encoder_outputs

        d_org = encoder_outputs.permute(0, 2, 3, 1)  # [B, C, T, F] -> [B, T, F, C]
        d_reshaped = torch.flatten(d_org, -2, -1)    # [B, T, F, C] -> [B, T, F*C]

        if self.n_GRU_split > 1:
            splits = torch.split(d_reshaped, self.n_nodes//self.n_GRU_split, -1)
            g1 = torch.concatenate([GRU_branch(split)[0] for GRU_branch, split in zip(self.rnn1, splits)], dim=-1)
        else:
            g1, _ = self.rnn1(d_reshaped)
            g1 = self.fcBN(g1)

        g1 = torch.unflatten(g1, -1, d_org.shape[-2:])
        g1 = g1.permute(0, 3, 1, 2)  # [B, T, F, C] -> [B, C, T, F]

        return [g1]


class VQEDecoder(VQEBase):
    def __init__(self, cfg, *args, **kwargs) -> None:
        super().__init__(cfg, *args, **kwargs)

        padding = (self.kernel_dec[0]-1, self.kernel_dec[1]//2)

        self.decoder_blocks = nn.ModuleList()
        for n in range(self.number_ed_blocks):
            # deepest block takes the bottleneck output, every other one the block below it
            in_channels = self.featuremap_C[-1] if n == self.number_ed_blocks - 1 else self.featuremap_D[n+1]
            self.decoder_blocks.append(VQE_Decoder(kernel_size=self.kernel_dec, stride_size=self.stride_dec,
                                                   in_channels=in_channels, in_skip=self.featuremap_C[n],
                                                   out_channels=self.featuremap_D[n], padding=padding,
                                                   last_layer=n == 0,
                                                   add_residual={'out_channels': in_channels} if self.dec_residual[n] else None))

        self.masking = CCM_block(split=getattr(cfg, 'ccm_split', 3),
                                 kernel_size=tuple(getattr(cfg, 'ccm_size', (3,3))))

        if self.featuremap_D[0] != self.masking.split * int(np.prod(self.masking.kernel_size)):
            raise ValueError(f'd1={self.featuremap_D[0]} must equal ccm_split*prod(ccm_size)='
                             f'{self.masking.split * int(np.prod(self.masking.kernel_size))}.')

    def forward(self, signals, meta=None):
        """
        :param signals: [mic STFT [B, F, T] complex (uncompressed), bottleneck output, skip connections]
        :return: [enhanced STFT [B, F, T] complex]
        """
        mic_stft = torch.view_as_real(signals[0]).permute(0,3,2,1)

        bottleneck_output, skips = signals[-2:]

        u = bottleneck_output
        for n, decoder_block in reversed(list(enumerate(self.decoder_blocks))):
            # no chomp: the sub-pixel conv chomps its own causal padding, so the block preserves T
            u = decoder_block(u, skips[n])

        enhanced_stft = self.masking(mic_stft, u)

        return [enhanced_stft.permute(0,2,1)]


class VQE(ModularModel):
    """
    Complete DeepVQE (encoder -> bottleneck -> decoder) as one module.

    Inputs: [mic STFT, far-end STFT], each [B, F, T] complex. Output: [enhanced STFT [B, F, T]].
    Weights are interchangeable with the separately wired parts.
    """

    def __init__(self, cfg, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.encoder = VQEEncoder(cfg)
        self.bottleneck = VQEBottleneck(cfg)
        self.decoder = VQEDecoder(cfg)

    def forward(self, signals, meta=None):
        encoder_outputs, skips = self.encoder(signals)
        bottleneck_output = self.bottleneck([encoder_outputs])[0]
        return self.decoder([signals[0], bottleneck_output, skips])
