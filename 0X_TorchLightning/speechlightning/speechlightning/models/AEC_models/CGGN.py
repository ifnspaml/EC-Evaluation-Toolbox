"""
CGGN for acoustic echo cancellation, cf. Seidel et al., 2022. DOI: 10.1109/IWAENC53105.2022.9914758

The network is available as one module (CGGN) and as its three parts (CGGNEncoder, CGGNBottleneck, CGGNDecoder),
which can be wired individually in the processing graph. CGGN holds the parts as submodules 'encoder', 'bottleneck'
and 'decoder', so weights can be exchanged between both forms (see ModularModel.load_pretrained).

Tensor layout inside the network: [B, C, F, T].

Real-time mode (cfg.rt_mode=True): the modules become stateful for chunk-/frame-wise streaming. Each call continues
from the state of the previous call (GRU hidden states, CCM history); call reset_state() before a new stream.
Streaming the frames of a signal yields the same output as processing the whole signal offline. Requires kernels of
time size 1 and no normalization over time (batch_norm off or norm_type 'batch' in eval mode).
"""
import math
from typing import List, Optional

import omegaconf
from omegaconf import OmegaConf
import numpy as np

import torch
from torch import nn
from torch.nn import Conv2d, ConvTranspose2d, LeakyReLU

from speechlightning.models.modular_model import ModularModel

LIST_TYPE = (omegaconf.listconfig.ListConfig, list)

ACTIVATIONS = {
    'leakyrelu': lambda: nn.LeakyReLU(0.2),
    'relu': nn.ReLU,
    'elu': nn.ELU,
    'prelu': nn.PReLU,
    'gelu': nn.GELU,
    'silu': nn.SiLU,
    'linear': nn.Identity,
}


def get_activation(act: str) -> nn.Module:
    try:
        return ACTIVATIONS[act]()
    except KeyError:
        raise ValueError(f'Activation {act} not recognized. Options: {list(ACTIVATIONS)}.') from None


def _detach_state(state):
    if isinstance(state, (list, tuple)):
        return type(state)(_detach_state(s) for s in state)
    return state.detach()


def apply_complex_mask(signal: torch.Tensor, mask: torch.Tensor, manip: None, return_mask=False) -> torch.Tensor:
    """
    Multily a complex signal with a complex mask. Operates on the shapes (Real/Complex x Frequency x Time)
    :param signal: Signal to mask of shape (CxFxT)
    :param mask: Mast to apply on signal of shape (CxFxT)
    :return: Signal with applied mask of shape (CxFxT)
    """
    mask_complex_permuted = torch.view_as_complex(mask.permute((0, 2, 3, 1)).contiguous())
    input_complex_permuted = torch.view_as_complex(signal.permute((0, 2, 3, 1)).contiguous())

    if manip is not None:
        mask_complex_permuted = torch.polar(manip(mask_complex_permuted.abs()), mask_complex_permuted.angle())

    masked = mask_complex_permuted * input_complex_permuted
    output = torch.permute(torch.nan_to_num(torch.view_as_real(masked)), (0, 3, 1, 2)).contiguous()

    if return_mask:
        mask = torch.permute(torch.nan_to_num(torch.view_as_real(mask_complex_permuted)), (0, 3, 1, 2)).contiguous()
        return [output, mask]

    return [output]


class ChannelSwapE(torch.nn.Module):
    """
    Maps features between two models of different width, and optionally of different depth.

    in_bins/out_bins give the size of the frequency axis on each side. They are only needed
    when the two models downsample the frequency axis a different number of times, e.g. a
    5 block DeepVQE teacher (9 bins at n_fft=512) against a 4 block DeepVQE-S student
    (17 bins). Leaving them out reproduces the old class exactly, parameters included.
    """

    def __init__(self, in_channels, out_channels, dim=1, in_bins=None, out_bins=None):
        super().__init__()

        self.aligns = torch.nn.ModuleList(
            [torch.nn.ModuleList([torch.nn.Conv2d(inc, outc, (1,1), groups=math.gcd(inc, outc)) for inc, outc in zip(in_channels, out_channels)]),
            torch.nn.ModuleList([torch.nn.Conv2d(outc, inc, (1,1), groups=math.gcd(inc, outc)) for inc, outc in zip(in_channels, out_channels)])]
            )

        # nn.Identity carries no parameters, so without bin counts the state dict is
        # unchanged and old checkpoints load as before
        n = len(self.aligns[0])
        in_bins = list(in_bins) if in_bins is not None else [None] * n
        out_bins = list(out_bins) if out_bins is not None else [None] * n

        self.bin_aligns = torch.nn.ModuleList(
            [torch.nn.ModuleList([self._bin_align(inb, outb) for inb, outb in zip(in_bins, out_bins)]),
            torch.nn.ModuleList([self._bin_align(outb, inb) for inb, outb in zip(in_bins, out_bins)])]
            )

    @staticmethod
    def _bin_align(src, dst):
        if src is None or dst is None or src == dst:
            return torch.nn.Identity()
        return torch.nn.Linear(src, dst)

    def forward(self, signals, meta=None):

        if isinstance(signals[0], LIST_TYPE):
            wrap = True
        else:
            signals = [[signal] for signal in signals]
            wrap = False

        out_sigs = []
        for i in range(len(signals)):
            aligns, bin_aligns = self.aligns[i], self.bin_aligns[i]

            # the aligns are matched to the *deepest* signals, so a list that is longer than
            # the align list (a 5 block encoder against 4 configured pairs) keeps its leading
            # entries untouched instead of losing its last one. Any other case, including
            # equal lengths, pairs from the front exactly as before.
            k = max(0, len(signals[i]) - len(aligns))

            out = list(signals[i][:k])
            out += [bin_align(align(signal)) for signal, align, bin_align
                    in zip(signals[i][k:], aligns, bin_aligns)]

            out_sigs.append(out if wrap else out[0])

        return out_sigs


class ChannelSwap(torch.nn.Module):

    def __init__(self, in_channels, out_channels, dim=1):
        super().__init__()

        self.aligns = torch.nn.ModuleList(
            [torch.nn.ModuleList([torch.nn.Conv2d(inc, outc, (1,1), groups=math.gcd(inc, outc)) for inc, outc in zip(in_channels, out_channels)]),
            torch.nn.ModuleList([torch.nn.Conv2d(outc, inc, (1,1), groups=math.gcd(inc, outc)) for inc, outc in zip(in_channels, out_channels)])]
            )

    def forward(self, signals, meta=None):

        if isinstance(signals[0], LIST_TYPE):
            wrap = True
        else:
            signals = [[signal] for signal in signals]
            wrap = False

        out_sigs = []
        for i in range(len(signals)):
            out = [align(signal) for signal, align in zip(signals[i], self.aligns[i])]
            out_sigs.append(out if wrap else out[0])

        return out_sigs


class ChannelSwapExt(ChannelSwap):
    def __init__(self, in_channels, out_channels, dim=1):
        super().__init__(in_channels, out_channels, dim)

        self.aligns = torch.nn.ModuleList(
            [torch.nn.ModuleList([torch.nn.Conv2d(inc, outc, (1,1)) for inc, outc in zip(in_channels, out_channels)]),
            torch.nn.ModuleList([torch.nn.Conv2d(outc, inc, (1,1)) for inc, outc in zip(in_channels, out_channels)])]
            )


class ChannelShuffle(torch.nn.Module):

    def __init__(self, shuffle_val, dim=1):
        super().__init__()

        self.forward = self.shuffle if shuffle_val > 1 else self.unit

        self.dim = dim
        self.shuffle_val = shuffle_val

    def shuffle(self, signal):

        tmp_dim = signal.shape[self.dim] // self.shuffle_val

        signal = signal.unflatten(self.dim, (tmp_dim, self.shuffle_val)).transpose(self.dim, self.dim+1).flatten(self.dim, self.dim+1)

        return signal

    def unit(self, signal):

        return signal


class PadCausal():
    def __init__(self, padding, c_axis=1) -> None:

        if isinstance(c_axis, int):
            c_axis = [c_axis]

        self.pad_vals = []
        for i, val in enumerate(padding):
            self.pad_vals.extend([0,val] if i in c_axis else [(val+1)//2, val//2])

        self.pad_vals = self.pad_vals[::-1]

    def __call__(self, signal):
        return torch.nn.functional.pad(signal, self.pad_vals)


def _norm_layers(norm_type, out_channels, affine):
    if norm_type == 'instance':
        return [nn.InstanceNorm2d(num_features=out_channels, affine=affine or False) for _ in range(2)]
    elif norm_type == 'batch':
        return [nn.BatchNorm2d(num_features=out_channels, affine=True if affine is None else affine) for _ in range(2)]
    elif norm_type == 'group':
        return [nn.GroupNorm(num_channels=out_channels, num_groups=4, affine=True if affine is None else affine) for _ in range(2)]
    elif norm_type == 'layer':
        return [nn.GroupNorm(num_channels=out_channels, num_groups=1, affine=True if affine is None else affine) for _ in range(2)]
    raise ValueError(f'Normalization type {norm_type} not recognized.')


class EncoderBlock(torch.nn.Module):
    """
    Encoder half of the EDBLock as used in the EffCRN with skip connection convolution
    """

    def __init__(self, in_channels_encoder, out_channels, kernel_size, stride,
                 skip_conv=True, skip_channels=None, residual_conv=False, batch_norm=False, fixed_norm=False,
                 groups_high=1, groups_low=1, shuffle_high=True, shuffle_low=True,
                 norm_type='batch', act='leakyrelu', affine=None):
        super().__init__()
        self.upper_encoder_conv = Conv2d(in_channels=in_channels_encoder, out_channels=out_channels,
                                         kernel_size=kernel_size, padding='same', groups=groups_high)
        self.lower_encoder_conv = Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=kernel_size,
                                         stride=(stride, 1), padding=(int((kernel_size[0]-1) / 2), 0) if stride > 1 else 'same', groups=groups_low)

        self.skip_conv = skip_conv
        self.res_conv = residual_conv
        self.batch_norm = batch_norm

        self.act = get_activation(act)

        if skip_conv:
            skip_channels = skip_channels or out_channels
            self.skip_connection = Conv2d(in_channels=out_channels, out_channels=skip_channels, groups=math.gcd(skip_channels, out_channels),
                                        kernel_size=(1, 1))
        if residual_conv:
            self.residual_conv = Conv2d(in_channels=in_channels_encoder, out_channels=out_channels, groups=math.gcd(in_channels_encoder, out_channels),
                                        kernel_size=(1, 1), stride=(stride, 1))

        if batch_norm:
            self.bn_up, self.bn_down = _norm_layers(norm_type, out_channels, affine)

            if fixed_norm:
                #freeze norms if pretrained
                for param in [*self.bn_up.parameters(), *self.bn_down.parameters()]:
                    param.requires_grad = False

        self.pad_causal = PadCausal([0, kernel_size[1]-1])

        self.mid_shuffle = ChannelShuffle(groups_high*shuffle_high)
        self.end_shuffle = ChannelShuffle(groups_low*shuffle_low)

    def forward(self, encoder_input):
        """
        Path down the encoder side of the EDBlock
        :param encoder_input: Encoder input as (in_channels_encoder x frequency x time)
        :return: encoder output as (out_channels, frequeny/stride, time), skip connection as (out_channels, frequency, time)
        """
        encoder_intermediate = self.mid_shuffle(self.act(self.upper_encoder_conv(self.pad_causal(encoder_input))))
        if self.batch_norm:
            encoder_intermediate = self.bn_up(encoder_intermediate)
        encoder_output = self.act(self.lower_encoder_conv(self.pad_causal(encoder_intermediate)))
        if self.batch_norm:
            encoder_output = self.bn_down(encoder_output)

        skip_connection_output = self.skip_connection(encoder_intermediate) if self.skip_conv else encoder_intermediate
        if self.res_conv:
            encoder_output = encoder_output + self.residual_conv(encoder_input)

        return self.end_shuffle(encoder_output), skip_connection_output


class DecoderBlock(torch.nn.Module):
    """
    Decoder half of the EDBlock as used in the CGGN without skip connection convolution
    """

    def __init__(self, in_channels_decoder, out_channels, kernel_size, stride,
                 use_skip=True, residual_conv=False, batch_norm=False, fixed_norm=False,
                 groups_high=1, groups_low=1, shuffle_high=True, shuffle_low=True,
                 subp_conv=False, norm_type='batch', act='leakyrelu', affine=None):
        super().__init__()
        self.upper_decoder_conv = Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=kernel_size,
                                         padding='same', groups=groups_high)

        self.stride = stride
        self.subp_conv = subp_conv
        if subp_conv:
            self.subpixel_conv = Subpixel_Convolution(in_channels=in_channels_decoder, upsample_value=stride)

            self.lower_decoder_conv = ConvTranspose2d(in_channels=in_channels_decoder, out_channels=out_channels,
                                                  kernel_size=kernel_size, stride=(1, 1),
                                                  padding=(1,0), groups=groups_low)
        else:
            self.lower_decoder_conv = ConvTranspose2d(in_channels=in_channels_decoder, out_channels=out_channels,
                                                  kernel_size=kernel_size, stride=(stride, 1),
                                                  padding=(int(kernel_size[0] / 2-1), 0) if stride > 1 else (1,0), groups=groups_low)

        self.use_skip = use_skip
        self.res_conv = residual_conv
        self.batch_norm = batch_norm

        self.act = get_activation(act)

        if residual_conv:
            self.residual_conv = ConvTranspose2d(in_channels=in_channels_decoder, out_channels=out_channels, groups=math.gcd(in_channels_decoder, out_channels),
                                        kernel_size=(1, 1), output_padding=(int(kernel_size[0] / 2), 0), stride=(stride, 1))

        if batch_norm:
            self.bn_up, self.bn_down = _norm_layers(norm_type, out_channels, affine)

            if fixed_norm:
                #freeze norms if pretrained
                for param in [*self.bn_up.parameters(), *self.bn_down.parameters()]:
                    param.requires_grad = False

        self.mid_shuffle = ChannelShuffle(groups_low*shuffle_low)
        self.end_shuffle = ChannelShuffle(groups_high*shuffle_high)

    def forward(self, decoder_input, skip_connection_input=None):
        """
        Path up the decoder side of the EDBlock
        :param decoder_input: Decoder input as (in_channels_decoder x frequency x time)
        :param encoder_intermediate: skip connection as (out_channels, frequency * stride, time)
        :return: decoder output as (out_channels, frequency * stride, time)
        """
        out_size = decoder_input.size(dim=2) * self.stride
        decoder_input2 = self.subpixel_conv(decoder_input) if self.subp_conv else decoder_input

        decoder_intermediate = self.mid_shuffle(self.act(self.lower_decoder_conv(decoder_input2)[:,:,:out_size,:]))
        if self.batch_norm:
            decoder_intermediate = self.bn_down(decoder_intermediate)
        if self.use_skip:
            decoder_intermediate = decoder_intermediate + skip_connection_input
        decoder_output = self.act(self.upper_decoder_conv(decoder_intermediate))
        if self.batch_norm:
            decoder_output = self.bn_up(decoder_output)
        if self.res_conv:
            decoder_output = decoder_output + self.residual_conv(decoder_input)
        return self.end_shuffle(decoder_output)


class CCM_block(nn.Module):
    """
    Complex convolving mask: applies a (kernel_size) complex filter per TF bin, estimated by the network.
    Causal in time (past frames only). Layout: x [B, 2, F, T], mask [B, split*k0*k1, F, T].
    """

    def __init__(self, split=3, kernel_size=(3,3)):
        super().__init__()

        self.split = split
        self.kernel_size = kernel_size
        self.angles = [i*2*np.pi/self.split for i in range(self.split)]
        # non-persistent buffer: follows .to(device), not part of the state dict
        self.register_buffer('v', torch.polar(torch.Tensor([1]), torch.Tensor(self.angles)).contiguous().view(1,self.split,1,1,1), persistent=False)
        self.pad = (self.kernel_size[0]-1, 0, (self.kernel_size[1]-1)//2, self.kernel_size[1]//2)
        self.throw = (self.kernel_size[0]-1, self.kernel_size[1]-1)

    @property
    def context(self) -> int:
        """Number of past frames the output depends on."""
        return max(self.kernel_size) - 1

    def forward(self, x, mask):
        mask = mask[:,:,:,:x.shape[-1]]

        b, c, f, t = mask.shape

        mask = mask.view(b, self.split, c//self.split, f, t).to(torch.complex64)

        c_mask = (self.v * mask).sum(axis=1)

        c_mask = c_mask.contiguous().view(b, self.kernel_size[0], self.kernel_size[1], f, t)

        c_x = torch.complex(x[:,0,:,:], x[:,1,:,:])

        y = torch.zeros_like(c_x)
        for i in range(self.kernel_size[0]):
            for j in range(self.kernel_size[1]):
                x_tmp = torch.nn.functional.pad(c_x, self.pad, "constant", 0)
                x_tmp = torch.roll(x_tmp, (i,j), (1,2))
                y = y + x_tmp[:,self.throw[0]:,self.throw[1]:] * c_mask[:,i,j]

        return [torch.view_as_real(y).permute([0,3,1,2]).contiguous()]


class PixelShuffle1D(nn.Module):
    def __init__(self, upsample_value=2):
        super().__init__()
        self.upsample = upsample_value

    def forward(self, x):
        B, C, F, T = x.shape

        C2 = C // self.upsample
        F2 = self.upsample * F

        x = x.contiguous().view([B, self.upsample, C2, F, T])
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = x.view(B, C2, F2, T)

        # B x uC x F x T -> B x C x uF x T
        return x


class Subpixel_Convolution(nn.Module):
    def __init__(self, kernel_size=(3,1), in_channels=1, upsample_value=2, stride_size=(1,1), padding=(1,0)) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride_size = stride_size
        self.in_channels = in_channels
        self.out_channels = in_channels * upsample_value
        self.padding = padding

        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=self.out_channels,
                             kernel_size=self.kernel_size, stride=self.stride_size, padding=self.padding)
        self.shuffle = PixelShuffle1D(upsample_value=upsample_value)

    def forward(self, x):
        return self.shuffle(self.conv(x))


# configuration keys read by the CGGN modules (can also be passed as keyword arguments, see CGGNBase)
CGGN_CONFIG_KEYS = {
    'n_fft', 'complex_valued', 'inp_compression_factor', 'compression_technique', 'skips', 'res_convs', 'gru_skip',
    'batch_norm', 'norm_type', 'groups_high', 'groups_low', 'shuffle_high', 'shuffle_low', 'number_ed_blocks',
    'kernel_N', 'featuremap_F', 'stride', 'experimental', 'act', 'affine', 'fixed_norm', 'rt_mode', 'num_in',
    'N_split', 'featuremap_G', 'recurrent_strat', 'bn_kernel', 'output_type', 'return_aux', 'ccm_split', 'ccm_size',
}
MODULAR_MODEL_KWARGS = {'inference_mode', 'export_onnx', 'pretrained_weights'}


def split_cggn_kwargs(cfg, kwargs):
    """
    Split keyword arguments into ModularModel arguments and CGGN parameters; the latter override cfg.

    Returns: (cfg with overrides, ModularModel kwargs, CGGN parameter overrides)
    """
    model_kwargs = {k: v for k, v in kwargs.items() if k in MODULAR_MODEL_KWARGS}
    overrides = {k: v for k, v in kwargs.items() if k not in MODULAR_MODEL_KWARGS}
    unknown = sorted(set(overrides) - CGGN_CONFIG_KEYS)
    if unknown:
        raise TypeError(f'Unknown CGGN parameters {unknown}. Valid: {sorted(CGGN_CONFIG_KEYS)}.')
    if overrides:
        cfg = OmegaConf.create({**{k: cfg[k] for k in CGGN_CONFIG_KEYS if k in cfg}, **overrides})
    return cfg, model_kwargs, overrides


class CGGNBase(ModularModel):
    """
    Shared config handling of the CGGN parts.

    All parameters are read from cfg (usually ${model.framework_config}); keyword arguments with the same names
    override cfg for this module only, e.g. CGGNEncoder(cfg, featuremap_F=24, N_split=6) for a larger teacher.

    Per-block parameters (groups_*, shuffle_*, skips, stride, res_convs, kernel_N) accept
    - a scalar:                     used for every encoder and decoder block,
    - a list with one entry:        same as the entry itself,
    - a list [encoder, decoder]:    each a scalar or a per-block list.
    Kernels are given as int k (-> (k, 1)) or as tuple (k_f, k_t) from Python code.
    """

    def __init__(self, cfg, *args, **kwargs) -> None:
        cfg, model_kwargs, _ = split_cggn_kwargs(cfg, kwargs)
        super().__init__(*args, **model_kwargs)
        self.cfg = cfg

        self.cplx_valued        = getattr(cfg, 'complex_valued', True)
        self.in_compo_fac       = getattr(cfg, 'inp_compression_factor', 1.0)
        self.comp_tech          = getattr(cfg, 'compression_technique', 'model_in') if self.in_compo_fac != 0 else 'none'
        self.skips              = getattr(cfg, 'skips', True)
        self.res_convs          = getattr(cfg, 'res_convs', False)
        self.gru_skip           = getattr(cfg, 'gru_skip', False)
        self.batch_norm         = getattr(cfg, 'batch_norm', False)
        self.norm_type          = getattr(cfg, 'norm_type', 'batch')
        self.groups_high        = getattr(cfg, 'groups_high', 1)
        self.groups_low         = getattr(cfg, 'groups_low', 1)
        self.shuffle_high       = getattr(cfg, 'shuffle_high', True)
        self.shuffle_low        = getattr(cfg, 'shuffle_low', True)
        self.number_ed_blocks   = getattr(cfg, 'number_ed_blocks', 3)
        self.kernel_N           = getattr(cfg, 'kernel_N', 3)
        featuremap_F            = getattr(cfg, 'featuremap_F', 40)
        self.stride             = getattr(cfg, 'stride', 2)
        self.experimental       = getattr(cfg, 'experimental', [])
        self.act                = getattr(cfg, 'act', 'leakyrelu')
        self.affine             = getattr(cfg, 'affine', None)
        self.fixed_norm         = getattr(cfg, 'fixed_norm', False)
        self.rt_mode            = getattr(cfg, 'rt_mode', False)

        # feature maps per block: int F -> [F, 2F, ..., N*F]; flat list -> same for encoder and decoder
        if isinstance(featuremap_F, int):
            featuremap_F = [featuremap_F * i for i in range(1, self.number_ed_blocks + 1)]
        featuremap_F = [list(f) for f in featuremap_F] if isinstance(featuremap_F[0], LIST_TYPE) else [list(featuremap_F)] * 2
        self.featuremap_F = featuremap_F

        if self.comp_tech not in ['model_in', 'io', 'model', 'none', 'log']:
            raise ValueError(f'Compression technique must be model_in, io, model, log or none. Received {self.comp_tech}.')

        get_activation(self.act)  # fail early on unknown activations

        for key in ['groups_high', 'groups_low', 'shuffle_high', 'shuffle_low', 'skips', 'stride', 'res_convs', 'kernel_N']:
            val = getattr(self, key)
            if isinstance(val, LIST_TYPE):
                sides = [val[0], val[0]] if len(val) == 1 else list(val)
            else:
                sides = [val, val]
            setattr(self, key, [list(side) if isinstance(side, LIST_TYPE) else [side] * self.number_ed_blocks for side in sides])

        self.kernel_size = [[(k, 1) if isinstance(k, int) else tuple(k) for k in kern] for kern in self.kernel_N]

        #BN reduction coefficient
        self.red_coeff = int(np.prod(self.stride[0]))

        n_feature = cfg['n_fft'] // 2 + 1
        self.n_feature = n_feature
        self.N_pad = n_feature % self.red_coeff
        if self.N_pad > 0:
            self.N_pad = self.red_coeff - self.N_pad

        if self.rt_mode:
            self._check_streamable()

    def _check_streamable(self):
        kernels = [k for side in self.kernel_size for k in side]
        if any(k[1] != 1 for k in kernels):
            raise ValueError(f'rt_mode requires kernels of time size 1, got {kernels}.')
        if self.batch_norm and self.norm_type != 'batch':
            raise ValueError(f'rt_mode does not support norm_type {self.norm_type} (normalizes over time).')

    def pad_input(self, input: torch.Tensor):
        return torch.nn.functional.pad(input, (0, 0, self.N_pad, 0))


class CGGNEncoder(CGGNBase):
    def __init__(self, cfg, *args, **kwargs) -> None:
        super().__init__(cfg, *args, **kwargs)

        self.num_in = getattr(self.cfg, 'num_in', 2)

        in_ch_num = self.num_in * 2 if self.cplx_valued else self.num_in

        for key in ['groups_high', 'groups_low', 'shuffle_high', 'shuffle_low', 'skips', 'stride', 'res_convs', 'kernel_size', 'featuremap_F']:
            setattr(self, key, getattr(self, key)[0])

        self.AEC_module = nn.Module()

        self.AEC_module.encoder_blocks = torch.nn.ModuleList()

        for i in range(self.number_ed_blocks):
            encoder_block = EncoderBlock(
                in_channels_encoder=in_ch_num if i == 0 else self.featuremap_F[i-1],
                out_channels=self.featuremap_F[i],
                kernel_size=self.kernel_size[i],
                stride=self.stride[i],
                skip_conv=self.skips[i],
                residual_conv=self.res_convs[i],
                groups_high=self.groups_high[i],
                groups_low=self.groups_low[i],
                shuffle_high=self.shuffle_high[i],
                shuffle_low=self.shuffle_low[i],
                batch_norm=self.batch_norm,
                norm_type=self.norm_type,
                act=self.act,
                affine=self.affine,
                fixed_norm=self.fixed_norm
            )
            self.AEC_module.encoder_blocks.append(encoder_block)

    def forward(self, signals, meta=None):
        """
        :param signals: list of num_in STFTs [B, F, T] (complex, or real if complex_valued=False)
        :return: [encoder outputs per block, skip connections per block]
        """
        inputs = []
        for sig in signals:
            if self.comp_tech == 'log':
                c_sig = torch.log10(torch.abs(sig)+torch.finfo(sig.dtype).eps)
            elif self.comp_tech != 'none':
                c_sig = torch.pow(torch.abs(sig), self.in_compo_fac)
            else:
                c_sig = sig
            if self.comp_tech != 'none' and self.cplx_valued:
                c_sig = torch.polar(c_sig, torch.angle(sig))

            c_sig = torch.view_as_real(c_sig[:,:self.n_feature]).permute([0,3,1,2]) if self.cplx_valued else c_sig[:,:self.n_feature].unsqueeze(1)
            inputs.append(self.pad_input(c_sig))

        input_stack = torch.concatenate(inputs, dim=1)

        encoder_outputs: List[Optional[torch.Tensor]] = [None] * self.number_ed_blocks
        skips = [None] * self.number_ed_blocks
        for n, encoder_block in enumerate(self.AEC_module.encoder_blocks):
            encoder_outputs[n], skips[n] = encoder_block.forward(
                input_stack if n == 0 else encoder_outputs[n - 1]
            )

        return [encoder_outputs, skips]


class CGGNBottleneck(CGGNBase):
    """
    Convolution -> (stacked) grouped GRU/LSTM layers -> convolution.

    N_split / featuremap_G may be lists to stack several recurrent layers, each split into N_split parallel
    recurrent units of equal size with a channel shuffle in between.
    """

    def __init__(self, cfg, *args, **kwargs) -> None:
        super().__init__(cfg, *args, **kwargs)

        N_split = getattr(self.cfg, 'N_split', 10)
        self.N_split = list(N_split) if isinstance(N_split, LIST_TYPE) else [N_split]
        featuremap_G = getattr(self.cfg, 'featuremap_G', None) or [self.featuremap_F[0][0]] * len(self.N_split)
        self.featuremap_G = [featuremap_G] if isinstance(featuremap_G, int) else list(featuremap_G)
        if len(self.featuremap_G) != len(self.N_split):
            raise ValueError(f'featuremap_G {self.featuremap_G} and N_split {self.N_split} must have the same length.')

        self.rec_strat = getattr(self.cfg, 'recurrent_strat', 'GRU')
        if self.rec_strat not in ['GRU', 'LSTM']:
            raise ValueError(f'recurrent_strat must be GRU or LSTM. Received {self.rec_strat}.')
        rec_layer = nn.GRU if self.rec_strat == 'GRU' else nn.LSTM

        bn_kernel = getattr(self.cfg, 'bn_kernel', None) or [self.kernel_size[0][-1], self.kernel_size[1][-1]]
        if not isinstance(bn_kernel, LIST_TYPE):
            bn_kernel = [bn_kernel, bn_kernel]
        self.bn_kernel = [(k, 1) if isinstance(k, int) else tuple(k) for k in bn_kernel]
        if self.rt_mode and any(k[1] != 1 for k in self.bn_kernel):
            raise ValueError(f'rt_mode requires kernels of time size 1, got bn_kernel {self.bn_kernel}.')

        N_bott = (self.n_feature+self.N_pad)//self.red_coeff
        for G, split in zip(self.featuremap_G, self.N_split):
            if (N_bott * G) % split:
                raise ValueError(f'Bottleneck size {N_bott}x{G} is not divisible by N_split={split}.')
        self.N_units_GRU = [N_bott*G//split for G, split in zip(self.featuremap_G, self.N_split)]

        self.AEC_module = nn.Module()
        self.AEC_module.GRU_splits = torch.nn.ModuleList()
        for c_N_split, c_N_units_GRU in zip(self.N_split, self.N_units_GRU):
            self.AEC_module.GRU_splits.append(torch.nn.ModuleList(
                [rec_layer(input_size=c_N_units_GRU, hidden_size=c_N_units_GRU) for _ in range(c_N_split)]
            ))

        self.AEC_module.bottleneck_conv_in = nn.Conv2d(in_channels=self.featuremap_F[0][-1], out_channels=self.featuremap_G[0],
                                                       kernel_size=self.bn_kernel[0], padding='same')
        self.AEC_module.bottleneck_conv_out = nn.Conv2d(in_channels=self.featuremap_G[-1], out_channels=self.featuremap_F[1][-1],
                                                        kernel_size=self.bn_kernel[1], padding='same')

        self.gru_shuffle = torch.nn.ModuleList(
            [ChannelShuffle(N_split, 2) for N_split in self.N_split]
        )

        if self.gru_skip:
            G = self.featuremap_G[-1]
            self.AEC_module.gru_skip_conv = nn.Conv2d(in_channels=G, out_channels=G, groups=G, kernel_size=(1, 1))

        self.unflatten = torch.nn.Unflatten(-1, (self.featuremap_G[-1], N_bott))
        self.bact = get_activation(self.act)
        self.manip = nn.Tanh()

        self.reset_state()

    def reset_state(self):
        """Start a new stream (rt_mode): the next call starts from zero recurrent states."""
        self._state = None

    def _initial_state(self, batch_size: int):
        if not self.rt_mode or self._state is None or torch.onnx.is_in_onnx_export():
            return None
        h = self._state[0][0]
        h = h[0] if isinstance(h, tuple) else h
        if h.shape[1] != batch_size:
            return None  # batch size changed -> new streams
        return self._state

    def forward(self, signals, meta=None):

        encoder_outputs = signals[0]
        encoder_outputs = encoder_outputs[-1] if isinstance(encoder_outputs, list) else encoder_outputs # if all ENC outputs are passed

        bottleneck_conv_in_output: torch.Tensor = self.bact(self.AEC_module.bottleneck_conv_in(encoder_outputs))

        # [B, C, H, T] -> [T, B, C*H]
        rec_out = torch.flatten(bottleneck_conv_in_output.permute(3, 0, 1, 2), -2, -1)

        state = self._initial_state(rec_out.shape[1])
        new_state = []
        for i, (c_GRU_splits, c_N_units_GRU) in enumerate(zip(self.AEC_module.GRU_splits, self.N_units_GRU)):
            if i > 0:
                rec_out = self.gru_shuffle[i-1](rec_out)
            splits = torch.split(rec_out, c_N_units_GRU, -1)

            outputs, states = [], []
            for n, GRU_branch in enumerate(c_GRU_splits):
                out, h = GRU_branch(splits[n], None if state is None else state[i][n])
                outputs.append(out)
                states.append(h)
            rec_out = torch.concatenate(outputs, dim=-1)
            new_state.append(states)

        if self.rt_mode and not torch.onnx.is_in_onnx_export():
            self._state = _detach_state(new_state)

        # [T, B, C*H] -> [T, B, C, H] -> [B, C, H, T]
        reshaped_gru_output = self.unflatten(rec_out).permute(1, 2, 3, 0)

        if self.gru_skip:
            reshaped_gru_output = reshaped_gru_output + self.AEC_module.gru_skip_conv(reshaped_gru_output)

        bottleneck_conv_out_output: torch.Tensor = self.bact(self.AEC_module.bottleneck_conv_out(reshaped_gru_output))

        return [bottleneck_conv_out_output]


class CGGNDecoder(CGGNBase):
    def __init__(self, cfg, *args, **kwargs) -> None:
        super().__init__(cfg, *args, **kwargs)

        output_type = getattr(self.cfg, 'output_type', 'mask')
        self.return_aux = getattr(self.cfg, 'return_aux', False)

        if output_type not in ['mask', 'echo', 'mapping', 'ccm']:
            raise ValueError(f'Output type must be mask, ccm, echo, or mapping. Received {output_type}.')
        self.output_type = output_type

        if self.output_type == 'ccm':
            self.ccm = CCM_block(split=getattr(self.cfg, 'ccm_split', 3),
                                 kernel_size=tuple(getattr(self.cfg, 'ccm_size', (3,3))))

        for key in ['groups_high', 'groups_low', 'shuffle_high', 'shuffle_low', 'skips', 'stride', 'res_convs', 'kernel_size', 'featuremap_F']:
            setattr(self, key, getattr(self, key)[1])

        self.AEC_module = nn.Module()

        self.AEC_module.decoder_blocks = torch.nn.ModuleList()

        for i in range(self.number_ed_blocks):
            decoder_block = DecoderBlock(
                in_channels_decoder=self.featuremap_F[i] if i == self.number_ed_blocks - 1 else self.featuremap_F[i+1],
                out_channels=self.featuremap_F[i],
                kernel_size=self.kernel_size[i],
                stride=self.stride[i],
                use_skip=self.skips[i],
                residual_conv=self.res_convs[i],
                groups_high=self.groups_high[i],
                groups_low=self.groups_low[i],
                shuffle_high=self.shuffle_high[i],
                shuffle_low=self.shuffle_low[i],
                batch_norm=self.batch_norm,
                norm_type=self.norm_type,
                subp_conv=True if 'Subpixel' in self.experimental else False,
                act=self.act,
                affine=self.affine,
                fixed_norm=self.fixed_norm
            )
            self.AEC_module.decoder_blocks.append((decoder_block))

        self.AEC_module.post_conv = nn.Conv2d(in_channels=self.featuremap_F[0],
                                              out_channels=self.ccm.split*np.prod(self.ccm.kernel_size) if self.output_type == 'ccm' else 2 if self.cplx_valued else 1,
                                              kernel_size=self.kernel_size[-1], padding='same')

        self.l_relu = LeakyReLU(0.2)
        self.manip = nn.Tanh()

        self.reset_state()

    def reset_state(self):
        """Start a new stream (rt_mode): forget the microphone history of the CCM."""
        self._ccm_history = None

    def unpad_output(self, input: torch.Tensor):
        return input[:, :, self.N_pad:, :]

    def _apply_ccm(self, mic, mask):
        context = self.ccm.context
        if not self.rt_mode or context == 0 or torch.onnx.is_in_onnx_export():
            return self.ccm(mic, mask)

        history = self._ccm_history
        if history is None or history.shape[0] != mic.shape[0]:
            history = mic.new_zeros(*mic.shape[:-1], context)  # equals the causal zero padding of offline processing

        mic_ext = torch.cat([history, mic], dim=-1)
        mask_ext = torch.nn.functional.pad(mask[..., :mic.shape[-1]], (context, 0))
        self._ccm_history = mic_ext[..., -context:].detach()

        return [out[..., context:] for out in self.ccm(mic_ext, mask_ext)]

    def forward(self, signals, meta=None):
        """
        :param signals: [mic STFT [B, F, T] (omitted for output_type 'mapping'), bottleneck output, skip connections]
        """
        if self.output_type != 'mapping':
            mic = signals[0]
            if self.comp_tech == 'log':
                mic = torch.log10(torch.abs(mic)+torch.finfo(mic.dtype).eps)
                if self.cplx_valued:
                    mic = torch.polar(mic, torch.angle(signals[0]))
            if self.comp_tech == 'io':
                mic = torch.pow(torch.abs(mic), self.in_compo_fac)
                if self.cplx_valued:
                    mic = torch.polar(mic, torch.angle(signals[0]))
            mic = torch.view_as_real(mic[:,:self.n_feature]).permute([0,3,1,2]) if self.cplx_valued else mic[:,:self.n_feature].unsqueeze(1)
            mic = self.pad_input(mic)

        bottleneck_conv_out_output, skips = signals[-2:]

        decoder_outputs: List[Optional[torch.Tensor]] = [None] * self.number_ed_blocks
        for n, decoder_block in reversed(list(enumerate(self.AEC_module.decoder_blocks))):
            decoder_outputs[n] = decoder_block.forward(
                decoder_input=bottleneck_conv_out_output if n == self.number_ed_blocks - 1 else decoder_outputs[n + 1],
                skip_connection_input=skips[n]
            )

        post_conv_output = self.AEC_module.post_conv(decoder_outputs[0])

        if self.comp_tech == 'model':
            post_conv_output = torch.view_as_complex(post_conv_output.transpose(1,-1).contiguous())
            post_conv_output = torch.view_as_real(torch.polar(torch.pow(torch.abs(post_conv_output), 1/self.in_compo_fac), torch.angle(post_conv_output))).transpose(1,-1)

        if self.output_type == 'mask':
            output = apply_complex_mask(mic, post_conv_output, self.manip, self.return_aux)
        elif self.output_type == 'ccm':
            output = self._apply_ccm(mic, post_conv_output)
        elif self.output_type == 'echo':
            output = mic - post_conv_output
            output = [output, post_conv_output] if self.return_aux else [output]
        else: # mapping
            output = [post_conv_output]

        if self.comp_tech == 'io':
            output = [torch.view_as_complex(sig.transpose(1,-1).contiguous()) for sig in output]
            output = [torch.view_as_real(torch.polar(torch.pow(torch.abs(sig), 1/self.in_compo_fac), torch.angle(sig))).transpose(1,-1) for sig in output]

        if self.cplx_valued:
            output = [self.unpad_output(sig).permute(1,0,2,3) for sig in output]
            output = [torch.complex(sig[0],sig[1]) for sig in output]
        else:
            output = [self.unpad_output(sig).squeeze(1) for sig in output]

        return output


class CGGN(ModularModel):
    """
    Complete CGGN (encoder -> bottleneck -> decoder) as one module.

    Inputs: [mic STFT, further input STFTs (e.g. far-end reference)], each [B, F, T].
    Outputs: as CGGNDecoder. Weights are interchangeable with the separately wired parts.
    """

    def __init__(self, cfg, *args, **kwargs) -> None:
        cfg, model_kwargs, _ = split_cggn_kwargs(cfg, kwargs)
        super().__init__(*args, **model_kwargs)

        self.encoder = CGGNEncoder(cfg)
        self.bottleneck = CGGNBottleneck(cfg)
        self.decoder = CGGNDecoder(cfg)

    def forward(self, signals, meta=None):
        encoder_outputs, skips = self.encoder(signals)
        bottleneck_output = self.bottleneck([encoder_outputs])[0]
        return self.decoder([signals[0], bottleneck_output, skips])


class CGGN_VAD_module(CGGNBase):
    def __init__(self, cfg, *args, **kwargs) -> None:
        super().__init__(cfg, *args, **kwargs)

        N_bott  = (self.n_feature+self.N_pad)//self.red_coeff
        C_BN    = self.featuremap_F[0][-1]

        self.VAD1 = torch.nn.Sequential(
            torch.nn.Linear(N_bott, 16),
            torch.nn.MaxPool2d((1,4), stride=(1,4)),
        )
        self.VAD2 = torch.nn.GRU(C_BN, C_BN, batch_first=True)
        self.VAD3 = torch.nn.Sequential(
            torch.nn.Linear(4,1),
            torch.nn.Flatten(-2,-1),
            torch.nn.Linear(C_BN, 2)
        )

    def forward(self, signals, meta=None):

        vad_calc1        = self.VAD1(signals[0].transpose(-2,-1))
        B, C, T, F       = vad_calc1.shape
        vad_calc1_flat   = vad_calc1.permute(3, 0, 2, 1)          # [B, C, T, F] -> [F, B, T, C]
        vad_calc1_flat   = torch.flatten(vad_calc1_flat, -3, -2)  # [F, B, T, C] -> [F, B*T, C]
        vad_calc2, _     = self.VAD2(vad_calc1_flat)
        vad_calc2_unflat = torch.unflatten(vad_calc2 + vad_calc1_flat, 1, (B,T))   # [F, B*T, C]  -> [F, B, T, C]
        vad_calc2_unflat = vad_calc2_unflat.permute(1, 2, 3, 0)   # [F, B, T, C] -> [B, T, C, F]
        vad_calc3        = self.VAD3(vad_calc2_unflat)

        return vad_calc3.permute(0, 2, 1)
