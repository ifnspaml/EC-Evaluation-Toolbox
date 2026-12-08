from typing import List, Optional, Union

import torch

from .transforms import Transform


class SubbandNLMSTransform(Transform):
    """
    Linear acoustic echo canceller (LEC): NLMS per frequency bin of the STFT (subband NLMS) with jointly optimized
    normalized step-size and regularization (JO-NLMS), as **stand-in** for the actual subNLMS, which we unfortunately
    cannot share. This implementation was created by Claude Opus 5.5 based on the descriptions in our articles and
    was **not** verified against the original implementation. It is therefore not guaranteed to produce the same results 
    as the original subNLMS, but it should yield reasonable results. and allows using our provided example configs.

    Inputs:  [microphone STFT, far-end STFT], complex [..., F, T]
    Outputs: [error (echo-reduced microphone)] or, with return_aux, [error, echo estimate]
    """

    NAME = 'SubbandNLMSTransform'

    def __init__(self,
                 filter_length: Union[int, List[int]] = (4, 8, 16, 32),
                 smoothing_factor: Union[float, List[float]] = 1.0,
                 overlap_frames: int = 4,
                 initial_misalignment: float = 1.0,
                 transition_factor: float = 0.998,
                 regularization: float = 1e-3,
                 prevent_amplification: bool = False,
                 return_aux: bool = False,
                 seed: int = 1234) -> None:
        """
        Args:
            filter_length:          Filter length(s) in frames of the parallel filters (at hop 128 / 16 kHz, 32 frames
                                    cover 256 ms of echo path). Per frame and bin, the filter with the smallest error wins.
            smoothing_factor:       beta, scales the time constant of the error PSD smoothing; [low, high] draws
                                    beta ~ U[low, high] per call (training: [0.5, 2]).
            overlap_frames:         Frames spanned by one analysis window (window length / hop), part of the time constant.
            initial_misalignment:   m(0) / L, i.e. the assumed initial echo path energy per tap (relative to unit gain).
            transition_factor:      A of the echo path model w(t) = A w(t-1) + u(t); lower bound of the path uncertainty
                                    (1 - A^2) ||w_hat||^2 / L for tracking. 1 disables the bound.
            regularization:         Floor of ||x||^2 relative to the mean far-end power (numerical safety in silence).
            prevent_amplification:  Output the microphone signal in bins where all filter errors are louder.
            return_aux:             Also return the echo estimate (microphone minus output).
        """
        super().__init__(seed=seed)

        self.filter_lengths = [int(filter_length)] if isinstance(filter_length, int) else [int(L) for L in filter_length]
        self.smoothing_factor = smoothing_factor
        self.overlap_frames = overlap_frames
        self.initial_misalignment = initial_misalignment
        self.transition_factor = transition_factor
        self.regularization = regularization
        self.prevent_amplification = prevent_amplification
        self.return_aux = return_aux

    def _draw_smoothing_factor(self) -> float:
        """beta of this call (random if given as [low, high])."""
        beta = self.smoothing_factor
        if not isinstance(beta, (int, float)):
            beta = self.rng.uniform(beta[0], beta[1])
        return float(beta)

    @torch.no_grad()
    def cancel_echo(self, mic: torch.Tensor, ref: torch.Tensor, smoothing_factor: Optional[float] = None,
                    return_all: bool = False):
        """
        Run the adaptive filters over all frames.

        Args:
            mic, ref:           Complex STFTs [..., F, T].
            smoothing_factor:   beta for this call (default: drawn as configured).
            return_all:         Additionally return the errors of all filters [n_filters, ..., F, T].
        Returns:
            (error, echo estimate) of the per-bin selection (and the errors of all filters).
        """
        if mic.shape != ref.shape:
            raise ValueError(f'Microphone and far-end STFT must have the same shape, got {tuple(mic.shape)} and {tuple(ref.shape)}.')

        beta = smoothing_factor or self._draw_smoothing_factor()

        shape = mic.shape
        Y = mic.reshape(-1, shape[-1])  # [K, T], K = all bins (and batch entries)
        X = ref.reshape(-1, shape[-1])
        K, T = Y.shape
        real = Y.real.dtype
        tiny = torch.finfo(real).tiny
        lengths = self.filter_lengths
        L_max = max(lengths)

        X_past = torch.nn.functional.pad(X, (L_max - 1, 0))  # frames before the signal start are zero

        # floor of ||x||^2 relative to the far-end power of each signal (batch entries do not influence each other)
        n_bins = shape[-2] if len(shape) > 1 else 1
        power = X.abs().pow(2).reshape(-1, n_bins * T).mean(-1).repeat_interleave(n_bins)

        # all filters as one bank [n_filters, K, L_max]; filter i only uses its last L_i taps (newest frames)
        n_f = len(lengths)
        L = torch.tensor(lengths, dtype=real, device=Y.device).unsqueeze(-1)                       # [n_f, 1]
        taps = torch.arange(L_max, device=Y.device)
        mask = (taps >= L_max - L.long()).to(real).unsqueeze(1)                                    # [n_f, 1, L_max]
        xx_floor = self.regularization * L * power + tiny                                          # [n_f, K]
        alpha = 1 - torch.exp(-1 / (beta * (L + self.overlap_frames)))                            # [n_f, 1]

        W = torch.zeros(n_f, K, L_max, dtype=Y.dtype, device=Y.device)
        m = (self.initial_misalignment * L).expand(n_f, K).clone()
        sigma_u2 = torch.zeros(n_f, K, dtype=real, device=Y.device)
        sigma_v2 = torch.zeros(n_f, K, dtype=real, device=Y.device)
        E_all = torch.empty(n_f, K, T, dtype=Y.dtype, device=Y.device)
        A2 = self.transition_factor ** 2

        for t in range(T):
            x = X_past[:, t:t + L_max].unsqueeze(0) * mask                 # [n_f, K, L_max]: frames t-L_i+1 ... t
            e = Y[:, t] - (W.conj() * x).sum(-1)                           # a priori errors [n_f, K]
            xx = x.abs().pow(2).sum(-1) + xx_floor
            sigma_v2 = (1 - alpha) * sigma_v2 + alpha * e.abs().pow(2)

            p = m + L * sigma_u2
            mu = p / (p * xx + L * sigma_v2 + tiny)
            dW = (mu * e.conj()).unsqueeze(-1) * x
            W += dW
            m = p * (1 - mu * xx / L)
            sigma_u2 = torch.maximum(dW.abs().pow(2).sum(-1), (1 - A2) * W.abs().pow(2).sum(-1)) / L
            E_all[:, :, t] = e

        # per frame and bin: error of the filter with the smallest error
        best = E_all.abs().argmin(0, keepdim=True)
        E = E_all.gather(0, best)[0]

        if self.prevent_amplification:
            E = torch.where(E.abs() > Y.abs(), Y, E)
        D = Y - E

        if return_all:
            return E.reshape(shape), D.reshape(shape), E_all.reshape(len(lengths), *shape)
        return E.reshape(shape), D.reshape(shape)

    def apply_transform(self, signals, meta=None):
        error, echo_estimate = self.cancel_echo(signals[0], signals[1])
        if self.return_aux:
            return [error, echo_estimate], dict()
        return [error], dict()
