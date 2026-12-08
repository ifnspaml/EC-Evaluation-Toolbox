import torch, torchaudio

from .transforms import Transform
from speechlightning.dataloader.datasets.stft_and_mel_dataset import mel_spec_from_stft


class MelTransform(Transform):
    """
    Calculates a Mel spectrogram from an STFT input. Legacy code.
    """

    Name = 'MelTransform'

    def __init__(
            self,
            n_fft: int,
            sampling_rate: int,
            num_mels: int,
            fmin: int,
            fmax: int,
            normalize: bool = True
    ):
        super().__init__()
        self.num_mels = num_mels
        self.fmin = fmin
        self.fmax = fmax
        self.n_fft = n_fft
        self.sampling_rate = sampling_rate
        self.normalize = normalize

    def apply_transform(self, signals, meta=None):

        out_sigs = list()
        for signal in signals:

            mel_spec = mel_spec_from_stft(
                signal,
                sampling_rate=self.sampling_rate,
                n_fft=self.n_fft,
                num_mels=self.num_mels,
                fmin=self.fmin,
                fmax=self.fmax,
                normalize=self.normalize
            )

            out_sigs.append(mel_spec)

        return out_sigs, dict()
    

class InverseMelTransform(Transform):
    """
    Calculates a STFT ouput from Mel spectogram, using phase from 2nd signal (e.g., MIC).
    """

    Name = 'InverseMelTransform'

    def __init__(
            self,
            n_fft: int,
            sampling_rate: int,
            num_mels: int,
            fmin: int,
            fmax: int,
            normalize='slaney',
            redundant=False
    ):
        super().__init__()

        self.inv_mel = torchaudio.transforms.InverseMelScale(n_fft, num_mels, sampling_rate, fmin, fmax, normalize)
        self.redundant = redundant
        self.n_fft = n_fft

    def apply_transform(self, signals, meta=None):

        if len(signals) > 1:
            ref_ang = torch.angle(signals[-1])
            signals = signals[:-1]
        else:
            ref_ang = None

        out_sigs = list()
        for signal in signals:
            self.inv_mel.to(signal.device)
            stft_sig = torch.sqrt(self.inv_mel(signal))
            if not self.redundant:
                stft_sig = stft_sig[:self.n_fft//2+1,:]
            if ref_ang is not None:
                stft_sig = torch.polar(stft_sig, ref_ang)
            out_sigs.append(stft_sig)

        return out_sigs, dict()