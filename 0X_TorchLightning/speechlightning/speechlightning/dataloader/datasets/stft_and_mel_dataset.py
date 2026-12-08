import itertools
import os
import random
import math
from pathlib import Path
from collections import namedtuple
from typing_extensions import deprecated

import soundfile
import numpy as np
from librosa.util import normalize
from scipy.io.wavfile import read

import torch
import torch.utils.data
import torchaudio


MAX_WAV_VALUE = 32768.0
data_tuple = namedtuple("data_tuple", (
    "noisy_stft", "clean_stft", "clean_mel", "noisy_mel", "clean_time_domain_signal", "noisy_time_domain_signal",
    "metadata", "sequence_lengths"))


def load_wav(full_path: Path, sampling_rate=16000):
    """
    Load a sound file. Format can be either .wav or .raw. For .raw, PCM_16 format is assumed.
    Output is normalized to float range
    :param full_path: pathlib.Path to file to be loaded
    :param sampling_rate: file samplign rate. only used for .raw files
    :return: data as a float np.ndarray normalized to [-1,+1]
    """
    if full_path.suffix == ".wav":
        sampling_rate, data = read(full_path)
        data = data / MAX_WAV_VALUE
    elif full_path.suffix == ".raw":
        data, sampling_rate = soundfile.read(full_path, samplerate=sampling_rate, format="RAW", subtype="PCM_16",
                                             channels=1)
    return data, sampling_rate


def dynamic_range_compression(x, C=1, clip_val=1e-5):
    return np.log(np.clip(x, a_min=clip_val, a_max=None) * C)


def dynamic_range_decompression(x, C=1):
    return np.exp(x) / C


def dynamic_range_compression_torch(x, C=1, clip_val=1e-5):
    return torch.log(torch.clamp(x, min=clip_val) * C)


def dynamic_range_decompression_torch(x, C=1):
    return torch.exp(x) / C


def spectral_normalize_torch(magnitudes):
    output = dynamic_range_compression_torch(magnitudes)
    return output


def spectral_de_normalize_torch(magnitudes):
    output = dynamic_range_decompression_torch(magnitudes)
    return output


mel_basis = {}
hann_window = {}


def mel_spectrogram(y, n_fft, num_mels, sampling_rate, hop_size, win_size, fmin, fmax, center=False, normalize=True):
    if torch.min(y) < -1.:
        print('min value is ', torch.min(y))
    if torch.max(y) > 1.:
        print('max value is ', torch.max(y))

    global mel_basis, hann_window
    if (fmax, fmin, num_mels, y.device) not in mel_basis:
        #mel = librosa_mel_fn(sampling_rate, n_fft, num_mels, fmin, fmax)
        mel = torchaudio.functional.melscale_fbanks(n_fft//2+1, fmin, fmax, num_mels, sampling_rate, mel_scale='slaney', norm='slaney')
        mel_basis[(fmax, fmin, num_mels, y.device)] = mel.T.float().to(y.device)
        hann_window[str(y.device)] = torch.hann_window(win_size).to(y.device)

    y = torch.nn.functional.pad(y.unsqueeze(1), (int((n_fft - hop_size) / 2), int((n_fft - hop_size) / 2)),
                                mode='reflect')
    y = y.squeeze(1)

    spec = torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size, window=hann_window[str(y.device)],
                      center=center, pad_mode='reflect', normalized=False, onesided=True, return_complex=True)

    spec = torch.abs(spec)

    spec = torch.matmul(mel_basis[(fmax, fmin, num_mels, y.device)], spec)
    if normalize:
        spec = spectral_normalize_torch(spec)

    return spec


def mel_spec_from_stft(spec, sampling_rate, n_fft, num_mels, fmin, fmax, normalize=True):
    global mel_basis, hann_window
    if (fmax, fmin, num_mels, spec.device) not in mel_basis:
        #mel = librosa_mel_fn(sampling_rate, n_fft, num_mels, fmin, fmax)
        mel = torchaudio.functional.melscale_fbanks(n_fft//2+1, fmin, fmax, num_mels, sampling_rate, mel_scale='slaney', norm='slaney')
        mel_basis[(fmax, fmin, num_mels, spec.device)] = mel.T.float().to(spec.device)

    spec = torch.abs(spec)

    spec = torch.matmul(mel_basis[(fmax, fmin, num_mels, spec.device)].type(spec.type()), spec)
    if normalize:
        spec = spectral_normalize_torch(spec)

    return spec


def STFT_spectrogram(y, n_fft, sampling_rate, hop_size, win_size, center=False):
    if torch.min(y) < -1.:
        print('min value is ', torch.min(y))
    if torch.max(y) > 1.:
        print('max value is ', torch.max(y))

    global hann_window
    if str(y.device) not in hann_window:
        hann_window[str(y.device)] = torch.hann_window(win_size).to(y.device)

    y = torch.nn.functional.pad(y.unsqueeze(1), (int((n_fft - hop_size) / 2), int((n_fft - hop_size) / 2)),
                                mode='reflect')
    y = y.squeeze(1)

    spec = torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size, window=hann_window[str(y.device)],
                      center=center, pad_mode='reflect', normalized=False, onesided=True, return_complex=True)

    return spec


def get_dataset_filelist(a):
    with open(a.input_training_file, 'r', encoding='utf-8') as fi:
        training_files = [os.path.join(a.input_wavs_dir, x.split('|')[0] + '.wav')
                          for x in fi.read().split('\n') if len(x) > 0]

    with open(a.input_validation_file, 'r', encoding='utf-8') as fi:
        validation_files = [os.path.join(a.input_wavs_dir, x.split('|')[0] + '.wav')
                            for x in fi.read().split('\n') if len(x) > 0]
    return training_files, validation_files


def get_noisy_dataset_filelist(noisy_root, set='val', limit=None):
    noisy_root = Path(noisy_root)
    noisy_files = []
    noise_files = []
    clean_files = []

    files = itertools.chain(noisy_root.glob(set + "_noisy/**/*.raw"), noisy_root.glob(set + "_noisy/**/*.wav"))
    if limit:
        files = itertools.islice(files, limit)

    for path in files:
        speaker = path.parents[0].name
        environment = path.parents[1].name
        snr = path.parents[2].name
        filename = path.name
        noisy_files.append(path.resolve())
        noise_files.append(noisy_root.joinpath(set + '_noise', snr, environment, speaker, filename).resolve())
        clean_files.append(noisy_root.joinpath(set + '_clean', speaker, filename).resolve())

    return noisy_files, noise_files, clean_files


@deprecated('MelDataset currently not updated for new dataloader.')
class STFT_and_MelDataset(torch.utils.data.Dataset):
    """
    Legacy code.
    """
    def __init__(self, noisy, noise, clean, segment_size, n_fft, num_mels,
                 hop_size, win_size, sampling_rate, fmin, fmax, split=True, shuffle=True, n_cache_reuse=1,
                 device=None, randomize_sequence_start=True, normalize_flag=False,
                 return_list=['noisy_stft', 'noisy_mel', 'clean_mel', 'noisy_time_domain_signal',
                              'clean_time_domain_signal', 'metadata', 'sequence_lengths'],
                 normalize_mel=True, return_complex=False):
        random.seed(1234)
        if shuffle:
            all_files = list(zip(noisy, noise, clean))
            random.shuffle(all_files)
            noisy, noise, clean = zip(*all_files)

        self.noisy = noisy
        self.noise = noise
        self.clean = clean
        self.audio_files = noisy  ##
        self.segment_size = segment_size
        self.sampling_rate = sampling_rate
        self.split = split
        self.n_fft = n_fft
        self.num_mels = num_mels
        self.hop_size = hop_size
        self.win_size = win_size
        self.fmin = fmin
        self.fmax = fmax
        self.cached_wav = None
        self.n_cache_reuse = n_cache_reuse
        self._cache_ref_count = 0
        self.device = device
        self.randomize_sequence_start = randomize_sequence_start
        self.normalize_flag = normalize_flag
        self.return_list = return_list
        self.normalize_mel = normalize_mel
        self.return_complex = return_complex

    def __getitem__(self, index):
        noisy, clean = self.noisy[index], self.clean[index]
        tmpaudio = []

        return_values = {
            'noisy_stft': [],
            'clean_stft': [],
            'clean_mel': [],
            'noisy_mel': [],
            'clean_time_domain_signal': [],
            'noisy_time_domain_signal': [],
            'metadata': [],
            'sequence_lengths': [],
        }

        for i, signal in enumerate([noisy, clean]):
            filename = signal
            if self._cache_ref_count == 0:
                audio, sampling_rate = load_wav(filename)

                if self.normalize_flag:
                    audio = normalize(audio) * 0.95
                self.cached_wav = audio
                if sampling_rate != self.sampling_rate:
                    raise ValueError("{} SR doesn't match target {} SR".format(
                        sampling_rate, self.sampling_rate))
                self._cache_ref_count = self.n_cache_reuse
            else:
                audio = self.cached_wav
                self._cache_ref_count -= 1

            audio = torch.FloatTensor(audio)
            audio = audio.unsqueeze(0)

            if i == 0:
                if self.randomize_sequence_start:
                    max_audio_start = audio.size(1) - self.segment_size
                    audio_start = random.randint(0, max_audio_start)
                else:
                    audio_start = 0

                if 'metadata' in self.return_list:
                    return_values['metadata'] = {
                        'SNR': filename.parents[2].stem,
                        'noise_condition': filename.parents[1].stem,
                        'speaker': filename.parents[0].stem,
                        'utterance_id': filename.stem,

                    }

                padded_signal = (self.segment_size + (self.win_size - self.hop_size))
                num_frames = math.floor((padded_signal - self.win_size) / self.hop_size) + 1

            if self.split:
                if audio.size(1) >= self.segment_size:
                    audio = audio[:, audio_start:audio_start + self.segment_size]
                else:
                    padded_signal = (audio.size(1) + (self.win_size - self.hop_size))
                    num_frames = math.floor((padded_signal - self.win_size) / self.hop_size) + 1
                    audio = torch.nn.functional.pad(audio, (0, self.segment_size - audio.size(1)), 'constant')
            tmpaudio.append(audio)

        if 'sequence_lengths' in self.return_list:
            return_values['sequence_lengths'] = torch.tensor(num_frames, dtype=torch.int16)

        noisy = tmpaudio[0]
        clean = tmpaudio[1]
        return self.batch_from_arrays(clean, noisy, return_values['sequence_lengths'], return_values['metadata'])

    def batch_from_arrays(self, clean, noisy, seq_lenghts, metadata):
        return_values = {
            'noisy_stft': [],
            'clean_stft': [],
            'clean_mel': [],
            'noisy_mel': [],
            'clean_time_domain_signal': [],
            'noisy_time_domain_signal': [],
        }
        if 'noisy_time_domain_signal' in self.return_list:
            return_values['noisy_time_domain_signal'] = noisy.squeeze(0)
        if 'clean_time_domain_signal' in self.return_list:
            return_values['clean_time_domain_signal'] = clean.squeeze(0)
        if 'clean_mel' in self.return_list:
            clean_mel = mel_spectrogram(clean, self.n_fft, self.num_mels,
                                        self.sampling_rate, self.hop_size, self.win_size, self.fmin, self.fmax,
                                        center=False, normalize=self.normalize_mel)
            return_values['clean_mel'] = clean_mel.squeeze()
        if 'noisy_mel' in self.return_list:
            noisy_mel = mel_spectrogram(noisy, self.n_fft, self.num_mels,
                                        self.sampling_rate, self.hop_size, self.win_size, self.fmin, self.fmax,
                                        center=False, normalize=self.normalize_mel)
            return_values['noisy_mel'] = noisy_mel.squeeze()
        if 'noisy_stft' in self.return_list:
            noisy_stft = STFT_spectrogram(noisy, self.n_fft, self.sampling_rate, self.hop_size, self.win_size,
                                          center=False)
            if not self.return_complex:
                noisy_stft = torch.view_as_real(noisy_stft).contiguous()
                noisy_stft = torch.swapaxes(noisy_stft, 3, 2)
                noisy_stft = torch.concat((noisy_stft[:, :, 0, :], noisy_stft[:, 1:self.n_fft // 2, 1, :]), dim=1)
            return_values['noisy_stft'] = noisy_stft.squeeze()
        if 'clean_stft' in self.return_list:
            clean_stft = STFT_spectrogram(clean, self.n_fft, self.sampling_rate, self.hop_size, self.win_size,
                                          center=False)
            if not self.return_complex:
                clean_stft = torch.view_as_real(clean_stft).contiguous()
                clean_stft = torch.swapaxes(clean_stft, 3, 2)
                clean_stft = torch.concat((clean_stft[:, :, 0, :], clean_stft[:, 1:self.n_fft // 2, 1, :]), dim=1)
            return_values['clean_stft'] = clean_stft.squeeze()
        if 'sequence_lengths' in self.return_list:
            ...  # assert return_values['sequence_lengths'].item() <= list(return_values['clean_mel'].shape)[1]
        return data_tuple(noisy_stft=return_values['noisy_stft'], clean_stft=return_values['clean_stft'],
                          clean_mel=return_values['clean_mel'], noisy_mel=return_values['noisy_mel'],
                          clean_time_domain_signal=return_values['clean_time_domain_signal'],
                          noisy_time_domain_signal=return_values['noisy_time_domain_signal'],
                          metadata=metadata,
                          sequence_lengths=seq_lenghts)

    def __len__(self):
        return len(self.noisy)
