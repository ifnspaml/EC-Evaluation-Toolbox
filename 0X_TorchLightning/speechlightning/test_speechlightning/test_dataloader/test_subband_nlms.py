import unittest

import numpy as np
import scipy.signal
import soundfile as sf
import torch

from speechlightning.dataloader import STFTTransform, InverseSTFTTransform, SubbandNLMSTransform
from speechlightning.utils import get_resources

STFT_CFG = dict(sampling_rate=16000, n_fft=512, hop_size=128, win_size=512)


def erle(echo, residual):
    return 10 * np.log10((echo ** 2).sum() / (residual ** 2).sum())


class TestSubbandNLMS(unittest.TestCase):

    def setUp(self):
        self.far = sf.read(get_resources() / "test_resources/AEC/general/farend.wav")[0]
        self.near = sf.read(get_resources() / "test_resources/AEC/general/nearend.wav")[0]
        rng = np.random.default_rng(0)
        rir = rng.standard_normal(1600) * np.exp(-np.arange(1600) / 300)
        rir[:200] = 0  # 12.5 ms delay, ~100 ms decay
        self.rir = rir
        self.echo = scipy.signal.lfilter(rir, 1, self.far)
        self.stft, self.istft = STFTTransform(STFT_CFG), InverseSTFTTransform(STFT_CFG)

    def _run(self, mic, **kwargs):
        mic_t = torch.tensor(mic, dtype=torch.float32)
        M, X = self.stft.apply_transform([mic_t, torch.tensor(self.far, dtype=torch.float32)])[0]
        E, D = SubbandNLMSTransform(return_aux=True, **kwargs).apply_transform([M, X])[0]
        self.assertTrue(torch.allclose(E + D, M, atol=1e-5))  # error + echo estimate = microphone
        return M, E, self.istft.apply_transform([E, mic_t])[0][0].numpy()

    def test_linear_echo_is_cancelled(self):
        _, _, e = self._run(self.echo)
        half = len(e) // 2
        self.assertGreater(erle(self.echo[half:], e[half:]), 20)

    def test_double_talk(self):
        """Continuous double talk: the optimized step size keeps the filter converged, the near-end speech passes."""
        _, _, e = self._run(self.echo + self.near)
        half = len(e) // 2
        self.assertGreater(erle(self.echo[half:], (e - self.near)[half:]), 15)

    def test_tracks_echo_path_change(self):
        half = len(self.far) // 2
        rir2 = 0.7 * np.roll(self.rir, 400)
        echo = np.concatenate([self.echo[:half], scipy.signal.lfilter(rir2, 1, self.far)[half:]])
        _, _, e = self._run(echo)
        self.assertGreater(erle(echo[half + 16000:], e[half + 16000:]), 5)  # re-converged after 1 s

    def test_random_smoothing_factor(self):
        nlms = SubbandNLMSTransform(smoothing_factor=[0.5, 2.0])
        draws = [nlms._draw_smoothing_factor() for _ in range(50)]
        self.assertTrue(all(0.5 <= beta <= 2.0 for beta in draws))
        self.assertGreater(len(set(draws)), 1)
        self.assertEqual(SubbandNLMSTransform()._draw_smoothing_factor(), 1.0)

    def test_parallel_filters_min_error(self):
        """Per frame and bin, the output is the smallest error of the parallel filters (4, 8, 16, 32 frames)."""
        mic = torch.tensor(self.echo + self.near, dtype=torch.float32)
        M, X = self.stft.apply_transform([mic, torch.tensor(self.far, dtype=torch.float32)])[0]
        E, D, E_all = SubbandNLMSTransform().cancel_echo(M, X, return_all=True)
        self.assertEqual(E_all.shape[0], 4)
        torch.testing.assert_close(E.abs(), E_all.abs().min(0).values)
        # single filter of the bank == the same filter run alone
        E16, _, _ = SubbandNLMSTransform(filter_length=16).cancel_echo(M, X, return_all=True)
        torch.testing.assert_close(E16, E_all[2], rtol=1e-4, atol=1e-5)

    def test_prevent_amplification(self):
        M, E, _ = self._run(self.echo + self.near, prevent_amplification=True, initial_misalignment=100.0)
        self.assertTrue(bool((E.abs() <= M.abs() + 1e-6).all()))

    def test_batched_input(self):
        mic = torch.tensor(self.echo, dtype=torch.float32)
        M, X = self.stft.apply_transform([mic, torch.tensor(self.far, dtype=torch.float32)])[0]
        nlms = SubbandNLMSTransform()
        single = nlms.apply_transform([M, X])[0][0]
        batched = nlms.apply_transform([torch.stack([M, M]), torch.stack([X, X])])[0][0]
        torch.testing.assert_close(batched[1], single, rtol=1e-4, atol=1e-4)

if __name__ == "__main__":
    unittest.main()
