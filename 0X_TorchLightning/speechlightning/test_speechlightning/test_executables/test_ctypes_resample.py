import unittest
import math

import soundfile as sf
import numpy as np

from speechlightning.dataloader.resampler import resampler
from speechlightning.dataloader.utils import resample
from speechlightning.utils.path_utils import get_resources


class TestResample(unittest.TestCase):
    def setUp(self) -> None:
        self.audio, self.fs = sf.read(get_resources() / "test_resources" / "speech.raw", samplerate=16000,
                                      format="RAW", subtype="PCM_16", channels=1)
        self.audio8k, _ = sf.read(get_resources() / "test_resources" / "speech8kHz.raw", samplerate=8000,
                                      format="RAW", subtype="PCM_16", channels=1)
        self.resampler = resampler()

    def test_resample(self):
        signal = resample(self.audio, self.fs, 8000)
        signal2 = self.resampler.resample(self.audio, self.fs, 8000)
        np.testing.assert_almost_equal(self.audio8k, signal, decimal=3)
        np.testing.assert_almost_equal(self.audio8k, signal2, decimal=3)

        implemented_sr_conversions = [[48, 8], [48, 16], [48, 32], [8, 48], [16, 48], [32, 48], [32, 8], [16, 32], [8, 32], [16, 8], [32,16]]

        for conversion in implemented_sr_conversions: # check if sequence length matches expectation
            signal = resample(self.audio, conversion[0]*1000, conversion[1]*1000)
            signal2 = self.resampler.resample(self.audio, conversion[0]*1000, conversion[1]*1000)
            np.testing.assert_almost_equal(signal, signal2, decimal=3)
            factor = conversion[1] / conversion[0]
            self.assertEqual(signal.shape[0], math.ceil(self.audio.shape[0] * factor))
