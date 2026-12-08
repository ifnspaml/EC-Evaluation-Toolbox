import unittest

import soundfile as sf

from speechlightning.dataloader.level_meter import LevelMeter
from speechlightning.dataloader.utils import get_level_and_gain
from speechlightning.dataloader.utils import get_gain
from speechlightning.utils.path_utils import get_resources


class TestActlev(unittest.TestCase):
    def setUp(self) -> None:
        self.audio, self.fs = sf.read(get_resources() / "test_resources" / "speech.raw", samplerate=16000,
                                      format="RAW", subtype="PCM_16", channels=1)
        self.level_meter = LevelMeter()

    def test_level_and_gain(self):
        level1, gain1 = get_level_and_gain(self.audio)
        gain2 = get_gain(self.audio, 16000, level=-26, rms_flag=False)
        _, gain3 = get_level_and_gain(self.audio, level=-28, rms_flag=True)
        gain4 = get_gain(self.audio, 16000, level=-28, rms_flag=True)
        level5, gain5 = self.level_meter.get_level_and_gain(self.audio)
        self.assertAlmostEqual(level1,-26.716531, places=3)
        self.assertAlmostEqual(gain1, gain2, places=3)
        self.assertAlmostEqual(gain3, gain4, places=3)
        self.assertAlmostEqual(level1, level5, places=3)
        self.assertAlmostEqual(gain1, gain5, places=3)

    def test_benchmark_speed(self):
        from timeit import default_timer as timer

        start1 = timer()
        for _ in range(0, 100):
            get_gain(self.audio, 16000, level=-26, rms_flag=False)
        end1 = timer()

        time1 = end1 - start1

        start2 = timer()
        for _ in range(0, 100):
            get_level_and_gain(self.audio)
        end2 = timer()

        time2 = end2 - start2

        start3 = timer()
        for _ in range(0, 100):
            self.level_meter.get_level_and_gain(self.audio, 16000, level=-26, rms_flag=False)
        end3 = timer()

        time3 = end3 - start3

        self.assertGreaterEqual(time1, time3)
        self.assertGreaterEqual(time2, time3)
