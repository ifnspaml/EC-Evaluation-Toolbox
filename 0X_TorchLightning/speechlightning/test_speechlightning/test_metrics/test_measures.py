import math
import unittest

import soundfile

from speechlightning.metrics import PESQ, DNSMOS, TUBS_ERLE, AECMOS, LSD
from speechlightning.utils.path_utils import get_resources, get_root

DEG_PATH = get_resources()/"test_resources/speech_bab_0dB.wav"
REF_PATH = get_resources()/"test_resources/speech.wav"


class TestQualityMeasures(unittest.TestCase):
    def setUp(self) -> None:
        self.deg_wav, self.sample_rate = soundfile.read(DEG_PATH)
        self.ref_wav, _ = soundfile.read(REF_PATH)

    def test_DNSMOS(self):
        """
        test values from file based DNSMOS variant
        :return:
        """
        dnsmos = DNSMOS()
        res_array = dnsmos.measure(sample=self.deg_wav)
        assert math.isclose(res_array['dnsmos.overall_quality'], 1.0888705556654712, abs_tol=1E-6)
        assert math.isclose(res_array['dnsmos.speech_quality'], 1.2046852792740734, abs_tol=1E-6)
        assert math.isclose(res_array['dnsmos.background_noise'], 1.1683466478333744, abs_tol=1E-6)

    def test_PESQ(self):
        """
        Reference value from the ITU-T P.862.2 reference implementation (incl. corrigendum 2)
        :return:
        """
        pesq = PESQ()
        res_array = pesq.measure(sample=self.deg_wav, reference=self.ref_wav)
        assert math.isclose(res_array['PESQ-wb'],1.5128041505813599, abs_tol=1E-6)


class TestAECMeasures(unittest.TestCase):
    """Sanity checks of the AEC metrics on the AEC test signals (mic = nearend + echo + noise)."""

    def setUp(self) -> None:
        load = lambda name: soundfile.read(get_resources() / "test_resources/AEC/general" / f"{name}.wav")[0]  # noqa: E731
        self.mic, self.echo, self.farend, self.nearend = (load(n) for n in ["mic", "echo", "farend", "nearend"])

    def test_ERLE(self):
        erle = TUBS_ERLE()
        no_aec = erle.measure(sample=self.mic, reference=self.mic, aux=[self.echo])['ERLE']
        aec_20dB = erle.measure(sample=self.mic - 0.9 * self.echo, reference=self.mic, aux=[self.echo])['ERLE']
        self.assertAlmostEqual(no_aec, 0.0, places=3)
        self.assertAlmostEqual(aec_20dB, 20.0, delta=0.5)

    def test_AECMOS(self):
        result = AECMOS().measure(sample=self.nearend, reference=self.mic, aux=[self.farend])
        self.assertSetEqual(set(result), {'AECMOS_echo', 'AECMOS_other'})
        for value in result.values():
            self.assertTrue(1.0 <= value <= 5.0)

    def test_LSD(self):
        lsd = LSD()
        identical = lsd.measure(sample=self.nearend, reference=self.nearend)
        distorted = lsd.measure(sample=self.mic, reference=self.nearend)
        key = next(iter(identical))
        self.assertAlmostEqual(identical[key], 0.0, places=5)
        self.assertGreater(distorted[key], identical[key])

    @unittest.skipUnless((get_root() / "speechlightning/models/other_models/wav2vec2/pytorch_model.bin").is_file(),
                         "wav2vec2 weights not downloaded (install.py)")
    def test_LPS(self):
        from speechlightning.metrics import LPS
        lps = LPS()
        n = 4 * 16000
        identical = lps.measure(sample=self.nearend[:n], reference=self.nearend[:n])
        self.assertAlmostEqual(identical['LPS'], 1.0, places=5)
