from pesqc2 import pesq

from .quality_measure import QualityMeasure


class PESQ(QualityMeasure):
    """
        Adapter for ITU-T P.862.2 complient with Corrigendum 2 from 2018
    """

    NAME = "PESQ"

    def __init__(self, sampling_rate=16000):
        """
        Args:
            sampling_rate:  Audio sampling rate.
        """
        super().__init__(PESQ.NAME)
        self.sampling_rate = sampling_rate

    def measure(self, sample, reference=None, aux:any = None) -> dict:
        """
        Run WB-PESQ on sample and reference
        :param sample: speech sample to test
        :param reference: clean reference signal
        :return: A dict containing the output of wideband PESQ under the key "PESQ-wb"
        """
        return {"PESQ-wb": pesq(fs=self.sampling_rate, ref=reference, deg=sample, mode='wb')}
