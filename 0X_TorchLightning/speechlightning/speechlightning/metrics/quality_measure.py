"""
Contains the base class for quality measures
"""

from collections import defaultdict

import numpy as np


class QualityMeasure:
    """
    Quality measure base class. Initializer + method for measuring
    """

    NAME = 'UnnamedMetric'

    def __init__(self, name: str = "Abstract quality measure"):
        self.name: str = name

    def measure(self, sample:np.ndarray, reference=None, aux:any = None) -> dict:
        """
        Apply the metric to either just the sample or the sample and the reference.
        Non-intrusive metrics don't require a reference.

        :param sample: The method output of which the quality is to be estimated
        :param reference: For intrusive metrics, a reference to compare to
        :return: a dictionary containing one or multiple measure values with name
        :param aux: any auxilary data required for metric calculation (e.g., a phoneme label)
        """
        pass

    def batch_measure(self, sample:np.ndarray, reference=None, aux:any = None):
        assert np.ndim(sample) > 1

        B = np.size(sample, 0)

        metric_out = defaultdict(list)
        for i in range(B):
            c_aux = [v[i] for v in aux]
            output = self.measure(sample[i], reference[i], c_aux)
            for key, value in output.items():
                metric_out[key].append(value)

        return metric_out
