import unittest

import torch

from speechlightning.utils.signal_processing import apply_complex_mask


class TestSignalProcessing(unittest.TestCase):
    def test_apply_complex_mask(self):
        mask = torch.rand(3,2,5,5)
        signal = torch.rand(3,2,5,5)
        output = apply_complex_mask(mask, signal)
        self.assertAlmostEqual(output[0,0,0,0], mask[0,0,0,0]*signal[0,0,0,0]-mask[0,1,0,0]*signal[0,1,0,0])
        self.assertAlmostEqual(output[1,1,1,1], mask[1,1,1,1]*signal[1,0,1,1] + mask[1,0,1,1]*signal[1,1,1,1])
