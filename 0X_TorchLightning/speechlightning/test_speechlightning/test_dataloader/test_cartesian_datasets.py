import unittest

import soundfile as sf

import torch
from torch.utils.data import TensorDataset

from speechlightning.dataloader import CartesianDataset, CartesianDatasetMeta
from speechlightning.dataloader import WavDataset
from speechlightning.utils import get_resources


class TestCartesianDataset(unittest.TestCase):

    def setUp(self) -> None:
        dataset_1 = TensorDataset(torch.Tensor([1, 2, 3]))
        dataset_10 = TensorDataset(torch.Tensor([10, 20]))
        dataset_100 = TensorDataset(torch.Tensor([100, 200, 300, 400]))
        self.datasets = {
            "one": dataset_1,
            "ten": dataset_10,
            "hundred": dataset_100
        }
        self.my_wav, _ = sf.read(get_resources() / "test_resources" / "out_000.wav")
        self.folder_path = get_resources() / "test_resources/wavdataset"

    def test_stft_mel(self):
        cartesian_set = CartesianDataset(self.datasets)

        self.assertEqual(len(cartesian_set), 3 * 2 * 4)
        self.assertEqual(str(cartesian_set[0]),
                         "{'one': (tensor(1.),), 'ten': (tensor(10.),), 'hundred': (tensor(100.),)}")
        self.assertEqual(str(cartesian_set[10]),
                         "{'one': (tensor(2.),), 'ten': (tensor(20.),), 'hundred': (tensor(200.),)}")

    def test_metadata(self):
        wavdataset1 = WavDataset(self.folder_path, lazy_load=False, metatags=["meta1", "meta2", "fn1"])
        wavdataset2 = WavDataset(self.folder_path / "foobar2", lazy_load=False, metatags=["meta3", "fn2"])
        cartesian_set = CartesianDatasetMeta({"outer": wavdataset1, "inner": wavdataset2})
        self.assertEqual(len(cartesian_set), 5 * 2)
        self.assertEqual(
            {'meta1': 'foobar2', 'meta2': 'bar', 'meta3': 'bar', 'fn1': "out_000", "fn2": "out_000"},
            cartesian_set[1]['meta']
        )
