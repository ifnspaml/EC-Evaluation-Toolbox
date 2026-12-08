import os
import unittest

import torch

from speechlightning.dataloader import TorchDataset, ShuffledDatasetMeta
from speechlightning.utils import get_resources


class TestTorchDataset(unittest.TestCase):

    def setUp(self) -> None:
        self.folder_path = get_resources() / "test_resources/AEC/general"

    def test_dataset(self):

        tag_list = ['local_SER', 'local_SNR', 'FE_IR', 'section_lengths']

        wav_data = TorchDataset(self.folder_path, file_extension='.wav')
        meta_data = TorchDataset(self.folder_path, file_extension='.mat', data_type='meta', metatags=tag_list)
        wav_item = wav_data[0]
        _, meta_item = meta_data[0]

        self.assertIsNotNone(wav_data[1])
        self.assertIsNotNone(meta_item)

        self.assertEqual(len(wav_item), 160000)
        self.assertEqual(len(meta_item), 4)

        self.assertSetEqual(set(tag_list), set(meta_item.keys()))

        combined_data = ShuffledDatasetMeta(component_datasets={'audio': wav_data, 'meta_data': meta_data})
        combined_item = combined_data[0]

        self.assertEqual(sum((wav_item-combined_item['audio']).numpy()),0)
        self.assertSetEqual(set(meta_item.keys()), set(combined_item['meta']))

    def test_relative_folder_path(self):
        """Datasets given relative to the working directory load the same files (with the same meta data)."""
        folder = get_resources() / "test_resources/AEC_dataset_minimal_version/train/nearend_speech"
        absolute = TorchDataset(folder, metatags=['speaker', 'utterance'])
        cwd = os.getcwd()
        try:
            os.chdir(get_resources())
            relative = TorchDataset(folder.relative_to(get_resources()), metatags=['speaker', 'utterance'])
            self.assertEqual(len(relative), len(absolute))
            for i in range(len(absolute)):
                (wav_a, meta_a), (wav_r, meta_r) = absolute[i], relative[i]
                self.assertTrue(torch.equal(wav_a, wav_r))
                self.assertEqual(meta_a, meta_r)
        finally:
            os.chdir(cwd)

    # def test_metadata(self):
    #     eager_wav_data = TorchDataset(self.folder_path, lazy_load=False, metatags=["foo", "foo2", "fn"])
    #     wav, meta = eager_wav_data[0]
    #     self.assertIn("foo", meta)
    #     self.assertEqual(meta["foo"], "foobar")
    #     wav1, meta1 = eager_wav_data[1]
    #     self.assertIn("foo2", meta1)
    #     self.assertEqual(meta1["foo2"], "bar")
