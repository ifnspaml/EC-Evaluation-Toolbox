import importlib.metadata
import os
import pathlib
import shutil
import subprocess
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from speechlightning.dataloader import (
    CacheableDataset,
    ChangeCacheDirectory,
    CutCompTransform,
    ModularDataset,
    PairedTorchDataset,
    ShuffledDataset,
    ShuffledDatasetMeta,
    TorchDataset,
    cache
)
from speechlightning.utils import get_resources


class TestCaching(unittest.TestCase):
    def setUp(self) -> None:
        self.path_to_dataset = get_resources() / "test_resources/AEC_dataset_minimal_version"
        self.path_to_cache_directory = Path(__file__).parent / "cache_path"

        if not os.path.exists(self.path_to_cache_directory):
            os.makedirs(self.path_to_cache_directory)

        # clear cache path
        files = [f for f in os.listdir(self.path_to_cache_directory)]
        for f in files:
            shutil.rmtree(Path(self.path_to_cache_directory, f))

        # create Cacheable dataset
        self.folder_path_speech = Path(self.path_to_dataset, "train/nearend_speech")
        self.torch_dataset_speech = TorchDataset(
            folder_path=self.folder_path_speech,
            metatags=["speaker", "utterance"],
            cache_active=True,
        )
        self.torch_dataset_noise = TorchDataset(
            folder_path=Path(self.path_to_dataset, "train/nearend_noise"),
            metatags=["speakers", "utterance"],
            cache_active=True,
        )

        self.shuffled_dataset = ShuffledDataset(
            {"speech": self.torch_dataset_speech, "noise": self.torch_dataset_noise},
            cache_active=True,
        )

        self.dataset_for_decorator_test = TorchDataset(
            folder_path=self.folder_path_speech,
            metatags=["speaker", "utterance"],
            cache_active=True,
            max_cache_space=1000,
            n_samples_item_size=77,
        )

        ChangeCacheDirectory(self.path_to_cache_directory)._crawler(self)

    def tearDown(self):
        # clear cache path
        files = [f for f in os.listdir(self.path_to_cache_directory)]
        for f in files:
            shutil.rmtree(Path(self.path_to_cache_directory, f))

        # clear cache_path_2
        files = [f for f in os.listdir(Path(__file__).parent / "cache_path_2")]
        for f in files:
            shutil.rmtree(Path(Path(__file__).parent / "cache_path_2", f))

    def test_id(self) -> None:
        # test format of git id
        git_id = self.torch_dataset_speech.get_git_hash()
        self.assertIsInstance(git_id, str)
        self.assertGreater(len(git_id), 0)

        # without a git checkout/executable, the package version is used
        for error in [subprocess.CalledProcessError(128, "git"), FileNotFoundError()]:
            with patch("speechlightning.dataloader.caching.subprocess.check_output", side_effect=error):
                self.assertEqual(
                    self.torch_dataset_speech.get_git_hash(),
                    "v" + importlib.metadata.version("speechlightning"),
                )

        # test format of cache id
        cache_id = self.torch_dataset_speech.get_cache_id()
        self.assertEqual(len(cache_id), 20)
        self.assertIsInstance(cache_id, str)

        # test different object cases for get_id
        self.assertEqual(
            self.torch_dataset_speech.get_id("Test_for_String"),
            "0c34409945ee131e6f988aaa4e3e7674b324a74565e7133e602ecc5f0733bfe8",
        )
        self.assertEqual(
            self.torch_dataset_speech.get_id({"A": 5, "B": "Test"}),
            "9e48afcf29425b9da6516579ba776dfa405f3a14db935acf32c3a1fb09828ed0",
        )
        self.assertEqual(
            self.torch_dataset_speech.get_id([1, 2, 3, 4, 5, 6, 7, 8]),
            "3ee6aad9e920237aab039900fc6396054f2c7523bbe62e35b9a24c2a3524a3e7",
        )
        self.assertEqual(
            self.torch_dataset_speech.get_id(np.random.default_rng(42)),
            "705ceb0d94798346742c4b61debcbd4d7ff8de1f9f2df9993f8b7147e8f186d6",
        )

        def fn():
            pass

        self.assertEqual(
            self.torch_dataset_speech.get_id(fn),
            "0776022678418ac0641fbc6b51e750202ee25167d25d90f66bda7a9f764c0526",
        )

        class cl:
            def __init__(self) -> None:
                self.a = 5
                self.b = "Das Pfed frisst keinen Gurkensalat"

        self.assertEqual(
            self.torch_dataset_speech.get_id(cl()),
            "35ba6d6c389f87cd61a85852c77ef8c99ac85386eec5fce1b2f4c582a93be64d",
        )
        self.assertEqual(
            self.torch_dataset_speech.get_id(42),
            "73475cb40a568e8da8a045ced110137e159f890ac4da883b6b17dc651b3a8049",
        )

        # testing changing ids while objects change.
        id_torch = self.torch_dataset_speech.get_id(self.torch_dataset_speech)
        id_shuffle = self.shuffled_dataset.get_id(self.shuffled_dataset)
        self.torch_dataset_speech.metatags = ["bla", "blabla"]
        self.assertNotEqual(
            self.torch_dataset_speech.get_id(self.torch_dataset_speech), id_torch
        )
        self.assertNotEqual(
            self.shuffled_dataset.get_id(self.shuffled_dataset), id_shuffle
        )
        self.torch_dataset_speech.metatags = ["speaker", "utterance"]
        self.assertEqual(
            self.torch_dataset_speech.get_id(self.torch_dataset_speech), id_torch
        )
        self.assertEqual(
            self.shuffled_dataset.get_id(self.shuffled_dataset), id_shuffle
        )

    def test_cache_information(self):
        # check if exist
        self.assertTrue(
            Path(
                self.torch_dataset_speech.cache_directory, "_information.txt"
            ).is_file()
        )
        # chek if non empty
        self.assertTrue(
            Path(self.torch_dataset_speech.cache_directory, "_information.txt")
            .stat()
            .st_size
            > 0
        )

    def test_initialize_lru_cache(self):
        # test itemsize calculation
        self.assertEqual(self.shuffled_dataset.calculate_item_size(99), 184.0)

        # test maxsize
        self.assertEqual(
            self.torch_dataset_speech.load_longterm_cache.cache_info().maxsize,
            175000000,
        )

    def test_initialize_cache_parameter(self):
        test_datase_0 = TorchDataset(
            folder_path=self.folder_path_speech,
            metatags=["speaker", "utterance"],
            cache_active=True,
            max_cache_space=1000,
            n_samples_item_size=77,
            cache_parent_directory=self.path_to_cache_directory
        )

        self.assertTrue(test_datase_0.cache_active)
        self.assertEqual(test_datase_0.max_cache_space, 1000)
        self.assertEqual(test_datase_0.n_samples_item_size, 77)
        self.assertFalse(test_datase_0.cache_error)
        self.assertIsInstance(test_datase_0.cache_id, str)
        self.assertEqual(len(test_datase_0.cache_id), 20)
        self.assertTrue(
            isinstance(test_datase_0.cache_parent_directory, str)
            or isinstance(test_datase_0.cache_parent_directory, pathlib.PosixPath)
        )

        test_datase_1 = TorchDataset(
            folder_path=self.folder_path_speech,
            metatags=["speaker", "utterance"],
            cache_active=False,
            max_cache_space=1000,
            n_samples_item_size=77,
            cache_parent_directory=self.path_to_cache_directory
        )
        self.assertFalse(test_datase_1.cache_active)
        self.assertFalse(hasattr(test_datase_1, "cache_id"))

    def test_load_and_filling(self):
        # test cache filling
        test_item = ["a", "b", "c"]
        self.torch_dataset_speech.fill_longterm_cache(index=213241, item=test_item)
        self.assertTrue(
            Path(self.torch_dataset_speech.cache_directory, "213241.pkl").is_file()
        )

        # test loading cache
        start_time = time.time()
        self.assertEqual(
            self.torch_dataset_speech.load_longterm_cache(index=213241), test_item
        )
        end_time = time.time()
        elapsed_time_longterm_cache = end_time - start_time

        start_time = (
            time.time()
        )  # the second call should get the item from the lru cache
        self.assertEqual(
            self.torch_dataset_speech.load_longterm_cache(index=213241), test_item
        )
        end_time = time.time()
        elapsed_time_lru_cache = end_time - start_time

        self.assertTrue(
            elapsed_time_longterm_cache > elapsed_time_lru_cache
        )  # loading from disk should take longer than from mamory

    def test_decorator(self):
        # prepare test
        @cache
        def dummy_fn(dataset, index):
            return index

        self.dataset_for_decorator_test.load_longterm_cache = Mock(
            side_effect=self.dataset_for_decorator_test.load_longterm_cache
        )
        self.dataset_for_decorator_test.fill_longterm_cache = Mock(
            side_effect=self.dataset_for_decorator_test.fill_longterm_cache
        )

        # test case: cache does not exist
        return_value = dummy_fn(self.dataset_for_decorator_test, index=49942)
        self.assertEqual(return_value, 49942)
        self.dataset_for_decorator_test.load_longterm_cache.assert_not_called()
        self.dataset_for_decorator_test.fill_longterm_cache.assert_called()

        # test case: cache exist
        self.dataset_for_decorator_test.load_longterm_cache.reset_mock()
        self.dataset_for_decorator_test.fill_longterm_cache.reset_mock()
        return_value = dummy_fn(self.dataset_for_decorator_test, index=49942)
        self.assertEqual(return_value, 49942)
        self.dataset_for_decorator_test.load_longterm_cache.assert_called()
        self.dataset_for_decorator_test.fill_longterm_cache.assert_not_called()

        # test case: cache_error (cache path does not exist)
        self.dataset_for_decorator_test.cache_error = True
        self.dataset_for_decorator_test.load_longterm_cache.reset_mock()
        self.dataset_for_decorator_test.fill_longterm_cache.reset_mock()
        return_value = dummy_fn(self.dataset_for_decorator_test, index=49942)
        self.assertEqual(return_value, 49942)
        self.dataset_for_decorator_test.load_longterm_cache.assert_not_called()
        self.dataset_for_decorator_test.fill_longterm_cache.assert_not_called()

    def test_ChangeCacheDirectory(self):
        torch_dataset = TorchDataset(
            folder_path=self.folder_path_speech,
            metatags=["speaker", "utterance"],
            cache_active=True,
            max_cache_space=1000,
            n_samples_item_size=77,
        )

        shuffle_dataset = ShuffledDataset(
            {"1": torch_dataset, "2": torch_dataset},
            cache_active=True,
            max_cache_space=1000,
            n_samples_item_size=42,
        )

        new_Path = Path(__file__).parent / "cache_path_2"
        ChangeCacheDirectory(new_Path)._crawler(shuffle_dataset)

        self.assertEqual(
            shuffle_dataset.cache_parent_directory, new_Path
        )
        self.assertEqual(
            torch_dataset.cache_parent_directory, new_Path
        )

    def test_torchdataset_implementation(self):
        # this test can be used as template for testing other datasets.
        dataset = TorchDataset(
            folder_path=self.folder_path_speech,
            metatags=["speaker", "utterance"],
            cache_active=True,
            max_cache_space=1000,
            n_samples_item_size=42,
        )
        # test subclass
        self.assertTrue(issubclass(TorchDataset, CacheableDataset))

        # test of _initialize_cache_parameter was called and arguments were added to __init__()
        self.assertTrue(dataset.cache_active)
        self.assertEqual(dataset.max_cache_space, 1000)
        self.assertEqual(dataset.n_samples_item_size, 42)

        # test decorator
        self.assertTrue(dataset.__getitem__.is_wrapped)

    def test_PairedTorchDataset_implementation(self):
        # this test can be used as template for testing other datasets.
        folder_reference = self.path_to_dataset / "train/farend_speech"
        follder_echo = self.path_to_dataset / "train/echo"
        dataset = PairedTorchDataset(
            folder_paths={"reference": folder_reference, "echo": follder_echo},
            metatags={
                "reference": ["fe_speaker", "fe_utterance"],
                "echo": ["fe_speaker", "fe_utterance"],
            },
            reference_path="reference",
            cache_active=True,
            max_cache_space=1000,
            n_samples_item_size=42,
        )
        # test subclass
        self.assertTrue(issubclass(PairedTorchDataset, CacheableDataset))

        # test of _initialize_cache_parameter was called and arguments were added to __init__()
        self.assertTrue(dataset.cache_active)
        self.assertEqual(dataset.max_cache_space, 1000)
        self.assertEqual(dataset.n_samples_item_size, 42)

        # test decorator
        self.assertTrue(dataset.__getitem__.is_wrapped)

    def test_ShuffledDataset_implementation(self):
        # this test can be used as template for testing other datasets.
        dataset = ShuffledDataset(
            {"speech": self.torch_dataset_speech, "noise": self.torch_dataset_noise},
            cache_active=True,
            max_cache_space=1000,
            n_samples_item_size=42,
        )
        # test subclass
        self.assertTrue(issubclass(ShuffledDataset, CacheableDataset))

        # test of _initialize_cache_parameter was called and arguments were added to __init__()
        self.assertTrue(dataset.cache_active)
        self.assertEqual(dataset.max_cache_space, 1000)
        self.assertEqual(dataset.n_samples_item_size, 42)

        # test decorator
        self.assertTrue(dataset.__getitem__.is_wrapped)

    def test_ModularDataset_implementation(self):
        shuffled_dataset = ShuffledDatasetMeta(
            {"speech": self.torch_dataset_speech, "noise": self.torch_dataset_noise},
            cache_active=True,
            max_cache_space=1000,
            n_samples_item_size=42,
        )
        transforms = {"CutTransform": CutCompTransform(segment_length=32000)}
        processing_graph = {
            "train": {
                "CutTransform": {
                    "input_keys": [["speech", "noise"]],
                    "output_keys": [["speech", "noise"]],
                }
            }
        }

        dataset = ModularDataset(
            datasets=shuffled_dataset,
            processing_graph=processing_graph,
            transforms=transforms,
            split="train",
            cache_active=True,
            max_cache_space=1000,
            n_samples_item_size=42,
        )
        # test subclass
        self.assertTrue(issubclass(ShuffledDataset, CacheableDataset))

        # test of _initialize_cache_parameter was called and arguments were added to __init__()
        self.assertTrue(dataset.cache_active)
        self.assertEqual(dataset.max_cache_space, 1000)
        self.assertEqual(dataset.n_samples_item_size, 42)

        # test decorator
        self.assertTrue(dataset.__getitem__.is_wrapped)

    def test_function(self):
        # test fill cache
        item = self.torch_dataset_speech.__getitem__(0)
        self.assertTrue(
            Path(self.torch_dataset_speech.cache_directory, "0.pkl").is_file()
        )

        # test load cache
        self.assertEqual(
            self.torch_dataset_speech.__getitem__(0), item
        )  # the second call is from cache
