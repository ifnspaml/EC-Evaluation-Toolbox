import unittest

from speechlightning.dataloader import WavDataset
from speechlightning.utils import get_resources


class TestWavDataset(unittest.TestCase):

    def setUp(self) -> None:
        self.folder_path = get_resources() / "test_resources/wavdataset"

    def test_caching(self):
        lazy_wav_data = WavDataset(self.folder_path, lazy_load=True, cache=True)
        eager_wav_data = WavDataset(self.folder_path, lazy_load=False, cache=True)
        l_item = lazy_wav_data[0]
        eager_item = lazy_wav_data[0]

        self.assertListEqual(list(l_item), list(eager_item))
        self.assertIsNone(lazy_wav_data.data[1])
        self.assertIsNotNone(eager_wav_data.data[1])
        self.assertIsNotNone(lazy_wav_data.data[0])

        self.assertEqual(len(lazy_wav_data), 5)
        self.assertEqual(len(eager_wav_data), 5)

    def test_metadata(self):
        eager_wav_data = WavDataset(self.folder_path, lazy_load=False, metatags=["foo", "foo2", "fn"])
        wav, meta = eager_wav_data[0]
        self.assertIn("foo", meta)
        self.assertEqual(meta["foo"], "foobar")
        wav1, meta1 = eager_wav_data[1]
        self.assertIn("foo2", meta1)
        self.assertEqual(meta1["foo2"], "bar")
