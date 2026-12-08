from typing import List, Dict

import numpy as np

from torch.utils.data import Dataset
from pytorch_lightning.callbacks import Callback

from speechlightning.dataloader import CacheableDataset, cache


class ShuffleCallback(Callback):
    """
    Shuffles individual component indices of training data at epoch start.
    """
    def __init__(self) -> None:
        super().__init__()

    def on_train_epoch_start(self, trainer, pl_module):
        trainer.datamodule.train_dataset.dataset.shuffle_components()


class ShuffledDataset(CacheableDataset):  #TODO: Test Schreiben
    """
    Dataset with shuffleable component indices. Similar to Cartesian,
    but retains dataset size and ensures even distribution of component items in training data.
    """
    def __init__(self,
                 component_datasets: Dict[str, Dataset],
                 seed=1234,
                 cache_active=False,
                 max_cache_space=10*10**9,
                 n_samples_item_size=100,
                 **kwargs
                 ):
        """
        Args:
            component_datasets: Datasets that provide separate components.
        """
        super().__init__(**kwargs)

        self.dataset_names = []
        self.datasets: List[Dataset] = []
        self.lengths_cache = []
        self.item_lists = []
        for k, v in component_datasets.items():
            self.dataset_names.append(k)
            self.datasets.append(v)
            self.lengths_cache.append(len(v))
            self.item_lists.append(np.arange(len(v)))

        self.rng = np.random.default_rng(seed)

        self._initialize_cache_parameter(cache_active, max_cache_space, n_samples_item_size)

    # TODO: shuffle train set on epoch start w/o callback?
    def shuffle_components(self):
        """
        Shuffles component datasets' index lists
        """
        for item_list in self.item_lists:
            self.rng.shuffle(item_list)

    @cache
    def __getitem__(self, index) -> Dict:
        samples = dict()
        dset: Dataset
        for dset, item_list, name, length in zip(self.datasets, self.item_lists, self.dataset_names, self.lengths_cache):
            item = dset[item_list[index % length]]
            if isinstance(item, dict): #already multiple components
                try:
                    item['meta'] |= samples['meta'] #TODO: verify, order
                except:
                    pass
                samples |= item
            else:
                samples[name] = item
        return samples

    def __len__(self):
        # return reduce(lambda x, y: x * y, [len(d) for d in self.datasets])
        return max(self.lengths_cache)


class ShuffledDatasetMeta(ShuffledDataset):
    """
    Shuffled dataset with metadata storing.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __getitem__(self, index):
        item = super().__getitem__(index)
        out = dict()
        for k, v in item.items():
            if isinstance(v, tuple):
                if v[0] is not None:
                    out[k] = v[0]
                if "meta" not in out:
                    out["meta"] = dict()
                out["meta"] |= v[1]
            else:
                out[k] = v
        return out
