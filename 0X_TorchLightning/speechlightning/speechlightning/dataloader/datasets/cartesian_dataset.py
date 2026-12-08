from typing import List, Dict
from functools import reduce

from torch.utils.data import Dataset


class CartesianDataset(Dataset):
    """
    Original Cartesin dataset. Allows to load any combination of factor dataset items. Legacy code.
    """
    def __init__(self, factor_datasets: Dict[str, Dataset]):
        """
        Args:
            factor_datasets: Datasets that provide separate components.
        """
        self.dataset_names = []
        self.datasets: List[Dataset] = []
        self.lengths_cache = []
        for k, v in factor_datasets.items():
            self.dataset_names.append(k)
            self.datasets.append(v)
            self.lengths_cache.append(len(v))

    def __getitem__(self, index) -> Dict:
        samples = dict()
        dset: Dataset
        for dset, name, length in zip(self.datasets, self.dataset_names, self.lengths_cache):
            samples[name] = dset[index % length]
            index = index // length
        return samples

    def __len__(self):
        return reduce(lambda x, y: x * y, [len(d) for d in self.datasets])


class CartesianDatasetMeta(CartesianDataset):
    """
    Cartesian dataset with metadata storing.
    """
    def __init__(self, factor_datasets: Dict[str, Dataset]):
        super().__init__(factor_datasets)

    def __getitem__(self, index):
        item = super().__getitem__(index)
        out = dict()
        for k, v in item.items():
            if isinstance(v, tuple):
                out[k] = v[0]
                if "meta" not in out:
                    out["meta"] = dict()
                out["meta"] |= v[1]
            else:
                out[k] = v
        return out
