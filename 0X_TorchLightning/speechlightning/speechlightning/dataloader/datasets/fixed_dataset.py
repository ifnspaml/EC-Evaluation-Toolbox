from typing import List, Dict

from torch.utils.data import Dataset


class FixedDataset(Dataset):
    """
    Fixed dataset. Loads same index from component dataset.
    """
    def __init__(self, component_datasets: Dict[str, Dataset]):
        """
        Args:
            component_datasets: Datasets that provide separate components.
        """
        self.dataset_names = []
        self.datasets: List[Dataset] = []
        self.lengths_cache = []
        for k, v in component_datasets.items():
            self.dataset_names.append(k)
            self.datasets.append(v)
            #if self.lengths_cache != []:
            #    assert(self.lengths_cache == len(v))
            self.lengths_cache = len(v)

    def __getitem__(self, index) -> Dict:
        samples = dict()
        dset: Dataset
        for dset, name in zip(self.datasets, self.dataset_names):
            samples[name] = dset[index]
        return samples

    def __len__(self):
        return self.lengths_cache


class FixedDatasetMeta(FixedDataset):
    """
    Fixed dataset with metadata storing.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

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
