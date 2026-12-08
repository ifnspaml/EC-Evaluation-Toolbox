from typing import Dict

from torch.utils.data import Dataset, ConcatDataset


class UnionDataset(Dataset):
    """
    Combines entries of multiple datasets.
    """
    def __init__(self, component_datasets: Dict[str, Dataset]):
        """
        Args:
            component_datasets: Datasets that provide the same component.
        """
        self.dataset_name = ""
        self.lengths_cache = 0
        self.dataset = ConcatDataset(component_datasets.values())
        for k, v in component_datasets.items():
            if self.dataset_name != "":
                self.dataset_name += "."
            self.dataset_name += k
            self.lengths_cache += len(v)

    def __getitem__(self, item) -> Dict:
        return self.dataset[item]

    def __len__(self):
        return self.lengths_cache
