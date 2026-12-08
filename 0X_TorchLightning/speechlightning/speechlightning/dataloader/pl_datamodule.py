from collections import namedtuple
from typing import Dict, List, Optional
from typing_extensions import deprecated

import omegaconf

import pytorch_lightning as pl
from pytorch_lightning.utilities.types import TRAIN_DATALOADERS, EVAL_DATALOADERS
from torch.utils.data import Dataset, DataLoader

from speechlightning.dataloader.transforms.transforms import Transform
from speechlightning.dataloader import CacheableDataset, cache

LIST_TYPE = (omegaconf.listconfig.ListConfig, list)


class ModularDatamodule(pl.LightningDataModule):
    """
    Main dataloader class. Creates datasets for training, validation, and test.
    """
    #TODO: only create needed datasets (e.g., no train during testing)

    def __init__(
            self,
            train_datasets: Dict[str, Dataset],
            val_datasets: Dict[str, Dataset],
            test_datasets: Dict[str, Dataset],
            transforms: Optional[Dict[str, Transform]],
            processing_graph: Optional[Dict[str, Optional[Dict[str, Dict]]]],
            batch_size: int|List[int] = 16,
            mode: str = 'all',
            seed: int = 1234,
            **kwargs
    ):
        """
        Args:
            train_datasets:     Datasets for training components.
            val_datasets:       Datasets for validation components.
            test_datasets:      Datasets for testing components.
            transforms:         List of transforms used.
            processing_graph:   Processing graphs for dataloader.
            batch_size:         Output batch size.
            seed:               RNG seed.
        """
        super().__init__()

        self.dl_args = kwargs

        self.batch_size = [batch_size] if isinstance(batch_size, int) else batch_size

        print(mode)

        for _ in range(3-len(self.batch_size)):
            self.batch_size.append(1)

        if mode in ['train', 'fit', 'all']:
            self.train_dataset = ModularDataset(
                train_datasets,
                transforms=transforms,
                processing_graph=processing_graph,
                seed=seed,
                split='train',
            )

        if mode in ['eval', 'train', 'fit', 'all']:
            self.val_dataset = ModularDataset(
                val_datasets,
                transforms=transforms,
                processing_graph=processing_graph,
                seed=seed,
                split='val'
            )

        if mode in ['test', 'all']:
            self.test_dataset = ModularDataset(
                test_datasets,
                transforms=transforms,
                processing_graph=processing_graph,
                seed=seed,
                split='test'
            )

    def setup(self, stage: str):
        pass

    def train_dataloader(self) -> TRAIN_DATALOADERS:
        return DataLoader(self.train_dataset, self.batch_size[0], shuffle=True, **self.dl_args)

    def val_dataloader(self) -> EVAL_DATALOADERS:
        return DataLoader(self.val_dataset, self.batch_size[1], **self.dl_args)

    def test_dataloader(self) -> EVAL_DATALOADERS:
        return DataLoader(self.test_dataset, self.batch_size[2], **self.dl_args)


class ModularDataset(CacheableDataset):
    """
    Main dataset function. Runs processing graphs with transformations.
    """
    def __init__(
            self,
            datasets: Dataset,
            transforms: Optional[Dict[str, Transform]],
            processing_graph: Optional[Dict[str, Optional[Dict[str, Dict]]]],
            cache: bool = False,
            seed: int = 1234,
            split=None,
            cache_active=False,
            max_cache_space=10*10**9,
            n_samples_item_size=100,
            **kwargs
    ):
        """
        Args:
            datasets:           Datasets for components.
            transforms:         List of transforms used.
            processing_graph:   Processing graph for dataloader.
            seed:               RNG seed.
            split:              train/val/test.
        """
        super().__init__(**kwargs) #CachableDataset arguments

        self.split = split

        self.dataset = datasets

        self.data = [None] * self.__len__()
        self.cache = cache

        self.processing_graph = processing_graph
        self.transforms = {}

        if processing_graph is not None and bool(self.processing_graph) and bool(processing_graph[split]):
            for transform_key, io_keys in processing_graph[split].items():
                self.transforms[transform_key] = transforms[transform_key]

                if not len(io_keys['input_keys']) == len(io_keys['output_keys']):
                    if len(io_keys['input_keys']) == 1 or not isinstance(io_keys['input_keys'], LIST_TYPE):
                        io_keys['output_keys'] = [io_keys['output_keys']]
                    elif len(io_keys['output_keys']) == 1 or not isinstance(io_keys['output_keys'], LIST_TYPE):
                        io_keys['input_keys'] = [io_keys['input_keys']]
                    else:
                        raise ValueError('Unresolvable input/target key combination.')

                for key_list in ['input_keys', 'output_keys']:
                    if not isinstance(io_keys[key_list], LIST_TYPE):
                        io_keys[key_list] = [io_keys[key_list]]
                    for i, val in enumerate(io_keys[key_list]):
                        if not isinstance(val, LIST_TYPE):
                            io_keys[key_list][i] = [io_keys[key_list][i]]

                self.processing_graph[split][transform_key] = io_keys

            for _, transform in transforms.items():
                transform.set_seed(seed)
        self.batch_tuple = None

        self._initialize_cache_parameter(cache_active, max_cache_space, n_samples_item_size)  #please call at the end of __init__()

    @cache
    def __getitem__(self, x):
        if self.data[x] is None:
            batch = self.dataset[x]
            if self.processing_graph is not None and bool(self.processing_graph) and bool(self.processing_graph[self.split]):
                for transform_key, io_keys in self.processing_graph[self.split].items():
                    cur_transform = self.transforms[transform_key]
                    batch = cur_transform.apply_transform_to_batch(batch, io_keys['input_keys'], io_keys['output_keys'])
            if self.cache:
                self.data[x] = batch
            else:
                return batch
        return self.data[x]

    def __len__(self):
        return len(self.dataset)

    @deprecated('Named tuples are not in use anymore.')
    def batch_to_named_tuple(self, batch):
        if self.batch_tuple is None:
            self.batch_tuple = namedtuple('batch_tuple', batch)
        named_tuple = self.batch_tuple(**batch)
        return named_tuple
