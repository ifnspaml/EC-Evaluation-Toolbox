from pathlib import Path
from typing import Union, List, Optional, Dict
import glob
import warnings

from scipy.io import loadmat
import numpy as np

from torch.utils.data import Dataset
import torch, torchaudio

from speechlightning.dataloader import CacheableDataset, cache
from speechlightning.utils.path_utils import get_default_cache_dir

SUPPORTED_TYPES = ['audio', 'meta']
SUPPORTED_EXT = ['.wav', '.mp3', '.flac', '.mat']

MATLAB_OVERHEAD = ['__header__', '__version__', '__globals__']


class TorchDataset(CacheableDataset):
    """
    Loads files from disk and enrich meta dictionary using file path. Can currently load (time-domain) audio or meta data files.
    """
    def __init__(self,
                 folder_path: Union[str, Path],
                 file_extension='.wav',
                 metatags: Optional[List[str]] = None,
                 restrict_length: Optional[List[float]] = [0, 1],
                 sample_rate: int = 16000,
                 data_type: str = 'audio',
                 debug=False,
                 cache_active=False,
                 max_cache_space=10*10**9,
                 n_samples_item_size=100,
                 **kwargs,
                 ):
        """
        Args:
            folder_path: Root path of audio files.
            file_extension: File type to be loaded (e.g. ".wav").
            metatags: List of tags for the metadata dictionary.
            restrict_length: Percentual cutoff (start,end) of audio files.
            sample_rate: Desired output sample rate.
            data_type: 'audio' or 'meta'. Latter requires .mat files.
            debug: Allows passing a single file as data directory.
            cache_active: If true, the dataset itself is cacheable
            max_cache_space: Max. RAM allocated for cache?
            n_samples_item_size: ??
        """
        super().__init__(**kwargs) #CachableDataset arguments

        folder_path = Path(folder_path)
        self.folder_path = folder_path

        if file_extension not in SUPPORTED_EXT:
            options = ', '.join(SUPPORTED_EXT)
            raise ValueError(f'Given file extension {file_extension} not supported. Supported extensions: {options}.')

        self.file_list = sorted(folder_path.glob(f"**/*{file_extension}"))
        for structure in ['**/', './', '']:
            self.file_list = sorted(folder_path.glob(f"{structure}*{file_extension}"))
            if len(self.file_list) > 0:
                break
        else:
            try:
                assert debug
                # single-file test
                self.file_list = sorted(Path(f) for f in glob.glob(f"{folder_path}{file_extension}"))
                assert len(self.file_list) > 0
            except:
                warnings.warn(f'Could not discover any files for {folder_path}.')
                # raise FileNotFoundError(f'Could not discover any files for {folder_path}.')

        self.metatags = metatags

        self.restrict_length = restrict_length

        self.load_file = self._choose_opmode(file_extension)

        self.sample_rate = sample_rate

        if data_type in SUPPORTED_TYPES:
            self.data_type = data_type
        else:
            options = ', '.join(SUPPORTED_TYPES)
            raise ValueError(f'Defined datatype {data_type} not supported. Supported datatypes: {options}.')

        if data_type == 'meta' and file_extension != '.mat':
            raise ValueError('Meta file dataset requires .mat extension.')

        self._initialize_cache_parameter(cache_active, max_cache_space, n_samples_item_size)  #please call at the end of __init__()

    @cache
    def __getitem__(self, index: int):
        metadata = None
        file_path = self.file_list[index]  # glob results include the folder path
        file_data = self.load_file(file_path)
        if self.data_type == 'meta':
            return (None, file_data)
        if self.metatags:
            metadata = {k: v for k, v in
                        zip(self.metatags, self.file_list[index].relative_to(self.folder_path).parts[:-1])}
            metadata[self.metatags[-1]] = self.file_list[index].stem
        return (file_data, metadata) if metadata else file_data

    def __len__(self):
        return len(self.file_list)

    def _choose_opmode(self, file_extension):
        if any(x == file_extension for x in ['.wav', '.mp3', '.flac']):
            return self._load_audio
        elif file_extension == '.mat':
            return self._load_mat

    def _load_audio(self, path):
        wav_file, sr = torchaudio.load(path)
        if sr != self.sample_rate:
            wav_file = torchaudio.functional.resample(wav_file, sr, self.sample_rate)
        return wav_file[0,int(wav_file.shape[1]*self.restrict_length[0]):int(wav_file.shape[1]*self.restrict_length[1])]

    def _load_mat(self, path):
        mat_file = loadmat(path, variable_names=self.metatags)

        for mkey in MATLAB_OVERHEAD:
            mat_file.pop(mkey, None)

        return mat_file


class TorchDatasetMeta(TorchDataset):
    """
    Torch dataset with metadata storing.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __getitem__(self, index: int):
        item = super().__getitem__(index)
        return {item[0], item[1]}


class PairedTorchDataset(TorchDataset):
    """
    Loads audio files from disk and enrich meta dictionary using file path, also loads related files.
    Currently under restructuring, DO NOT USE. TODO
    """
    def __init__(self,
                 folder_paths: Dict[str, Union[str, Path]],
                 reference_path: str,
                 file_extension='.wav',
                 metatags: Dict[str, List[str]] = None,
                 restrict_length: Optional[List[float]] = [0, 1],
                 sample_rate: int = 16000,
                 cache_active=False,
                 max_cache_space=10*10**9,
                 n_samples_item_size=100,
                 cache_parent_directory=None,
                 ):
        """
        Args:
            folder_paths: Root paths of audio files.
            reference path: ?
            file_extension: File type to be loaded (e.g. ".wav").
            metatags: List of tags for the metadata dictionary.
            restrict_length: Percentual cutoff (start,end) of audio files.
            sample_rate: Desired output sample rate.
            cache_active: If true, the dataset itself is cacheable
            max_cache_space: Max. RAM allocated for cache?
            n_samples_item_size: ??
        """
        self.cache_parent_directory = Path(cache_parent_directory or get_default_cache_dir())

        self.folder_paths = {}
        self.path_types = [path_type for path_type, _ in folder_paths.items()]
        for path_type in self.path_types:
            self.folder_paths[path_type] = Path(folder_paths[path_type])
        self.reference_path = reference_path
        self.file_list = sorted(self.folder_paths[self.reference_path].glob(f"**/*{file_extension}"))

        self.metatags = metatags

        self.restrict_length = restrict_length
        self.load_file = self._choose_opmode(file_extension)

        self.sample_rate = sample_rate

        self._initialize_cache_parameter(cache_active, max_cache_space, n_samples_item_size)  #please call at the end of __init__()

    @cache
    def __getitem__(self, index: int):
        metadata = None

        fp = self.file_list[index]  # glob results include the folder path
        suffix = fp.suffix

        reference_metatag_values = {}
        for metatag in self.metatags[self.reference_path][::-1]:
            reference_metatag_values[metatag] = fp.stem
            fp = fp.parent

        datapoint = {}

        for path_type, base_path in self.folder_paths.items():
            current_metatags = []
            for metatag in self.metatags[path_type]:
                current_metatags.append(reference_metatag_values[metatag])
            current_metatags[-1] += suffix
            file_path = base_path / '/'.join(current_metatags)
            file_data = self.load_file(file_path)
            if path_type == self.reference_path:
                metadata = {k: v for k, v in
                            zip(self.metatags[path_type], self.file_list[index].relative_to(base_path).parts[:-1])}
                metadata[self.metatags[path_type][-1]] = self.file_list[index].stem

                datapoint['meta'] = metadata

            datapoint[path_type] = file_data

        return datapoint

    def __len__(self):
        return len(self.file_list)


class WGNGenerator(Dataset):
    """
    Dataset that creates white Gaussian noise instead of loading existing files.
    """

    def __init__(self,
                 length: int,
                 lazy_load=True,
                 cache=True,
                 cached_options: int = 1000,
                 seed: int = 1234
                 ) -> None:
        """
        Args:
            length: Resulting audio length.
            lazy_load: If false, load all files into RAM on instantiation.
            cache: Cache files once loaded.
            cached_options: Cache length.
            seed: RNG seed.
        """
        self.data = [None]
        self.length = length
        self.cache = cache
        if cache:
            self.cached_options = cached_options

        self.rng = torch.Generator()
        self.rng.manual_seed(seed)

        if not lazy_load:
            for i in range(self.__len__()):
                self.__getitem__(i)

    def __getitem__(self, index: int):
        if self.data[index] is None:

            wav_file = torch.randn(1, self.length, generator=self.rng)

            if self.cache:
                self.data[index] = wav_file
            else:
                return wav_file
        return self.data[index]

    def __len__(self):
        if self.cache:
            return self.cached_options
        return 1


class RawDataset(TorchDataset):
    """
    Torch dataset extension that loads audio files until a certain file length is reached.
    """
    #TODO: verify integrity

    def __init__(self, desired_length: Union[int, float], sort_by: str, *args, sample_size: Optional[int] = None, seed=1234, **kwargs):
        """
        Args:
            desired_length: minimum length of output component.
            sort_by: Sorting criteria, e.g., same speaker.
            sample_size: (optional) dataset size.

            folder_path: Root path of audio files.
            file_extension: File type to be loaded (e.g. ".wav").
            lazy_load: If false, load all files into RAM on instantiation.
            cache: Cache files once loaded.
            metatags: List of tags for the metadata dictionary.
            restrict_length: Percentual cutoff (start,end) of audio files.
            sample_rate: Desired output sample rate.
            data_type: 'audio' or 'meta'. Latter requires .mat files.
            debug: Allows passing a single file as data directory.
        """
        super().__init__(*args, **kwargs)

        self.desired_length = desired_length
        self.sample_size = sample_size

        self.rng = np.random.default_rng(seed)

        self.sort_by(sort_by)

        self.meta_flag = sort_by

    def sort_by(self, meta_flag):

        self.sorted_list = {}

        for i, path in enumerate(self.file_list):
            metadata = {k: v for k, v in
                            zip(self.metatags, path.relative_to(self.folder_path).parts[:-1])}
            metadata[self.metatags[-1]] = path.stem

            if metadata[meta_flag] in self.sorted_list.keys():
                self.sorted_list[metadata[meta_flag]].append(i)
            else:
                self.sorted_list[metadata[meta_flag]] = [i]

    def __getitem__(self, index: int):

        (data, meta) = super().__getitem__(index)

        meta = meta[self.meta_flag]
        choices: list = self.sorted_list[meta]

        if len(choices) > 1:
            choices.remove(index)
            choices = self.rng.permutation(choices)

        i = 0
        while len(data) <= self.desired_length:
            (app_data, _) = super().__getitem__(choices[i % len(choices)])
            data = torch.concatenate([data, app_data])
            i += 1

        return (data, {self.meta_flag: meta})

    def __len__(self):
        if self.sample_size is not None:
            return self.sample_size
        return super().__len__()
