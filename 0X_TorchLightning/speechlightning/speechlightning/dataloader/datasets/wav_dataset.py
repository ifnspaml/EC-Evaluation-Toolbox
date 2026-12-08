from pathlib import Path
from typing import Union, List, Optional, Dict

import soundfile as sf

from torch.utils.data import Dataset


class WavDataset(Dataset):
    """
    Loads audio files from disk and enrich meta dictionary using file path. Legacy code.
    """
    def __init__(self,
                 folder_path: Union[str, Path],
                 file_extension='.wav',
                 lazy_load=True,
                 cache=False,
                 metatags: Optional[List[str]] = None,
                 restrict_length: Optional[List[float]] = [0, 1]
                 ):
        """

        Args:
            folder_path: root path of audio files
            file_extension: file type to be loaded (e.g. ".wav")
            lazy_load: If false, load all files into RAM on instantiation
            cache: cache files once loaded
            metatags: list of tags for the metadata dictionary.
            restrict_length: Percentual cutoff (start,end) of audio files.
        """
        folder_path = Path(folder_path)
        self.folder_path = folder_path
        self.file_list = sorted(folder_path.glob(f"**/*{file_extension}"))

        self.data = [None] * len(self.file_list)
        self.cache = cache
        self.metatags = metatags
        self.restrict_length = restrict_length

        if not lazy_load:
            for i in range(self.__len__()):
                self.__getitem__(i)

    def __getitem__(self, index: int):
        metadata = None
        if self.data[index] is None:
            file_path = self.file_list[index]  # glob results include the folder path
            wav_file, _ = sf.read(file_path)
            wav_file = wav_file[int(len(wav_file)*self.restrict_length[0]):int(len(wav_file)*self.restrict_length[1])]
            if self.metatags:
                metadata = {k: v for k, v in
                            zip(self.metatags, self.file_list[index].relative_to(self.folder_path).parts[:-1])}
                metadata[self.metatags[-1]] = self.file_list[index].stem
            if self.cache:
                self.data[index] = (wav_file, metadata) if metadata else wav_file
            else:
                return (wav_file, metadata) if metadata else wav_file
        return self.data[index]

    def __len__(self):
        return len(self.data)


class PairedWavDataset(WavDataset):
    """
    Loads audio files from disk and enrich meta dictionary using file path, also loads related clean speech files
    """
    def __init__(self,
                 folder_paths: Dict[str, Union[str, Path]],
                 reference_path: str,
                 file_extension='.wav',
                 lazy_load=True,
                 cache=False,
                 metatags: Dict[str, List[str]] = None,
                 restrict_length: Optional[List[float]] = [0, 1]
                 ):
        """

        Args:
            folder_path: root path of audio files
            file_extension: file type to be loaded (e.g. ".wav")
            lazy_load: If false, load all files into RAM on instantiation
            cache: cache files once loaded
            metatags: list of tags for the metadata dictionary.
        """
        self.folder_paths = {}
        self.path_types = [path_type for path_type, _ in folder_paths.items()]
        for path_type in self.path_types:
            self.folder_paths[path_type] = Path(folder_paths[path_type])
        self.reference_path = reference_path
        self.file_list = sorted(self.folder_paths[self.reference_path].glob(f"**/*{file_extension}"))

        self.data = {}
        for path_type in self.path_types:
            self.data[path_type] = [None] * len(self.file_list)
        self.data['meta'] = [None] * len(self.file_list)
        self.cache = cache
        self.metatags = metatags
        self.restrict_length = restrict_length

        if not lazy_load:
            for i in range(self.__len__()):
                self.__getitem__(i)

    def __getitem__(self, index: int):
        metadata = None
        if self.data[self.reference_path][index] is None:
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
                wav_file, _ = sf.read(file_path)
                wav_file = wav_file[int(len(wav_file)*self.restrict_length[0]):int(len(wav_file)*self.restrict_length[1])]

                if path_type == self.reference_path:
                    metadata = {k: v for k, v in
                                zip(self.metatags[path_type], self.file_list[index].relative_to(base_path).parts[:-1])}
                    metadata[self.metatags[path_type][-1]] = self.file_list[index].stem
                    self.data['meta'][index] = metadata
                    datapoint['meta'] = metadata

                if self.cache:
                    self.data[path_type][index] = wav_file
                datapoint[path_type] = wav_file

            return datapoint

        return None #{self.reference_path: self.data[index], }

    def __len__(self):
        return len(self.data[self.reference_path])