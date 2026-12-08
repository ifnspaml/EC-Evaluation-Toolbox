from pathlib import Path
from typing import List, Optional, Type

import soundfile as sf

import torch

from .transforms import Transform


class NamedTupleTransform(Transform):
    """
    Transformation to named tuples. Legacy code.
    """
    def __init__(
            self,
            out_type: Type[type],
            signal_mappings: dict[str, str],
            meta_mappings: dict[str, str]
            ):
        super().__init__()
        self.out_type = out_type
        self.signal_mappings = signal_mappings
        self.meta_mappings = meta_mappings

    def apply_transform_to_batch(self, batch) -> dict:
        self.out_type()


class Output(Transform):
    """
    Saves input signal as .wav file to disk.
    """

    NAME = 'Output'

    def __init__(self,
                 write_location: str,
                 sampling_rate: int,
                 file_descriptors: List[str],
                 path_descriptors: Optional[List[str]] = None,
                 running_idx: bool = False,
                 **kwargs
                 ):
        """
        Args:
            write_location:     Path to write audio files to.
            sampling_rate:      Sampling rate of input signal.
            file_descriptors:   Meta info to build file name.
            path_descriptors:   Meta info to build file path.
            running_idx:        (optional) running index (in case of ambigous file names).
            seed:               RNG seed.
        """
        super().__init__(**kwargs)

        write_location = Path(write_location)

        self.write_location = write_location
        write_location.mkdir(exist_ok=True, parents=True)
        self.sampling_rate = sampling_rate
        self.file_descriptors = file_descriptors
        self.path_descriptors = path_descriptors or []
        self.running_idx = running_idx
        if not running_idx:
            try:
                assert self.file_descriptors is not None
            except:
                raise AttributeError('If not using running idx, you must define file descriptors.')
        self.file_nr = 0

    def apply_transform(self, signals: torch.Tensor, meta=None):

        new_meta = dict()

        if self.running_idx:
            new_meta['file_nr'] = str(self.file_nr)
            filename = f"{self.file_nr:04d}-" + "-".join(
                [str(meta[k]) if k in meta else "None" for k in self.file_descriptors]
            )
            self.file_nr += 1
        else:
            filename = "-".join(
                [str(meta[k]) if k in meta else "None" for k in self.file_descriptors]
            )

        out_sigs = list()
        for signal in signals: #TODO: multi?

            out_path = self.write_location
            if self.path_descriptors:
                out_path = out_path / Path(*[str(meta[k]) if k in meta else "None" for k in self.path_descriptors])
            out_path.mkdir(parents=True, exist_ok=True)
            sf.write(out_path / f"{filename}.wav", signal.detach().cpu(), samplerate=self.sampling_rate, format="wav")

            out_sigs.append(signal)

        new_meta['filename'] = filename

        return out_sigs, new_meta #TODO: remove
