# Adapted from Jean-Marie Lemercier.
# Copied for https://github.com/sp-uhh/storm/blob/master/preprocessing/nonlinear_mixing.py

import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple, Union, List
from typing_extensions import deprecated

import numpy as np
import soundfile as sf

from .transforms import Transform



def buildFFmpegCommand(params):
    filter_commands = ""
    #filter_commands += "[1:a]asplit=2[sc][mix];"
    filter_commands += "[0:a][1:a]sidechaincompress=" + \
                       f"threshold={params['threshold']}:" + \
                       f"ratio={params['ratio']}:" + \
                       f"level_sc={params['sc_gain']}" + \
                       f":release={params['release']}" + \
                       f":attack={params['attack']}" #+ \
#                       "[compr];"
#    filter_commands += "[compr][mix]amix=sum=1"

    commands_list = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        params["speech_path"],
        "-i",
        params["noise_path"],
        "-filter_complex",
        filter_commands,
        params["output_path"]
    ]

    # return (" ").join(commands_list)
    return commands_list


@deprecated('Not adjusted for new dataloader.')
class WindMixingTransform(Transform):
    """
    Legacy code.
    """

    def __init__(self,
                 target_key: Union[str, List[str], List[List[str]]],
                 output_key: Union[str, List[str], List[List[str]]],
                 ):
        super().__init__(target_key, output_key)
        self.sr = 16000
        self.params = {
            "snr_range": [-6, 14],
            "threshold_range": [0.1, 0.3],
            "ratio_range": [1, 20],
            "attack_range": [5, 100],
            "release_range": [5, 500],
            "sc_gain_range": [0.8, 1.2],
            "clipping_threshold_range": [0.85, 1.],
            "clipping_chance": .75,
        }

    def apply_transform(self, signal, meta=None) -> Optional[Tuple]:
        clean = signal[0]
        wind = signal[1]
        threshold = self.rng.uniform(self.params["threshold_range"][0], self.params["threshold_range"][1])
        ratio = self.rng.uniform(self.params["ratio_range"][0], self.params["ratio_range"][1])
        attack = self.rng.uniform(self.params["attack_range"][0], self.params["attack_range"][1])
        release = self.rng.uniform(self.params["release_range"][0], self.params["release_range"][1])
        sc_gain = self.rng.uniform(self.params["sc_gain_range"][0], self.params["sc_gain_range"][1])
        # per-call temporary directory: safe with several dataloader workers
        tmp_dir = tempfile.TemporaryDirectory(prefix="sl_windmixing_")
        clean_path = Path(tmp_dir.name) / "clean.wav"
        sf.write(clean_path, clean, self.sr)
        wind_path = Path(tmp_dir.name) / "wind.wav"
        sf.write(wind_path, wind, self.sr)
        output_tmp = Path(tmp_dir.name) / "out.wav"

        commands = buildFFmpegCommand({
            "speech_path": clean_path,
            "noise_path": wind_path,
            "output_path": output_tmp,
            "threshold": threshold,
            "ratio": ratio,
            "attack": attack,
            "release": release,
            "sc_gain": sc_gain
        })

        logging.debug(commands)
        if subprocess.run(commands).returncode != 0:
            print("There was an error running your FFmpeg script")

        # Clipper
        mix, _ = sf.read(output_tmp)
        tmp_dir.cleanup()
        mix = mix + wind
        if self.rng.random() < self.params["clipping_chance"]:
            clipping_threshold = self.rng.uniform(self.params["clipping_threshold_range"][0],
                                                   self.params["clipping_threshold_range"][1])
            mix = np.maximum(clipping_threshold * np.min(mix) * np.ones_like(mix), mix)
            mix = np.minimum(clipping_threshold * np.max(mix) * np.ones_like(mix), mix)
        return mix, {"wind_params": self.params}
