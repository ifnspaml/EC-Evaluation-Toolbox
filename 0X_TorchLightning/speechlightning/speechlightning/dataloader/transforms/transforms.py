from abc import ABC
from typing import Optional, Tuple

import numpy as np
import omegaconf

import torch


class Transform(ABC):
    """
    Base transform function for dataloader.
    """

    LIST_TYPE = (omegaconf.listconfig.ListConfig, list)

    NAME = "UnnamedTransform"

    def __init__(self, seed=1234) -> None:
        """
        Args:
            seed:   RNG seed
        """
        self.seed = seed
        self.rng: Optional[np.random.Generator] = None
        self.set_seed()

    def apply_transform(self, signals, meta=None) -> Optional[Tuple]:
        """
        Main function. Applies transformation per batch entry.

        Args:
            signal: (list of) input signals.
            meta:   Optional meta data (always passed by DL).
        """
        out_sigs = list()
        for signal in signals:
            out_sigs.append(signal)

        return out_sigs, dict()

    def apply_batchwise_transform(self, signals, meta) -> Optional[Tuple]:

        B = signals[0].shape[0] if isinstance(signals, self.transform.LIST_TYPE) else signals.shape[0]

        output = []

        for i in range(B):
            if isinstance(signals, self.transform.LIST_TYPE):
                c_signals = [s[i] for s in signals]
            else:
                c_signals = signals[i]

            c_meta = {k:v[i] for k,v in meta.items()}

            tmp_out = self.transform.apply_transform(c_signals, c_meta)[0]
            output.append(tmp_out)

        # stack components for batch entries; TODO: improve
        if isinstance(tmp_out, list):
            out_sigs = list()
            for i in range(len(tmp_out)):
                out_sigs.append(torch.stack([s[i] for s in output]))
        else:
            out_sigs = torch.stack(output)

    def apply_transform_to_batch(self, batch, target_keys, output_keys) -> dict:
        """
        Extracts dict keys for apply_transform funtion. Never changes.

        Args:
            target_keys: Dict entries for transform inputs.
            output_keys: Dict entries for transform outputs.
        """
        #TODO: REAL batch transform

        if "meta" not in batch:
            batch["meta"] = dict()
        assert len(target_keys) == len(output_keys)
        for targets, output_key in zip(target_keys, output_keys):
            batches = [batch[x] for x in targets]
            output = self.apply_transform(batches, batch["meta"])
            if output_key is not None:
                batch = batch | {o_key: o for o_key, o in zip(output_key, output[0])}
                batch["meta"] = batch["meta"] | output[1]

        return batch

    def set_seed(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
