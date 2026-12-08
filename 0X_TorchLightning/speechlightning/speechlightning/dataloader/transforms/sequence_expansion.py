import torch

from .transforms import Transform

ST_SYNONYMS = {'single-talk', 'singletalk', 'ST'}
DTNE_SYNONYMS = {'double-talk near-end', 'doubletalk nearend', 'DTNE'}
DTFE_SYNONYMS = {'double-talk far-end', 'doubletalk farend', 'DTFE'}
SCENARIO_LIST = ST_SYNONYMS | DTNE_SYNONYMS | DTFE_SYNONYMS

assert not ST_SYNONYMS & DTNE_SYNONYMS & DTFE_SYNONYMS

METHOD_LIST = ['repeat', 'split', 'mask']


def type_check(signals):
    try:
        assert isinstance(signals, torch.Tensor)
    except:
        raise TypeError('Expected torch.Tensor. Received ' + str(type(signals)) + '.')
    try:
        assert signals.ndim == 1
    except:
        raise TypeError('Expected 1-dimensional tensor. Received ' + str(signals.ndim) + ' dimensional tensor.')


class SeqExpansionTransform(Transform):
    """
    Expand a sequence for distinct convergence and evaluation sections.
    """

    NAME = 'SeqExpansionTransform'

    def __init__(self,
                 scenario: str,
                 method: str = 'repeat',
                 seed=1234
                 ) -> None:
        """
        Args:
            scenario:   Echo scenario (ST/DTNE/DTFE).
            method:     Exansion method (repeat/split/mask).
            seed:       RNG seed.
        """
        super().__init__(seed=seed)

        try:
            assert scenario in SCENARIO_LIST
        except:
            raise ValueError(f'Given scenario {scenario} not in available scenario list. Available methos: {", ".join(SCENARIO_LIST)}.')

        try:
            assert method in METHOD_LIST
        except:
            raise ValueError(f'Given method {method} not in available method list. Available methos: {", ".join(METHOD_LIST)}.')

        self.scenario = scenario
        self.method = method

    def apply_transform(self, signals: torch.Tensor, meta=None):

        for i, signal in enumerate(signals):

            type_check(signal)

            if self.scenario in ST_SYNONYMS:
                match self.method:
                    case 'repeat':
                        eval_start = len(signal)
                        signal = torch.concatenate([signal, signal])
                    case _ if self.method in ['mask', 'split']:
                        eval_start = len(signal)//2
            elif self.scenario in DTNE_SYNONYMS:
                match self.method:
                    case 'repeat':
                        eval_start = 2 * len(signal)
                        signal = torch.concatenate([torch.zeros_like(signal), signal, signal])
                    case 'mask':
                        sec_len = len(signal)//3
                        eval_start = 2 * sec_len
                        signal[:sec_len] *= 0
                    case 'split':
                        sec_len = len(signal)//2
                        eval_start = 2 * sec_len
                        signal = torch.concatenate([torch.zeros(sec_len, dtype=signal.dtype), signal])
            elif self.scenario in DTFE_SYNONYMS:
                match self.method:
                    case 'repeat':
                        eval_start = 2 * len(signal)
                        signal = torch.concatenate([signal, torch.zeros_like(signal), signal])
                    case 'mask':
                        sec_len = len(signal)//3
                        eval_start = 2 * sec_len
                        signal[sec_len:eval_start] *= 0
                    case 'split':
                        sec_len = len(signal)//2
                        eval_start = 2 * sec_len
                        signal = torch.concatenate([signal[:sec_len], torch.zeros(sec_len, dtype=signal.dtype), signal[sec_len:]])

            signals[i] = signal

        return signals, {'EvalSeqStart': eval_start}


class SeqReductionTransform(Transform):
    """
    Reduce processed files to evaluation section.
    Usable with SeqExpansionTransform or by passing the section start in the meta data.

    The meta data entry `key` holds either the start of the evaluation section (one value, e.g. 'EvalSeqStart') or
    the lengths of all sections in samples (several values, e.g. 'section_lengths' = [convergence, ..., evaluation]);
    the evaluation section is the last one. Arrays of any shape are accepted (.mat files store vectors as 1 x N).
    """

    NAME = 'SeqReductionTransform'

    def __init__(self, key:str = 'EvalSeqStart', fs: int = 16000, seed=1234) -> None:
        """
        Args:
            key:    Meta data key with the evaluation section start or the section lengths, or one of
                    'Chall_STFE', 'Chall_STNE' (second half), 'Chall_DT' (AEC Challenge double-talk files).
            seed:   RNG seed.
        """
        super().__init__(seed)

        self.key = key
        self.fs = fs

    def apply_transform(self, signals, meta=None):

        sig_out = []

        if self.key in ['Chall_STFE', 'Chall_STNE']:
            cutoff = -len(signals[0])//2
        elif self.key == 'Chall_DT':
            cutoff = int(-(len(signals[0])-15*self.fs)//2)

        else:
            if meta is None or self.key not in meta:
                raise KeyError(self.key + ' not defined.')
            values = torch.as_tensor(meta[self.key]).flatten()
            cutoff = int(values[0]) if values.numel() == 1 else int(values[:-1].sum())

        for i, signal in enumerate(signals):

            type_check(signal)

            sig_out.append(signal[cutoff:])

        return sig_out, dict()
