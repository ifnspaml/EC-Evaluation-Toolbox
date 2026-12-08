from typing import Union, List
from typing_extensions import override
import glob, os

import numpy as np
import scipy.io

import torch, torchaudio

# import pyroomacoustics as pra

from speechlightning.dataloader.transforms.transforms import Transform


class ReverberateBaseTransform(Transform):
    """
    Add reverberation to the signal. Base function to be extended.
    """
    #TODO: verify and improve.

    def __init__(self,
                 rt60: Union[int, List[int]], #in samples TODO: in s?
                 cutoff: Union[None, int] = None,
                 distribution='uniform',
                 seed=1234
                 ) -> None:
        """
        Args:
            rt60:           Value or range of RT60 values.
            cutoff:         RIR length cutoff.
            distribution:   RT60 distribution (currently only uniform).
            seed:           RNG seed.
        """
        #TODO: distributions

        super().__init__(seed=seed)

        if not isinstance(rt60, self.LIST_TYPE):
            self.rt60 = [rt60,rt60] if isinstance(rt60, int) else [rt60*32768,rt60*32768]
        else:
            self.rt60 = rt60 if isinstance(rt60[0], int) else [x * 32768 for x in rt60]
        self.cutoff = cutoff
        self.seed = seed

        if distribution == "uniform":
            self.dist = self.rng.uniform

    def compute_RIR(self, rt, meta=None):

        #sanity check
        cutoff = 1 if self.cutoff is None else self.cutoff
        rirs = torch.zeros((cutoff,),dtype=torch.float64)
        rirs[0] = 1.

        # #echo test
        # rirs[cutoff-1] = 1.
        return rirs

    @override
    def apply_transform(self, signals, meta=None):

        out_sigs = list()
        for signal in signals:

            # rt60s = int(self.rt60[0]+(self.rt60[1]-self.rt60[0])*self.dist((signal[0],)))
            rt60s = int(self.dist(self.rt60[0], self.rt60[1]))

            rirs = self.compute_RIR(rt60s).type(signal.dtype) if rt60s > 1 else torch.ones(1)

            #TODO: apply
            echoes = torchaudio.functional.convolve(signal,rirs,"full")[:len(signal)]

            out_sigs.append(echoes)

        return out_sigs, dict()


class RevMetaTransform(ReverberateBaseTransform):

    NAME = 'RevMetaTransform'

    def __init__(self, *args, meta_id='FE_IR', **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.meta_id = meta_id

    @override
    def compute_RIR(self, rt60_i, meta=None):
        return meta[self.meta_id]


class RevExTransform(ReverberateBaseTransform):

    NAME = 'RevExTransform'

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.fs = 16000

    @override
    def compute_RIR(self, rt60_i, meta=None):

        rir_length = rt60_i #  if self.cutoff is None else self.cutoff
        cur_rir = torch.asarray(self.rng.standard_normal((rir_length,)))

        rt60_i = rt60_i / self.fs

        c_t60 = -1
        expo = 3
        it = 0
        x = torch.arange(1,10+1/rir_length,9/rir_length)

        while (c_t60 < rt60_i-0.001 or c_t60 > rt60_i+0.001) and it < 50:
            if c_t60 < rt60_i-0.001:
                expo = expo-rt60_i
            else:
                expo = expo+rt60_i
            EDC = torch.exp(-x**expo)

            wdecay = cur_rir*EDC[:-1]

            # t60 = reverb(wdecay, fs)
            EDC_temp = torch.zeros((rir_length,))
            for i in range(rir_length):
                EDC_temp[i] = torch.sum(wdecay[i:]**2)
            EDC_temp = EDC_temp/(EDC_temp[0]+10**(-15))
            EDC_temp = 20*torch.log10(EDC_temp)

            idx_s = torch.argmin(torch.abs(EDC_temp+40)) #-40dB
            idx_e = torch.argmin(torch.abs(EDC_temp+60)) #-60dB

            q_opt = (EDC_temp[idx_e]-EDC_temp[idx_s])/(idx_e-idx_s+10**(-15))   #TODO: remove eps?
            p_opt = EDC_temp[idx_s]-q_opt*idx_s
            J = torch.sum((EDC_temp[idx_s:idx_e]-(p_opt+q_opt*torch.arange(idx_s,idx_e)))**2)

            for p in torch.arange(p_opt-5,p_opt+5, 0.5):
                for q in torch.arange(q_opt-1,min(q_opt+1,0),0.01):
                    temp = torch.sum((EDC_temp[idx_s:idx_e]-(p+q*torch.arange(idx_s,idx_e)))**2)
                    if temp < J:
                        p_opt = p
                        q_opt = q
                        J = temp

            c_t60 = (-60-p_opt)/(q_opt*self.fs+10**(-15))

            it = it+1

        return wdecay


class RevPreTransform(ReverberateBaseTransform):

    NAME = 'RevPreTransform'

    def __init__(self, dir, *args, **kwargs) -> None:
        """
        Args:
            dir:            Path to load RIRs from.

            rt60:           Value or range of RT60 values.
            cutoff:         RIR length cutoff.
            distribution:   RT60 distribution (currently only uniform).
            seed:           RNG seed.
        """
        super().__init__(*args, **kwargs)

        self.fs = 16000

        self.RIR_list = glob.glob(os.path.join(dir, '*.mat'))

    @override
    def compute_RIR(self, rt60_i, meta=None):

        choice = np.random.choice(self.RIR_list)

        RIR = torch.Tensor(scipy.io.loadmat(choice)).squeeze()

        assert RIR.ndim == 1

        return RIR

# class RevImTransform(ReverberateBaseTransform):
#     def __init__(self, a, b, c, max_order=None,  **kwargs) -> None:
#         super().__init__(**kwargs)

#         self.fs = 16000

#         self.room = [a,b,c]
#         self.max_order = max_order

#     @override
#     def compute_RIR(self, rt60_i, meta=None):

#         material = pra.Material()

#         room = pra.ShoeBox(self.room, self.fs, max_order=self.max_order)

#         [a,b,c] = self.room
#         corners = np.array([0,0], [0,b], [a,b], [a,0])
#         wall = pra.Room.from_corners(corners)

#         room = pra.room.Room()