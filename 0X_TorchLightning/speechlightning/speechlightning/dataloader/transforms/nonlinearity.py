from typing import Union, List

import torch

from .transforms import Transform

NL_MODES = ['sigmoid', 'SEF', 'atan']

class NonlinearTransform(Transform):
    """
    Applies a linear distortion to the input signal.
    """
    #TODO: verify and improve.

    NAME = 'NonlinearTransform'

    def __init__(self,
                 nl_chance: Union[float, List[float]],
                 nonlin:    Union[str, List[str]],
                 nl_params: Union[None, float, List[float]],
                 seed=1234
                 ) -> None:
        """
        Args:
            clipping:   (optional) min/max clipping values.
            seed:       RNG seed.
        """
        super().__init__(seed=seed)

        if not isinstance(nonlin, self.LIST_TYPE):
            self.nl_chance  = [nl_chance]
            self.nonlin     = [nonlin]
            self.nl_params  = [torch.tensor(nl_params)] if isinstance(nl_params, self.LIST_TYPE) else [[torch.tensor(nl_params)]]
        else:
            # sum chances
            for i in reversed(range(len(nl_chance))):
                nl_chance[i] = sum(nl_chance[i:])
            self.nl_chance  = nl_chance
            self.nonlin     = nonlin
            self.nl_params  = torch.tensor(nl_params)

        try:
            for nl in self.nonlin:
                assert nl in NL_MODES
        except AssertionError:
            raise AttributeError(f'Only the nonlinear function labels {", ".join(NL_MODES)} are supported.')

        try:
            assert self.nl_chance[-1] <= 1.0
        except AssertionError:
            raise AttributeError('Nonlinear chances amount to more than 100%. Sum: ' + str(nl_chance[-1]))

    def apply_nonlinear(self, x, mode, nl_params):

        if x.dtype == torch.float32 or x.dtype == torch.float16:
            x_type = 'float'
        else:
            x_type = 'int16'

        if mode == "sigmoid":
            # fit data range
            if x_type == "int16":
                x_in = x / 32768
            elif x_type == "float":
                x_in = x

            # speaker clipping
            x_max = 0.8
            x_hard = torch.clip(x_in, min=-x_max, max=x_max)

            # nonlinear amplification
            b = 1.5 * x_hard - 0.3*(x_hard**2)
            gamma = 1
            a = 4*torch.ones_like(x_in)
            for i in range(len(x_in)):
                if b[i] <= 0:
                    a[i] = 0.5

            c = -a*b
            div = 1+torch.exp(c)
            x_NL = gamma*(2/div-1)

            # restore original data range
            if x_type == "int16":
                x_NL = x_NL * 32768

            NL_param = 'sigmoid'

        elif mode == "atan":
            # fit data range
            if x_type == "int16":
                x_in = x
            elif x_type == "float":
                x_in = x * 32768

            alpha = 0.0001
            x_NL = torch.atan(alpha*x_in)/alpha

            # restore original data range
            if x_type == "float":
                x_NL = x_NL / 32768

            NL_param = 'atan'

        elif mode == "SEF":
            # fit data range
            if x_type == "int16":
                x_in = x / 32768
            elif x_type == "float":
                x_in = x

            nu = nl_params[self.rng.integers(0, len(nl_params), size=1)[0]]
            if nu < 100:
                x_NL=torch.sqrt(torch.pi*nu/2)*torch.erf(x_in/(torch.sqrt(2*nu)))
            else:
                x_NL = x_in

            if x_type == "int16":
                x_NL = x_NL * 32768

            NL_param = nu

        return x_NL, NL_param

    def apply_transform(self, signals, meta=None):

        param_list = []

        out_sigs = list()
        for signal in signals:
            

            curr_chance = self.rng.uniform()
            for j, chance in enumerate(self.nl_chance):
                if curr_chance < chance:
                    signal, param = self.apply_nonlinear(signal, self.nonlin[j], self.nl_params[j])
                    param_list.append(param)

                    # signals[i] = self.apply_nonlinear(signals[i], self.nonlin[j])
                    break

            out_sigs.append(signal)

        return out_sigs, dict() #{'nonlin_param': param_list}