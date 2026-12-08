"""
implementation of the DLAC model for AEC, based on the paper
"End-to-End Deep Learning-Based Adaptation Control for Linear Acoustic Echo Cancellation", 
IEEE/ACM Transactions on Audio, Speech, and Language Processing, vol. 32, pp. 227-238, 2024 
by T. Haubner, A. Brendel and W. Kellermann (doi: 10.1109/TASLP.2023.3325923).
https://ieeexplore.ieee.org/document/10288049

modified for our framework after the original official implementation by T. Haubner, available at 
https://github.com/ThomasHaubner/e2e_dnn_ad_control_for_lin_aec 
(Copyright (c) 2022, Thomas Haubner, Friedrich-Alexander-Universität Erlangen-Nürnberg.)
"""
from typing import Optional

import torch
from torch import Tensor
from torch import nn

from speechlightning.models.modular_model import ModularModel


class DLAC(nn.Module):
    def __init__(self, L, fc_dim, rnn_layers, rnn_dim, fdim, device):
        super().__init__()
        self.L = L
        self.rnn_layers = rnn_layers
        self.rnn_dim = rnn_dim
        self.fdim = fdim
        self.device = device

        self.fc_in = nn.Sequential(
            nn.Linear(self.L, fc_dim, bias=True),
            nn.LeakyReLU()
        )

        self.gru = nn.GRU(fc_dim, rnn_dim, rnn_layers, batch_first=True, bidirectional=False)

        self.fc_out1 = nn.Linear(rnn_dim, 1, bias=True)
        self.fc_out2 = nn.Linear(rnn_dim, 1, bias=True)

    def register_buffer(self, name: str, tensor: Optional[Tensor], persistent: bool = True) -> None:
        if persistent is False and isinstance(self, torch.jit.ScriptModule):
            raise RuntimeError("ScriptModule does not support non-persistent buffers")

        if '_buffers' not in self.__dict__:
            raise AttributeError(
                "cannot assign buffer before Module.__init__() call")
        elif '.' in name:
            raise KeyError("buffer name can't contain \".\"")
        elif name == '':
            raise KeyError("buffer name can't be empty string \"\"")
        elif hasattr(self, name) and name not in self._buffers:
            raise KeyError("attribute '{}' already exists".format(name))
        elif tensor is not None and not isinstance(tensor, torch.Tensor):
            raise TypeError("cannot assign '{}' object to buffer '{}' "
                            "(torch Tensor or None required)"
                            .format(torch.typename(tensor), name))
        else:
            self._buffers[name] = tensor
            if persistent:
                self._non_persistent_buffers_set.discard(name)
            else:
                self._non_persistent_buffers_set.add(name)

    def init_hidden(self, batch_size, device):
        return torch.zeros(self.rnn_layers, batch_size, self.rnn_dim).to(device=device)

    def forward(self, feat_maps, h, meta_data=None):

        # if meta_data is not None:
        #     epoch =  meta_data['epoch']

        #     if epoch < len(self.norm_list):
        #         with torch.no_grad():
        #             self.feat_mean = self.norm_list[epoch] * self.feat_mean + (1 - self.norm_list[epoch]) * torch.mean(feat_maps, dim=0, keepdim=True)       # estimate statistics by averaging over batch dimensions
        #             self.feat_pow = self.norm_list[epoch] * self.feat_pow + (1 - self.norm_list[epoch]) * torch.mean(feat_maps**2, dim=0, keepdim=True)

        #             if torch.any(self.feat_pow < self.feat_mean ** 2):
        #                 raise Exception('The feature normalization estimator does not work properly!')

        #             self.feat_std = torch.sqrt(self.feat_pow - self.feat_mean ** 2)

        # # normalizing feature batch
        # feat_maps = (feat_maps - self.feat_mean) / self.feat_std

        input_feature = feat_maps.flatten(0,1)

        feat = self.fc_in(input_feature).unsqueeze(1)
        rnn_out, h = self.gru(feat, h)
        m_mu = self.fc_out1(rnn_out).squeeze(1) #.permute(0, 2, 1)
        m_e = self.fc_out2(rnn_out).squeeze(1) #.permute(0, 2, 1)

        return m_mu, m_e, h


class DLAC_model(ModularModel):

    def __init__(self, cfg, *args, return_aux=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.fb_precision = 'float64'
        self.n_fft = cfg['n_fft']
        self.fdim = self.n_fft//2+1
        self.device = getattr(cfg, 'device', 'cpu')  # unused for tensor placement

        self.sr = cfg['sampling_rate']

        self.L = 8
        self.dlac = DLAC(L=4, fc_dim=64, rnn_layers=2, rnn_dim=64, fdim=self.fdim, device=self.device)
        self.delta_VSS = 1e-3
        self.psi = 0.9
        # non-persistent buffers: follow the module to its device, not part of the state dict
        self.register_buffer('floor_val', torch.tensor(10 ** (-12)), persistent=False)

        self.register_buffer('G', torch.Tensor([cfg['hop_size'] / cfg['win_size']]), persistent=False)

        self.return_aux = return_aux

    def encoder(self, s): #Dim_In: (B x t)
        # S = self.pytorch_filterbank.stft_train_full_nowindow(s, full=False)
        S = self.pytorch_filterbank.stft_train(s)
        return torch.permute(S, (0, 2, 1)) #Dim_Out: (B x Nfft x T)

    def decoder(self, S): #Dim_In: (B x Nfft x T)
        # s = self.pytorch_filterbank.istft_train_full_overlap_save(torch.permute(S, (0, 2, 1)), full=False)
        s = self.pytorch_filterbank.istft_train(torch.permute(S, (0, 2, 1)))
        return s #Dim_Out: (B x t)

    def forward(self, input_batch, meta_data=None):
        """
        Forward model
        :param input_batch: Time signal batch (B x T)
        :return: Time signal batch (B x T)
        """
        #x: torch.Tensor, y: torch.Tensor
        y = input_batch[0]
        x = input_batch[1]

        B, F, T = x.shape
        device = x.device
        # h_prior = torch.zeros(B * F, self.L, dtype=torch.complex64, device=device)
        h_posterior = torch.zeros(B * F, self.L, dtype=torch.complex64, device=device)
        hidden = self.dlac.init_hidden(B * F, device)

        # xt_in = x

        x = x.flatten(0,1)
        y = y.flatten(0,1)
        echo_hat = torch.zeros(B * F, T, dtype=torch.complex64, device=device)
        x_en = torch.zeros(B* F, dtype=torch.complex64, device=device)

        for t in range(T):
            if t < self.L:
                xt = torch.cat([torch.zeros(B*F, self.L - t - 1, dtype=torch.complex64, device=device), x[:, :t + 1]],
                               dim=-1)
            else:
                xt = x[:, t - self.L + 1:t + 1]
            # if xt.abs().mean() < 1e-5:
            #     continue

            if t == 0:
                x_en = torch.sum(torch.max(torch.abs(xt)**2,self.floor_val), -1, keepdim=True)
            else:
                x_en = self.psi * x_en + (1-self.psi) * torch.sum(torch.abs(xt)**2, -1, keepdim=True)

            # dh = h_posterior - h_prior
            # h_prior = h_posterior
            # e = y[:, t] - torch.matmul(xt.unsqueeze(1), h_prior).squeeze()

            # input_feature = torch.cat([xt, e.unsqueeze(1), dh.squeeze()], dim=1)

            d_prior = torch.sum(xt * h_posterior, dim=-1,keepdim=True)
            e = y[:, t:t+1] - d_prior
            input_feature = torch.stack([torch.abs(y[:, t]), torch.abs(x[:, t]), torch.abs(e).squeeze(-1), torch.abs(d_prior).squeeze(-1)], dim=-1)
            m_mu, m_e, hidden = self.dlac(input_feature.unflatten(0, (B,F)), hidden, meta_data)
            mu = m_mu / (x_en + torch.abs(m_e*e)**2 + self.delta_VSS)
            h_posterior = h_posterior + mu*(torch.conj(xt)*e)

            echo_hat[:, t] = torch.sum(xt * h_posterior, dim=-1) #xt*h_posterior #torch.matmul(xt.unsqueeze(1), h_posterior).squeeze()

        output = (y - echo_hat).unflatten(0, (B,F))

        # output_time = self.decoder(output)

        # output_time = output_time[:,:fin_len]

        return [output, echo_hat.unflatten(0, (B,F))] if self.return_aux else [output]