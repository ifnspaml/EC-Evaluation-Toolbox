
"""
Implementation of the ULCNet model for AEC, based on the paper
"Align-ULCNet: Towards Low-Complexity and Robust Acoustic Echo and Noise Reduction"
https://ieeexplore.ieee.org/document/11226254
implementation adopted from https://github.com/kooBH/ULCNet/blob/main/ULCNet.py
"""

import omegaconf
import numpy as np

import torch
from torch import nn

from speechlightning.models.modular_model import ModularModel

LIST_TYPE = (omegaconf.listconfig.ListConfig, list)
import torch.nn.functional as F

"""
Channelwise Feature Orientation

Shetu, Shrishti Saha, et al. "Ultra Low Complexity Deep Learning Based Noise Suppression." arXiv preprint arXiv:2312.08132 (2023).
<-
Liu, Haohe, et al. "Channel-wise subband input for better voice and accompaniment separation on high resolution music." arXiv preprint arXiv:2008.05216 (2020).
"""


class CR(nn.Module):
    def __init__(self, n_band=130, sampling=5, **kwargs):
        super(CR, self).__init__()
        self.n_band = n_band
        self.sampling = sampling

    def forward(self,x):

        B,C,T,n_freq = x.shape
        sz_band = n_freq/(self.n_band)
        sz_band = int(np.ceil(sz_band))

        # pad frequency axis
        pad_freq = (sz_band*self.n_band) - n_freq
        if pad_freq > 0 :
            x = F.pad(x,(0,pad_freq))

        # B x C x T x n_band x sz_band
        x = x.view(B,C,T,self.n_band,sz_band)

        #reorientation of bands: stack every 'sampling' bands along channel axis
        y = torch.zeros(B,C,self.sampling,T,sz_band*self.n_band//self.sampling).to(x.device)

        for i in range(self.sampling):
            y[:, :, i, :, :] = x[:, :, :, i::self.sampling, :].contiguous().flatten(-2,-1)

        y = y.flatten(1,2)  # B x (C*sampling) x T x (sz_band*n_band/sampling)

        return y


class Encoders(nn.Module):
    def __init__(self, in_channels=8, channels=[64,96], kernel_sizes=[(1,3),(1,3)]):
        super(Encoders,self).__init__()

        for i in range(len(channels)):
            conv1 = nn.Conv2d(in_channels,in_channels,kernel_sizes[i],padding=(0,1),groups=in_channels)
            bn1 = nn.BatchNorm2d(in_channels)
            conv2 = nn.Conv2d(in_channels,channels[i],(1,1))
            bn2 = nn.BatchNorm2d(channels[i])

            setattr(self, 'conv'+str(i+1)+'1', conv1)
            setattr(self, 'bn'+str(i+1)+'1', bn1)
            setattr(self, 'conv'+str(i+1)+'2', conv2)
            setattr(self, 'bn'+str(i+1)+'2', bn2)

            in_channels = channels[i]

        self.maxpool = nn.MaxPool2d((1,2))

    def forward(self,x):

        x = F.relu(self.conv11(x))
        x = F.relu(self.conv12(x))

        x = F.relu(self.conv21(x))
        x = F.relu(self.conv22(x))
        x = self.maxpool(x)

        return x


class JointEncoder(nn.Module):
    def __init__(self, in_channels=64, channels=[64,96], kernel_sizes=[(1,3),(1,3)], stride=[(1,2), (1,2)]):
        super(JointEncoder,self).__init__()

        for i in range(len(channels)):
            conv1 = nn.Conv2d(in_channels,channels[i],kernel_sizes[i],padding=(0,1),stride=stride[i])
            bn1 = nn.BatchNorm2d(channels[i])

            setattr(self, 'conv'+str(i+1)+'1', conv1)
            setattr(self, 'bn'+str(i+1)+'1', bn1)

            in_channels = channels[i]

        self.maxpool = nn.MaxPool2d((1,2))

    def forward(self,x):

        x = F.relu(self.conv11(x))
        x = F.relu(self.conv21(x))

        return x


class FC(nn.Module):
    def __init__(self,in_dim = 256):
        super(FC,self).__init__()
        self.FC1 = nn.Linear(in_dim,257)
        self.FC2 = nn.Linear(257,257)

    def forward(self,x):
        x = F.leaky_relu(self.FC1(x))
        x = F.sigmoid(self.FC2(x))

        return x


class CNN(nn.Module):
    def __init__(self):
        super(CNN,self).__init__()
        self.conv1 = nn.Conv2d(2,32,(1,3),padding=(0,1))
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32,32,(1,3),padding=(0,1))
        self.bn2 = nn.BatchNorm2d(32)

    def forward(self,x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        return x

class ULCNet_Model(nn.Module):
    def __init__(self) :
        super(ULCNet_Model,self).__init__()
        """
        CR : Channel-wise reorientation
            n_band = 130
            overlap = 0
            sampling = 5
        """
        self.CR = CR()
        """
        Conv :
            4 separable conv layers
                (1 x 3) kernel
                channels { 32, 64, 96, 128} 
                except for thr first Conv layers
                downsampling is achieved through max-pooing at a factor of 2.
        """
        self.encoder_E = Encoders(in_channels=5, channels=[32,32], kernel_sizes=[(1,5),(1,3)])
        self.encoder_X = Encoders(in_channels=5, channels=[32,32], kernel_sizes=[(1,5),(1,3)])
        self.j_encoder = JointEncoder()

        """
        FGRU :
            bidirectional
            64 units
        """
        self.FGRU = nn.GRU(96,64,bidirectional=True,batch_first=True)

        """
        Pointwise Conv : 
            64 filters
        """
        self.pointwise1 = nn.Conv2d(128,64,(1,1))

        """
        Subband GRU : 
        2-subband TGRU blocks with 2 layers with 128 units
        """
        self.TGRU1 = nn.GRU(224,128,num_layers=2,bidirectional=False,batch_first=True)
        self.TGRU2 = nn.GRU(224,128,num_layers=2,bidirectional=False,batch_first=True)

        """
        FC : 
            2-layers with 257 neurons
        """
        self.FC = FC()

        """
        2nd Stage

        CNN
            two 2D Convs with 32 filter
            (1,3) kernel
        """
        self.CNN = CNN()

        """
        Pointwise 
            2 output channels
        """
        self.pointwise2 = nn.Conv2d(32,2,(1,1))

    """
    x : TF domain after STFT.
    window length : 32 ms
    16 ms hop size
    n_fft  = 512
    """
    def forward(self, e: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # e : [B,T,F]
        e_r = e.real.sign() * e.real.abs().pow(0.3)
        e_i = e.imag.sign() * e.imag.abs().pow(0.3)
        e_m = e.abs().pow(0.3).unsqueeze(1)  # [B,1,T,F]
        e_p = torch.atan2(e_i,e_r)

        x_m = x.abs().pow(0.3).unsqueeze(1)

        # CR
        e_z = self.CR(e_m)
        x_z = self.CR(x_m)

        e_z = self.encoder_E(e_z)  # [B,32,T,F]
        x_z = self.encoder_X(x_z)  # [B,32,T,F]

        z = torch.concat((e_z,x_z),dim=1)  # [B,3C,T,F]

        ### 1st Stage ###

        # Conv
        z = self.j_encoder(z)

        # FGRU
        # [B,C,T,F] -> [B*T,F,C]
        nB, nC, nT, nF = z.shape
        z = z.permute(0,2,3,1).contiguous()
        z = torch.reshape(z,(-1,nF,nC)).contiguous()
        z, _ = self.FGRU(z)
        # [B*T,F,C] -> [B,C,T,F]
        z = torch.reshape(z,(nB,nT,nF,-1)).contiguous()
        z = z.permute(0,3,1,2).contiguous()

        # Pointwise COnv
        z = self.pointwise1(z)

        # Subband Splitting
        # Flattening
        nB, nC, nT, nF = z.shape
        z = z.permute(0,2,1,3).contiguous()
        z = torch.reshape(z,(nB,nT,nC*nF)).contiguous()
        # Subband GRU blocks
        z1, _ = self.TGRU1(z[:,:,:224])
        z2, _ = self.TGRU2(z[:,:,224:])

        # Featrue Concatenation
        z = F.relu(torch.cat((z1,z2),dim=2))

        # FC Layers
        M_m = self.FC(z)

        # Intermediate Feature Computation
        Y_hat_r = M_m * torch.cos(e_p)
        Y_hat_i = M_m * torch.sin(e_p)
        Y_hat = torch.stack((Y_hat_r,Y_hat_i),dim=1)

        ### 2nd Stage ###

        # CNN
        z = self.CNN(Y_hat)

        # Pointwise Conv
        M = F.tanh(self.pointwise2(z))

        # Clean Speach Estimation
        s_r = M[:,0] * e_r
        s_i = M[:,1] * e_i

        # Power Law Decomposition
        s_r = s_r.sign() * s_r.abs().pow(1/0.3)
        s_i = s_i.sign() * s_i.abs().pow(1/0.3)

        z = torch.complex(s_r,s_i)

        return z


class ULCNet(ModularModel):
    """
        x : TF domain after STFT.
        window length : 32 ms
        16 ms hop size
        n_fft  = 512
    """
    def __init__(self,
        *args,
        n_fft = 512,
        #cfg,
        **kwargs
        ) :
        super().__init__(*args, **kwargs)

        self.n_feature = n_fft // 2 + 1

        self.model = ULCNet_Model()

    def forward(self, input_batch, meta_data=None):
        # input 

        in_sigs = [sig[:,:self.n_feature].transpose(1,2) for sig in input_batch]

        # [B,T,F]

        Y = self.model(*in_sigs)

        # [B,T,F]

        Y = torch.permute(Y,(0,2,1))

        return [Y]
