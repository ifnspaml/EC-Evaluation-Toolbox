import numpy as np
from scipy import linalg as LA

import torch

class Kalman(torch.nn.Module):
    """
    Frequency-domain adaptive Kalman filter, cf. Seidel, 2024. DOI: 10.1109/TASLP.2024.3402552
    """

    def __init__(self, K=1024, R=256, alpha=0.998, beta=0.5, Lambda=1.5, smoothing=False, return_aux=False, device='cpu', **kwargs):
        super(Kalman, self).__init__(**kwargs)
        self.M = K
        self.L = R
        self.beta = beta
        self.alpha = alpha
        self.A = alpha
        self.Lambda = Lambda
        self.smoothing = smoothing
        self.state_size = [K,K,K,K]

        self.f = 1 #self.L/self.M

        # if K == 1024 and R == 128:
        #     print('Loading pre-computed G matrix for K=1024, R=128')
        #     G_path = get_resources() / 'G_1024.mat'
        #     G = loadmat(G_path)
        #     G = torch.from_numpy(G['G'])
        # else:
        Fm = LA.dft(K)
        Fmi = np.conjugate(Fm) / K
        Q = np.concatenate((np.zeros((K - R, R)), np.eye(R)), 0)
        Qi = np.transpose(Q)
        G = torch.from_numpy(Fm @ Q @ Qi @ Fmi)

        self.G = G.type(torch.complex64).to(device)

        self.return_aux = return_aux

        # self.G = torch.Tensor([R/K]).to(device)

        # self.KC_mask = torch.from_numpy(np.concatenate((np.ones((K-R,)),np.zeros((R,))))).type(torch.complex64).to(device)

    def build(self, input_shape):

        self.built = True

    def get_initial_state(self,batch_size=None, device='cpu'):
        # [self.psi_d, self.psi_s, self.filter, self.P] = [torch.zeros((batch_size, self.K), dtype=torch.float32, device=device),
        #         torch.zeros((batch_size, self.K), dtype=torch.float32, device=device),
        #         torch.zeros((batch_size, self.K), dtype=torch.complex64, device=device),
        #         torch.ones((batch_size, self.K), dtype=torch.float32, device=device)]

        self.W_est = torch.zeros((batch_size, self.M),dtype=torch.complex64, device=device)
        self.P = torch.ones((batch_size, self.M),dtype=torch.float32, device=device)
        self.P_pred = torch.ones((batch_size, self.M),dtype=torch.float32, device=device)
        self.Psi_delta = torch.ones((batch_size, self.M),dtype=torch.float32, device=device)
        self.Psi_s = torch.zeros((batch_size, self.M),dtype=torch.complex64, device=device)
        self.Psi_s_last = torch.zeros((batch_size, self.M),dtype=torch.complex64, device=device)
        self.Psi_s_smooth = torch.zeros((batch_size, self.M),dtype=torch.complex64, device=device)
        self.H = torch.zeros((batch_size, self.M),dtype=torch.complex64, device=device)

        self.G_use = self.G.to(device) # .expand((batch_size,-1,-1))

    def update(self, Y, X, D_real=None):
        self.Psi_delta = self.W_est * torch.conj(self.W_est) + self.P
        self.Psi_delta *= (1-self.alpha**2)

        self.P_pred = self.alpha**2 * self.P + self.Psi_delta * self.Lambda

        self.W_est *= self.A

        E_tilde = Y - (X * self.W_est) # @ self.G_use) #.unsqueeze(-1)).squeeze(-1)

        self.Psi_s = E_tilde * torch.conj(E_tilde) + self.f * (X * self.P_pred * torch.conj(X))

        self.Psi_s_smooth = (1-self.beta)*self.Psi_s + self.beta*self.Psi_s_last
        self.Psi_s_last = self.Psi_s
        self.Psi_s = self.Psi_s_smooth

        D = self.f * (X * self.P_pred * torch.conj(X)) + self.Psi_s #
        D_inv = 1/(D+1e-15)
        mu = self.f * self.P_pred * D_inv # 
        K = mu * torch.conj(X)

        self.W_est += K * E_tilde

        if self.smoothing:
            W_est_c = torch.fft.ifft(self.W_est) #np.concatenate((self.W_est, self.W_est[-2:0:-1])))
            self.W_est = torch.fft.fft(W_est_c[:,1:self.M-self.L], n=self.M)

        self.P = self.P_pred - (self.f * K) * (X * self.P_pred)

    def enhance(self, Y, X):
        D_est = X*self.W_est # @ self.G_use) #).unsqueeze(-1)).squeeze(-1) #self.G @
        E = Y - D_est

        if self.return_aux == 'H':
            return E, self.W_est
        elif self.return_aux:
            return E, D_est

        return E

    def forward(self, Y, X):

        self.G_use = self.G_use.to(X.dtype)

        self.update(Y,X)

        return self.enhance(Y,X)


class Kalman2(torch.nn.Module):
    def __init__(self, K=1024, R=256, alpha=0.998, beta=0.5, Lambda=1.5, step_out='mu', smoothing=False, return_aux=False, device='cpu', **kwargs):

        self.K = K
        self.R = R
        self.beta = beta
        self.alpha = alpha
        self.Lambda = Lambda
        self.state_size = [K,K,K,K]
        self.step_out = step_out

        self.return_aux = return_aux

        Fm = LA.dft(K)
        Fmi = np.conjugate(Fm) / K
        Q = np.concatenate((np.zeros((K - R, R)), np.eye(R)), 0)
        Qi = np.transpose(Q)

        self.G = torch.tensor(Fm @ Q @ Qi @ Fmi).to(dtype=torch.complex64, device=device)

        super(Kalman2, self).__init__(**kwargs)

    def build(self, input_shape):

        self.built = True

    def get_initial_state(self,batch_size=None, device='cpu'):
        # [self.psi_d, self.psi_s, self.filter, self.P] = [torch.zeros((batch_size, self.K), dtype=torch.float32, device=device),
        #         torch.zeros((batch_size, self.K), dtype=torch.float32, device=device),
        #         torch.zeros((batch_size, self.K), dtype=torch.complex64, device=device),
        #         torch.ones((batch_size, self.K), dtype=torch.float32, device=device)]

        self.filter = torch.zeros((batch_size, self.K),dtype=torch.complex64, device=device)
        self.P = torch.ones((batch_size, self.K),dtype=torch.float32, device=device)
        self.P_pred = torch.ones((batch_size, self.K),dtype=torch.float32, device=device)
        self.psi_d = torch.ones((batch_size, self.K),dtype=torch.float32, device=device)
        self.psi_s = torch.zeros((batch_size, self.K),dtype=torch.float32, device=device)
        # self.psi_s_last = torch.zeros((batch_size, self.K),dtype=torch.complex64, device=device)
        # self.psi_s_smooth = torch.zeros((batch_size, self.K),dtype=torch.complex64, device=device)
        self.H = torch.zeros((batch_size, self.K),dtype=torch.complex64, device=device)

        self.G_use = self.G.to(device)

    def calculate_stepsize(self, X_squared, E_tilde):
        F = self.R / self.K

        mu_1 = F * self.P
        mu_2 = F * X_squared * self.P  # D-psi_s

        # self.psi_s=(
        #   (1 - self.beta) * (tf.math.conj(E_tilde)*E_tilde + F * (self.P * X_squared)) + self.beta * self.psi_s)
        self.psi_s = (
        (1 - self.beta) * (torch.real(E_tilde)**2 + torch.imag(E_tilde)**2 + F * (self.P * X_squared)) + self.beta * self.psi_s)

        mu = (mu_1/(mu_2 + self.psi_s)).nan_to_num(0)

        return mu

    def update_step(self, Y, X):

        X_squared = torch.real(X)**2 + torch.imag(X)**2 #X * torch.conj(X)

        F = self.R / self.K
        #self.psi_d=((1 - self.alpha ** 2) * (self.filter * torch.conj(self.filter) + self.P))
        self.psi_d = ((1 - self.alpha ** 2) * (torch.real(self.filter)**2 + torch.imag(self.filter)**2 + self.P))
        self.filter *= self.alpha
        self.P = (self.alpha ** 2 * self.P + self.Lambda * self.psi_d)

        #print(self.G.shape)
        #input(f"\nfilter {self.filter[0][:10]}\nG {self.G[0][:10]}")
        filtered = X * self.filter
        E_tilde = Y - (filtered @ self.G)

        mu = self.calculate_stepsize(X_squared, E_tilde)
        #input(f"E_tilde {E_tilde[0][:10]} \nmu {mu[0]}")
        K = mu * torch.conj(X)
        update = K * E_tilde

        self.filter += update
        self.P -= (F * mu * X_squared * self.P)

        if self.step_out == "mu":
            return mu
        elif self.step_out == "K":
            return K
        elif self.step_out == "Franzen":
            return mu * X_squared
        else:
            return update

    def prediction_step(self, Y, X):
        filtered = X * self.filter
        D = filtered @ self.G
        return D

    def forward(self, Y, X):

        self.G = self.G.to(X.dtype)

        self.update_step(Y, X)
        D = self.prediction_step(Y, X)
        E = Y - D

        if self.return_aux == 'H':
            return E, self.filter
        elif self.return_aux:
            return E, D

        return E


class FDKF_AEC_model(torch.nn.Module):

    def __init__(self, cfg, return_aux=False, return_redundant=True, smoothing=False):
        super().__init__()
        self.fb_precision = 'float64'
        self.n_fft = cfg['n_fft']

        self.return_aux = return_aux
        self.return_redundant = return_redundant

        self.Kalman = Kalman(K=cfg['n_fft'], R=cfg['hop_size'], smoothing=smoothing, return_aux=return_aux)#, device=self.device)

    def forward(self, input_batch, meta_data=None):
        """
        Forward model
        :param input_batch: frequency-domain signal batch for MIC and REF (2 x B x T)
        :return: frequency-domain signal batch (B x T)
        """
        #x: torch.Tensor, y: torch.Tensor

        Y = input_batch[0]
        X = input_batch[1]

        B, F, T = X.shape

        if F != self.n_fft:
            Y = torch.concat((Y, torch.flip(Y[:, 1:-1, :], dims=(1,))), dim=1) # reconstruct redundant frequencies
            X = torch.concat((X, torch.flip(X[:, 1:-1, :], dims=(1,))), dim=1)

        E_hat = torch.zeros_like(Y)
        if self.return_aux == 'H':
            H_hat = torch.zeros_like(Y)
        elif self.return_aux:
            D_hat = torch.zeros_like(Y)
        self.Kalman.get_initial_state(batch_size=B, device=Y.device)

        for t in range(T):
            if self.return_aux == 'H':
                E_hat[:,:,t], H_hat[:,:,t] = self.Kalman.forward(Y[:,:,t], X[:,:,t])
            elif self.return_aux:
                E_hat[:,:,t], D_hat[:,:,t] = self.Kalman.forward(Y[:,:,t], X[:,:,t])
            else:
                E_hat[:,:,t] = self.Kalman.forward(Y[:,:,t], X[:,:,t])

        if not self.return_redundant:
            E_hat = E_hat[:,:self.n_fft//2+1,:]
            if self.return_aux == 'H':
                H_hat = H_hat[:,:self.n_fft//2+1,:]
            elif self.return_aux:
                D_hat = D_hat[:,:self.n_fft//2+1,:]

        if self.return_aux == 'H':
            return [E_hat, H_hat]
        elif self.return_aux:
            return [E_hat, D_hat]
        return [E_hat]


class Kalman_filter():
    def __init__(self, K=1024, R=256, U=None, A=0.998, alpha=None, beta=0.5, overest=1.5, fs=16000, return_aux=None, **kwargs):
        self.L = R
        self.R = R
        if U is None:
            self.U = R
        else:
            self.U = U
        self.A = A
        if alpha is None:
            self.alpha = A
        else:
            self.alpha = alpha
        self.beta = beta
        self.Lambda = overest
        self.fs = fs

        self.M = K
        self.Nw = self.M-self.L
        self.f = self.L/self.M

        self.return_aux = return_aux

        Fm = LA.dft(self.M)
        Fmi = np.conjugate(Fm)/self.M
        Q = np.concatenate((np.zeros((self.M-self.L,self.L)), np.eye(self.L)), 0)
        Qi = np.transpose(Q)

        self.G = Fm @ Q @ Qi @ Fmi

        self.win = np.hanning(2*self.R)
        self.win_sqrt = np.sqrt(self.win)
        self.win_s_pad = np.concatenate((self.win_sqrt, np.zeros((self.M-2*self.R,))))

        self.get_initial_state()

    def get_initial_state(self,batch_size=None, device='cpu'):
        self.W_est = np.zeros((self.M,),dtype='complex128')
        self.P = np.ones((self.M,))
        self.P_pred = np.ones((self.M,))
        self.Psi_delta = np.ones((self.M,))
        self.Psi_s = np.zeros((self.M,),dtype='complex128')
        self.Psi_s_last = np.zeros((self.M,),dtype='complex128')
        self.Psi_s_smooth = np.zeros((self.M,),dtype='complex128')
        self.eVec = np.zeros((self.R*2,))
        self.H = np.zeros((self.M,),dtype='complex128')

        self.oracle = False
        self.settings_dict = None

    def update(self, Y, X):
        self.Psi_delta = self.W_est * np.conj(self.W_est) + self.P
        self.Psi_delta *= (1-self.alpha**2)

        self.P_pred = self.alpha**2 * self.P + self.Psi_delta * self.Lambda

        self.W_est *= self.A

        E_tilde = Y - self.G @ (X * self.W_est)

        self.Psi_s = E_tilde * np.conj(E_tilde) + self.f * (X * self.P_pred * np.conj(X))

        self.Psi_s_smooth = (1-self.beta)*self.Psi_s + self.beta*self.Psi_s_last
        self.Psi_s_last = self.Psi_s
        self.Psi_s = self.Psi_s_smooth

        D = self.f * (X * self.P_pred * np.conj(X)) + self.Psi_s
        D_inv = 1/(D+np.finfo(float).eps)
        mu = self.f * self.P_pred * D_inv
        K = mu * np.conj(X)

        self.W_est += K * E_tilde

        self.P = self.P_pred - (self.f * K) * (X * self.P_pred)

    def enhance(self, Y, X):
        D_est = self.G @ (X*self.W_est)

        return D_est

    def forward(self, Y, X, reset_filter=False):

        Y_in = Y

        Y = Y.squeeze(0).cpu().numpy()
        X = X.squeeze(0).cpu().numpy()

        if reset_filter:
            self.get_initial_state()

        self.update(Y,X)

        D_est = torch.tensor(self.enhance(Y,X)).unsqueeze(0).to(Y_in.device).to(Y_in.dtype)
        E = Y_in - D_est

        if self.return_aux == 'H':
            return E, torch.tensor(self.W_est).unsqueeze(0).to(Y_in.device).to(Y_in.dtype)
        elif self.return_aux:
            return E, D_est

        return E