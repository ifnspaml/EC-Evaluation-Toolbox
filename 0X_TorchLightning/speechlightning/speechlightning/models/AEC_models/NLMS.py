import torch


class NLMS_filter(torch.nn.Module):
    """
    Basic nonlinear least means square filter.
    """

    def __init__(self, length=1024, mu=0.7, **kwargs):
        super(NLMS_filter, self).__init__()
        self.length = length
        self.state_size = [length,length]
        self.mu = mu
        self.delta = 1

    def reset(self, device):
        self.filter = torch.zeros((self.length,), device=device)
        self.reference = torch.zeros((self.length,), device=device)

    def update_step(self, y, x):
        norm = torch.dot(self.reference,self.reference)
        self.reference = torch.roll(self.reference, shifts=1, dims=-1)
        self.reference[0] = x

        d = torch.dot(self.reference, self.filter)
        e_prio = y - d
        pre_factor = self.mu * e_prio / (norm + self.delta)
        self.filter += pre_factor * self.reference

    def prediction_step(self, y):
        d = torch.dot(self.reference, self.filter)
        return y - d

    def call_step(self, y, x):

        self.update_step(y, x)
        output = self.prediction_step(y)

        return output

    def run(self, y,x):

        self.reset(y.device)

        length = min(len(y),len(x))
        e = torch.zeros_like(y)
        for i in range(length):
            self.update_step(y[i], x[i])
            e[i] = self.prediction_step(y[i])

        return e

    def forward(self, input_batch, meta_data=None):
        """
        Forward model
        :param input_batch: Time signal batch for MIC and REF (B x T)
        :return: Time signal batch (B x T)
        """
        #x: torch.Tensor, y: torch.Tensor

        y = input_batch[0]
        x = input_batch[1]

        B, _ = y.shape

        e_hat = torch.zeros_like(y)

        for b in range(B):
            e_hat[b] = self.run(y[b], x[b])

        return [e_hat]