import unittest

import torch

from speechlightning.losses import BraunLoss


class TestBraunLoss(unittest.TestCase):
    def setUp(self) -> None:
        self.braun_loss = BraunLoss()
        self.test_input = torch.complex(torch.rand(5, 256, 30), torch.rand(5, 256, 30))
        self.test_target = torch.complex(torch.rand(5, 256, 30), torch.rand(5, 256, 30))

    def test_inference(self):
        with torch.no_grad():
            loss = self.braun_loss(self.test_input, self.test_target)
        self.assertEqual([], list(loss.shape))

    def test_zero(self):
        zeros = torch.zeros_like(self.test_input)
        with torch.no_grad():
            loss = self.braun_loss(zeros, zeros)
        print(loss)

    def test_train(self):
        """
        Test if loss sinks with autograd
        :return:
        """
        current_prediction = torch.autograd.Variable(self.test_input[0], requires_grad=True)
        # current_prediction = torch.autograd.Variable(torch.zeros_like(self.test_input[0]),requires_grad=True)
        with torch.no_grad():
            current_prediction[0, 0] = 0.0
        last_loss = float('inf')
        optim = torch.optim.SGD([current_prediction], lr=1)
        with torch.autograd.detect_anomaly():
            for n in range(10):
                loss: torch.Tensor = self.braun_loss(current_prediction, self.test_target)
                loss.backward()
                optim.step()
                optim.zero_grad()
                self.assertGreater(last_loss, loss)
