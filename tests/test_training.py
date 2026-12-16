import unittest

import torch
from torch.testing import assert_close

from examples.train import ToyMoE, step
from hlfr import bias_delta


class TrainingTest(unittest.TestCase):
    def test_step_and_restore(self):
        torch.manual_seed(1234)
        model = ToyMoE()
        batches = [torch.randn(32, 16) for _ in range(4)]
        counts = sum(torch.bincount(model(x)[1].flatten(), minlength=8) for x in batches)
        assert_close(model.bias, torch.zeros(8))
        step(model, torch.optim.SGD(model.parameters(), lr=0.01), batches)
        assert_close(model.bias, bias_delta(counts, 2))
        clone = ToyMoE()
        clone.load_state_dict(model.state_dict())
        assert_close(model.bias, clone.bias)
        assert_close(model(batches[0]), clone(batches[0]))
