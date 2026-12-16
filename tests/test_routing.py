import unittest

import torch
from torch.testing import assert_close

from hlfr import bias_delta, route


class FeedbackTest(unittest.TestCase):
    def test_same_expert_signs_opposite_overload(self):
        c = torch.tensor([[190, 30, 150, 30], [150, 30, 190, 30]])
        e10 = bias_delta(c, 2, rho=0)
        assert_close(e10[0], e10[1])
        d = bias_delta(c, 2) - e10
        assert_close(d[0], torch.tensor([-.001, -.001, .001, .001]))
        assert_close(d[0], -d[1])

    def test_center_after_clipping(self):
        c = torch.tensor([60, 60, 49, 49, 41, 41])
        d = bias_delta(c, 3, eta=0, rho=1)
        raw = torch.tensor([-1., .2, 1.])
        assert_close(d, (raw - raw.mean()).repeat_interleave(2))

    def test_empty_and_balanced(self):
        c = torch.tensor([[0, 0, 0, 0], [1, 9, 2, 8]])
        assert_close(bias_delta(c, 2), bias_delta(c, 2, rho=0))

    def test_stacked_layers_and_fp32(self):
        c = torch.tensor([[0, 1, 0, 0], [3, 4, 7, 9]], dtype=torch.bfloat16)
        delta = bias_delta(c, 4)
        self.assertEqual(delta.dtype, torch.float32)
        assert_close(delta, torch.stack([bias_delta(row, 4) for row in c]))
        assert_close(delta[0], torch.tensor([.0015, -.0025, .0015, .0015]))

    def test_unbiased_weights_and_gradient(self):
        x = torch.tensor([[3., 2., 1., 0.]], requires_grad=True)
        ids, w = route(x, torch.tensor([0., 0., 0., 1.]), 2)
        self.assertEqual(ids.tolist(), [[3, 0]])
        a = x.sigmoid()[:, [3, 0]]
        assert_close(w, a / a.sum(-1, keepdim=True))
        w[0, 0].backward()
        self.assertGreater(x.grad[0, 3].item(), 0)
        self.assertEqual(x.grad[0, 1].item(), 0)

    def test_group_selection(self):
        x = torch.logit(torch.tensor([[.99, .1, .7, .6]]))
        ids, _ = route(x, torch.zeros(4), 2, groups=2, keep_groups=1)
        self.assertEqual(ids.tolist(), [[2, 3]])

    def test_invalid_settings(self):
        for kwargs in [dict(ep_size=3), dict(ep_size=1, clip=0), dict(ep_size=2, eta=-1)]:
            with self.assertRaises(ValueError):
                bias_delta(torch.ones(4), **kwargs)
        with self.assertRaises(ValueError):
            route(torch.ones(4), torch.zeros(4), 3, groups=2)


if __name__ == "__main__":
    unittest.main()
