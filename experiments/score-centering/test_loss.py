"""Compare autograd against explicit vocabulary sums, independently of the trainer."""

import unittest

import torch

from loss import CENTERED, METHODS, token_objective


class ScoreCenteringTest(unittest.TestCase):
    def check_gradient(self, method, p, q, head, sampled):
        theta = p.log().requires_grad_()
        logp = theta.log_softmax(0)
        cap = 2.
        loss = token_objective(method, logp[sampled], q[sampled].log(), cap,
                               logp[head], q[head].log())
        grad, = torch.autograd.grad(loss, theta)
        scores = torch.eye(len(p), dtype=p.dtype) - p
        weights = p / q
        if method == "sc":
            weights = torch.ones_like(q)
        elif method != "naive-is":
            weights = weights.clamp(max=cap)
        expected = weights[sampled] * scores[sampled]
        if method in CENTERED:
            expected -= (q * weights) @ scores
        torch.testing.assert_close(grad, expected)

    def test_corrections_and_tail(self):
        p = torch.tensor([.60, .10, .20, .10], dtype=torch.float64)
        # Unobserved tail proportional to trainer probabilities, with a non-unit mass ratio.
        q = torch.tensor([.25, .42, .22, .11], dtype=torch.float64)
        for method in METHODS:
            for sampled in range(len(p)):
                with self.subTest(method=method, sampled=sampled):
                    self.check_gradient(method, p, q, [1, 0], sampled)

    def test_truncated_tail(self):
        p = torch.tensor([.30, .10, .40, .20], dtype=torch.float64)
        q = torch.tensor([.55, .30, .10, .05], dtype=torch.float64)
        self.check_gradient("tis-sc", p, q, [0, 1], 3)

    def test_no_mismatch(self):
        p = torch.tensor([.55, .3, .15], dtype=torch.float64)
        for method in METHODS:
            self.check_gradient(method, p, p, [0, 1], 2)


if __name__ == "__main__":
    unittest.main()
