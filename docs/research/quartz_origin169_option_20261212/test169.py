"""Behavior tests to run from the checkout via venv/bin/python -B."""

import unittest
from common169 import *


class Test169(unittest.TestCase):
    def test_center(self):
        from training169 import relative
        import torch

        x = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
        self.assertTrue(torch.equal(relative(x), relative(x.flip(1))))
        self.assertTrue(torch.allclose(relative(x), relative(x + 10)))
        self.assertFalse(torch.allclose(relative(x), relative(x.flip(-1))))
        self.assertEqual(relative(x * 0).abs().max().item(), 0)
        self.assertEqual(relative(x[:, :1]).abs().max().item(), 0)


if __name__ == "__main__":
    unittest.main()
