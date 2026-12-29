"""Small, offline checks. No model download or input images needed."""
from types import SimpleNamespace
import unittest

import torch

from mixed100.purifier import Mixed100Purifier


class Denoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 3, 1, bias=False)
        torch.nn.init.dirac_(self.conv.weight)
        self.calls = []

    def forward(self, x, t):
        self.calls.append((int(t[0]), x.dtype))
        return SimpleNamespace(sample=self.conv(x) * .05)


class Mixed100Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_replay_and_input_gradient(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        purifier = Mixed100Purifier(Denoiser()).to(device)
        image = torch.full((2, 3, 5, 7), .1, device=device, requires_grad=True)
        noise = torch.zeros_like(image)
        reverse = torch.zeros(100, *image.shape, device=device)
        result = purifier(image, noise, reverse)
        self.assertEqual(purifier.model.calls, [(i, torch.float32) for i in reversed(range(100))])
        probe = torch.ones_like(image)
        probe[0] *= 1e-10
        (gradient,) = torch.autograd.grad(result, image, probe)
        self.assertEqual(purifier.backward_model.calls, [(i, torch.float16) for i in range(100)])
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient[0].abs().min().item(), 0)
        self.assertFalse(any(p.requires_grad for p in purifier.parameters()))
        with torch.no_grad():
            replay = purifier(image, noise, lambda index, state: noise)
            torch.testing.assert_close(result, replay)
            # Here the entire trajectory is linear, away from clipping.
            torch.testing.assert_close(gradient * image, result * probe, rtol=.003, atol=1.e-15)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton")
    def test_filter_gradients(self):
        from mixed100.filter import Filter

        torch.manual_seed(4)
        guide = torch.rand(2, 3, 23, 37, device="cuda") * .04
        image = torch.rand_like(guide).requires_grad_()
        filt = Filter(image.shape).cuda()
        out = filt(image, guide)
        self.assertEqual(out.shape, image.shape)
        self.assertTrue((out >= 0).all() and (out <= 1.00001).all())
        objective = out.square().mean() + filt.compute_loss(out, guide).mean()
        gradients = torch.autograd.grad(objective, [image, *filt.parameters()])
        for gradient in gradients:
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.norm().item(), 0)

    def test_overflow_replays_one_image_at_a_time(self):
        purifier = Mixed100Purifier(Denoiser())
        image = torch.full((2, 3, 5, 7), .1, requires_grad=True)
        noise = torch.zeros_like(image)
        result = purifier(image, noise, lambda i, state: noise)
        batch_sizes = []
        purifier.model.register_forward_pre_hook(
            lambda module, inputs: batch_sizes.append(len(inputs[0]))
        )
        with torch.no_grad():
            purifier.backward_model.conv.weight.fill_(float("inf"))
        # The forward path is linear for this denoiser and small inputs.
        # Use different probes to detect swapped or duplicated replay slices.
        probe = torch.tensor([.25, -.5]).view(2, 1, 1, 1).expand_as(image)
        gradient, = torch.autograd.grad(result, image, probe)
        self.assertEqual(batch_sizes, [1] * 200)
        torch.testing.assert_close(gradient * image, result * probe, rtol=1.e-4, atol=1.e-7)


if __name__ == "__main__":
    unittest.main()
