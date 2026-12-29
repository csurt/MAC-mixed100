"""Optimize the filters and image modifier against a fixed surrogate."""
import lpips
import torch

from .filter import Filter
from .purifier import Mixed100Purifier


class Protection:
    """State that persists across outer iterations for a single image batch."""

    def __init__(self, images, ddpm):
        device = images.device
        self.guide = images.detach().clone()
        self.metric = lpips.LPIPS(net="vgg").to(device).requires_grad_(False).eval()
        self.purifier = Mixed100Purifier.from_pretrained(ddpm).to(device)
        self.filter = Filter(images.shape).to(device)
        self.filter.prepare_guidance(self.guide)

        unit = (self.guide.clamp(-1, 1) + 1) / 2
        self.base = torch.atanh((unit * 2 - 1) * .999999)
        self.modifier = torch.zeros_like(self.base, requires_grad=True)
        groups = [{"params": [p], "lr": .05} for p in self.filter.parameters()]
        groups.append({"params": [self.modifier], "lr": .008})
        self.optimizer = torch.optim.Adam(groups)

    def step(self, objective):
        unit = (torch.tanh(self.modifier + self.base) + 1) / 2
        image = self.filter(unit * 2 - 1, self.guide)
        purified = self.purifier(image)

        # This is the training penalty, including the normalization used to
        # calibrate its threshold. It is not a standalone LPIPS evaluation.
        distance = self.metric(image, self.guide, normalize=True).flatten()
        perceptual = 2 * distance * (distance.detach() >= .005)
        structural = self.filter.compute_loss(image, self.guide) * self.filter.loss_factor
        penalties = (structural + perceptual).sum()
        penalty_grad, = torch.autograd.grad(penalties, image)

        # Release the perceptual branch before building the SD graph. Both
        # gradients meet at the filtered image, with a single filter backward.
        attack = objective(purified)
        attack_grad, = torch.autograd.grad(attack.sum(), image)
        image.backward(penalty_grad - attack_grad)
        for group in self.optimizer.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        metrics = torch.stack([term.detach().mean() for term in (attack, perceptual, structural)])
        # A checkpoint is the evaluated image, before the current Adam step.
        return image.detach(), metrics.tolist()
