"""Mixed100 DDPM purification for RGB images in [-1, 1]."""

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_STEPS = 100


class _InputGradientConv(torch.autograd.Function):
    """A frozen convolution only needs its weights and input shape for the VJP."""

    @staticmethod
    def forward(ctx, image, weight, bias, stride, padding, dilation, groups):
        ctx.save_for_backward(weight)
        ctx.input_size = image.shape
        ctx.options = (stride, padding, dilation, groups)
        return F.conv2d(image, weight, bias, *ctx.options)

    @staticmethod
    def backward(ctx, grad_output):
        (weight,) = ctx.saved_tensors
        grad_image = nn.grad.conv2d_input(ctx.input_size, weight, grad_output, *ctx.options)
        return grad_image, None, None, None, None, None, None


class _FrozenConv2d(nn.Conv2d):
    def forward(self, image):
        if (
            not torch.is_grad_enabled() or not image.requires_grad
            or self.weight.requires_grad or (self.bias is not None and self.bias.requires_grad)
            or image.ndim != 4 or self.padding_mode != "zeros" or isinstance(self.padding, str)
            or image.dtype != self.weight.dtype
        ):
            return super().forward(image)
        return _InputGradientConv.apply(
            image, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups
        )


class _DDPMChain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, purifier, step_noises):
        # Save image states and the FP32 clamp decisions instead of UNet
        # activations. On CUDA both copies use the denoiser's current stream.
        states = torch.empty(
            (_STEPS, *image.shape), dtype=image.dtype, device="cpu", pin_memory=image.is_cuda
        )
        masks = torch.empty_like(states, dtype=torch.bool, pin_memory=image.is_cuda)
        result = purifier._sample(image, step_noises, states, masks)
        ctx.save_for_backward(states, masks)
        ctx.purifier = purifier
        return result

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        states, masks = ctx.saved_tensors
        gradient = ctx.purifier._chain_vjp(grad_output, states, masks)
        if not torch.isfinite(gradient).all():
            # Retry the same trajectory in FP32 on overflow, without drawing
            # new noise or passing a nonfinite FP16 result to the optimizer.
            # Limit the exceptional FP32 replay to one image at a time so it
            # also fits the memory budget used for mixed-precision batches.
            gradient = torch.cat([
                ctx.purifier._chain_vjp(grad_output[i:i + 1], states[:, i:i + 1], None)
                for i in range(len(grad_output))
            ])
            if not torch.isfinite(gradient).all():
                raise FloatingPointError("Nonfinite DDPM gradient after FP32 replay")
        return gradient, None, None


class Mixed100Purifier(nn.Module):
    """Frozen epsilon-prediction DDPM with a mixed-precision first-order VJP.

    The forward pass starts at timestep 99 and samples down to 0 in FP32.
    Backward visits every saved state and recomputes the UNet in FP16, so
    its derivatives are approximate. DDPM arithmetic and propagated image
    gradients stay in FP32. Move this module with .to(device) without casting
    its two models to a common dtype.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model.requires_grad_(False).eval().float()
        for layer in self.model.modules():
            # Keep parameters, hooks and shared references. Leave custom
            # Conv2d subclasses with their own forward implementations intact.
            if type(layer) is nn.Conv2d:
                layer.__class__ = _FrozenConv2d
        self.backward_model = copy.deepcopy(self.model).half()

        # Use the first 100 levels of a 1,000-level linear variance schedule.
        # Construct coefficients in float64, then store in sampling order.
        betas = torch.from_numpy(np.linspace(0.0001, 0.02, 1000, dtype=np.float64))[:_STEPS]
        alpha_bar = (1 - betas).cumprod(0)
        previous = torch.cat((alpha_bar.new_ones(1), alpha_bar[:-1]))
        self.register_buffer("timesteps", torch.arange(_STEPS - 1, -1, -1, device="cpu"))
        self.register_buffer("initial_alpha", alpha_bar[-1].sqrt().float())
        self.register_buffer("initial_sigma", (1 - alpha_bar[-1]).sqrt().float())
        sigma = torch.exp(0.5 * betas.log().float())
        sigma[0] = 0
        coefficients = {
            "sqrt_recip_alpha": (1 / alpha_bar).sqrt(),
            "sqrt_recipm1_alpha": (1 / alpha_bar - 1).sqrt(),
            "mean_x0": betas * previous.sqrt() / (1 - alpha_bar),
            "mean_xt": (1 - previous) * (1 - betas).sqrt() / (1 - alpha_bar),
            "step_sigma": sigma,
        }
        for name, value in coefficients.items():
            self.register_buffer(name, value.flip(0).float())
        self.eval()

    @classmethod
    def from_pretrained(cls, model_path):
        """Load a Diffusers UNet2DModel checkpoint or model identifier."""
        from diffusers import UNet2DModel

        return cls(UNet2DModel.from_pretrained(model_path))

    def _mean_step(self, image, index, *, save_mask=None, replay_mask=None):
        timestep = self.timesteps[index].expand(image.shape[0])
        with torch.autocast(device_type=image.device.type, enabled=False):
            if replay_mask is None:
                output = self.model(image, timestep)
            else:
                output = self.backward_model(image.half(), timestep)
        epsilon = output.sample if hasattr(output, "sample") else output["sample"]
        if epsilon.shape != image.shape:
            raise ValueError("Expected an epsilon-only RGB UNet with fixed variance")
        prediction = self.sqrt_recip_alpha[index] * image - self.sqrt_recipm1_alpha[index] * epsilon.float()
        if replay_mask is None:
            if save_mask is not None:
                save_mask.copy_(prediction.abs() <= 1, non_blocking=image.is_cuda)
            prediction = prediction.clamp(-1, 1)
        else:
            # Only the local derivative is needed here. Reuse the forward
            # derivative of clamp even when FP16 rounds across a boundary.
            prediction = prediction * replay_mask
        return self.mean_x0[index] * prediction + self.mean_xt[index] * image

    def _sample(self, image, step_noises, states=None, masks=None):
        for index in range(_STEPS):
            if states is not None:
                states[index].copy_(image, non_blocking=image.is_cuda)
            mask = masks[index] if masks is not None else None
            mean = self._mean_step(image, index, save_mask=mask)
            if index == _STEPS - 1:
                return mean
            if step_noises is None:
                noise = torch.randn_like(image)
            elif callable(step_noises):
                noise = step_noises(index, image)
                self._check_noise(noise, image, image.shape)
            else:
                noise = step_noises[index]
            image = mean + self.step_sigma[index] * noise

    def _chain_vjp(self, gradient, states, masks):
        for index in reversed(range(_STEPS)):
            state = states[index].to(gradient.device, non_blocking=gradient.is_cuda)
            mask = None
            if masks is not None:
                mask = masks[index].to(gradient.device, non_blocking=gradient.is_cuda)
                # Normalize each incoming gradient to avoid FP16 underflow,
                # then undo the scaling after this linear VJP.
                scale = 32.0 / gradient.abs().amax((1, 2, 3), keepdim=True).clamp_min(1e-20)
                gradient = gradient * scale
            with torch.enable_grad():
                image = state.detach().requires_grad_()
                # The sampler's additive noise has zero image derivative.
                mean = self._mean_step(image, index, replay_mask=mask)
                (gradient,) = torch.autograd.grad(mean, image, gradient)
            if masks is not None:
                gradient = gradient / scale
        return gradient

    @staticmethod
    def _check_noise(noise, image, shape):
        if (
            not isinstance(noise, torch.Tensor) or noise.shape != shape
            or noise.device != image.device or noise.dtype != image.dtype or noise.requires_grad
        ):
            raise ValueError(f"Expected fixed FP32 noise of shape {tuple(shape)} on {image.device}")

    def forward(self, x, noise=None, step_noises=None):
        """Purify [B, 3, H, W] images, optionally replaying fixed noise.

        Initial noise matches the image shape. Reverse noise may be a tensor
        [100, B, 3, H, W] or a callable (index, image) returning one noise
        tensor. The last transition is deterministic.
        """
        if x.ndim != 4 or x.shape[1] != 3 or x.shape[0] == 0:
            raise ValueError("Expected a nonempty [B, 3, H, W] batch")
        image = x.float().clamp(-1, 1)
        if noise is not None:
            self._check_noise(noise, image, image.shape)
        if step_noises is not None and not callable(step_noises):
            self._check_noise(step_noises, image, (_STEPS, *image.shape))
        if noise is None:
            noise = torch.randn_like(image)
        noisy = self.initial_alpha * image + self.initial_sigma * noise
        if torch.is_grad_enabled() and noisy.requires_grad:
            result = _DDPMChain.apply(noisy, self, step_noises)
        else:
            result = self._sample(noisy, step_noises)
        return result.clamp(-1, 1)
