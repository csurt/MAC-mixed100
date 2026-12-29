"""Content-guided RGB filtering and structural loss for mixed100.

Each pixel has independent spatial logits. The CUDA kernel reconstructs
reflected quadrants on demand, so only the images and parameters need to
survive until backward. Atomic gradient accumulation can vary in the last
few bits between runs.
"""

from collections import Counter

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from kornia.filters import get_gaussian_kernel2d
from torch import nn


_KERNELS = ((21, 5), (5, 5), (17, 33), (7, 7), (17, 17), (5, 5), (3, 3))
_COUNTS = Counter(_KERNELS)


@triton.jit
def _reflect(i, size: tl.constexpr):
    # Take the absolute value before Triton's signed remainder at the border.
    i = tl.abs(i) % (2 * (size - 1))
    return tl.minimum(i, 2 * (size - 1) - i)


@triton.jit
def _filter(
    X, W, G, Y, DY, DX, DW,
    H: tl.constexpr, WIDTH: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    COLOR: tl.constexpr, BACKWARD: tl.constexpr, BLOCK: tl.constexpr,
):
    p = tl.program_id(0)
    batch = p // (H * WIDTH)
    pos = p % (H * WIDTH)
    row, col = pos // WIDTH, pos % WIDTH
    offsets = tl.arange(0, BLOCK)
    valid = offsets < KH * KW
    kr, kc = offsets // KW, offsets % KW
    rr = _reflect(row + kr - KH // 2, H)
    cc = _reflect(col + kc - KW // 2, WIDTH)
    xy = batch * 3 * H * WIDTH + rr * WIDTH + cc

    # All four reflections of an offset share the same quadrant parameter.
    qr = tl.minimum(kr, KH - 1 - kr)
    qc = tl.minimum(kc, KW - 1 - kc)
    wi = p * ((KH // 2 + 1) * (KW // 2 + 1)) + qr * (KW // 2 + 1) + qc
    logits = tl.load(W + wi, valid, other=-float("inf"))
    a = tl.exp(logits - tl.max(logits, 0))
    x0 = tl.load(X + xy, valid, other=0)
    x1 = tl.load(X + xy + H * WIDTH, valid, other=0)
    x2 = tl.load(X + xy + 2 * H * WIDTH, valid, other=0)

    center = batch * 3 * H * WIDTH + pos
    c0 = tl.load(G + center).to(tl.float64)
    c1 = tl.load(G + center + H * WIDTH).to(tl.float64)
    c2 = tl.load(G + center + 2 * H * WIDTH).to(tl.float64)
    d0 = tl.load(G + xy, valid, other=0).to(tl.float64) - c0
    d1 = tl.load(G + xy + H * WIDTH, valid, other=0).to(tl.float64) - c1
    d2 = tl.load(G + xy + 2 * H * WIDTH, valid, other=0).to(tl.float64) - c2
    d = tl.abs(d0) + tl.abs(d1) + tl.abs(d2)
    color = tl.exp((d * d).to(tl.float32) * (-0.5 / (COLOR * COLOR)))
    ac = a * color
    # The normalization epsilon acts after spatial softmax.
    denom = tl.sum(ac, 0) + 1.e-8 * tl.sum(a, 0)
    weight = ac / denom
    y0, y1, y2 = tl.sum(weight * x0, 0), tl.sum(weight * x1, 0), tl.sum(weight * x2, 0)
    if BACKWARD:
        g0 = tl.load(DY + center)
        g1 = tl.load(DY + center + H * WIDTH)
        g2 = tl.load(DY + center + 2 * H * WIDTH)
        tl.atomic_add(DX + xy, weight * g0, valid, sem="relaxed")
        tl.atomic_add(DX + xy + H * WIDTH, weight * g1, valid, sem="relaxed")
        tl.atomic_add(DX + xy + 2 * H * WIDTH, weight * g2, valid, sem="relaxed")
        dot_y = g0 * y0 + g1 * y1 + g2 * y2
        dw = a / denom * (color * (g0 * x0 + g1 * x1 + g2 * x2 - dot_y) - 1.e-8 * dot_y)
        tl.atomic_add(DW + wi, dw, valid, sem="relaxed")
    else:
        tl.store(Y + center, y0)
        tl.store(Y + center + H * WIDTH, y1)
        tl.store(Y + center + 2 * H * WIDTH, y2)


class _FusedFilter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weights, guidance):
        batch, _, height, width = x.shape
        kh, kw = weights.shape[-2] * 2 - 1, weights.shape[-1] * 2 - 1
        if weights.device != x.device or weights.dtype != torch.float32:
            raise ValueError("Filter parameters must be float32 on the input CUDA device")
        weights = weights.contiguous()
        out = torch.empty_like(x)
        ctx.grid = (batch * height * width,)
        ctx.config = dict(
            H=height, WIDTH=width, KH=kh, KW=kw, COLOR=0.05,
            BLOCK=triton.next_power_of_2(kh * kw), num_warps=4, enable_fp_fusion=False,
        )
        _filter[ctx.grid](x, weights, guidance, out, out, out, out, BACKWARD=False, **ctx.config)
        ctx.save_for_backward(x, weights, guidance)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gradient):
        x, weights, guidance = ctx.saved_tensors
        dx, dw = torch.zeros_like(x), torch.zeros_like(weights)
        _filter[ctx.grid](
            x, weights, guidance, gradient, gradient.contiguous(), dx, dw,
            BACKWARD=True, **ctx.config,
        )
        return dx, dw, None


def _initial_logits(kernel, batch, pixels):
    kh, kw = kernel
    w = get_gaussian_kernel2d(kernel, torch.tensor([[1.5, 0.2]], dtype=torch.float32))
    quadrant = w[..., :kh // 2 + 1, :kw // 2 + 1].clamp(1.e-5, 0.999999).log()
    return nn.Parameter(quadrant.unsqueeze(0).repeat(batch, pixels, 1, 1))


def _median_map(guide, kernel):
    """Broadcast channel medians of disjoint, reflection-padded blocks."""
    h, w = guide.shape[-2:]
    kh, kw = kernel
    ph, pw = (-h) % kh, (-w) % kw
    padded = F.pad(guide, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), mode="reflect")
    blocks = padded.unfold(2, kh, kh).unfold(3, kw, kw)
    medians = blocks.flatten(-2).median(dim=-1).values
    return medians.repeat_interleave(kh, 2).repeat_interleave(kw, 3)[..., :h, :w]


def _box_sum(x, kernel):
    kh, kw = kernel
    padded = F.pad(x, (kw // 2, kw // 2, kh // 2, kh // 2), mode="reflect")
    columns = F.avg_pool2d(padded, (kh, 1), stride=1, divisor_override=1)
    return F.avg_pool2d(columns, (1, kw), stride=1, divisor_override=1)


class Filter(nn.Module):
    """Seven per-pixel guided filter stages with fixed clean-image guidance."""

    loss_factor = 0.015

    def __init__(self, shape):
        super().__init__()
        batch, channels, height, width = shape
        if batch < 1 or channels != 3 or height <= 10 or width <= 16:
            raise ValueError("Expected a nonempty RGB batch large enough for reflection padding")
        if batch * height * width * 153 >= 2**31:
            raise ValueError("Filter logits exceed the kernel's 32-bit indexing range")
        self.shape = tuple(shape)
        self.kernels = nn.ParameterList(
            [_initial_logits(k, batch, height * width) for k in _KERNELS]
        )
        self._guide = None
        self._median_cache = {}

    def prepare_guidance(self, guidance):
        if guidance.requires_grad or guidance.shape != self.shape:
            raise ValueError("Guidance must be fixed and match the configured RGB batch")
        self._guide = guidance
        self._version_at_cache = guidance._version
        self._median_cache.clear()

    def forward(self, x, guidance):
        if not x.is_cuda or x.dtype != torch.float32 or x.shape != self.shape:
            raise ValueError("Expected a float32 CUDA image batch matching the filter shape")
        if guidance.device != x.device or guidance.shape != x.shape or guidance.requires_grad:
            raise ValueError("Expected fixed, same-shaped guidance on the input device")
        x = x.contiguous()
        guidance = guidance.float().contiguous()
        with torch.cuda.device(x.device):
            for weights in self.kernels:
                x = _FusedFilter.apply(x, weights, guidance)
        return x

    def compute_loss(self, x, guidance, normalize=False):
        """Per-image structural penalty before multiplication by loss_factor."""
        if guidance is not self._guide or guidance._version != self._version_at_cache:
            self.prepare_guidance(guidance)
        # Center first to avoid cancellation in nearly constant regions.
        offset = x.detach().mean(dim=(-2, -1), keepdim=True)
        centered = x - offset
        losses = []
        for kernel, count in _COUNTS.items():
            if kernel not in self._median_cache:
                self._median_cache[kernel] = _median_map(guidance, kernel)
            median = self._median_cache[kernel] - offset
            area = kernel[0] * kernel[1]
            # Expand sum_q ||x_q - median_p||^2 using separable box sums.
            local = (
                _box_sum(centered.square(), kernel)
                - 2 * median * _box_sum(centered, kernel)
                + area * median.square()
            )
            loss = local.flatten(1).sum(-1, keepdim=True) / x[0].numel()
            losses.append(loss / (area if normalize else 1) * count)
        factor = sum(kh * kw for kh, kw in _KERNELS) if normalize else 1.0
        return torch.cat(losses, dim=-1).sum(-1) * factor
