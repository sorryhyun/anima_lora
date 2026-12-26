"""Block linears that train in fp16 (``--block_dtype fp16``, ``library.anima.stream``).

A value is rounded to fp16, handed on in fp32 so its gradient arrives in fp32 (in fp16 a small
one is zero), and kept for the backward in fp16. The backwards leave autocast themselves: a
compiled one is traced under the DiT's bf16 autocast, which would run their GEMMs in bf16 on a
weight cast every call. Imports torch alone: the LoRA modules read it,
and ``library.anima.models`` imports ``networks``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Round16(torch.autograd.Function):
    """fp16 rounding handed on in fp32, with a straight-through gradient."""

    @staticmethod
    def forward(ctx, x):
        return x.to(torch.float16).float()

    @staticmethod
    def backward(ctx, dy):
        return dy


# dY times 2 to this before its fp16 GEMM, by default. On 6 states of a LoRA's start the largest |dY| of the 196
# block linears was 2^-6.3, the largest |dX| 2^-7.9 and the smallest rms of a dY 2^-29.6
# (private experiment): 8 bits of room for dX, and fp16's absolute step 2^-24 sits 2^-11 under
# that rms. A maximum a row costs a pass over dY in every linear. The room is for a loss that
# is a mean; a sum's gradient overflows and takes a lower exponent.
DY_EXP = 16


def _dx16(dy: torch.Tensor, w: torch.Tensor, exp: int) -> torch.Tensor:
    """``dy @ w`` by an fp16 GEMM on ``dy`` times ``2**exp``, saturating; fp32 in and out."""
    scale = 2.0**exp
    top = 65504 / scale
    d16 = (dy.clamp(-top, top) * scale).to(torch.float16)
    return (d16 @ w).float() / scale


class _Linear16(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, exp):
        ctx.save_for_backward(w)
        ctx.exp = exp
        return F.linear(x.to(torch.float16), w).float()

    @staticmethod
    def backward(ctx, dy):
        (w,) = ctx.saved_tensors
        with torch.autocast(dy.device.type, enabled=False):
            return _dx16(dy, w, ctx.exp), None, None


def proj_grad16(dh: torch.Tensor, x16: torch.Tensor) -> torch.Tensor:
    """``dhᵀ @ x16`` over the M tokens, the gradient of a projection's weight, by an fp16
    GEMM. ``dh`` is scaled by its maximum and M: with ``|dh| <= 32 / M`` the sum stays under
    ``32 max|x|`` (``|x| < 1,000``)."""
    dh, x16 = dh.flatten(0, -2), x16.flatten(0, -2)
    s = dh.abs().amax().clamp_min(1e-30) * (dh.shape[0] / 32)
    return ((dh / s).to(torch.float16).t() @ x16).float() * s


class Norm16(torch.autograd.Function):
    """RMSNorm in fp32 on an fp16-valued ``x``, kept in fp16."""

    @staticmethod
    def forward(ctx, x, w, eps):
        ctx.save_for_backward(x.to(torch.float16), w)
        ctx.eps = eps
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w

    @staticmethod
    def backward(ctx, dy):
        x16, w = ctx.saved_tensors
        x, g = x16.float(), dy * w
        r = torch.rsqrt(x.square().mean(-1, keepdim=True) + ctx.eps)
        dx = r * (g - x * r.square() * (g * x).mean(-1, keepdim=True))
        return dx, None, None


class LoraUp16(torch.autograd.Function):
    """``h @ upᵀ`` by an fp16 GEMM, fp32 in and out. ``up`` starts at zero and grows by the
    learning rate, so it goes over its largest value, which keeps it off fp16's floor. Both
    backward GEMMs read one bf16 ``dy``: an fp16 one needs its maximum and a second copy,
    two passes over the full width."""

    @staticmethod
    def forward(ctx, h, up):
        h16 = h.to(torch.float16)
        ctx.save_for_backward(h16, up)
        s = up.abs().amax().clamp_min(1e-30)
        return F.linear(h16, (up / s).to(torch.float16)).float() * s

    @staticmethod
    def backward(ctx, dy):
        h16, up = ctx.saved_tensors
        bf16 = torch.bfloat16
        with torch.autocast(dy.device.type, enabled=False):
            dy = dy.to(bf16)
            dup = dy.flatten(0, -2).t() @ h16.to(bf16).flatten(0, -2)
            return (dy @ up.to(bf16)).float(), dup.float()


class _LinearProj16(torch.autograd.Function):
    """:class:`_Linear16` and the projection ``x @ pᵀ``, both fp16 GEMMs on one ``x``, the
    only copy kept; a bf16 projection would cast ``x`` again in each direction."""

    @staticmethod
    def forward(ctx, x, w, p, exp):
        x16 = x.to(torch.float16)
        ctx.save_for_backward(x16, w, p)
        ctx.exp = exp
        return F.linear(x16, w).float(), F.linear(x16, p.to(torch.float16)).float()

    @staticmethod
    def backward(ctx, dy, dh):
        x16, w, p = ctx.saved_tensors
        bf16 = torch.bfloat16
        with torch.autocast(dy.device.type, enabled=False):
            dx = _dx16(dy, w, ctx.exp) + (dh.to(bf16) @ p.to(bf16)).float()
            dp = proj_grad16(dh, x16)
        return dx, None, dp, None


class Fp16TrainLinear(nn.Linear):
    """The block linear in training: an fp16 weight, fp32 accumulation, fp16 values in fp32 on the way out.
    ``dy_exp``: :data:`DY_EXP`'s, set by the loss it trains on."""

    dy_exp = DY_EXP
    fp16_values = True  # what a LoRA module reads (``networks.lora_modules.base``)

    def _apply(self, fn, recurse=True):
        # the trainer's unet.to(dtype=bf16) would round the fp16 weight
        w = self.weight.data
        super()._apply(fn, recurse)
        if self.weight.dtype != w.dtype:
            self.weight.data = w.to(self.weight.device)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            return _Linear16.apply(x, self.weight, self.dy_exp)

    def forward_proj(
        self, x: torch.Tensor, p: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(self(x), x @ pᵀ)`` from one rounded ``x``, as the int8 linears' (a LoRA down
        on the base linear's input, ``networks.lora_modules.base``); fp32 in and out."""
        with torch.autocast(x.device.type, enabled=False):
            return _LinearProj16.apply(x, self.weight, p, self.dy_exp)
