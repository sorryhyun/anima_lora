"""FlashAttention on our wheel's fp16 input and output for blocks that train in fp16: Anima's
(``networks.attention_dispatch``) and MOSS's (``library.moss.model``)."""

from __future__ import annotations

import torch

try:
    from flash_attn import flash_attn_interface
    from flash_attn.flash_attn_interface import (
        _wrapped_flash_attn_backward,
        _wrapped_flash_attn_forward_f16in,
    )
except ImportError:
    flash_attn_interface = None
    _wrapped_flash_attn_backward = _wrapped_flash_attn_forward_f16in = None

# Wheel 261229 on: the backward kernel reads O in fp16 too (for dO·O; a bf16 O leaves its rounding in
# dQ and dK). Older ones want it in dO's bf16.
_BWD_TAKES_FP16_O = getattr(flash_attn_interface, "BACKWARD_TAKES_FP16_OUT", False)


class FlashAttn16(torch.autograd.Function):
    """flash_attn's ``FlashAttnF16inFunc`` with fp16 O, kept so and handed on in fp32: its own
    fp16 return would bring dO back in fp16, where a small one is zero. O leaves flattened to
    ``[B, L, H*D]``: with no view between them the compiler drops this widening and the
    output linear's rounding, which otherwise copy O."""

    @staticmethod
    def forward(ctx, q, k, v, scale, s_acc):
        q16, k16, v16 = (t.to(torch.float16) for t in (q, k, v))
        out, lse, rng = _wrapped_flash_attn_forward_f16in(
            q16, k16, v16, scale, s_acc, True
        )
        ctx.save_for_backward(q16, k16, v16, out, lse, rng)
        ctx.scale, ctx.s_acc = scale, s_acc
        return out.flatten(2).float()

    @staticmethod
    def backward(ctx, dout):
        q16, k16, v16, out, lse, rng = ctx.saved_tensors
        dout = dout.unflatten(-1, out.shape[-2:])
        # dO in bf16: a small one is zero in fp16
        dout = dout.to(torch.bfloat16)
        if not _BWD_TAKES_FP16_O:
            out = out.to(torch.bfloat16)
        dq, dk, dv = (torch.empty_like(t, dtype=dout.dtype) for t in (q16, k16, v16))
        _wrapped_flash_attn_backward(
            dout, q16, k16, v16, out, lse, dq, dk, dv,
            0.0, ctx.scale, False, -1, -1, 0.0, None, False,
            rng_state=rng, s_acc=ctx.s_acc,
        )  # fmt: skip
        return dq, dk, dv, None, None
