"""int8 ConvRot base linears for LoRA training on a frozen DiT.

A converted ``nn.Linear`` runs its forward ``Y = X Wᵀ`` through
``comfy_kitchen.int8_linear`` (per-256-column Hadamard rotation, per-token int8
activations, per-row int8 weight). Its input gradient ``dX = dY W`` runs either in
bf16 against the kept weight (mode ``fwd``) or through the same kernel against a
second int8 copy of ``Wᵀ`` rotated along N (mode ``full``, the weight is dropped).
The base weight gradient is never computed. Mode ``infer`` keeps only the forward copy,
for generation on the int8 base. :func:`stream_wqt_` turns ``full`` linears into
``stream`` ones, whose ``wq_t`` lives on the host and reaches the card only for the
block the backward is in.

``convert_(module, mode)`` swaps the class in place, so LoRA modules that hold a
reference to the original module object keep working. The forward copy is round to
nearest unless a calibrated one is given; the backward copy ``wq_t`` is always round
to nearest. Both sit in :class:`HeldCopy` children, where the block swapper's walk
over ``.weight`` finds them.
"""

from __future__ import annotations

import hashlib
import json
import math
import os

import comfy_kitchen
import torch
import torch.nn as nn
from safetensors import safe_open
from torch.utils.flop_counter import register_flop_formula

from library.int8.stream import WqtStream
from library.int8.convrot import INT8_MAX, rotate, row_scale

GROUP = 256
MODES = ("fwd", "full", "infer")


def quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(int8 (N, K) rotated along K, fp32 (N, 1) row scale)`` on ``w``'s device."""
    w_rot = rotate(w.float())
    scale = row_scale(w_rot)
    q = (w_rot / scale[:, None]).round().clamp(-INT8_MAX - 1, INT8_MAX)
    return q.to(torch.int8), scale[:, None].contiguous()


_fp32_division: bool | None = None


def kernel_divides_fp32() -> bool:
    """Whether ``comfy_kitchen.int8_linear`` divides a bf16 activation in fp32, so that a
    bf16 input gives the bits of the same input cast to fp32 (comfy-kitchen#289: stock
    0.2.41 rounds the value, scale and quotient to bf16; the ``fa2-sm120-fp32div`` stack's
    wheel does not). Probed once on the card; False without one."""
    global _fp32_division
    if _fp32_division is None:
        _fp32_division = False
        if torch.cuda.is_available():
            g = torch.Generator(device="cuda").manual_seed(0)
            x = torch.randn(64, 1024, device="cuda", generator=g).bfloat16()
            wq = torch.randint(
                -127, 128, (256, 1024), device="cuda", generator=g, dtype=torch.int8
            )
            s = torch.ones(256, 1, device="cuda")

            def run(a):
                return comfy_kitchen.int8_linear(
                    a,
                    wq,
                    s,
                    out_dtype=torch.bfloat16,
                    convrot=True,
                    convrot_groupsize=GROUP,
                )

            _fp32_division = torch.equal(run(x), run(x.float()))
    return _fp32_division


def int8_input_tag() -> str:
    """The compile-signature value for the int8 linears' input: ``fp32`` while the
    forward casts for a stock kernel, ``native`` when it passes its input through."""
    return "native" if kernel_divides_fp32() else "fp32"


@torch.library.custom_op("int8_train::mm", mutates_args=())
def int8_mm(x: torch.Tensor, wq: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """``x (…, K) @ dequant(wq)ᵀ`` → bf16 ``(…, N)``. A stock kernel rounds around its
    activation division to ``x``'s dtype (:func:`kernel_divides_fp32`): the forward then
    passes fp32, and the backward's bf16 ``dY`` takes that rounding."""
    y = comfy_kitchen.int8_linear(
        x.reshape(-1, x.shape[-1]),
        wq,
        s,
        out_dtype=torch.bfloat16,
        convrot=True,
        convrot_groupsize=GROUP,
    )
    return y.reshape(*x.shape[:-1], wq.shape[0])


@int8_mm.register_fake
def _(x, wq, s):
    return x.new_empty((*x.shape[:-1], wq.shape[0]), dtype=torch.bfloat16)


_dy_fast: bool | None = None


def dy_fast_available() -> bool:
    """Whether ``comfy_kitchen``'s standalone ConvRot quantizer takes the fast bf16 path
    (comfy-kitchen #333, which the fork's build turns on for that quantizer alone), on a
    card. The backward's ``dY`` then goes through it (:func:`mm_dy`) and the forward keeps
    ``int8_linear``'s fp32 division: the fast path costs the forward 5% of prediction
    error and leaves the LoRA gradient level on ``dY``. Probed once: on that path a bf16
    row and the same row cast to fp32 quantize differently. ``ANIMA_INT8_DY_FAST=0`` turns
    it off."""
    global _dy_fast
    if _dy_fast is None:
        _dy_fast = False
        if (
            torch.cuda.is_available()
            and hasattr(comfy_kitchen, "int8_mm_quantized")
            and os.environ.get("ANIMA_INT8_DY_FAST", "1") != "0"
        ):
            from comfy_kitchen.backends import cuda as ckc

            g = torch.Generator(device="cuda").manual_seed(0)
            x = torch.randn(64, 3072, device="cuda", generator=g).bfloat16()
            q16, _ = ckc.quantize_int8_rowwise_convrot(x, GROUP)
            q32, _ = ckc.quantize_int8_rowwise_convrot(x.float(), GROUP)
            _dy_fast = not torch.equal(q16, q32)
    return _dy_fast


@torch.library.custom_op("int8_train::mm_dy", mutates_args=())
def mm_dy(dy: torch.Tensor, wq_t: torch.Tensor, s_t: torch.Tensor) -> torch.Tensor:
    """:func:`int8_mm` for the backward's ``dY``: with :func:`dy_fast_available` its rows
    are quantized by the standalone quantizer ahead of the GEMM."""
    if not dy_fast_available():
        return int8_mm(dy, wq_t, s_t)
    from comfy_kitchen.backends import cuda as ckc

    rows = dy.reshape(-1, dy.shape[-1]).contiguous()
    q, xs = ckc.quantize_int8_rowwise_convrot(rows, GROUP)
    y = comfy_kitchen.int8_mm_quantized(q, xs, wq_t, s_t, out_dtype=torch.bfloat16)
    return y.reshape(*dy.shape[:-1], wq_t.shape[0])


@mm_dy.register_fake
def _(dy, wq_t, s_t):
    return dy.new_empty((*dy.shape[:-1], wq_t.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op("int8_train::linear_full", mutates_args=())
def linear_full(
    x: torch.Tensor,
    wq: torch.Tensor,
    s: torch.Tensor,
    wq_t: torch.Tensor,
    s_t: torch.Tensor,
) -> torch.Tensor:
    return int8_mm(x, wq, s)


@linear_full.register_fake
def _(x, wq, s, wq_t, s_t):
    return x.new_empty((*x.shape[:-1], wq.shape[0]), dtype=torch.bfloat16)


def _full_setup(ctx, inputs, output):
    x, _wq, _s, wq_t, s_t = inputs
    ctx.save_for_backward(wq_t, s_t)
    ctx.x_dtype = x.dtype


def _full_backward(ctx, dy):
    wq_t, s_t = ctx.saved_tensors
    dx = None
    if ctx.needs_input_grad[0]:
        dx = mm_dy(dy, wq_t, s_t).to(ctx.x_dtype)
    return dx, None, None, None, None


linear_full.register_autograd(_full_backward, setup_context=_full_setup)


@torch.library.custom_op("int8_train::linear_fwd", mutates_args=())
def linear_fwd(
    x: torch.Tensor, wq: torch.Tensor, s: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    return int8_mm(x, wq, s)


@linear_fwd.register_fake
def _(x, wq, s, w):
    return x.new_empty((*x.shape[:-1], wq.shape[0]), dtype=torch.bfloat16)


def _fwd_setup(ctx, inputs, output):
    x, _wq, _s, w = inputs
    ctx.save_for_backward(w)
    ctx.x_dtype = x.dtype


def _fwd_backward(ctx, dy):
    (w,) = ctx.saved_tensors
    dx = None
    if ctx.needs_input_grad[0]:
        dx = (dy.to(w.dtype) @ w).to(ctx.x_dtype)
    return dx, None, None, None


linear_fwd.register_autograd(_fwd_backward, setup_context=_fwd_setup)


_stream: WqtStream | None = None


def stream_wqt_(blocks: list[list[nn.Linear]]) -> WqtStream:
    """``full`` linears to ``stream``: ``blocks`` holds each DiT block's converted
    linears in one order, in execution order, with the same shapes block to block."""
    global _stream
    if _stream is not None:
        _stream.close()
    _stream = WqtStream(blocks)
    return _stream


def stream_compacted_(blocks: list[list[nn.Linear]]) -> WqtStream:
    """:func:`stream_wqt_` on a resident DiT. What stays on the card sat between the
    dropped weights and ``wq_t`` and would pin their pages, so it moves off and back."""
    stream = stream_wqt_(blocks)
    device = blocks[0][0].wq.device
    mods = [m for block in blocks for m in block]
    kept = [(m.held_wq, "weight") for m in mods]
    kept += [(m, k) for m in mods for k in ("s", "s_t")]
    for m, k in kept:
        m._buffers[k] = m._buffers[k].cpu()
    torch.cuda.empty_cache()
    for m, k in kept:
        m._buffers[k] = m._buffers[k].to(device)
    return stream


def close_stream() -> None:
    """Unregister the stream's host buffers; no-op without one."""
    global _stream
    if _stream is None:
        return
    _stream.close()
    _stream = None


@torch.library.custom_op("int8_train::dx_stream", mutates_args=())
def dx_stream(dy: torch.Tensor, s_t: torch.Tensor, sid: torch.Tensor) -> torch.Tensor:
    return mm_dy(dy, _stream.get(int(sid)), s_t)


@dx_stream.register_fake
def _(dy, s_t, sid):
    return dy.new_empty((*dy.shape[:-1], s_t.shape[0]), dtype=torch.bfloat16)


# sid is a tensor: as an int it would be a constant, one graph per block
@torch.library.custom_op("int8_train::linear_stream", mutates_args=())
def linear_stream(
    x: torch.Tensor,
    wq: torch.Tensor,
    s: torch.Tensor,
    s_t: torch.Tensor,
    sid: torch.Tensor,
) -> torch.Tensor:
    return int8_mm(x, wq, s)


@linear_stream.register_fake
def _(x, wq, s, s_t, sid):
    return x.new_empty((*x.shape[:-1], wq.shape[0]), dtype=torch.bfloat16)


def _stream_setup(ctx, inputs, output):
    x, _wq, _s, s_t, sid = inputs
    ctx.save_for_backward(s_t, sid)
    ctx.x_dtype = x.dtype


def _stream_backward(ctx, dy):
    s_t, sid = ctx.saved_tensors
    dx = None
    if ctx.needs_input_grad[0]:
        dx = dx_stream(dy, s_t, sid).to(ctx.x_dtype)
    return dx, None, None, None, None


linear_stream.register_autograd(_stream_backward, setup_context=_stream_setup)


_proj_ok: bool | None = None


def proj_available() -> bool:
    """Whether a LoRA down is read by the int8 quantizer: on a card, with a
    ``comfy_kitchen`` that has ``quantize_int8_convrot_proj`` (the ``fa2-sm120-fp32div``
    stack's wheel); ``ANIMA_INT8_PROJ=0`` turns it off. Probed once and kept in a module
    global, which a compiled forward guards on: call it before the blocks are compiled
    (both lines' training does, through ``qkv_save.prepare_training_compile``), or the
    first traced call sets it and the next one recompiles. At ``activation_memory_budget``
    0.4 the partitioner would recompute the q|k|v GEMM in the backward once that op
    carries the downs; training marks it saved while this is on (``qkv_save.QKVSave``).
    Users: MOSS's adapters (``library.lines.adapters``) and Anima's LoRA scaffold
    (``networks.lora_modules.base``)."""
    global _proj_ok
    if _proj_ok is None:
        _proj_ok = (
            torch.cuda.is_available()
            and hasattr(comfy_kitchen, "quantize_int8_convrot_proj")
            and os.environ.get("ANIMA_INT8_PROJ", "1") != "0"
        )
    return _proj_ok


# backward GEMM of the base, by Int8TrainLinear mode
_PROJ_MODES = {"infer": 0, "full": 1, "stream": 2, "fwd": 3}


@torch.library.custom_op("int8_train::proj", mutates_args=())
def proj_op(
    x: torch.Tensor,
    wq: torch.Tensor,
    s: torch.Tensor,
    p: torch.Tensor,
    bwd: torch.Tensor | None,
    bwd_s: torch.Tensor | None,
    sid: torch.Tensor | None,
    mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(x @ dequant(wq)ᵀ, x @ pᵀ)``: the base linear and a rank projection ``p``
    (R, K) (the LoRA downs on this input, stacked), with ``x`` read once for the
    quantizer and the projection. The second output is in ``p``'s dtype."""
    k = x.shape[-1]
    q, xs, h = comfy_kitchen.quantize_int8_convrot_proj(
        x.reshape(-1, k), p, out_dtype=p.dtype
    )
    y = comfy_kitchen.int8_mm_quantized(q, xs, wq, s, out_dtype=torch.bfloat16)
    lead = x.shape[:-1]
    return y.reshape(*lead, wq.shape[0]), h.reshape(*lead, p.shape[0])


@proj_op.register_fake
def _(x, wq, s, p, bwd, bwd_s, sid, mode):
    lead = x.shape[:-1]
    return (
        x.new_empty((*lead, wq.shape[0]), dtype=torch.bfloat16),
        x.new_empty((*lead, p.shape[0]), dtype=p.dtype),
    )


def _proj_setup(ctx, inputs, output):
    x, _wq, _s, p, bwd, bwd_s, sid, mode = inputs
    ctx.save_for_backward(x, p, bwd, bwd_s, sid)
    ctx.mode = mode


def _proj_backward(ctx, dy, dh):
    x, p, bwd, bwd_s, sid = ctx.saved_tensors
    dx = dp = None
    if ctx.needs_input_grad[0]:
        if ctx.mode == 1:
            dx = mm_dy(dy, bwd, bwd_s)
        elif ctx.mode == 2:
            dx = dx_stream(dy, bwd_s, sid)
        elif ctx.mode == 3:
            dx = dy.to(bwd.dtype) @ bwd
        else:
            raise RuntimeError("int8_train::proj: no input gradient in mode infer")
        dx = dx.to(x.dtype)
        if dh is not None:
            dx = dx + (dh.to(p.dtype) @ p).to(x.dtype)
    if ctx.needs_input_grad[3] and dh is not None:
        k = x.shape[-1]
        dp = dh.reshape(-1, p.shape[0]).to(p.dtype).t() @ x.reshape(-1, k).to(p.dtype)
    return dx, None, None, dp, None, None, None, None


proj_op.register_autograd(_proj_backward, setup_context=_proj_setup)


@register_flop_formula(torch.ops.int8_train.proj)
def _proj_flops(x_shape, wq_shape, s_shape, p_shape, *args, **kwargs) -> int:
    m = math.prod(x_shape[:-1])
    return int(0.5 * m * wq_shape[0] * wq_shape[1] + 2 * m * p_shape[0] * p_shape[1])


# The partitioner's knapsack prices an op by its flops, and an op with no formula at 1:
# recomputed first at any budget. 0.5 = int8's 0.42 ms against bf16's 0.87 ms (gemm_bench).
@register_flop_formula(
    [torch.ops.int8_train.linear_full, torch.ops.int8_train.linear_stream]
    + [torch.ops.int8_train.linear_fwd, torch.ops.int8_train.mm]
    + [torch.ops.int8_train.mm_dy]
)
def _int8_flops(x_shape, wq_shape, *args, **kwargs) -> int:
    return int(0.5 * math.prod(x_shape[:-1]) * wq_shape[0] * wq_shape[1])


class HeldCopy(nn.Module):
    """One int8 copy as a child's ``weight``, the name the block swapper moves."""

    def __init__(self, copy: torch.Tensor):
        super().__init__()
        self.register_buffer("weight", copy, persistent=False)


class Int8TrainLinear(nn.Linear):
    """Only ever made by :func:`convert_`; never constructed directly."""

    int8_mode: str

    @property
    def wq(self) -> torch.Tensor:
        return self.held_wq.weight

    @property
    def wq_t(self) -> torch.Tensor:
        return self.held_wq_t.weight

    def _apply(self, fn, recurse=True):
        # the trainer's unet.to(dtype=bf16) would round the fp32 row scales; keep
        # them fp32 and follow wq (int8, so dtype casts skip it) to its device
        scales = {k: v for k, v in self._buffers.items() if k in ("s", "s_t")}
        sid = self._buffers.get("sid")
        super()._apply(fn, recurse)
        for k, v in scales.items():
            self._buffers[k] = v.to(self.wq.device)
        if sid is not None:  # read in Python by the op, so it stays on the CPU
            self._buffers["sid"] = sid
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # a stock kernel rounds a bf16 input around its division: cast outside the
        # opaque op, where inductor fuses it into the producer (inside it ran as its own
        # copy kernel, ~3.5 ms per step: status.md). Never cast down: adaLN-fed inputs
        # arrive in fp32.
        if not _fp32_division:
            x = x.float()
        if self.int8_mode == "infer":
            return int8_mm(x, self.wq, self.s)
        if self.int8_mode == "full":
            return linear_full(x, self.wq, self.s, self.wq_t, self.s_t)
        if self.int8_mode == "stream":
            return linear_stream(x, self.wq, self.s, self.s_t, self.sid)
        return linear_fwd(x, self.wq, self.s, self.weight)

    def forward_proj(
        self, x: torch.Tensor, p: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(self(x), x @ pᵀ)`` from one read of ``x`` (:func:`proj_op`); needs
        :func:`proj_available`."""
        mode = self.int8_mode
        bwd = bwd_s = sid = None
        if mode == "full":
            bwd, bwd_s = self.wq_t, self.s_t
        elif mode == "stream":
            bwd_s, sid = self.s_t, self.sid
        elif mode == "fwd":
            bwd = self.weight
        return proj_op(x, self.wq, self.s, p, bwd, bwd_s, sid, _PROJ_MODES[mode])


def load_int8_file(path: str, name_keys) -> tuple[dict, dict]:
    """``({module name: (wq, s)}, metadata)`` from a GPTQ file, for the converted
    module names. ``name_keys``: module name → its checkpoint weight keys, whose rows
    are concatenated."""
    out = {}
    with safe_open(path, framework="pt") as f:
        meta = dict(f.metadata() or {})
        keys = set(f.keys())
        names = json.loads(meta["int8_modules"])
        for name in names:
            ks = name_keys(name)
            missing = [k for k in ks if k not in keys]
            if missing:
                raise ValueError(f"{path}: no {missing[0]}")
            wq = torch.cat([f.get_tensor(k) for k in ks])
            s = torch.cat(
                [f.get_tensor(k.removesuffix("weight") + "weight_scale") for k in ks]
            )
            out[name] = (wq, s.float().reshape(-1, 1))
    return out, meta


def convert_(module: nn.Linear, mode: str, forward_copy=None) -> None:
    """``forward_copy``: a calibrated ``(wq, s)`` in place of round to nearest."""
    if mode not in MODES:
        raise ValueError(f"int8 mode {mode!r}, expected one of {MODES}")
    kernel_divides_fp32()
    if module.bias is not None:
        raise ValueError("int8 base linears are bias-free")
    w = module.weight.detach()
    if forward_copy is None:
        wq, s = quantize(w)
    else:
        wq, s = (t.to(w.device) for t in forward_copy)
    module.held_wq = HeldCopy(wq)
    module.register_buffer("s", s, persistent=False)
    if mode == "full":
        wq_t, s_t = quantize(w.t().contiguous())
        module.held_wq_t = HeldCopy(wq_t)
        module.register_buffer("s_t", s_t, persistent=False)
    if mode != "fwd":
        del module.weight
    module.int8_mode = mode
    module.__class__ = Int8TrainLinear


def attach_infer_(module: nn.Linear, wq: torch.Tensor, s: torch.Tensor) -> None:
    """Mode ``infer`` on a linear whose float weight was never loaded (meta): the
    forward copy ``(wq, s)`` goes in as is."""
    kernel_divides_fp32()
    if module.bias is not None:
        raise ValueError("int8 base linears are bias-free")
    module.held_wq = HeldCopy(wq)
    module.register_buffer("s", s, persistent=False)
    del module.weight
    module.int8_mode = "infer"
    module.__class__ = Int8TrainLinear


def base_fingerprint(targets: list[tuple[str, nn.Linear]]) -> str:
    """sha256 over the bf16 bytes of the first and last target weights, before any
    conversion: an int8 file applies only to the checkpoint it was made from."""
    return fingerprint(
        [(name, mod.weight.detach()) for name, mod in (targets[0], targets[-1])]
    )


def fingerprint(named: list[tuple[str, torch.Tensor]]) -> str:
    """:func:`base_fingerprint` over ``(name, float weight)`` pairs."""
    h = hashlib.sha256()
    for name, w in named:
        h.update(name.encode())
        h.update(w.to(torch.bfloat16).cpu().view(torch.int16).numpy().tobytes())
    return h.hexdigest()
