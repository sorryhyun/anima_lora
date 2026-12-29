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
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.flop_counter import register_flop_formula

from library.runtime.fp16_linear import proj_grad16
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
    0.2.41 rounds the value, scale and quotient to bf16; our build, pinned in
    ``pyproject.toml`` for every card, does not). Probed once on the card, at a width for each quantizer kernel a bf16
    row can take (1024 columns the old one, 2048 and 3072 the fast ones, which round to
    bf16 in upstream's build and pack from fp32 in ours); False without a card."""
    global _fp32_division
    if _fp32_division is None:
        _fp32_division = False
        if torch.cuda.is_available():
            g = torch.Generator(device="cuda").manual_seed(0)

            def same(k):
                x = torch.randn(64, k, device="cuda", generator=g).bfloat16()
                wq = torch.randint(
                    -127, 128, (256, k), device="cuda", generator=g, dtype=torch.int8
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

                return torch.equal(run(x), run(x.float()))

            _fp32_division = all(same(k) for k in (1024, 2048, 3072))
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


@torch.library.custom_op("int8_train::mm16", mutates_args=())
def int8_mm16(
    x: torch.Tensor, wq: torch.Tensor, s: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """:func:`int8_mm` with an fp16 output, plus ``bias`` (N). No gradient of its own:
    training calls it inside :class:`_Int8Linear16`."""
    y = comfy_kitchen.int8_linear(
        x.reshape(-1, x.shape[-1]),
        wq,
        s,
        bias=bias,
        out_dtype=torch.float16,
        convrot=True,
        convrot_groupsize=GROUP,
    )
    return y.reshape(*x.shape[:-1], wq.shape[0])


@int8_mm16.register_fake
def _(x, wq, s, bias):
    return x.new_empty((*x.shape[:-1], wq.shape[0]), dtype=torch.float16)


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
        dx = int8_mm(dy, wq_t, s_t).to(ctx.x_dtype)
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
    return int8_mm(dy, _stream.get(int(sid)), s_t)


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


def _hip_int8_proj_supported() -> bool:
    """Whether the installed comfy_kitchen HIP backend supports int8 proj ops."""
    try:
        from comfy_kitchen.backends import hip as ckh
    except Exception:  # noqa: BLE001
        return False
    has_wmma = getattr(ckh, "has_wmma", None)
    return (
        hasattr(ckh, "quantize_int8_rowwise_convrot")
        and (has_wmma is None or bool(has_wmma()))
    )


def proj_available() -> bool:
    """Whether a LoRA down is read by the int8 quantizer: on a card, with a
    ``comfy_kitchen`` that has ``quantize_int8_convrot_proj`` (our build); ``ANIMA_INT8_PROJ=0`` turns it off. Probed once and kept in a module
    global, which a compiled forward guards on: call it before the blocks are compiled
    (both lines' training does, through ``qkv_save.prepare_training_compile``), or the
    first traced call sets it and the next one recompiles. At ``activation_memory_budget``
    0.4 the partitioner would recompute the q|k|v GEMM in the backward once that op
    carries the downs; training marks it saved while this is on (``qkv_save.QKVSave``).
    Users: MOSS's adapters (``library.lines.adapters``) and Anima's LoRA scaffold
    (``networks.lora_modules.base``)."""
    global _proj_ok
    if _proj_ok is None:
        base_ok = (
            torch.cuda.is_available()
            and hasattr(comfy_kitchen, "quantize_int8_convrot_proj")
            and hasattr(comfy_kitchen, "int8_mm_quantized")
            and os.environ.get("ANIMA_INT8_PROJ", "1") != "0"
        )
        if base_ok and getattr(torch.version, "hip", None):
            base_ok = _hip_int8_proj_supported()
        _proj_ok = base_ok
    return _proj_ok


def _fast_rows(rows: torch.Tensor) -> bool:
    """Whether ``comfy_kitchen``'s fast ConvRot quantizer takes ``rows`` (M, K) on an
    RTX 50 (0.2.43+anima.3): 16-bit, more than 8 of them, 2048 or 3072 to 16384 columns.
    Elsewhere the same call runs the older kernel, with the same codes."""
    k = rows.shape[-1]
    return (
        rows.dtype in (torch.bfloat16, torch.float16)
        and rows.shape[0] > 8
        and (k == 2048 or 3072 <= k <= 16384)
    )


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
    (R, K) (the LoRA downs on this input, stacked). The second output is in ``p``'s
    dtype. An fp32 row is read once by one kernel for the quantizer and the projection;
    a 16-bit row the fast quantizer takes (:func:`_fast_rows`) goes through that kernel
    and one GEMM in less time (about 3 ms of an Anima step and 5 of a MOSS one): the
    plain int8 forward's output and a separate ``F.linear``'s projection, which sit by
    the fused kernel's to a code at a rounding tie and the scale's last bit."""
    k = x.shape[-1]
    rows = x.reshape(-1, k)
    use_rocm_fused = (
        bool(getattr(torch.version, "hip", None))
        and p.shape[0] <= 128
        and os.environ.get("ANIMA_INT8_PROJ_ROCM_FUSED", "1") != "0"
    )
    if _fast_rows(rows) and kernel_divides_fp32() and not use_rocm_fused:
        rows = rows.contiguous()
        if getattr(torch.version, "hip", None):
            from comfy_kitchen.backends import hip as ckh

            if hasattr(ckh, "quantize_int8_rowwise_convrot"):
                q, xs = ckh.quantize_int8_rowwise_convrot(rows, GROUP)
                h = F.linear(rows.to(p.dtype), p)
            else:
                q, xs, h = comfy_kitchen.quantize_int8_convrot_proj(
                    rows, p, out_dtype=p.dtype
                )
        else:
            from comfy_kitchen.backends import cuda as ckc

            q, xs = ckc.quantize_int8_rowwise_convrot64(rows, GROUP)
            h = F.linear(rows.to(p.dtype), p)
    else:
        q, xs, h = comfy_kitchen.quantize_int8_convrot_proj(rows, p, out_dtype=p.dtype)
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


def _base_dx(dy, mode, bwd, bwd_s, sid) -> torch.Tensor:
    """The base linear's ``dY W`` in :data:`_PROJ_MODES`' ``mode``."""
    if mode == 1:
        return int8_mm(dy, bwd, bwd_s)
    if mode == 2:
        return dx_stream(dy, bwd_s, sid)
    if mode == 3:
        return dy.to(bwd.dtype) @ bwd
    raise RuntimeError("int8 base linear: no input gradient in mode infer")


def _proj_backward(ctx, dy, dh):
    x, p, bwd, bwd_s, sid = ctx.saved_tensors
    dx = dp = None
    if ctx.needs_input_grad[0]:
        dx = _base_dx(dy, ctx.mode, bwd, bwd_s, sid).to(x.dtype)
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
    + [torch.ops.int8_train.mm16]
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
        # the trainer's unet.to(dtype=bf16) would round the fp32 row scales and the
        # input mean; keep them and follow wq (int8, so dtype casts skip it) to its device
        kept = ("s", "s_t", "mean", "mean_out")
        scales = {k: self._buffers.get(k) for k in kept}
        scales = {k: v for k, v in scales.items() if v is not None}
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

    def _backward_copy(self) -> tuple:
        """``(bwd, bwd_s, sid, mode)`` of :func:`_base_dx`."""
        mode = self.int8_mode
        bwd = bwd_s = sid = None
        if mode == "full":
            bwd, bwd_s = self.wq_t, self.s_t
        elif mode == "stream":
            bwd_s, sid = self.s_t, self.sid
        elif mode == "fwd":
            bwd = self.weight
        return bwd, bwd_s, sid, _PROJ_MODES[mode]

    def forward_proj(
        self, x: torch.Tensor, p: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(self(x), x @ pᵀ)`` from one read of ``x`` (:func:`proj_op`); needs
        :func:`proj_available`."""
        return proj_op(x, self.wq, self.s, p, *self._backward_copy())


class Int8Fp16Linear(Int8TrainLinear):
    """Mode ``infer`` with the kernel's input and output in fp16, made by
    :func:`infer_fp16_`. With ``mean`` (K) the kernel rounds ``x − mean`` and adds
    ``mean_out = W · mean`` back: the input's amax, and with it the int8 step, is smaller."""

    # no shared read of x with a LoRA down: the adapter runs its own, in fp16
    forward_proj = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mean is not None:
            x = x.float() - self.mean
        # a stock kernel rounds a 16-bit input around its division (kernel_divides_fp32)
        x = x.to(torch.float16) if _fp32_division else x.float()
        return int8_mm16(x, self.wq, self.s, self.mean_out)


def _mm16(x16: torch.Tensor, wq, s, mean_out) -> torch.Tensor:
    # a stock kernel rounds a 16-bit input around its division (kernel_divides_fp32)
    return int8_mm16(x16 if _fp32_division else x16.float(), wq, s, mean_out)


def _centred16(x: torch.Tensor, mean: torch.Tensor | None) -> torch.Tensor:
    return (x if mean is None else x.float() - mean).to(torch.float16)


class _Int8Linear16(torch.autograd.Function):
    """The base linear with fp16 values handed on in fp32, so that dY arrives in fp32
    (``library.runtime.fp16_linear``). The backward GEMM reads dY in bf16 and scales each row
    of it, so a small one needs no exponent."""

    @staticmethod
    def forward(ctx, x, wq, s, mean, mean_out, bwd, bwd_s, sid, mode):
        ctx.save_for_backward(bwd, bwd_s, sid)
        ctx.mode = mode
        return _mm16(_centred16(x, mean), wq, s, mean_out).float()

    @staticmethod
    def backward(ctx, dy):
        with torch.autocast(dy.device.type, enabled=False):
            dx = _base_dx(dy.to(torch.bfloat16), ctx.mode, *ctx.saved_tensors)
        return dx.float(), *(None,) * 8


@torch.library.custom_op("int8_train::proj16", mutates_args=())
def proj16_op(
    x16: torch.Tensor,
    wq: torch.Tensor,
    s: torch.Tensor,
    p: torch.Tensor,
    mean_out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(int8_mm16(x16, wq, s, mean_out), x16 @ p.to(fp16)^T)`` from one read of ``x16``.

    Fuses ConvRot INT8 quantization with the fp16 LoRA down projection via
    ``comfy_kitchen.quantize_int8_convrot_proj`` and calls ``int8_mm_quantized`` with
    ``bias=mean_out`` directly. Benchmarked -32% to -50% faster on RDNA4 (including
    R=96 stacked QKV via br=32 multi-tiling).
    """
    k = x16.shape[-1]
    rows = x16.reshape(-1, k)
    q, xs, h = comfy_kitchen.quantize_int8_convrot_proj(rows, p, out_dtype=torch.float16)
    y = comfy_kitchen.int8_mm_quantized(
        q, xs, wq, s, bias=mean_out, out_dtype=torch.float16
    )
    lead = x16.shape[:-1]
    return y.reshape(*lead, wq.shape[0]), h.reshape(*lead, p.shape[0])


@proj16_op.register_fake
def _(x16, wq, s, p, mean_out):
    lead = x16.shape[:-1]
    return (
        x16.new_empty((*lead, wq.shape[0]), dtype=torch.float16),
        x16.new_empty((*lead, p.shape[0]), dtype=torch.float16),
    )


@register_flop_formula(torch.ops.int8_train.proj16)
def _proj16_flops(x_shape, wq_shape, s_shape, p_shape, *args, **kwargs) -> int:
    m = math.prod(x_shape[:-1])
    return int(0.5 * m * wq_shape[0] * wq_shape[1] + 2 * m * p_shape[0] * p_shape[1])


class _Int8LinearProj16(torch.autograd.Function):
    """:class:`_Int8Linear16` and the projection ``x @ pᵀ``. Both GEMMs read ``x − mean`` in
    fp16, the one copy kept, and ``mean @ pᵀ`` goes back on the projection in fp32."""

    @staticmethod
    def forward(ctx, x, wq, s, p, mean, mean_out, bwd, bwd_s, sid, mode):
        x16 = _centred16(x, mean)
        ctx.save_for_backward(x16, p, mean, bwd, bwd_s, sid)
        ctx.mode = mode
        if (
            getattr(torch.version, "hip", None)
            and proj_available()
            and p.shape[0] <= 128
            and os.environ.get("ANIMA_INT8_PROJ16_ROCM_FUSED", "1") != "0"
        ):
            y16, h16 = proj16_op(x16, wq, s, p, mean_out)
            h = h16.float()
            if mean is not None:
                h = h + p.float() @ mean
            return y16.float(), h
        h = F.linear(x16, p.to(torch.float16)).float()
        if mean is not None:
            h = h + p.float() @ mean
        return _mm16(x16, wq, s, mean_out).float(), h

    @staticmethod
    def backward(ctx, dy, dh):
        x16, p, mean, *copy = ctx.saved_tensors
        bf16 = torch.bfloat16
        with torch.autocast(dy.device.type, enabled=False):
            dx = _base_dx(dy.to(bf16), ctx.mode, *copy).float()
            dx = dx + (dh.to(bf16) @ p.to(bf16)).float()
            dp = proj_grad16(dh, x16)
            if mean is not None:
                dp = dp + dh.flatten(0, -2).sum(0)[:, None] * mean
        return dx, None, None, dp, *(None,) * 6


class Int8Fp16TrainLinear(Int8TrainLinear):
    """The training modes with the kernel's input and output in fp16 and, with ``mean``, the
    input centred, as :class:`Int8Fp16Linear` generates; made by :func:`train_fp16_`. A LoRA
    down on it is of ``x``, the mean included."""

    fp16_values = True  # what a LoRA module reads (networks.lora_modules.base)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            return _Int8Linear16.apply(
                x, self.wq, self.s, self.mean, self.mean_out, *self._backward_copy()
            )

    def forward_proj(
        self, x: torch.Tensor, p: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(self(x), x @ pᵀ)`` from one rounded ``x``; fp32 in and out."""
        with torch.autocast(x.device.type, enabled=False):
            return _Int8LinearProj16.apply(
                x, self.wq, self.s, p, self.mean, self.mean_out, *self._backward_copy()
            )


def infer_fp16_(
    module: Int8TrainLinear,
    mean: torch.Tensor | None = None,
    mean_out: torch.Tensor | None = None,
) -> None:
    """A mode ``infer`` linear to :class:`Int8Fp16Linear`. ``mean`` (K) is taken off its
    input, ``mean_out`` (N) is the float weight's product with it."""
    if module.int8_mode != "infer":
        raise ValueError("infer_fp16_: a mode infer linear")
    _hold_mean(module, mean, mean_out)
    module.__class__ = Int8Fp16Linear


def train_fp16_(
    module: Int8TrainLinear,
    mean: torch.Tensor | None = None,
    mean_out: torch.Tensor | None = None,
) -> None:
    """:func:`infer_fp16_` for the training modes."""
    if module.int8_mode == "infer":
        raise ValueError("train_fp16_: a linear in a training mode")
    _hold_mean(module, mean, mean_out)
    module.__class__ = Int8Fp16TrainLinear


def _hold_mean(module, mean, mean_out) -> None:
    if (mean is None) != (mean_out is None):
        raise ValueError("an int8 linear takes mean and mean_out together")
    device = module.wq.device
    if mean is not None:
        mean = mean.to(device, torch.float32)
        mean_out = mean_out.to(device, torch.float16)
    module.register_buffer("mean", mean, persistent=False)
    module.register_buffer("mean_out", mean_out, persistent=False)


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
