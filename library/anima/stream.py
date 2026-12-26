"""fp32 residual stream for Anima: the stream, modulation, q / k norms, RoPE, embedder and
head run in fp32 around the block GEMMs and FA2, which are int8 on the int8 base, fp16 in
generation on FlashAttention (:func:`block_fp16_`), and in training bf16, or fp16 with
``--block_dtype fp16`` (:func:`block_fp16_train_`). User doc:
``docs/anima/optimizations/fp32_stream.md``.

:func:`stream_fp32_` runs at the point int8 converts: after the conversion and before the
adapters attach and ``compile_blocks``, so a LoRA's ``org_forward`` captures the fp32
forward. No parameter changes dtype, so the fp32 linears cost no VRAM and a later
``.to(bf16)`` cannot undo them. The swapped classes run outside autocast, and everything
else inside the DiT forward runs under bf16 autocast, which rounds the block linears' input
and feeds the int8 linears fp32.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from library.anima.fp16_linear import DY_EXP, Fp16TrainLinear
from library.anima.models import Anima, LLMAdapterRMSNorm, RMSNorm

logger = logging.getLogger(__name__)


class Fp32Linear(nn.Linear):
    """Computes in fp32 on the kept weight; casts for the call only."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            bias = None if self.bias is None else self.bias.float()
            return F.linear(x.float(), self.weight.float(), bias)


class Fp16Linear(nn.Linear):
    """fp16 in and out on an fp16 weight, accumulated in fp32 (torch's default). fp16 keeps
    3 bits more than bf16 at the same time; an Anima block's values stay under 750."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            return F.linear(x.to(torch.float16), self.weight, self.bias)


_BLOCK_LINEAR = re.compile(
    r"^blocks\.\d+\.(self_attn\.(qkv|output)_proj|cross_attn\.(q|kv|output)_proj"
    r"|mlp\.layer[12])(\.weight)?$"
)
_STREAM_WEIGHT = re.compile(r"^(x_embedder|t_embedder|final_layer|blocks\.\d+\.adaln_)")


def fp16_block_dtype(key: str, weight: torch.Tensor) -> torch.dtype:
    """``load_anima_model``'s dtype a key for :func:`block_fp16_`: fp16 for the block linears;
    for the weights the stream casts to fp32 a call, bf16 where it holds the value and else
    the dtype given, fp32 after a LoRA merge and fp16 from an fp16 file; bf16 for the rest."""
    if _BLOCK_LINEAR.match(key):
        return torch.float16
    if _STREAM_WEIGHT.match(key) and not torch.equal(
        weight.to(torch.bfloat16).to(weight.dtype), weight
    ):
        return weight.dtype
    return torch.bfloat16


def block_fp16_(dit: Anima) -> None:
    """The blocks' float linears to :class:`Fp16Linear`, FA2 following their dtype
    (``networks.attention_dispatch``); on the int8 base that is ``kv_proj``, and
    ``library.anima.int8.infer_blocks_fp16_`` runs this. Generation only: a gradient would come back through
    fp16 outputs, where a small one rounds to zero (``load_dit_model(dy_exp=…)`` takes
    :func:`block_fp16_train_`). Runs where int8 converts."""
    for name, m in dit.named_modules():
        if _BLOCK_LINEAR.match(name) and not hasattr(m, "int8_mode"):
            m.weight.data = m.weight.data.to(torch.float16)
            m.__class__ = Fp16Linear


class _Norm16(torch.autograd.Function):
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


def block_fp16_train_(dit: Anima, dy_exp: int = DY_EXP) -> None:
    """The blocks' float linears to :class:`Fp16TrainLinear` (on the int8 base ``kv_proj``;
    ``library.anima.int8.train_blocks_fp16_`` runs this) and the q / k norms to a form that
    keeps fp16. FA2 follows v's fp32 (``networks.attention_dispatch``). Runs where int8
    converts, after :func:`stream_fp32_`; the weights load by :func:`fp16_block_dtype`.
    ``dy_exp``: a linear's dY is times ``2**dy_exp`` in its fp16 GEMM; the default is for a
    loss that is a mean."""
    for name, m in dit.named_modules():
        if _BLOCK_LINEAR.match(name) and not hasattr(m, "int8_mode"):
            m.weight.data = m.weight.data.to(torch.float16)
            m.__class__ = Fp16TrainLinear
            m.dy_exp = dy_exp
        elif type(m) is Fp32RMSNorm:
            m.__class__ = Fp16KeptRMSNorm


class Fp32RMSNorm(RMSNorm):
    """Keeps fp32 on the way out, so RoPE rotates q and k in fp32. ``Attention.forward``
    rounds them on entry to FA2."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._norm(x.float()) * self.weight.float()


class Fp16KeptRMSNorm(Fp32RMSNorm):
    """:class:`Fp32RMSNorm` after an :class:`Fp16TrainLinear`."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _Norm16.apply(x.float(), self.weight.float(), self.eps)


def fp32_linears(dit: Anima) -> Iterator[nn.Linear]:
    """The embedder, head and modulation linears."""
    yield dit.x_embedder.proj[1]
    yield dit.final_layer.linear
    for part in (dit.t_embedder, dit.final_layer.adaln_modulation):
        yield from (m for m in part.modules() if isinstance(m, nn.Linear))
    for block in dit.blocks:
        for name, m in block.named_modules():
            if name.startswith("adaln_") and isinstance(m, nn.Linear):
                yield m


def stream_fp32_(dit: Anima, rope: bool = True) -> None:
    """``rope=False`` leaves the q / k norms and RoPE in the block's dtype."""
    for m in fp32_linears(dit):
        m.__class__ = Fp32Linear
    if rope:
        for block in dit.blocks:
            for attn in (block.self_attn, block.cross_attn):
                attn.q_norm.__class__ = Fp32RMSNorm
                attn.k_norm.__class__ = Fp32RMSNorm

    forward = dit.forward_mini_train_dit

    def under_autocast(x: torch.Tensor, *args, **kwargs):
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            return forward(x, *args, **kwargs)

    dit.forward_mini_train_dit = under_autocast
    dit.stream = "fp32"


class Fp32Embedding(nn.Embedding):
    """Returns fp32 rows (a bf16 row casts exactly), so the vocab pack's F32 rows and a
    trained delta land on the output unrounded."""

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return super().forward(ids).float()


class Fp32AdapterRMSNorm(LLMAdapterRMSNorm):
    """``LLMAdapterRMSNorm`` without the cast back to the weight's dtype."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        var = x.pow(2).mean(-1, keepdim=True)
        return self.weight.float() * (x * torch.rsqrt(var + self.variance_epsilon))


class Fp32LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = None if self.weight is None else self.weight.float()
        b = None if self.bias is None else self.bias.float()
        return F.layer_norm(x.float(), self.normalized_shape, w, b, self.eps)


# The TE cache's and the uncond sidecar's embedding. An fp16 ``kv_proj`` reads the same value
# from it as from fp32 (its values stay under 2), at bf16's file size.
CROSSATTN_CACHE_DTYPE = torch.float16


def adapter_fp32_(dit: Anima) -> None:
    """:func:`llm_adapter_fp32_` on ``dit``'s own adapter, if it has one. ``load_dit_model``
    runs it on the fp32 stream."""
    adapter = getattr(dit, "llm_adapter", None)
    if adapter is not None:
        llm_adapter_fp32_(adapter)


def llm_adapter_fp32_(adapter: nn.Module) -> None:
    """``llm_adapter`` computed in fp32 on its kept bf16 weights: the embed output, the
    norms, the linears and the attention (SDPA: the FA2 path takes bf16 only). Its output
    reaches the blocks unrounded and rounds at the cross-attn ``kv_proj``. The TE cache and
    the uncond sidecar are written through it."""
    if getattr(adapter, "fp32", False):
        return
    for m in adapter.modules():
        if type(m) is nn.Linear:
            m.__class__ = Fp32Linear
        elif type(m) is nn.Embedding:
            m.__class__ = Fp32Embedding
        elif type(m) is LLMAdapterRMSNorm:
            m.__class__ = Fp32AdapterRMSNorm
        elif type(m) is nn.LayerNorm:
            m.__class__ = Fp32LayerNorm

    forward = adapter.forward

    def outside_autocast(*args, **kwargs):
        def up(v):
            return v.float() if torch.is_tensor(v) and v.is_floating_point() else v

        with torch.autocast("cuda", enabled=False):
            return forward(
                *(up(v) for v in args), **{k: up(v) for k, v in kwargs.items()}
            )

    adapter.forward = outside_autocast
    adapter.fp32 = True


def training_input_dtype(args, narrow: torch.dtype) -> torch.dtype:
    """The dtype training hands the DiT its noisy input, σ and text embedding in: fp32 on the
    fp32 stream, as generation does; ``narrow`` off it."""
    return torch.float32 if getattr(args, "stream", "bf16") == "fp32" else narrow


def latent_dtype(dit: nn.Module, narrow: torch.dtype = torch.bfloat16) -> torch.dtype:
    """The sampler state's dtype on ``dit``; ``narrow`` off the fp32 stream."""
    return torch.float32 if getattr(dit, "stream", "bf16") == "fp32" else narrow


def settle_training_stream(args) -> None:
    """Writes back the stream this run trains on; before anything loads."""
    if args.network_module == "networks.methods.easycontrol":
        logger.warning("EasyControl runs on the bf16 stream; ignoring --stream fp32")
        args.stream = "bf16"


def settle_block_dtype(args) -> None:
    """Writes back the dtype this run's block linears train in; after
    :func:`settle_training_stream`."""
    if args.block_dtype != "fp16":
        return
    from library.runtime.backend import resolve_attention_mode
    from networks.attention_dispatch import takes_fp16_blocks

    if args.stream != "fp32":
        why = "the stream is bf16"
    elif not takes_fp16_blocks(resolve_attention_mode(args.attn_mode, torch)):
        why = "it needs attn_mode='flash' on a FlashAttention wheel with out_dtype"
    else:
        return
    logger.warning(f"--block_dtype fp16 is off, the block linears stay bf16: {why}")
    args.block_dtype = "bf16"
