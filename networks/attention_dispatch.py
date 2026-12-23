from dataclasses import dataclass
import inspect
import os

import torch
from typing import Optional, Union

try:
    import flash_attn
    from flash_attn.flash_attn_interface import _flash_attn_forward
    from flash_attn.flash_attn_interface import flash_attn_varlen_func
    from flash_attn.flash_attn_interface import flash_attn_func
    from flash_attn.flash_attn_interface import _wrapped_flash_attn_forward
    from flash_attn.flash_attn_interface import _wrapped_flash_attn_backward
except ImportError:
    flash_attn = None
    flash_attn_varlen_func = None
    _flash_attn_forward = None
    flash_attn_func = None
    _wrapped_flash_attn_forward = None
    _wrapped_flash_attn_backward = None
try:
    # the sm_120 build's fp16-input path (library/runtime/fa2.py): fp16 copies made in the
    # caller's graph, no 1024-key gate on the PV forward
    from flash_attn import flash_attn_f16in_func, flash_attn_f16in_takes
except ImportError:
    flash_attn_f16in_func = flash_attn_f16in_takes = None
try:
    from flash_attn.flash_attn_interface import _wrapped_flash_attn_forward_f16in
except ImportError:
    _wrapped_flash_attn_forward_f16in = None


# Self-attention blocks whose S = QKᵀ stays on fp32 accumulation, by DiT depth. Block 25 of the
# 28-block base carries raw logits near 2,400 (the other blocks stay under 350), and two fp16
# accumulators read 2.2–7.4x stock's error on its dK. Block 6 reads 1.2x there, and with its S in
# fp16 the gradient of a LoRA's targets in blocks 0–11 sits 1.2–2.8x as far from an fp32 pass as
# with every call on fp32 accumulation; with block 6 on fp32, 0.9–1.1x (four images, σ 0.3–1.0).
# A depth that is not a key has not been measured: every call of that model keeps the wheel's
# default.
S_ACC_FP32_SELF_BLOCKS = {28: (6, 25)}


def _s_acc_enabled() -> bool:
    """Whether Anima's calls pick their own S mode by ``flash_attn_f16in_func``'s ``s_acc``.

    Off with ``FLASH_ATTN_FP16ACC_FWD`` set (the variable then decides for every call; empty =
    the wheel's default) and on a wheel without the argument (its ``all`` is one accumulator,
    at 1.2–1.3x the error).
    """
    if flash_attn_f16in_func is None or "FLASH_ATTN_FP16ACC_FWD" in os.environ:
        return False
    return "s_acc" in inspect.signature(flash_attn_f16in_func).parameters


# Wheel 261222 on: the kernel writes O in the dtype asked for.
_F16IN_OUT_DTYPE = (
    flash_attn_f16in_func is not None
    and "out_dtype" in inspect.signature(flash_attn_f16in_func).parameters
)


class _FlashAttn16(torch.autograd.Function):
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
        # the backward kernel reads O and dO in bf16
        out, dout = out.to(torch.bfloat16), dout.to(torch.bfloat16)
        dq, dk, dv = (torch.empty_like(t, dtype=out.dtype) for t in (q16, k16, v16))
        _wrapped_flash_attn_backward(
            dout, q16, k16, v16, out, lse, dq, dk, dv,
            0.0, ctx.scale, False, -1, -1, 0.0, None, False,
            rng_state=rng, s_acc=ctx.s_acc,
        )  # fmt: skip
        return dq, dk, dv, None, None


def takes_fp16_blocks(attn_mode: str) -> bool:
    """Whether the block linears may run in fp16 (generation, and training with
    ``--block_dtype fp16``): FlashAttention with fp16 O. Elsewhere they stay bf16; SDPA is under the DiT forward's bf16 autocast, which rounds
    fp16 q, k and v back."""
    return attn_mode == "flash" and _F16IN_OUT_DTYPE


def anima_s_acc(num_blocks: int, block: int) -> tuple[Optional[int], Optional[int]]:
    """``s_acc`` of block ``block``'s self- and cross-attention in a ``num_blocks`` DiT.

    1 is what ``FLASH_ATTN_FP16ACC_FWD=all`` names, QKᵀ in two fp16 accumulators of 64 head
    dims: stock FlashAttention's error on Anima's calls outside the blocks above, and a LoRA
    step 4% shorter. 0 is fp32 accumulation, ``None`` the wheel's default. It is an argument
    of the call and not the process environment, so another model's calls keep their own mode.
    """
    if not _s_acc_enabled() or num_blocks not in S_ACC_FP32_SELF_BLOCKS:
        return None, None
    return (0 if block in S_ACC_FP32_SELF_BLOCKS[num_blocks] else 1), 1


# Flash Attention 4 (flash-attention-sm120) is disabled; see docs/anima/optimizations/fa4.md.
_flash_attn_4_func_raw = None
flash_attn_4_func = None
flash_attn_4_varlen_func = None

try:
    from sageattention import sageattn_varlen, sageattn
except ImportError:
    sageattn_varlen = None
    sageattn = None

# Deterministic flash-attn backward (--deterministic): the dK/dV atomic-add
# reduction order is the one un-seedable noise source in training. GOTCHA:
# read at trace time under compile, so it must be set BEFORE the first
# forward (train.py setup does).
_deterministic = False


def set_deterministic(value: bool) -> None:
    global _deterministic
    _deterministic = bool(value)


try:
    from torch.nn.attention.flex_attention import (
        flex_attention as _flex_attention,
        create_block_mask,
    )

    # Not pre-compiled: compile_blocks already traces it, and nesting
    # compilation exhausts dynamo's recompile limit (slow fallback).
    compiled_flex_attention = _flex_attention

except ImportError:
    compiled_flex_attention = None
    create_block_mask = None


@dataclass
class AttentionParams:
    attn_mode: Optional[str] = None
    img_len: Optional[int] = None
    attention_mask: Optional[torch.Tensor] = None
    seqlens: Optional[torch.Tensor] = None
    cu_seqlens: Optional[torch.Tensor] = None
    max_seqlen: Optional[int] = None
    softmax_scale: Optional[float] = None  # default: 1/sqrt(head_dim)
    crossattn_block_mask: Optional[object] = None  # precomputed BlockMask (flex only)
    selfattn_block_mask: Optional[object] = None  # precomputed BlockMask (flex, static)
    uniform_seqlens: bool = False  # caller guarantees equal seqlens (skips sync check)

    @property
    def supports_fp32(self) -> bool:
        # flash4 unsupported, kept in the exclusion list for parity
        return self.attn_mode not in ["flash", "flash4"]

    @staticmethod
    def create_attention_params(
        attn_mode: Optional[str],
        softmax_scale: Optional[float] = None,
    ) -> "AttentionParams":
        return AttentionParams(attn_mode, softmax_scale=softmax_scale)

    @staticmethod
    def create_attention_params_from_mask(
        attn_mode: Optional[str],
        img_len: Optional[int],
        attention_mask: Optional[torch.Tensor],
    ) -> "AttentionParams":
        if attention_mask is None:
            return AttentionParams(attn_mode, None, None, None, None, None)
        else:
            # attention_mask is only for text tokens, not including image tokens
            seqlens = attention_mask.sum(dim=1).to(torch.int32) + img_len  # [B]
            max_seqlen = attention_mask.shape[1] + img_len

            # Cumulative sequence lengths for flash attention
            batch_size = attention_mask.shape[0]
            cu_seqlens = torch.zeros(
                [2 * batch_size + 1], dtype=torch.int32, device=attention_mask.device
            )
            offsets = (
                torch.arange(
                    batch_size, dtype=torch.int32, device=attention_mask.device
                )
                * max_seqlen
            )
            cu_seqlens[1::2] = offsets + seqlens  # end of valid tokens per batch
            cu_seqlens[2::2] = offsets + max_seqlen  # end of all tokens per batch

            # Expand attention mask to include image tokens
            attention_mask = torch.nn.functional.pad(
                attention_mask, (img_len, 0), value=1
            )  # [B, img_len + L]

            if attn_mode in ("torch", "flex"):
                attention_mask = attention_mask[:, None, None, :].to(
                    torch.bool
                )  # [B, 1, 1, img_len + L]

            return AttentionParams(
                attn_mode,
                img_len,
                attention_mask,
                seqlens,
                cu_seqlens,
                max_seqlen,
            )


def dispatch_attention(
    qkv_or_q: Union[torch.Tensor, list],
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    attn_params: Optional[AttentionParams] = None,
    drop_rate: float = 0.0,
    s_acc: Optional[int] = None,
) -> torch.Tensor:
    """Scaled dot-product attention, routed to the active backend.

    ``qkv_or_q``/``k``/``v`` are ``[B, L, H, D]`` (or ``qkv_or_q`` a list of
    such tensors). Returns ``[B, L, H*D]``. ``s_acc`` reaches the sm_120 FlashAttention
    build's fp16-input call (``anima_s_acc``); ``None`` leaves the wheel's default.
    """
    if isinstance(qkv_or_q, list):
        q, k, v = qkv_or_q
        q: torch.Tensor = q
        qkv_or_q.clear()
        del qkv_or_q
    else:
        q: torch.Tensor = qkv_or_q
        del qkv_or_q
        assert k is not None and v is not None, (
            "k and v must be provided if qkv_or_q is a tensor"
        )
    if attn_params is None:
        attn_params = AttentionParams.create_attention_params("torch")

    # Flex attention: early return using BlockMask for variable-length handling
    if attn_params.attn_mode == "flex":
        q = q.transpose(1, 2)  # [B, H, L, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scale = attn_params.softmax_scale
        B, H, Q_LEN, D = q.shape
        KV_LEN = k.shape[2]

        block_mask = None
        if Q_LEN != KV_LEN and attn_params.crossattn_block_mask is not None:
            # Cross-attention with pre-computed BlockMask (skips padding in text tokens)
            block_mask = attn_params.crossattn_block_mask
        elif Q_LEN == KV_LEN and attn_params.selfattn_block_mask is not None:
            # Self-attention with pre-computed BlockMask (static-shape padding)
            block_mask = attn_params.selfattn_block_mask
        elif attn_params.seqlens is not None:
            # Variable-length: mask padding positions via BlockMask
            seqlens = attn_params.seqlens

            def mask_mod(b, h, q_idx, kv_idx):
                return kv_idx < seqlens[b]

            block_mask = create_block_mask(
                mask_mod, B, H, Q_LEN, KV_LEN, device=q.device
            )
        elif attn_params.attention_mask is not None and isinstance(
            attn_params.attention_mask, torch.Tensor
        ):
            bool_mask = attn_params.attention_mask.squeeze(1).squeeze(1)  # [B, L]

            def mask_mod(b, h, q_idx, kv_idx):
                return bool_mask[b, kv_idx]

            block_mask = create_block_mask(
                mask_mod, B, H, Q_LEN, KV_LEN, device=q.device
            )

        x = compiled_flex_attention(q, k, v, block_mask=block_mask, scale=scale)
        del q, k, v
        x = x.transpose(1, 2)  # [B, L, H, D]
        x = x.flatten(2)  # [B, L, H*D]
        return x

    # If mask is provided and all sequence lengths are the same, trim the sequence
    seqlen_trimmed = False
    if attn_params.attention_mask is not None and attn_params.seqlens is not None:
        if attn_params.uniform_seqlens or torch.all(
            attn_params.seqlens == attn_params.seqlens[0]
        ):
            seqlen = attn_params.seqlens[0].item()
            q = q[:, :seqlen]
            k = k[:, :seqlen]
            v = v[:, :seqlen]
            max_seqlen = attn_params.max_seqlen
            attn_params = AttentionParams.create_attention_params(
                attn_params.attn_mode, softmax_scale=attn_params.softmax_scale
            )  # do not in-place modify
            attn_params.max_seqlen = max_seqlen  # keep max_seqlen for padding
            seqlen_trimmed = True

    # Determine tensor layout based on attention implementation
    if attn_params.attn_mode == "torch" or (
        attn_params.attn_mode == "sageattn" and attn_params.cu_seqlens is None
    ):

        def transpose_fn(x):
            return x.transpose(
                1, 2
            )  # [B, H, L, D] for SDPA and sageattn with fixed length
    else:

        def transpose_fn(x):
            return x  # [B, L, H, D] for other implementations

    q = transpose_fn(q)
    k = transpose_fn(k)
    v = transpose_fn(v)

    scale = attn_params.softmax_scale  # None = default 1/sqrt(head_dim)

    if attn_params.attn_mode == "torch":
        x = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_params.attention_mask,
            dropout_p=drop_rate,
            scale=scale,
        )
        del q, k, v

    elif attn_params.attn_mode == "sageattn":
        if attn_params.cu_seqlens is None:  # all tokens are valid
            x = sageattn(q, k, v, sm_scale=scale)  # B, L, H, D. No dropout support
            del q, k, v
        else:
            # Reshape to [(bxs), a, d]
            batch_size, seqlen = q.shape[0], q.shape[1]
            q = q.view(q.shape[0] * q.shape[1], *q.shape[2:])  # [B*L, H, D]
            k = k.view(k.shape[0] * k.shape[1], *k.shape[2:])  # [B*L, H, D]
            v = v.view(v.shape[0] * v.shape[1], *v.shape[2:])  # [B*L, H, D]

            # Assume cu_seqlens_q == cu_seqlens_kv and max_seqlen_q == max_seqlen_kv. No dropout support
            x = sageattn_varlen(
                q,
                k,
                v,
                attn_params.cu_seqlens,
                attn_params.cu_seqlens,
                attn_params.max_seqlen,
                attn_params.max_seqlen,
                sm_scale=scale,
            )
            del q, k, v

            # Reshape x with shape [(bxs), a, d] to [b, s, a, d]
            x = x.view(batch_size, seqlen, x.shape[-2], x.shape[-1])  # B, L, H, D

    elif attn_params.attn_mode == "flash":
        if attn_params.cu_seqlens is None:  # all tokens are valid
            if (
                flash_attn_f16in_func is not None
                and drop_rate == 0.0
                and not _deterministic
                and flash_attn_f16in_takes(q, k, v)
            ):
                if _F16IN_OUT_DTYPE and v.dtype == torch.float32:
                    # fp16 values in fp32 (library.anima.stream.Fp16TrainLinear)
                    x = _FlashAttn16.apply(
                        q,
                        k,
                        v,
                        q.shape[-1] ** -0.5 if scale is None else scale,
                        -1 if s_acc is None else int(s_acc),
                    )
                else:
                    extra = {} if s_acc is None else {"s_acc": s_acc}
                    if _F16IN_OUT_DTYPE and v.dtype == torch.float16:
                        extra["out_dtype"] = torch.float16  # else O comes back in bf16
                    x = flash_attn_f16in_func(q, k, v, softmax_scale=scale, **extra)
            else:
                out_dtype = v.dtype
                if out_dtype == torch.float32:  # Fp16TrainLinear with --deterministic
                    q, k, v = (t.to(torch.bfloat16) for t in (q, k, v))
                x = flash_attn_func(
                    q,
                    k,
                    v,
                    drop_rate,
                    softmax_scale=scale,
                    deterministic=_deterministic,
                ).to(out_dtype)  # B, L, H, D
            del q, k, v
        else:
            # Reshape to [(bxs), a, d]
            batch_size, seqlen = q.shape[0], q.shape[1]
            q = q.view(q.shape[0] * q.shape[1], *q.shape[2:])  # [B*L, H, D]
            k = k.view(k.shape[0] * k.shape[1], *k.shape[2:])  # [B*L, H, D]
            v = v.view(v.shape[0] * v.shape[1], *v.shape[2:])  # [B*L, H, D]

            # Assume cu_seqlens_q == cu_seqlens_kv and max_seqlen_q == max_seqlen_kv
            x = flash_attn_varlen_func(
                q,
                k,
                v,
                attn_params.cu_seqlens,
                attn_params.cu_seqlens,
                attn_params.max_seqlen,
                attn_params.max_seqlen,
                drop_rate,
                softmax_scale=scale,
                deterministic=_deterministic,
            )
            del q, k, v

            # Reshape x with shape [(bxs), a, d] to [b, s, a, d]
            x = x.view(batch_size, seqlen, x.shape[-2], x.shape[-1])  # B, L, H, D

    elif attn_params.attn_mode == "flash4":
        raise NotImplementedError(
            "attn_mode='flash4' is disabled in this build "
            "(see docs/anima/optimizations/fa4.md). "
            "Use 'flash', 'torch', 'flex', or 'sageattn'."
        )

    else:
        raise ValueError(f"Unsupported attention mode: {attn_params.attn_mode}")

    if x.dim() == 4:  # _FlashAttn16's is flat
        x = transpose_fn(x)  # [B, L, H, D]
        x = x.flatten(2)  # [B, L, H*D]

    if seqlen_trimmed:
        x = torch.nn.functional.pad(
            x, (0, 0, 0, attn_params.max_seqlen - x.shape[1]), value=0
        )  # pad back to max_seqlen

    return x


def attention_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mode: str,
    softmax_scale: Optional[float] = None,
    drop_rate: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SDPA that returns ``(out, softmax_lse)``.

    ``q, k, v`` are BLHD tensors (S_q/S_kv may differ). Only ``"flash"`` (FA2)
    is supported; other backends raise ``NotImplementedError``. Returns
    ``out [B,S_q,H,D]`` (same dtype as q) and ``lse [B,H,S_q]`` (fp32).

    GOTCHA: FA2's ``FlashAttnFunc.backward`` silently drops the gradient on the
    returned ``lse``. Callers needing it must call FA's lower-level ops from a
    custom ``torch.autograd.Function`` (see
    ``networks/methods/easycontrol_attention.py:_ExtendedSelfAttnLSEFunc``).
    """
    if attn_mode != "flash" or flash_attn_func is None:
        raise NotImplementedError(
            f"attention_with_lse currently requires attn_mode='flash' with "
            f"flash-attn installed (got attn_mode={attn_mode!r}, "
            f"flash_attn={'installed' if flash_attn is not None else 'missing'})."
        )
    out, lse, _ = flash_attn_func(
        q, k, v, drop_rate, softmax_scale=softmax_scale, return_attn_probs=True
    )
    return out, lse
