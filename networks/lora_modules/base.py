# Refs:
#   https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
#   https://github.com/cloneofsimo/lora/blob/master/lora_diffusion/lora.py

import random

import torch
from library.runtime.fp16_linear import Round16
from library.log import setup_logging

setup_logging()
import logging  # noqa: E402

logger = logging.getLogger(__name__)


def _absorb_channel_scale(
    weight: torch.Tensor, channel_scale: torch.Tensor, eps: float = 1e-12
) -> torch.Tensor:
    """SmoothQuant-style channel-scale absorption into a Linear's input columns.

    Mutates ``weight`` so ``W[:, c] *= s_norm[c]``; returns
    ``inv_scale = 1 / s_norm`` (caller applies ``x * inv_scale`` at forward).
    Output is unchanged; rebalances per-column gradient magnitude. See
    ``docs/anima/optimizations/channel_scaling.md``.
    """
    assert channel_scale.ndim == 1, (
        f"channel_scale must be 1D, got shape {tuple(channel_scale.shape)}"
    )
    assert channel_scale.shape[0] == weight.shape[1], (
        f"channel_scale length {channel_scale.shape[0]} does not match "
        f"weight in_features {weight.shape[1]}"
    )
    s = channel_scale.detach().to(dtype=torch.float32).clamp_min(eps)
    s = s / s.mean().clamp_min(eps)
    with torch.no_grad():
        weight.mul_(s.to(weight).unsqueeze(0))
    # Must track weight's device (forward multiply + save-time bake can't
    # straddle cuda/cpu); fp32 storage is intentional, only the device moves.
    return (1.0 / s).to(weight.device).contiguous()


class BaseLoRAModule(torch.nn.Module):
    """Shared scaffolding: alpha→scale, multiplier, dropouts, channel_scale,
    timestep masking, ``apply_to`` monkey-patching. Subclasses own ``forward``
    or supply ``_down`` / ``_gate`` / ``_up`` to the shared one.

    On an int8 base linear (``--int8``, turbo's ``int8``) a training forward takes
    the base output and the down from one ``forward_proj`` call when the wheel has
    the kernel (``ANIMA_INT8_PROJ=0`` turns it off) and the variant gives
    ``_proj_down``; eval forwards keep the separate down.

    An fp16 base linear (``--block_dtype fp16``, an int8 one included) takes the same call. Its output is fp16
    values in fp32, so the up (and a down of its own) runs in bf16 (``_work_dtype``) and the
    sum is rounded to fp16 again (``_residual``)."""

    supports_conv2d: bool = False

    def __init__(
        self,
        lora_name,
        org_module: torch.nn.Module,
        multiplier: float = 1.0,
        lora_dim: int = 4,
        alpha=1,
        dropout=None,
        rank_dropout=None,
        module_dropout=None,
    ):
        super().__init__()
        self.lora_name = lora_name

        if org_module.__class__.__name__ == "Conv2d" and not self.supports_conv2d:
            raise ValueError(f"{type(self).__name__} does not support Conv2d")

        self.lora_dim = lora_dim
        self.multiplier = multiplier
        self.org_module = org_module
        self.dropout = dropout
        self.rank_dropout = rank_dropout
        self.module_dropout = module_dropout

        if isinstance(alpha, torch.Tensor):
            alpha = alpha.detach().float().numpy()  # without casting, bf16 causes error
        alpha = lora_dim if alpha is None or alpha == 0 else alpha
        self.scale = alpha / lora_dim
        self.register_buffer("alpha", torch.tensor(alpha))

        self._has_channel_scale = False
        # All-ones mask by default → identity multiply, so forward never needs a
        # None-vs-Tensor guard under torch.compile. Rebound live by
        # LoRANetwork.set_timestep_mask (T-LoRA).
        self.register_buffer(
            "_timestep_mask",
            torch.ones(1, lora_dim, dtype=torch.float32),
            persistent=False,
        )
        self.enabled = True
        self._eval_mask = False  # eval forward applies _timestep_mask
        # Set by apply_to: the int8 base linear this module can take its down from (in a
        # list, so it is not registered as a submodule), and the LoRA modules stacked
        # between this one and it, which must all be off for the read (_proj_base).
        self._proj_base_ref: list[torch.nn.Module] = []
        self._proj_inner: tuple["BaseLoRAModule", ...] = ()
        # set by apply_to: the base hands on fp16 values in fp32 (Fp16TrainLinear,
        # Int8Fp16TrainLinear)
        self._base_fp16 = False

    def _register_channel_scale(
        self,
        target_weight: torch.Tensor,
        channel_scale,
        *,
        linear_only: bool = True,
    ) -> None:
        if channel_scale is None:
            return
        if linear_only and target_weight.dim() != 2:
            raise ValueError(
                "channel_scale is only supported for Linear LoRA modules, "
                f"got weight with dim {target_weight.dim()}"
            )
        inv_scale = _absorb_channel_scale(target_weight, channel_scale)
        self.register_buffer("inv_scale", inv_scale, persistent=True)
        self._has_channel_scale = True

    def apply_to(self):
        self.org_forward = self.org_module.forward
        self._find_proj_base(self.org_module)
        self._base_fp16 = getattr(self.org_module, "fp16_values", False)
        self.org_module.forward = self.forward
        del self.org_module

    def _find_proj_base(self, org_module: torch.nn.Module) -> None:
        """What ``org_forward`` is: the class forward of an int8 base linear that has
        ``forward_proj`` (the read is possible), another LoRA module's forward (stacked:
        turbo's fake on the student; the read is possible while that one and everything
        under it is off), or anything else (never)."""
        inner = getattr(self.org_forward, "__self__", None)
        if isinstance(inner, BaseLoRAModule):
            self._proj_base_ref = list(inner._proj_base_ref)
            self._proj_inner = (*inner._proj_inner, inner)
        elif (
            inner is org_module
            and getattr(self.org_forward, "__func__", None)
            is getattr(type(org_module), "forward", None)
            and hasattr(org_module, "forward_proj")
        ):
            self._proj_base_ref = [org_module]

    def _work_dtype(self, org_forwarded: torch.Tensor) -> torch.dtype:
        """The training dtype of the rank GEMMs."""
        return torch.bfloat16 if self._base_fp16 else org_forwarded.dtype

    def _residual(self, org_forwarded: torch.Tensor, delta: torch.Tensor):
        """The training output: ``delta`` on the base output, in its precision."""
        y = org_forwarded + delta.to(org_forwarded.dtype)
        return Round16.apply(y) if self._base_fp16 else y

    def _skip_module(self) -> bool:
        return (
            self.module_dropout is not None
            and self.training
            and random.random() < self.module_dropout
        )

    def _rebalance(self, x: torch.Tensor) -> torch.Tensor:
        # inv_scale stays fp32 in storage; cast at the multiply site so
        # bf16 × fp32 → bf16 instead of promoting to fp32.
        if not self._has_channel_scale:
            return x
        return x * self.inv_scale.to(device=x.device, dtype=x.dtype)

    def _fold_scale(self, down: torch.Tensor) -> torch.Tensor:
        """``down · diag(inv_scale)`` in fp32: ``_rebalance`` moved onto the weight, so
        the rank GEMM reads the base linear's own input and no scaled copy of the
        activation is written (nor recomputed in the backward)."""
        if not self._has_channel_scale:
            return down
        scale = self.inv_scale.to(down.device, torch.float32)
        return down.float() * scale.unsqueeze(0)

    def _apply_rank_dropout(self, lx: torch.Tensor):
        if self.rank_dropout is not None and self.training:
            mask = (
                torch.rand((lx.size(0), self.lora_dim), device=lx.device)
                > self.rank_dropout
            )
            if len(lx.size()) == 3:
                mask = mask.unsqueeze(1)
            elif len(lx.size()) == 4:
                mask = mask.unsqueeze(-1).unsqueeze(-1)
            lx = lx * mask
            return lx, self.scale * (1.0 / (1.0 - self.rank_dropout))
        return lx, self.scale

    # Forward scaffold (template method): the invariant chain (enable/fuse
    # short-circuit, eval delegation, module dropout, dtype policy, T-LoRA
    # gate, dropout, residual add) lives here once; two-GEMM variants (LoRA,
    # StepExpert) supply only _down/_gate/_up (and _proj_down for the int8
    # read). The router-gated Hydra module (gate consumed inside the
    # up-projection) keeps its own forward.

    def forward(self, x):
        if not self.enabled or getattr(self, "_fused", False):
            return self.org_forward(x)

        base = self._proj_base() if self.training else None
        if base is not None:
            # The int8 base linear computes the down from its quantizer's read of x
            # (Int8TrainLinear.forward_proj). Everything between it and this module
            # is off (_proj_base), so org_forward would be that linear's forward.
            if self._skip_module():
                return self.org_forward(x)
            org_forwarded, lx = self._proj_read(base, x)
            work = self._work_dtype(org_forwarded)
        else:
            org_forwarded = self.org_forward(x)

            if not self.training:
                # Full rank unless _eval_mask is set (inference --lora_timestep_mask).
                delta = self._eval_delta(x, org_forwarded)
                return org_forwarded + delta.to(org_forwarded.dtype)

            if self._skip_module():
                return org_forwarded

            # Rank GEMMs run in the model compute dtype (org_forwarded.dtype), not
            # x.dtype — AdaLN's LayerNorm hands fp32 under autocast(bf16), which
            # would leave the rank path fp32 (OOMs). Pinned by
            # tests/test_lora_dtype_policy.py.
            work = self._work_dtype(org_forwarded)
            lx = self._down(x.to(work), work)
        lx = self._gate(lx, work)
        if self.dropout is not None:
            lx = torch.nn.functional.dropout(lx, p=self.dropout)
        lx, scale = self._apply_rank_dropout(lx)
        lx = self._up(lx.to(work), work)
        return self._residual(org_forwarded, lx * self.multiplier * scale)

    def _proj_base(self) -> torch.nn.Module | None:
        """The int8 or fp16 base linear to take the down from, or None: the module sits on
        one (``apply_to``), has a Linear down (``_proj_down``), every LoRA module stacked
        under it is off, and on int8 the wheel has the kernel (``proj_available``, read
        before the blocks compile: ``library.int8.qkv_save.prepare_training_compile``)."""
        if not self._proj_base_ref or self._proj_down() is None:
            return None
        for inner in self._proj_inner:
            if inner.enabled and not getattr(inner, "_fused", False):
                return None
        if self._base_fp16:
            return self._proj_base_ref[0]
        from library.int8.linear import proj_available

        return self._proj_base_ref[0] if proj_available() else None

    def _proj_read(
        self, base: torch.nn.Module, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(base(x), down(rebalanced x))`` from one read of ``x``. The channel scale
        folds into the projection (``down · diag(inv_scale)``); the projection runs in
        the base linear's dtype: fp16 on an fp16 base, else bf16. The int8 op is
        tagged for ``library.int8.qkv_save.QKVSave``: carrying a down, it would be an
        item of the partitioner's knapsack, which at budget 0.4 leaves some of these
        GEMMs to the backward where the separate down has none recomputed."""
        from library.int8 import SAVE_TAG
        from library.lines.adapters import PROJ_DTYPE

        p = self._fold_scale(self._proj_down())
        # an fp16 linear rounds p itself
        p = p.float() if self._base_fp16 else p.to(PROJ_DTYPE)
        with torch.fx.traceback.annotate({SAVE_TAG: True}):
            return base.forward_proj(x, p)

    def _proj_down(self) -> torch.Tensor | None:
        """The ``(rank, in)`` down weight an int8 base linear can apply on its own read
        of ``x``, or None (the default: the variant runs its own down)."""
        return None

    def _gate(self, lx: torch.Tensor, work: torch.dtype) -> torch.Tensor:
        """Default T-LoRA gate: ``lx * mask`` (fp32 mask promotes ``lx``; ``_up``
        casts back to ``work``). Override to gate differently."""
        return lx * self._timestep_mask

    def _down(self, x: torch.Tensor, work: torch.dtype) -> torch.Tensor:
        """The down GEMM on the raw ``x`` (in ``work``), channel scale included."""
        raise NotImplementedError(
            f"{type(self).__name__} uses the forward scaffold but does not "
            "implement _down"
        )

    def _up(self, lx: torch.Tensor, work: torch.dtype) -> torch.Tensor:
        raise NotImplementedError(
            f"{type(self).__name__} uses the forward scaffold but does not "
            "implement _up"
        )

    def _eval_delta(self, x: torch.Tensor, org_forwarded: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            f"{type(self).__name__} uses the forward scaffold but does not "
            "implement _eval_delta"
        )

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype
