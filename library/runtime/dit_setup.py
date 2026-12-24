"""DiT placement, compile and gradient checkpointing for training runs.

For the trainers that build a fresh network with their own freeze / optimizer /
swap ordering (``train.py``, the distillers) and so can't call
``library.harness.build_anima``. The DiT and the network come in as arguments;
nothing here loads a model. Compile runs after the network's ``apply_to`` +
``load_weights``, or dynamo traces the unpatched forward.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

import torch

from library.runtime.dynamo import (
    compile_signature,
    isolate_compile_cache,
    pin_dynamo_limit,
    set_activation_memory_budget,
)

log = logging.getLogger(__name__)


def place_dit_for_training(
    anima: object, device: torch.device, *, blocks_to_swap: int = 0
) -> None:
    """Move a (frozen-base) DiT onto ``device`` for a training run.

    With block swap, swapped blocks stay on CPU and ride the forward+backward
    swap hooks. Call before ``compile_dit_blocks`` / ``train()``.
    """
    if blocks_to_swap > 0:
        anima.enable_block_swap(blocks_to_swap, device)
        anima.move_to_device_except_swap_blocks(device)
        anima.switch_block_swap_for_training()
    else:
        anima.to(device)


def compile_dit_blocks(
    anima: object,
    *,
    enabled: bool = True,
    cache_size_limit: int = 64,
    backend: str = "inductor",
    mode: Optional[str] = None,
    dynamic_seq: bool = False,
    n_token_families: Optional[int] = None,
    seq_range: Optional[tuple] = None,
) -> None:
    """``torch.compile`` each ``Block._forward`` for a distillation/training run.

    Native-shape flattening traces one graph per token count, so the dynamo
    cache is raised to ``cache_size_limit`` first, else shapes fall back to
    eager mid-warmup. ``dynamic_seq`` marks only the seq axis dynamic (one
    graph), bounded by ``seq_range``. Run after the adapter's ``apply_to``.
    """
    if not enabled:
        return
    # pin the canonical .default so it survives into the backward compile context
    pin_dynamo_limit("recompile_limit", cache_size_limit)
    anima.compile_blocks(
        backend,
        mode=mode,
        n_token_families=n_token_families,
        dynamic_seq=dynamic_seq,
        seq_range=seq_range,
    )


def _apply_activation_memory_budget(
    budget: float, *, grad_ckpt: bool, logger: logging.Logger = log
) -> None:
    """Cap the AOT min-cut partitioner's saved-for-backward set.

    ``budget < 1.0`` recomputes cheap intermediates instead of saving them
    (0.85 fixed a first-step OOM at 16 GB / 4200 tokens without grad-ckpt).
    Set before the block compile (partitioning happens at first-forward
    compile). Skipped under gradient checkpointing: repartitioning lets the
    recompute pass pick a different graph than forward, raising
    ``CheckpointError`` (torch #166926).
    """
    if budget < 1.0 and not grad_ckpt:
        set_activation_memory_budget(budget)
        logger.info(
            "torch.compile activation_memory_budget = %.3g "
            "(partitioner recomputes cheap intermediates in backward)",
            budget,
        )
    elif budget < 1.0:
        logger.info(
            "activation_memory_budget ignored: incompatible with "
            "gradient_checkpointing (and redundant under it)"
        )


def _apply_partitioner_tuning(
    *,
    recompute_views: bool,
    aggressive_recomputation: bool,
    grad_ckpt: bool,
    logger: logging.Logger = log,
) -> None:
    """Tune the AOT min-cut partitioner's default save/recompute heuristics.

    These change what the default partition will recompute at all:
    ``recompute_views`` stops saving view ops, ``aggressive_recomputation``
    drops the recompute ban list when the min-cut is cheap (in a private
    experiment the default partition moved by ~0.8 GB of saved activations when a
    custom autograd.Function was removed). Skipped under gradient
    checkpointing, as for the budget.
    """
    if not (recompute_views or aggressive_recomputation):
        return
    if grad_ckpt:
        logger.info(
            "partitioner tuning (recompute_views=%s, aggressive_recomputation=%s) "
            "ignored: incompatible with gradient_checkpointing (and redundant "
            "under it)",
            recompute_views,
            aggressive_recomputation,
        )
        return
    import torch._functorch.config as _functorch_config

    if recompute_views:
        _functorch_config.recompute_views = True
    if aggressive_recomputation:
        _functorch_config.aggressive_recomputation = True
    logger.info(
        "partitioner tuning: recompute_views=%s aggressive_recomputation=%s",
        recompute_views,
        aggressive_recomputation,
    )


def _apply_cudagraph_skip_dynamic(
    mode: Optional[str], *, logger: logging.Logger = log
) -> None:
    """Opt-in: skip CUDAGraph capture for dynamic-shape graphs (env toggle).

    Under ``reduce-overhead`` inductor records a CUDAGraph per input size, and
    free-fit bucketing yields many seq lengths, each pinning its own static
    buffers. ``ANIMA_CUDAGRAPH_SKIP_DYNAMIC=1`` keeps CUDAGraphs for static
    graphs only.
    """
    if os.environ.get("ANIMA_CUDAGRAPH_SKIP_DYNAMIC", "0") not in ("1", "true", "True"):
        return
    if mode not in ("reduce-overhead", "max-autotune"):
        logger.info(
            "ANIMA_CUDAGRAPH_SKIP_DYNAMIC set but mode=%r has no cudagraphs — no-op",
            mode,
        )
        return
    import torch._inductor.config as _inductor_config

    _inductor_config.triton.cudagraph_skip_dynamic_graphs = True
    logger.info(
        "cudagraph_skip_dynamic_graphs = True "
        "(dynamic-seq blocks run as inductor launches; cudagraphs only for static graphs)"
    )


def compile_blocks_for_training(
    unet: object,
    network: object,
    *,
    backend: str,
    mode: Optional[str] = None,
    n_token_families: Optional[int] = None,
    seq_range: Optional[tuple] = None,
    seq_bands: Optional[list] = None,
    dynamic_seq: bool = False,
    signature_suffix: str = "",
    activation_memory_budget: float = 1.0,
    partitioner_recompute_views: bool = False,
    partitioner_aggressive_recomputation: bool = False,
    grad_ckpt: bool = False,
    logger: logging.Logger = log,
) -> None:
    """The LoRA-training (``train.py``) compile sequence, post ``apply_to``.

    Run after ``network.apply_to`` + ``load_weights``. ``signature_suffix``
    keeps a base the signature cannot see (int8) in its own compile cache.

    EasyControl's patched ``Block.forward`` routes its cond path through
    ``_two_stream_inner``, bypassing the compiled ``block._forward``, so
    ``compile_cond_stream`` must run too or the cond stream stays eager.
    """
    _apply_activation_memory_budget(
        activation_memory_budget, grad_ckpt=grad_ckpt, logger=logger
    )
    _apply_partitioner_tuning(
        recompute_views=partitioner_recompute_views,
        aggressive_recomputation=partitioner_aggressive_recomputation,
        grad_ckpt=grad_ckpt,
        logger=logger,
    )
    _apply_cudagraph_skip_dynamic(mode, logger=logger)
    isolate_compile_cache(
        compile_signature(
            n_token_families=n_token_families,
            seq_range=seq_range,
            dynamic_seq=dynamic_seq,
            backend=backend,
            mode=mode,
            seq_bands=seq_bands,
        )
        + signature_suffix
    )
    unet.compile_blocks(
        backend,
        mode=mode,
        n_token_families=n_token_families,
        dynamic_seq=dynamic_seq,
        seq_range=seq_range,
        seq_bands=seq_bands,
    )
    # The cond stream stays on the union range (no seq_bands).
    if hasattr(network, "compile_cond_stream"):
        network.compile_cond_stream(
            backend,
            mode=mode,
            n_token_families=n_token_families,
            dynamic_seq=dynamic_seq,
            seq_range=seq_range,
        )


@dataclass
class PoolCompileResult:
    """What :func:`compile_dit_blocks_for_pool` derived, for caller-side logging.

    ``n_token_families`` / ``seq_range`` are ``None`` on the static (per-shape)
    path; ``n_shapes`` is always the distinct-token-count tally (≥1).
    """

    n_shapes: int
    n_token_families: Optional[int]
    seq_range: Optional[tuple]


def compile_dit_blocks_for_pool(
    anima: object,
    token_counts,
    *,
    enabled: bool = True,
    dynamic_seq: bool = True,
    backend: str = "inductor",
    mode: Optional[str] = None,
    activation_memory_budget: float = 1.0,
    grad_ckpt: bool = False,
    cache_size_limit: Optional[int] = None,
    logger: logging.Logger = log,
) -> PoolCompileResult:
    """Partitioner budget → per-signature cache isolation → block compile, for a
    self-describing distillation pool.

    Shared by ``distill_turbo`` / ``distill_mod``. ``token_counts`` are the
    distinct ``(W//patch)*(H//patch)`` counts of the cached pool. The dynamo
    cache defaults to ``2*n_shapes + 8``. Returns the result even when
    ``enabled`` is False, for logging. Run after the network's ``apply_to``.
    """
    counts = {int(c) for c in token_counts}
    n_shapes = max(1, len(counts))
    if dynamic_seq and counts:
        # one symbolic-seq graph for every shape, bounded by the pool's token range
        n_token_families: Optional[int] = n_shapes
        seq_range: Optional[tuple] = (min(counts), max(counts))
    else:
        # static path: one graph per distinct token count (no padding)
        n_token_families = None
        seq_range = None
    result = PoolCompileResult(n_shapes, n_token_families, seq_range)

    if not enabled:
        return result

    _apply_activation_memory_budget(
        activation_memory_budget, grad_ckpt=grad_ckpt, logger=logger
    )

    isolate_compile_cache(
        compile_signature(
            n_token_families=n_token_families,
            seq_range=seq_range,
            dynamic_seq=dynamic_seq,
            backend=backend,
            mode=mode,
        )
    )
    compile_dit_blocks(
        anima,
        enabled=True,
        cache_size_limit=(
            2 * n_shapes + 8 if cache_size_limit is None else cache_size_limit
        ),
        backend=backend,
        mode=mode,
        dynamic_seq=dynamic_seq,
        n_token_families=n_token_families,
        seq_range=seq_range,
    )
    return result


def enable_training_grad_ckpt(anima: object, *, enabled: bool) -> None:
    """Toggle unsloth CPU-offload gradient checkpointing for a training run.

    The model must stay in ``train()`` mode: ``Block.forward`` gates
    checkpointing on ``self.training``.
    """
    if enabled:
        anima.enable_gradient_checkpointing(unsloth_offload=True)
        log.info("gradient checkpointing: on (unsloth CPU offload)")
    else:
        log.info("gradient checkpointing: off")
