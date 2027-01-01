"""Train a LoRA on a precached folder: flow matching, batch 1.

Reads only what ``cache.py`` wrote (latents + text embeddings), so neither the
Qwen3.5-9B TE nor the VAE is loaded. ``--caption_dropout`` reads the empty prompt
from the shipped ``library/moss/asset/empty_prompt.safetensors`` (key ``embeds``;
one file for every cache, re-encoded only if it is missing).

A layout-JSON cache also holds each image's plain Anima caption
(``embeds_plain``); a step trains on it with probability ``plain_caption_rate``,
else on one of the TE file's caption variants (``embeds_v{k}``) with probability
``caption_variant_rate``, then on the empty prompt with ``caption_dropout``
(``choose_embeds``). Each of the three draws has its own RNG, so the shuffle and
σ sequence match a run with none of them. Samples stay in RAM up to
``PRELOAD_LIMIT_GB``; a larger set is read from disk each step (variants always are).
With ``--fit_report``, step 1 is the largest sample with its longest caption (full,
plain or a variant) and no dropout, so the report bounds the worst case.

Objective (report App. A.2): ``z_σ = (1−σ)·z0 + σ·ε``, the DiT predicts
``ε − z0`` at timestep ``1000·σ``, MSE averaged over image tokens and channels
(text tokens never reach the head), with no σ/SNR weighting. With
``region_weight`` / ``rest_weight`` off 1 (i2i, full-size reference) each token's
error is multiplied before the mean: ``region_weight`` on the tokens the edit
changes (``edit_region``, moving linearly to ``region_weight_end`` by the last
step), ``rest_weight`` on the copied ones. ``region_detail_weight`` multiplies, on the
edited tokens, the error outside the latent's 32 largest principal directions.

Two ways to push the training signal through the DiT's caption-row reads instead
of the prompt-independent shift a style set invites (seen in our private experiments):
``delta_rows`` confines the adapter delta to the text / caption / trigger rows of
the joint sequence (``row_mask``, a per-step mask on ``LoRANetwork``; the trigger
rows are found with the tokenizer, ``loader.trigger_rows``), and
``preserve_weight`` adds, on the same noisy latent, the MSE between the LoRA's and
the base model's prediction for the trigger-stripped caption (``preserve_loss``;
the pair comes from ``{stem}.moss_te_neg.safetensors``, ``load_neg``).

``up_init grad`` (``sketch_init``, ``training/grad_init.py``) runs backward passes at
the base weights after the blocks compile and before the optimizer is built, and
starts each ``up`` on the summed gradient's top output directions with ``down`` zero.

σ follows the final Stage-3 interval exactly: ``Z ~ N(μ, s²)``, ``S = 1 − sigmoid(Z)``,
truncated to ``S ≤ cutoff`` and rescaled onto the grid ``{1/1000 … 1}``
(``σ = ⌈1000·S/cutoff⌉ / 1000``), mixed with 1 % discrete uniform. Shift 1, no
resolution shift: that interval trained at area ≤ 1024², the size the cache
targets.

Default memory plan: ``docs/moss/optimization/training_step.md``;
``configs/moss/lora_bf16.toml`` is the bf16 plan.
``--grad_checkpointing`` wraps each block's ``forward`` (``checkpoint_blocks``;
not ``__call__``), so the block swapper's forward hooks fire once per step and
never again during the recompute.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import time
from dataclasses import replace
from pathlib import Path

import torch

from library.env import resolve_under_home
from library.moss.loader import (
    compile_blocks,
    empty_cache,
    free_vram_gb,
    load_transformer,
    stream_fp32_,
)
from library.moss.lora import LoRANetwork, load_channel_stats
from library.moss.requests import LORA_ALPHA, TrainRequest
from library.moss.training import setup
from library.moss.training.holes import HoleSampler
from library.moss.training.data import (  # noqa: F401  (this module is their import path)
    EMPTY_PROMPT_PATH,
    NEG_SUFFIX,
    NUM_TRAIN_TIMESTEPS,
    Sample,
    choose_embeds,
    delta_row_ids,
    empty_prompt_embeds,
    load_neg,
    bank_masks,
    cache_prompt_tail,
    row_mask,
    sample_captions,
    sample_sigma,
    samples_from_cache,
)
from library.moss.training.ema import ema_decay, ema_step, ema_step_card  # noqa: F401
from library.moss.training.losses import (  # noqa: F401
    edit_region,
    outline_weight,
    preserve_loss,
    region_mse,
    tone_loss,
    tone_projection,
    training_loss,
)
from library.moss.training.memory import (  # noqa: F401
    budget_for_free,
    checkpoint_blocks,
    place,
    report_fit,
    set_activation_memory_budget,
    step_reserve_gb,
)
from library.moss.weights import dit_path
from library.runtime.progress import ProgressSink, command_job_path, run_scope


def _teacher_fn(transformer, weights, embeds, mix, attached):
    """``training_loss``'s ``teacher``: the regression target at ``(noisy, timestep)``
    from the image-conditioned ``embeds`` under ``weights``, mixed with the flow
    target at ``mix``. The teacher's text rows sit at RoPE ``(0, 0)``: the step's
    ``text_hw`` (``clause_hw``) is for the student's caption and is off for its
    forward."""

    def teach(noisy, timestep, flow, ref=None):
        hw, transformer.text_hw = transformer.text_hw, None
        try:
            with torch.no_grad(), weights:
                out = transformer(noisy, timestep, embeds, return_dict=False, ref=ref)[
                    0
                ]
        finally:
            transformer.text_hw = hw
        if attached is not None:
            attached.prepare(free_cache=False)
        out = out.float()
        return out if not mix else mix * flow + (1.0 - mix) * out

    return teach


def _ensure_teachers(req: TrainRequest, cache_dir: Path) -> None:
    """Build the distill teacher files a cache lacks (missing, or older than their TE
    file) before the DiT loads, on the TE weights the cache was encoded with.
    ``cache_teachers`` re-encodes only files whose stamp changed."""
    from library.moss.scan import (
        VIS_SUFFIX,
        cache_text_encoder,
        header_metadata,
        stale_teachers,
    )

    n = stale_teachers(cache_dir)
    if not n:
        return
    from library.moss.distill import cache_teachers
    from library.moss.requests import DistillCacheRequest

    encoder, te_file = cache_text_encoder(cache_dir)
    # keep the tail of the teacher files already there (DistillCacheRequest default: off)
    vis = next(cache_dir.glob(f"*{VIS_SUFFIX}"), None)
    tail = header_metadata(vis).get("prompt_tail", "off") if vis else "off"
    print(
        f"distill: {n} teacher files missing or stale; encoding ({encoder} TE, tail {tail})",
        flush=True,
    )
    cache_teachers(
        DistillCacheRequest(
            cache=str(cache_dir),
            text_encoder=encoder,
            te_file=te_file,
            tail=tail,
            model_dir=req.model_dir,
        )
    )


def sketch_init(
    req: TrainRequest,
    network,
    transformer,
    samples: list[Sample],
    get,
    empty,
    *,
    rows_of: dict,
    hw_of: dict,
    set_rows,
    device,
) -> None:
    """``up_init grad`` (``training/grad_init.py``): ``grad_init_samples`` passes of the
    flow loss at the base weights, the samples, captions, σ and noise drawn as the loop
    draws them but from RNGs of their own, so the run's draws by step are the same
    with and without the sketch. Skipped when ``init_lora`` gave the weights."""
    if req.init_lora:
        print(
            f"up_init grad: the weights come from {req.init_lora}; no sketch",
            flush=True,
        )
        return
    from library.moss.training.grad_init import grad_up_init

    seed = req.seed + 104729
    order_rng = random.Random(seed)
    sigma_gen = torch.Generator().manual_seed(seed + 1)
    noise_gen = torch.Generator(device=device).manual_seed(seed + 2)
    use_variants = req.caption_variant_rate > 0
    rates = dict(
        plain_rate=req.plain_caption_rate,
        variant_rate=req.caption_variant_rate,
        dropout=req.caption_dropout,
        plain_rng=random.Random(seed + 3),
        drop_rng=random.Random(seed + 4),
        variant_rng=random.Random(seed + 5),
    )
    use_plain = req.plain_caption_rate > 0
    queue: list[Sample] = []

    def loss_at(_i: int) -> torch.Tensor:
        if not queue:
            queue.extend(order_rng.sample(samples, len(samples)))
        s = queue.pop()
        latent, embeds, alt, ref = get(s)
        embeds, kind = choose_embeds(
            embeds,
            alt if use_plain else None,
            s.n_variants if use_variants else 0,
            s.load_variant,
            empty,
            **rates,
        )
        latent = latent.unsqueeze(0).to(device, torch.float32)
        embeds = embeds.unsqueeze(0).to(device)
        if ref is not None:
            ref = ref.unsqueeze(0).to(device, torch.float32)
        if set_rows is not None:
            rows = rows_of.get((s.stem, kind))
            set_rows(embeds.shape[1], (rows or []) if rows_of else None, s)
        transformer.text_hw = hw_of.get((s.stem, kind))
        sigma = sample_sigma(
            sigma_gen,
            req.sigma_mu,
            req.sigma_s,
            req.sigma_cutoff,
            req.sigma_uniform,
            sigma_min=req.sigma_min,
        )
        return training_loss(transformer, latent, embeds, sigma, gen=noise_gen, ref=ref)

    try:
        grad_up_init(network, req.grad_init_samples, loss_at)
    finally:
        transformer.text_hw = None


def run_train(req: TrainRequest) -> Path:
    cache_dir = resolve_under_home(req.cache)
    samples = samples_from_cache(cache_dir)
    if not samples:
        raise SystemExit(f"no cached pairs under {cache_dir}")
    if req.distill != "off":
        _ensure_teachers(req, cache_dir)
    empty = None
    if req.caption_dropout > 0:
        empty = empty_prompt_embeds(req, cache_prompt_tail(samples))
    return train(req, samples, empty)


def settle_block_dtype(req: TrainRequest) -> TrainRequest:
    """``req`` with the dtype its blocks train in: fp16 needs the int8 kernels, and hands
    its values on in fp32."""
    if req.block_dtype != "fp16":
        return req
    if req.int8 == "off":
        why = "it needs the int8 base"
    elif req.stream != "fp32":
        why = "the stream is bf16"
    else:
        return req
    print(f"block_dtype fp16 is off, the blocks train in bf16: {why}", flush=True)
    return replace(req, block_dtype="bf16")


def train(
    req: TrainRequest, samples: list[Sample], empty: torch.Tensor | None = None
) -> Path:
    """The loop, over already-built ``samples`` (``run_train`` reads the cache;
    a fit smoke passes synthetic ones)."""
    # The sm_120 FA2 build's fp16 dQ accumulator runs short of range in MOSS's blocks 40 and 41
    # at 2^0; its 2^-2 variant costs MOSS nothing measurable (report_dq.md in the build's repo).
    # Read on each backward call, so it applies under compile too; other wheels ignore it.
    os.environ.setdefault("FLASH_ATTN_FP16ACC_DQ_SHIFT", "-2")
    req = settle_block_dtype(req)
    if req.int8 != "off":
        from library.moss.dit_int8 import base as dit_int8

        dit_int8.check_plan(req)
    setup.check_ref_adapters(req)
    prompt_tail = cache_prompt_tail(samples)
    if prompt_tail != "off" and (req.delta_rows != "all" or req.preserve_weight):
        raise SystemExit(
            "delta_rows / preserve_weight count rows of the shipped template; "
            f"the cache stamps prompt_tail={prompt_tail}"
        )
    torch.manual_seed(req.seed)
    # Its own RNG: a rich log record draws from the global one (rich's Style link ids).
    shuffle_rng = random.Random(req.seed)
    gen = torch.Generator().manual_seed(req.seed)
    device = torch.device("cuda")

    img = sorted(s.n_img for s in samples)
    txt = sorted(s.n_text for s in samples)
    print(
        f"{len(samples)} samples, image {img[0]}-{img[-1]} tokens, text {txt[0]}-{txt[-1]} tokens",
        flush=True,
    )
    n_refs = sum(s.load_ref is not None for s in samples)
    if n_refs:
        ref_tok = sorted(s.n_ref for s in samples if s.load_ref is not None)
        print(
            f"reference latents: {n_refs}/{len(samples)} samples, "
            f"{ref_tok[0]}-{ref_tok[-1]} tokens",
            flush=True,
        )
    req = setup.outline_off_on_i2i(req, n_refs, len(samples))
    joint = max(s.n_img + s.n_ref + s.n_text for s in samples)
    use_plain = req.plain_caption_rate > 0
    n_plain = sum(s.load_plain is not None for s in samples) if use_plain else 0
    if n_plain:
        print(
            f"plain Anima captions: {n_plain}/{len(samples)} samples, "
            f"rate {req.plain_caption_rate}",
            flush=True,
        )

    get = setup.preload(samples, use_plain)
    regions, region_end = setup.edit_regions(req, samples, get)
    rests, tone_proj, tone_proj_b = setup.tone_setup(req, samples, get, device)
    holes = None
    if req.ref_gate != "off":
        if not any(s.n_ref for s in samples):
            raise SystemExit("ref_gate needs a cache with reference latents")
        holes = HoleSampler(req.gate_holes, req.seed)
        print(
            f"ref_gate {req.ref_gate}: {len(holes.layouts)} text layouts, "
            f"a hole on {req.gate_rate:.0%} of the steps",
            flush=True,
        )
    use_variants = req.caption_variant_rate > 0
    n_variant_samples = sum(1 for s in samples if s.n_variants) if use_variants else 0
    if n_variant_samples:
        print(
            f"caption variants: {n_variant_samples}/{len(samples)} samples, "
            f"rate {req.caption_variant_rate}",
            flush=True,
        )
    rates = dict(
        plain_rate=req.plain_caption_rate,
        variant_rate=req.caption_variant_rate,
        dropout=req.caption_dropout,
        plain_rng=random.Random(req.seed + 1),
        drop_rng=random.Random(req.seed + 2),
        variant_rng=random.Random(req.seed + 3),
    )
    kinds = {
        "plain": 0,
        "variant": 0,
        "empty": 0,
        "preserve": 0,
        "distill": 0,
        "distill_open": 0,
        "distill_extra": 0,
    }

    rows_of = setup.delta_rows(req, samples, get)
    hw_of = setup.clause_offsets(req, samples, prompt_tail)
    if req.up_init != "zero" and req.algo != "lora":
        raise SystemExit(f"up_init {req.up_init} sets a LoRA's up; {req.algo} has none")
    negs = setup.load_negs(req, samples)
    teachers = None
    if req.distill != "off":
        from library.moss.distill import Teachers

        if rows_of or req.ref_adapters == "all":
            raise SystemExit(
                "distill: the teacher's sequence has the image rows ahead of the "
                "caption, so per-row adapter masks (delta_rows, ref_adapters all) do "
                "not line up with it"
            )
        if req.distill_extra_sigma and req.repa_weight:
            raise SystemExit(
                "distill_extra_sigma: its second forward would overwrite REPA's capture"
            )
        if req.distill_balance and req.distill_add:
            raise SystemExit(
                "distill_balance scales the replace mode; distill_add balances itself"
            )
        if (
            req.distill_gate
            and not req.distill_add
            and (req.distill_mix or req.distill_sigma_ramp)
        ):
            raise SystemExit(
                "distill_gate compares the teacher's own flow loss: in replace mode "
                "it needs distill_mix 0 and no distill_sigma_ramp"
            )
        teachers = Teachers(samples)
        joint_t = max(s.n_img + s.n_ref + teachers.longest(s.stem) for s in samples)
        print(
            f"distill {req.distill}: teacher text "
            f"{min(teachers.shortest(s.stem) for s in samples)}-"
            f"{max(teachers.longest(s.stem) for s in samples)} rows, joint up to "
            f"{joint_t}, mix {req.distill_mix}, from sigma {req.distill_sigma_min}"
            + (" (balanced to the flow norm)" if req.distill_balance else "")
            + (" (gated on the teacher's flow loss)" if req.distill_gate else "")
            + (
                f" (linear from {req.distill_sigma_min - req.distill_sigma_ramp:g})"
                if req.distill_sigma_ramp
                else ""
            ),
            flush=True,
        )
        if req.distill_extra_sigma:
            print(
                f"distill extra term: sigma in [{req.distill_extra_sigma:g}, 1], "
                f"weight {req.distill_extra_weight:g} (gradient-norm balanced)",
                flush=True,
            )
    elif req.distill_balance or req.distill_gate:
        raise SystemExit("distill_balance / distill_gate need distill base or ema")

    out_path = resolve_under_home(req.output)
    sampler = None
    if req.sample_every_epochs or req.sample_at_first:
        from library.moss.training.sampling import Sampler

        # Runs the TE: before the DiT loads.
        sampler = Sampler(
            req,
            samples,
            token_split=setup.cache_token_split(samples),
            prompt_tail=prompt_tail,
            out_dir=out_path.parent / out_path.stem / "samples",
            device=device,
        )

    dit = dit_path(req)
    if dit is not None:
        print(f"dit from {dit}", flush=True)
    transformer = load_transformer(req.model_dir, req.model, dit=dit)
    transformer.requires_grad_(False)
    if req.stream == "fp32":
        stream_fp32_(transformer)
    transformer.ref_timestep = req.ref_timestep if req.ref_timestep >= 0 else None
    transformer.ref_isolate = req.ref_isolate
    transformer.ref_pos = req.ref_pos
    alpha = req.alpha if req.alpha is not None or req.algo != "lora" else LORA_ALPHA
    network = LoRANetwork(
        transformer,
        rank=req.rank,
        alpha=alpha,
        targets=req.targets,
        dtype=torch.float32,
        down_init=req.down_init,
        algo=req.algo,
        factor=req.factor,
        channel_stats=load_channel_stats(resolve_under_home(req.channel_stats))
        if req.algo == "lora" and req.svd_drop_loud
        else None,
        channel_mean=load_channel_stats(resolve_under_home(req.channel_mean))
        if req.algo == "lora" and req.down_init == "weight_svd_nodc"
        else None,
        svd_slice=req.svd_slice,
        svd_slice_count=req.svd_slice_count,
        svd_drop_loud=req.svd_drop_loud,
        rank_pattern=setup.rank_pattern(req, alpha),
        ref_rank=req.ref_rank if req.ref_adapters != "off" else 0,
        ref_adapters=req.ref_adapters,
    )
    setup.load_init_lora(req, network)
    int8_base = None
    if req.int8 != "off":
        int8_base = dit_int8.convert_for_training(transformer, req)
    patched = network.apply_to()
    network.to(device)
    print(
        f"{req.algo}: rank {req.rank} alpha {network.alpha} ({setup.adapter_detail(req, network)}) on {patched} linears, "
        f"{network.num_parameters / 1e6:.1f}M params (fp32 masters, saved {req.lora_dtype})",
        flush=True,
    )

    budgeted = req.compile and not req.grad_checkpointing
    budget = req.activation_memory_budget if budgeted else 1.0
    reserve_gb = step_reserve_gb(
        joint, grad_checkpointing=req.grad_checkpointing, budget=budget
    )
    attached = place(
        transformer, device, req.blocks_to_swap, reserve_gb, req.swap_h2d_only
    )
    if budgeted and budget < 1.0:
        set_activation_memory_budget(budget)
        print(f"activation memory budget {budget}", flush=True)
    elif not req.compile and not req.grad_checkpointing:
        print(
            "warning: eager without checkpointing saves ~10 MB per joint token "
            "per step; add --grad_checkpointing unless the card has room",
            flush=True,
        )
    repa, repa_targets = setup.repa_setup(req, samples, transformer)
    if req.compile:

        def shortest(s):
            n = s.n_text_min or s.n_text
            for _pos, neg in negs.get(s.stem, {}).values():
                n = min(n, neg.shape[0])
            return n if empty is None else min(n, len(empty))

        seq_range = (min(s.n_img + s.n_ref + shortest(s) for s in samples), joint)
        if teachers is not None:
            seq_range = (seq_range[0], max(joint, joint_t))
        ref_range = None
        if req.ref_adapters == "kv":
            refs = [s.n_ref for s in samples]
            ref_range = (min(refs), max(refs))
            seq_range = (
                min(s.n_img + shortest(s) for s in samples),
                max(s.n_img + s.n_text for s in samples),
            )
            if teachers is not None:
                # the teacher's main axis: the image and its longer text (no reference)
                seq_range = (
                    seq_range[0],
                    max(
                        seq_range[1],
                        max(s.n_img + teachers.longest(s.stem) for s in samples),
                    ),
                )
        if sampler is not None:
            lo, hi = sampler.seq_range()
            seq_range = (min(seq_range[0], lo), max(seq_range[1], hi))
        print(
            f"compile: token axis marked {seq_range[0]}-{seq_range[1]}"
            + (f", reference {ref_range[0]}-{ref_range[1]}" if ref_range else ""),
            flush=True,
        )
        compile_blocks(transformer.layers, seq_range, ref_range)
    else:
        seq_range = None

    ref_rows = req.ref_adapters == "all"

    def set_rows(n_text: int, rows: list[int] | None, s: Sample) -> None:
        """The step's row masks on the network; their token axis marked like the
        block inputs' (``compile_blocks``), or it would specialise against them."""
        if ref_rows:
            masks = bank_masks(s.n_img, n_text, rows, s.n_ref, device)
        else:
            masks = (row_mask(s.n_img, n_text, rows, s.n_ref, device),)
        if seq_range is not None and seq_range[0] <= masks[0].shape[1] <= seq_range[1]:
            for mask in masks:
                torch._dynamo.mark_dynamic(mask, 1, min=seq_range[0], max=seq_range[1])
        network.set_row_mask(*masks)

    if req.grad_checkpointing:
        checkpoint_blocks(transformer.layers)
    empty_cache()
    print(f"free VRAM before training: {free_vram_gb():.2f} GB", flush=True)

    if req.up_init == "grad":
        sketch_init(
            req,
            network,
            transformer,
            samples,
            get,
            empty,
            rows_of=rows_of,
            hw_of=hw_of,
            set_rows=set_rows if rows_of or ref_rows else None,
            device=device,
        )
        if not req.init_lora:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            folder = out_path.parent / out_path.stem
            folder.mkdir(parents=True, exist_ok=True)
            init_path = folder / f"{out_path.stem}_init{out_path.suffix}"
            network.save(
                init_path,
                "fp32",
                up_init=req.up_init,
                grad_init_samples=req.grad_init_samples,
            )
            print(f"  saved the init {init_path}", flush=True)

    params = list(network.parameters())  # EMA and saves
    adapter_params = params
    optimizer, optimizer_name = setup.make_optimizer(req, adapter_params)
    teacher_w = None
    if teachers is not None:
        from library.moss.distill import TeacherWeights

        teacher_w = TeacherWeights(
            req.distill, network, adapter_params, req.distill_ema_decay
        )
    extra = None
    if teachers is not None and req.distill_extra_sigma:
        from library.moss.distill import ExtraTerm

        extra = ExtraTerm(req.distill_extra_sigma, req.seed, device)
    total = req.epochs * len(samples)
    if req.max_steps:
        total = min(total, req.max_steps) if req.epochs else req.max_steps
    if req.grad_accum < 1:
        raise SystemExit(f"grad_accum must be >= 1, got {req.grad_accum}")
    accum = req.grad_accum
    updates = math.ceil(total / accum)
    warmup = max(1, int(updates * req.warmup_ratio))
    lr_sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda update: min(1.0, (update + 1) / warmup)
    )
    epochs = math.ceil(total / len(samples))
    print(
        f"{total} steps ({epochs} epochs x {len(samples)}), "
        + (f"{updates} updates of {accum}, " if accum > 1 else "")
        + f"warmup {warmup}",
        flush=True,
    )
    spans, decays = setup.ema_plan(req, updates)
    shadows = [[] for _ in spans]
    main_shadow = shadows[0] if req.ema_window else None
    update_ema = ema_step_card if req.ema_card else ema_step
    staging, n_updates = [], 0
    if spans:
        staging = [
            torch.empty(p.shape, dtype=torch.float32, pin_memory=True) for p in params
        ]
        print(
            f"EMA from update {warmup}, {'card' if req.ema_card else 'CPU'} shadow: "
            + ", ".join(
                f"span {s:g} = decay {d:.4f} (~{1 / (1 - d):.0f} updates)"
                for s, d in zip(spans, decays)
            ),
            flush=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = setup.run_metadata(
        req,
        n_samples=len(samples),
        total=total,
        image_tokens=f"{img[0]}-{img[-1]}",
        n_plain=n_plain,
        n_variant_samples=n_variant_samples,
        n_refs=n_refs,
        optimizer=optimizer_name,
        has_repa=repa is not None,
        has_regions=bool(regions),
        region_end=region_end,
        token_split=setup.cache_token_split(samples),
        prompt_tail=prompt_tail,
    )
    if int8_base is not None:
        meta.update(int8_base.metadata())

    @contextlib.contextmanager
    def weights_of(shadow: list | None):
        """A started EMA ``shadow`` in place of the live weights, swapped in through
        the staging buffers and back out after."""
        if not shadow:
            yield
            return
        with torch.no_grad():
            for buf, s, p in zip(staging, shadow, params):
                buf.copy_(p)
                p.copy_(s)
        try:
            yield
        finally:
            with torch.no_grad():
                for buf, p in zip(staging, params):
                    p.copy_(buf)

    def save(tag: str | None = None, shadow: list | None = None) -> Path:
        """The final file at ``out_path``; an epoch save under ``<dir>/<stem>/``.
        A started EMA ``shadow`` is saved in place of the live weights."""
        if tag is None:
            path = out_path
        else:
            folder = out_path.parent / out_path.stem
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{out_path.stem}_{tag}{out_path.suffix}"
        if not shadow:
            network.save(path, req.lora_dtype, **meta)
            return path
        k = next(i for i, s in enumerate(shadows) if s is shadow)
        with weights_of(shadow):
            network.save(
                path,
                req.lora_dtype,
                **meta,
                ema_window=spans[k],
                ema_decay=round(decays[k], 6),
            )
        return path

    def sample(tag: str) -> None:
        """The prompts at the weights the save of this point holds."""
        with weights_of(main_shadow):
            sampler.render(transformer, attached, tag)

    sink_path = command_job_path(
        str(
            out_path.parent.parent
            / "logs"
            / "progress"
            / f"{out_path.stem}.progress.jsonl"
        )
    )
    sink = ProgressSink(sink_path, run=out_path.stem, method="moss", preset=None)
    sink.run_start(
        total_steps=total,
        total_epochs=epochs,
        pid=os.getpid(),
        config={k: getattr(req, k) for k in req.__dataclass_fields__},
    )
    sink.attach_log_mirror()

    largest = max(samples, key=lambda s: s.n_img + s.n_ref + s.n_text)
    history, losses_all, fit = [], [], None
    step, grad_norm = 0, float("nan")
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    act_offload = None
    with (
        contextlib.ExitStack() as _offload_cleanup,
        run_scope(sink, final_step=lambda: step),
    ):
        if req.act_offload_blocks > 0:
            if req.grad_checkpointing:
                print(
                    "act_offload_blocks ignored under --grad_checkpointing",
                    flush=True,
                )
            else:
                from library.moss.act_offload import attach_act_offload

                act_offload = attach_act_offload(
                    transformer.layers, req.act_offload_blocks, device
                )

                def _close_act_offload() -> None:
                    if step > 0:
                        print(
                            f"act_offload: {act_offload.bytes / max(1, step) / 1e9:.2f} GB/step, "
                            f"peak host {act_offload.peak_host_bytes / 1024**3:.2f} GiB, "
                            f"wait fwd {act_offload.wait_fwd / max(1, step) * 1e3:.1f} ms / "
                            f"bwd {act_offload.wait_bwd / max(1, step) * 1e3:.1f} ms, "
                            f"cold {act_offload.cold / max(1, step):.2f}/step",
                            flush=True,
                        )
                    act_offload.close()

                _offload_cleanup.callback(_close_act_offload)
                print(
                    f"act_offload: offloading saved activations of first "
                    f"{act_offload.n}/{len(transformer.layers)} blocks to pinned RAM",
                    flush=True,
                )
        if sampler is not None and req.sample_at_first:
            sample("e0")
        for epoch in range(epochs):
            order = shuffle_rng.sample(samples, len(samples))
            if epoch == 0 and req.fit_report:
                # Only the largest sample moves to step 1, the worst case the fit
                # report bounds; the rest of epoch 1 stays shuffled.
                order.remove(largest)
                order.insert(0, largest)
            losses, aligns, t_epoch = [], [], time.time()
            for s in order:
                if step >= total:
                    break
                latent, embeds, alt, ref = get(s)
                embeds, kind = choose_embeds(
                    embeds,
                    alt,
                    s.n_variants if use_variants else 0,
                    s.load_variant,
                    empty,
                    worst_case=step == 0 and req.fit_report,
                    **rates,
                )
                teacher_kind = kind
                neg = negs.get(s.stem, {}).get(kind)
                if neg is not None:
                    embeds, neg = neg  # the sidecar's own encode of the full caption
                    kinds["preserve"] += 1
                text_rows = rows_of.get((s.stem, kind))
                kind = "variant" if kind.startswith("v") else kind
                if kind in kinds:
                    kinds[kind] += 1
                latent = latent.unsqueeze(0).to(device, torch.float32)
                embeds = embeds.unsqueeze(0).to(device)
                if ref is not None:
                    ref = ref.unsqueeze(0).to(device, torch.float32)
                if rows_of:
                    set_rows(embeds.shape[1], text_rows or [], s)
                elif ref_rows:
                    set_rows(embeds.shape[1], None, s)
                sigma = sample_sigma(
                    gen,
                    req.sigma_mu,
                    req.sigma_s,
                    req.sigma_cutoff,
                    req.sigma_uniform,
                    sigma_min=req.sigma_min,
                )
                teach, teach_add = None, 0.0
                ramp_lo = req.distill_sigma_min - req.distill_sigma_ramp
                if teachers is not None and (
                    sigma > ramp_lo if req.distill_sigma_ramp else sigma >= ramp_lo
                ):
                    weight = (
                        min(1.0, (sigma - ramp_lo) / req.distill_sigma_ramp)
                        if req.distill_sigma_ramp
                        else 1.0
                    )
                    teach = _teacher_fn(
                        transformer,
                        teacher_w,
                        teachers.get(s.stem, teacher_kind).unsqueeze(0).to(device),
                        0.0
                        if req.distill_add
                        else 1.0 - weight * (1.0 - req.distill_mix),
                        attached,
                    )
                    teach_add = req.distill_add * weight
                    kinds["distill"] += 1
                transformer.text_hw = hw_of.get((s.stem, teacher_kind))
                transformer.ref_gate = (
                    holes.gate(latent.shape[-2:], ref.shape[-2:], device)
                    if holes is not None
                    and ref is not None
                    and holes.rng.random() < req.gate_rate
                    else None
                )
                if repa is not None:
                    target, grid = repa_targets.get(s.stem, (None, None))
                    repa.prime(
                        None if target is None else target.to(device),
                        grid,
                        tuple(latent.shape[-2:]),
                    )
                parts, state = {}, {}
                # A pair's outline stands in its reference: the plain loss there.
                outline = (
                    outline_weight(
                        req.outline_loss_weight,
                        req.outline_loss_schedule,
                        step / max(total - 1, 1),
                    )
                    if ref is None
                    else 1.0
                )
                tone = None
                if s.stem in rests:
                    rest = rests[s.stem].to(device)
                    if transformer.ref_gate is not None:
                        # The hole is filled, not copied: keep it out of the tone term.
                        rest = rest.clone()
                        rest.view(-1)[transformer.ref_gate[0]] = False
                    tone = dict(
                        rest=rest,
                        pool=req.tone_pool,
                        proj=tone_proj_b
                        if step >= total * req.tone_b_start
                        else tone_proj,
                        weight=req.tone_weight
                        if step >= total * req.tone_start
                        else 0.0,
                        log_weight=req.tone_weight,
                    )
                if s.stem in regions or tone is not None:
                    loss = training_loss(
                        transformer,
                        latent,
                        embeds,
                        sigma,
                        ref=ref,
                        region=regions[s.stem].to(device)
                        if s.stem in regions
                        else None,
                        region_weight=req.region_weight
                        + (region_end - req.region_weight) * step / max(total - 1, 1),
                        rest_weight=req.rest_weight,
                        detail_weight=req.region_detail_weight,
                        parts=parts,
                        tone=tone,
                        state=state,
                        teacher=teach,
                        teacher_add=teach_add,
                        teacher_balance=req.distill_balance,
                        teacher_gate=req.distill_gate,
                        outline=outline,
                    )
                else:
                    loss = training_loss(
                        transformer,
                        latent,
                        embeds,
                        sigma,
                        ref=ref,
                        state=state,
                        parts=parts,
                        teacher=teach,
                        teacher_add=teach_add,
                        teacher_balance=req.distill_balance,
                        teacher_gate=req.distill_gate,
                        outline=outline,
                    )
                kinds["distill_open"] += int(parts.get("gate", 0.0))
                align = repa.loss() if repa is not None else None
                if align is not None:
                    ((loss + req.repa_weight * align) / accum).backward()
                    aligns.append(align.item())
                else:
                    (loss / accum).backward()
                if neg is not None:
                    # Its own backward: the two graphs never sit on the card together.
                    neg = neg.unsqueeze(0).to(device)
                    if rows_of:
                        # The stripped caption has no trigger rows.
                        set_rows(
                            neg.shape[1],
                            delta_row_ids(req.delta_rows, neg.shape[1], []),
                            s,
                        )
                    elif ref_rows:
                        set_rows(neg.shape[1], None, s)
                    pres = preserve_loss(
                        transformer,
                        network,
                        state["noisy"],
                        state["timestep"],
                        neg,
                        ref,
                        attached,
                    )
                    (req.preserve_weight * pres / accum).backward()
                    parts["pres"] = pres.item()
                if extra is not None:
                    xsigma = extra.sigma()
                    xparts = {}
                    xloss = training_loss(
                        transformer,
                        latent,
                        embeds,
                        xsigma,
                        gen=extra.noise,
                        ref=ref,
                        parts=xparts,
                        teacher=_teacher_fn(
                            transformer,
                            teacher_w,
                            teachers.get(s.stem, teacher_kind).unsqueeze(0).to(device),
                            req.distill_mix,
                            attached,
                        ),
                    )
                    scale = req.distill_extra_weight * extra.balance(loss, xloss)
                    (scale * xloss / accum).backward()
                    kinds["distill_extra"] += 1
                    parts.update(
                        x=xloss.item(),
                        x_fm=xparts["fm"],
                        x_sigma=xsigma,
                        x_scale=scale,
                    )
                step += 1
                updated = step % accum == 0 or step == total
                if updated:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        adapter_params, req.max_grad_norm
                    ).item()
                    optimizer.step()
                    lr_sched.step()
                    optimizer.zero_grad(set_to_none=True)
                    n_updates += 1
                    if teacher_w is not None:
                        teacher_w.update()
                    if shadows and n_updates >= warmup:
                        update_ema(shadows, staging, params, decays)
                value = loss.item()
                if teach is None and "fm" in parts:
                    # Log the plain loss: the weighted one rises with its schedule.
                    parts["weighted"], value = value, parts.pop("fm")
                losses.append(value)
                sink.step(
                    {
                        "loss": value,
                        "loss_epoch": sum(losses) / len(losses),
                        "sigma": sigma,
                        "lr": lr_sched.get_last_lr()[0],
                    }
                    | ({"grad_norm": grad_norm} if updated else {})
                    | ({"repa": aligns[-1]} if align is not None else {})
                    | {f"loss_{k}": v for k, v in parts.items()},
                    global_step=step,
                    epoch=epoch + 1,
                )
                losses_all.append(
                    {"step": step, "loss": value, "sigma": sigma}
                    | ({"repa": aligns[-1]} if align is not None else {})
                    | {f"loss_{k}": v for k, v in parts.items()}
                )
                if step == 1:
                    if req.fit_report:
                        fit = report_fit(
                            transformer, attached, s.n_img, embeds.shape[1]
                        )
                    t_start = time.time()  # s/step excludes step 1's allocator warm-up
                if (
                    req.save_every_steps
                    and step % req.save_every_steps == 0
                    and step < total
                ):
                    saved = save(f"s{step}", main_shadow)
                    sink.ckpt(global_step=step, path=str(saved))
            if not losses:
                break
            mean = sum(losses) / len(losses)
            history.append(
                {"epoch": epoch + 1, "loss": mean, "seconds": time.time() - t_epoch}
                | ({"repa": sum(aligns) / len(aligns)} if aligns else {})
            )
            repa_mean = f" repa {sum(aligns) / len(aligns):.4f}" if aligns else ""
            print(
                f"epoch {epoch + 1}/{epochs}: loss {mean:.4f}{repa_mean} {time.time() - t_epoch:.0f}s "
                f"peak {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB",
                flush=True,
            )
            if (
                req.save_every_epochs
                and (epoch + 1) % req.save_every_epochs == 0
                and epoch + 1 < epochs
            ):
                saved = save(f"e{epoch + 1}", main_shadow)
                sink.ckpt(global_step=step, path=str(saved))
            if sampler is not None and sampler.due(epoch + 1, epochs):
                sample(f"e{epoch + 1}")

        transformer.ref_gate = None
        transformer.text_hw = None
        if holes is not None and holes.cover:
            print(
                f"ref_gate: {len(holes.cover)} holes, cover mean "
                f"{sum(holes.cover) / len(holes.cover):.3f}",
                flush=True,
            )
        final = save(shadow=main_shadow)
        sink.ckpt(global_step=step, path=str(final))
        if any(shadows):
            print(f"  saved raw weights {save('raw')}", flush=True)
        for span, shadow in zip(spans, shadows):
            if shadow is not main_shadow and shadow:
                print(
                    f"  saved EMA {span:g} {save(f'ema{span:g}', shadow)}", flush=True
                )
        seconds = time.time() - t_start
        summary = {
            "output": str(final),
            "request": {k: getattr(req, k) for k in req.__dataclass_fields__},
            "fit": fit,
            "steps": step,
            "plain_steps": kinds["plain"],
            "variant_steps": kinds["variant"],
            "dropout_steps": kinds["empty"],
            "preserve_steps": kinds["preserve"],
            "distill_steps": kinds["distill"],
            "distill_open_steps": kinds["distill_open"],
            "distill_extra_steps": kinds["distill_extra"],
            "minutes": seconds / 60,
            "s_per_step": seconds / max(1, step - 1),
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1024**3,
            "history": history,
            "losses": losses_all,
        }
        report = out_path.with_suffix(".json")
        report.write_text(json.dumps(summary, indent=2))
        if sampler is not None:
            sampler.close()
        print(f"wrote {final} and {report} — {seconds / 60:.1f} min", flush=True)
    if int8_base is not None:
        int8_base.close()
    if attached is not None:
        attached.detach()
    return final
