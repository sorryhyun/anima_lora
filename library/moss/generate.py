"""MOSS-Image text-to-image: the reference sampler, run in three phases.

Encode every distinct prompt with the layer-offloaded Qwen3.5-9B and drop it,
denoise every job with the DiT resident, then take the DiT off the card before
the fp16 VAE decode (3.7 GiB at its peak at ~2 MP).

``denoise`` is the sampler loop on its own (Euler or ER-SDE on the snapped
shift-5 grid, CFG with the uncond branch skipping block 22, all combining in
fp32); with ``sampler="euler"``, ``spectrum=None`` it is
``MOSSImagePipeline.__call__`` op for op.

``ref_image`` makes each job i2i: the reference is VAE-encoded at 1/``ref_scale``
of the output's sides and rides every forward (``denoise(ref=…)``); with
``ref_vision`` it also enters the TE through the vision tower ahead of the prompt
(``library.moss.vision_te``), as a colorize cache encodes the page.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from library.env import resolve_under_home
from library.moss.generation.conditioning import (  # noqa: F401  (this module is their import path)
    cached_embeds,
    ref_latents,
    vision_embeds,
)
from library.moss.generation.jobs import (  # noqa: F401
    build_jobs,
    fingerprint,
    parse_skip,
    ref_images,
)
from library.moss.generation.records import (  # noqa: F401
    image_path,
    latent_path,
    load_latent,
    read_latent_record,
    save_latent,
    write_manifest,
)
from library.moss.loader import (
    compile_blocks,
    empty_cache,
    load_transformer,
    load_vae,
    DECODE_DTYPE,
    pad_embeds,
    stream_fp32_,
    block_fp16_,
)
from library.moss.model import RefCache, TextCache, decode, snapped_sigmas
from library.moss.prompt_tail import resolve_prompt_tail
from library.moss.token_split import resolve_token_split
from library.moss.requests import (
    DEFAULT_CFG,
    DEFAULT_UNCOND_SKIP,
    GenerateRequest,
    resolve_model_dir,
)
from library.moss.weights import dit_path, require, te_source, vae_path


def _features(
    transformer, latents, t, embeds, mask, skip, batched, ref=None, cond_hw=None
):
    """Image-token features of the cond rows then the uncond rows, ``(R, H·W, D)``.
    ``embeds`` / ``mask`` / ``skip`` are per-branch lists (one entry = no CFG);
    ``ref`` (clean reference latents) goes to every branch. ``cond_hw`` (the cond
    prompt's RoPE ``(h, w)``, ``MOSSImageTransformer.text_hw``) rides the cond
    branch alone."""
    kw = {} if ref is None else {"ref": ref}
    if not batched or len(embeds) == 1:
        out = []
        try:
            for i, (e, m, s) in enumerate(zip(embeds, mask, skip)):
                transformer.text_hw = cond_hw if i == 0 else None
                out.append(
                    transformer(
                        latents, t, e, m, skip_layers=s, return_features=True, **kw
                    )
                )
        finally:
            transformer.text_hw = None
        return out
    if cond_hw is not None:
        raise ValueError("cond_hw runs on the per-sample forward (batched off)")
    rows = []
    skips = []
    for e, m, s in zip(embeds, mask, skip):
        for b in range(e.shape[0]):
            rows.append(e[b, m[b]])
            skips.append(s)
    joint, joint_mask = pad_embeds(rows, device=latents.device)
    feats = transformer.forward_batched(
        latents.repeat(len(embeds), 1, 1, 1),
        t,
        joint,
        joint_mask,
        skip_layers=skips,
        return_features=True,
        **({} if ref is None else {"ref": ref.repeat(len(embeds), 1, 1, 1)}),
    )
    return list(feats.chunk(len(embeds)))


@torch.no_grad()
def denoise(
    transformer,
    latents,
    cond,
    cond_mask,
    uncond,
    uncond_mask,
    sigmas,
    *,
    cfg=DEFAULT_CFG,
    uncond_skip=DEFAULT_UNCOND_SKIP,
    batched=False,
    spectrum=None,
    sampler="euler",
    seed=None,
    cns=None,
    dave=None,
    on_step=None,
    progress=None,
    ref=None,
    cond_hw=None,
    before_step=None,
):
    """Integrate ``latents (B,128,h,w)`` over ``sigmas`` (``snapped_sigmas``:
    descending, no terminal 0) with Euler or ER-SDE (``sampler``). Returns fp32
    latents.

    ``cond`` / ``uncond`` are ``(B,S,4096)`` embeds with bool masks; ``uncond`` is
    unused when ``cfg == 1``. ``spectrum`` (optional) is called as ``begin(sigmas)``,
    then per step ``is_full_step(i)`` → ``observe(i, features, noise)`` and
    ``keep_x0(x̂₀)`` on a real forward, or ``forecast(i)`` and ``correct(i, x̂₀, σ,
    noise)`` instead of one; ``features`` are the image tokens after the last block,
    ``(R, H·W, D)``, cond rows then uncond rows, ``x̂₀`` is the guided one, and
    ``noise`` is ER-SDE's injected noise in the latent (over σ in ``observe``).

    ``sampler="er_sde"`` swaps the Euler update for Anima's ER-SDE-Solver-3
    (``library.inference.sampling.ERSDESampler``) on the same σ grid, fed
    ``x̂₀ = x_t − σ·v``; ``seed`` seeds its injected noise and ``cns``
    (``library.moss.cns.MossCNS``) recolors it. ``on_step(i, x̂₀)`` sees each
    step's guided x̂₀ (CNS calibration).

    The text embedder runs once per prompt for the loop (``TextCache``): ``cond`` and
    ``uncond`` are read as they are at the first step.

    ``ref (B,128,h,w)``: clean reference latents in every forward (i2i).
    Under ``ref_isolate`` at a fixed ``ref_timestep`` the reference stream runs
    once for the loop (``RefCache``) and every forward reads its keys and values.

    ``dave`` (``library.moss.dave.MossDAVE``) is installed as the transformer's
    ``layer_hook`` on its active steps (both branches) and removed after.

    ``cond_hw (S, 2)``: the cond prompt's RoPE ``(h, w)`` (``grounding.text_hw``),
    on the cond branch only.

    ``before_step(i, σ)`` runs ahead of each step (the LoRA's σ gate).
    """
    device = latents.device
    batch, _, height, width = latents.shape
    latents = latents.to(dtype=torch.float32)
    # FlowMatchEulerDiscreteScheduler.set_timesteps(sigmas=…): fp32, ×1000, append 0.
    sigma_t = sigmas.to(dtype=torch.float32, device=device)
    timesteps = sigma_t * 1000
    sigma_t = torch.cat([sigma_t, torch.zeros(1, device=device)])
    do_cfg = cfg != 1.0
    skip = tuple(uncond_skip or ())
    embeds, masks, skips = [cond], [cond_mask], [()]
    if do_cfg:
        embeds.append(uncond)
        masks.append(uncond_mask)
        skips.append(skip)
    er_sde = None
    if sampler == "er_sde":
        from library.inference.sampling import ERSDESampler

        er_sde = ERSDESampler(sigma_t, seed=seed, device=device, cns=cns)
    elif sampler != "euler":
        raise ValueError(f"unknown sampler {sampler!r}")
    if spectrum is not None:
        spectrum.begin(sigmas)
    if dave is not None:
        dave.begin(len(timesteps))
    if ref is not None:
        transformer.ref_cache = RefCache()
    transformer.text_cache = TextCache()
    try:
        for i, t in enumerate(timesteps):
            if before_step is not None:
                before_step(i, float(sigma_t[i]))
            if dave is not None:
                transformer.layer_hook = dave if dave.is_active(i) else None
            full = spectrum is None or spectrum.is_full_step(i)
            noise = None if er_sde is None else er_sde.injected_noise
            if full:
                branches = _features(
                    transformer, latents, t, embeds, masks, skips, batched, ref, cond_hw
                )
                if spectrum is not None:
                    share = None if noise is None else noise / sigma_t[i]
                    spectrum.observe(i, torch.cat(branches), share)
            else:
                branches = list(spectrum.forecast(i).chunk(len(embeds)))
            # The head per branch, as each reference forward applies it.
            _mod, head_mod = transformer.time_conditioning(t, batch)
            velocity = [
                transformer.head(f, head_mod, height, width).float() for f in branches
            ]
            prediction = velocity[0]
            if do_cfg:
                prediction = velocity[1] + cfg * (velocity[0] - velocity[1])
            if spectrum is not None:
                x0 = latents - sigma_t[i] * prediction
                if full:
                    spectrum.keep_x0(x0)
                else:
                    x0 = spectrum.correct(i, x0, sigma_t[i], noise)
                    prediction = (latents - x0) / sigma_t[i]
            if on_step is not None:
                on_step(i, latents - sigma_t[i] * prediction)
            if er_sde is None:
                latents = latents + (sigma_t[i + 1] - sigma_t[i]) * prediction
            else:
                latents = er_sde.step(latents, latents - sigma_t[i] * prediction, i)
            if progress is not None:
                progress(i, len(timesteps))
    finally:
        if dave is not None:
            transformer.layer_hook = None
        transformer.ref_cache = None
        transformer.text_cache = None
    return latents


def initial_noise(
    seed: int, height: int, width: int, channels: int = 128
) -> torch.Tensor:
    """fp32 noise from a CPU generator, ``(1, 128, H/16, W/16)``: what the Space
    and ``randn_tensor(generator=torch.Generator('cpu'))`` draw."""
    gen = torch.Generator("cpu").manual_seed(seed)
    return torch.randn(
        (1, channels, height // 16, width // 16), generator=gen, dtype=torch.float32
    )


def build_spectrum(req: GenerateRequest):
    """A fresh Spectrum forecaster at ``req``'s settings (one per denoise), or None."""
    if not req.spectrum:
        return None
    from library.moss.spectrum import MossSpectrum

    return MossSpectrum(
        window_size=req.spectrum_window_size,
        flex_window=req.spectrum_flex_window,
        warmup=req.spectrum_warmup,
        stop_caching_step=req.spectrum_stop_caching_step,
        w=req.spectrum_w,
        m=req.spectrum_m,
        lam=req.spectrum_lam,
        low_hold=req.spectrum_low_hold,
        remove_noise=req.spectrum_remove_noise,
    )


def _build_cns(req: GenerateRequest, cfg: float):
    """``MossCNS`` for one job's cfg, or None."""
    if not req.cns:
        return None
    from library.moss.cns import MossCNS

    return MossCNS.from_spec(req.cns, req.model, cfg, req.cns_strength)


def _build_dave(req: GenerateRequest, num_blocks: int):
    """DAVE hook for every job, or None."""
    if not req.dave:
        return None
    from library.moss.dave import MossDAVE

    dave = MossDAVE.from_spec(req.dave, num_blocks, req.dave_strength, req.dave_tau)
    if req.spectrum and req.dave_tau * req.steps > req.spectrum_warmup:
        # A forecast step runs no blocks, so DAVE skips it.
        print(
            f"[dave] tau {req.dave_tau} of {req.steps} steps reaches past Spectrum's "
            f"{req.spectrum_warmup} warmup steps; forecast steps are not attenuated",
            flush=True,
        )
    return dave


def _grounding_tokenizer(req: GenerateRequest, model_dir):
    """The tokenizer ``clause_hw`` / ``text_box_hw`` find rows with (the cache's
    template and prompt tail), or None with both off."""
    if not (req.clause_hw or req.text_box_hw):
        return None
    if req.batched:
        raise SystemExit("clause_hw / text_box_hw run on the per-sample forward")
    if resolve_token_split(req) != "off":
        raise SystemExit(
            "clause_hw / text_box_hw find rows on the default tokenization"
        )
    from library.moss.loader import load_tokenizer
    from library.moss.prompt_tail import with_prompt_tail

    return with_prompt_tail(load_tokenizer(model_dir), resolve_prompt_tail(req))


def _denoise_pending(req, model_dir, out_dir, pending, device) -> None:
    """TE for the pending jobs only, then the DiT; each latent hits disk as soon
    as its denoise returns, so a killed job loses at most the one in flight."""
    convert_int8 = None
    if req.int8 == "on":
        from library.moss.dit_int8.base import generate_base

        convert_int8 = generate_base(req)
    te = te_source(req.text_encoder, req.te_file)
    dit = require(dit_path(req))
    jobs = [j for j, _ in pending]
    texts = [j["prompt"] for j in jobs if not j.get("ref_vision")]
    texts += [j["negative"] for j in jobs if j["cfg"] != 1.0]
    embeds = cached_embeds(
        model_dir,
        texts,
        out_dir / "_te_cache",
        te.precision,
        resolve_token_split(req),
        resolve_prompt_tail(req),
        te.path,
    )
    seen = [j for j in jobs if j.get("ref_vision")]
    seen = vision_embeds(model_dir, seen, out_dir / "_te_cache", te.precision, te.path)
    refs = [j for j in jobs if j.get("ref")]
    refs = ref_latents(model_dir, refs, device, vae_path(req.vae)) if refs else {}

    t0 = time.time()
    swap = req.blocks_to_swap
    transformer = load_transformer(
        model_dir, req.model, device=None if swap else device, dit=dit
    )
    print(
        f"[dit] {dit or req.model} loaded in {time.time() - t0:.1f}s, "
        f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB",
        flush=True,
    )
    lora_gate = None
    if req.lora:
        from library.moss.lora import load_for_inference

        network = load_for_inference(
            transformer,
            resolve_under_home(req.lora),
            req.lora_multiplier,
            before_apply=convert_int8,
        )
        # Held outside the blocks: the swapper never moves it.
        network.to(device)
        print(f"[lora] {req.lora} x{req.lora_multiplier}", flush=True)
        if req.lora_sigma_min > 0.0 or req.lora_sigma_max < 1.0:
            lo, hi, on = req.lora_sigma_min, req.lora_sigma_max, req.lora_multiplier

            def lora_gate(_i, sigma):
                network.set_multiplier(on if lo <= sigma <= hi else 0.0)

            print(f"[lora] on at sigma in [{lo}, {hi}]", flush=True)
    elif convert_int8 is not None:
        convert_int8(transformer)
    if req.stream == "fp32":
        stream_fp32_(transformer)
        if convert_int8 is None:
            block_fp16_(transformer)
    attached = None
    if swap:
        from library.runtime.blockswap import place

        attached = place(
            transformer, "layers", device, blocks_to_swap=swap, label="[dit]"
        )
        if attached is not None:
            # The uncond branch skips block 22: its swap hooks still run.
            transformer.skip_hook = attached.skip
    if req.compile:
        compile_blocks(transformer.layers)
    dave = _build_dave(req, len(transformer.layers))
    hw_tok = _grounding_tokenizer(req, model_dir)
    for j, rec in pending:
        cond = seen[j["key"]] if j.get("ref_vision") else embeds[j["prompt"]]
        cond, cond_mask = pad_embeds([cond], device=device)
        uncond = uncond_mask = None
        if j["cfg"] != 1.0:
            uncond, uncond_mask = pad_embeds([embeds[j["negative"]]], device=device)
        cond_hw = None
        if hw_tok is not None:
            from library.moss.training.grounding import text_hw

            grid = (j["height"] // 16, j["width"] // 16)
            cond_hw = text_hw(hw_tok, j["prompt"], grid, req.clause_hw, req.text_box_hw)
            if cond_hw is not None:
                rec["text_hw_rows"] = int(cond_hw.any(1).sum())
        sigmas = snapped_sigmas(j["steps"], j["shift"])
        noise = initial_noise(j["seed"], j["height"], j["width"]).to(device)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        latent = denoise(
            transformer,
            noise,
            cond,
            cond_mask,
            uncond,
            uncond_mask,
            sigmas,
            cfg=j["cfg"],
            uncond_skip=j["skip"],
            batched=req.batched,
            spectrum=build_spectrum(req),
            sampler=req.sampler,
            seed=j["seed"],
            cns=_build_cns(req, j["cfg"]),
            dave=dave,
            ref=refs[j["key"]].to(device) if j["key"] in refs else None,
            cond_hw=cond_hw,
            before_step=lora_gate,
        ).cpu()
        torch.cuda.synchronize()
        seconds = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 2**30
        rec.update(
            steps_run=len(sigmas),
            text_tokens=int(cond.shape[1]),
            denoise_s=round(seconds, 2),
            denoise_peak_gib=round(peak, 2),
            compiled=req.compile,
        )
        save_latent(latent_path(out_dir, rec), latent, rec)
        print(
            f"[{req.model}] {j['key']} {j['width']}x{j['height']} cfg {j['cfg']} "
            f"{len(sigmas)} steps{f' ({dave.describe()})' if dave else ''}: "
            f"{seconds:.1f}s, peak {peak:.1f} GiB -> "
            f"{latent_path(out_dir, rec).name}",
            flush=True,
        )
    # Decode with the DiT off the card.
    if attached is not None:
        attached.detach()
    transformer.to("cpu")
    del transformer
    empty_cache()


def _decode_all(model_dir, out_dir, records, device, vae_file=None) -> None:
    """Decode each record's latent from disk; an existing PNG is kept."""
    todo = [r for r in records if not image_path(out_dir, r).is_file()]
    for r in records:
        r["image"] = str(image_path(out_dir, r))
    if not todo:
        return
    from diffusers.image_processor import VaeImageProcessor

    vae = load_vae(model_dir, dtype=DECODE_DTYPE, device=device, vae_file=vae_file)
    processor = VaeImageProcessor(vae_scale_factor=16)
    for rec in todo:
        torch.cuda.reset_peak_memory_stats()
        image = decode(load_latent(latent_path(out_dir, rec)).to(device), vae).float()
        processor.postprocess(image, output_type="pil")[0].save(rec["image"])
        rec["decode_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        print(
            f"[vae] {rec['key']} -> {rec['image']} (peak {rec['decode_peak_gib']} GiB)",
            flush=True,
        )
    del vae
    empty_cache()


def run_generate(req: GenerateRequest) -> Path:
    """Render every job; returns the output folder.

    Latents land in ``<out_dir>/latents/`` (record in the metadata) before any
    decode, and a rerun skips every job whose saved latent matches it, then
    decodes only the PNGs that are missing. ``decode_only`` decodes whatever is
    in ``latents/`` and loads nothing else."""
    if req.cns and req.sampler != "er_sde":
        raise SystemExit("cns recolors ER-SDE noise: needs --sampler er_sde")
    model_dir = resolve_model_dir(req.model_dir)
    vae_file = require(vae_path(req.vae))
    out_dir = resolve_under_home(req.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.init()
    device = torch.device("cuda")

    if req.decode_only:
        records = [
            r
            for r in map(
                read_latent_record, sorted((out_dir / "latents").glob("*.safetensors"))
            )
            if r
        ]
        if not records:
            raise SystemExit(f"no latents in {out_dir / 'latents'}")
    else:
        jobs = build_jobs(req)
        for j in jobs:
            if j["width"] % 16 or j["height"] % 16:
                raise SystemExit(
                    f"{j['key']}: {j['width']}x{j['height']} is not a multiple of 16"
                )
        records, pending = [], []
        for j in jobs:
            rec = fingerprint(req, j)
            saved = latent_path(out_dir, rec)
            old = read_latent_record(saved) if saved.is_file() else None
            if old is not None and all(old.get(k) == v for k, v in rec.items()):
                print(f"[resume] {j['key']}: latent on disk, skipped", flush=True)
                records.append(old)
                continue
            if old is not None:
                print(
                    f"[resume] {j['key']}: saved latent was made differently, redoing",
                    flush=True,
                )
                image_path(out_dir, rec).unlink(missing_ok=True)
            records.append(rec)
            pending.append((j, rec))
        if pending:
            _denoise_pending(req, model_dir, out_dir, pending, device)

    _decode_all(model_dir, out_dir, records, device, vae_file)
    manifest = write_manifest(out_dir, req, records)
    print(f"manifest -> {manifest}", flush=True)
    return out_dir
