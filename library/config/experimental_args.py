"""Flags of the opt-in training experiments, one function and ``--help`` group each.

Every feature here is off by default. The keys are ordinary config keys: a TOML, the
CLI and the GUI set them like any other. A new experiment declares its flags here, not in
``cli_args.py`` or ``library/anima/training.py``; a retired one takes its function
with it. An experiment that is only an extra loss term needs no flag at all: a
``MethodAdapter`` reads ``method_adapter_args`` (``examples/15_custom_loss_adapter.py``).
"""

from __future__ import annotations

import argparse


def _add_sigma_lowres_arguments(parser: argparse.ArgumentParser) -> None:
    """σ-demoted training
    (`library/anima/trainer/sigma_route.py`, `docs/anima/optimizations/sigma_lowres.md`)."""
    group = parser.add_argument_group("experimental: sigma_lowres")
    group.add_argument(
        "--sigma_lowres",
        action="store_true",
        help="σ-conditional low-res training (sigma_lowres Phase 1b): when a "
        "step's σ draw exceeds --sigma_lowres_threshold, train on the 896-tier "
        "sibling latent (the demoted_* npz key emitted by `make "
        "preprocess`) instead of the native 1024-tier latent. Only the "
        "measured-safe 1024→896 route; images native to other tiers train "
        "as-is. Opt-in; plain train.py methods only (bespoke adapter loops "
        "need their own operating-point probe).",
    )
    group.add_argument(
        "--sigma_lowres_threshold",
        type=float,
        default=0.5,
        help="σ gate for --sigma_lowres: demote only when every σ in the batch "
        "exceeds this. 0.5 is the measured-safe boundary for 1024→896 — lower "
        "values are OUTSIDE the probe's safe region.",
    )
    group.add_argument(
        "--sigma_lowres_threshold_max",
        type=float,
        default=None,
        metavar="SIGMA",
        help="optional upper σ bound for --sigma_lowres: demote only when "
        "every σ in the batch is BELOW this too, turning the half-line gate "
        "into a window (threshold, threshold_max). The measured demote-safe "
        "region is a per-route window — e.g. 768's least-liability region is "
        "~(0.65, 0.95), with the σ=1 endpoint elevated again. Default: no "
        "upper bound (the shipped 1024:896 half-line gate).",
    )
    group.add_argument(
        "--sigma_lowres_route",
        type=str,
        default="1024:896",
        metavar="NATIVE:DEMOTE",
        help="demote route for --sigma_lowres as native:demote edge. The "
        "default 1024:896 is the only measured-safe route; other values "
        "(e.g. 1024:768 — the E4 negative-control arm) are for probe/control "
        "runs only. The sibling latents must have been emitted with the SAME "
        'route (`make preprocess ARGS="--only demote --sigma_demote N:D"`) — a '
        "missing key degrades that batch to native with a warn-once.",
    )
    group.add_argument(
        "--sigma_lowres_yarnsig",
        type=str,
        nargs="?",
        const="1,4,0.35,2",
        default=None,
        metavar="ALPHA,BETA,CENTER,GAMMA",
        help="on demoted steps, build RoPE with the σ-gated YaRN banded "
        "alignment (yarnsig). Spatial frequency bands with fewer than "
        "ALPHA·μ(σ) rotations across the demoted extent get the full PI "
        "stretch to native coordinates, bands above BETA·μ(σ) keep native "
        "spacing, linear ramp between; μ(σ) = sigmoid(GAMMA·[logit(σ) − "
        "logit(CENTER)]) is SigMa's boundary gate. No second σ-threshold — "
        "the gate lives inside the rope schedule; native steps are untouched. "
        "ON BY DEFAULT whenever --sigma_lowres is set, at the probe's "
        "operating point (1,4,0.35,2) — it is part of the shipped "
        "recipe. Pass ALPHA,BETA,CENTER,GAMMA to move the operating point, or "
        "`off` to disable it. Applies to PRIMARY-rule demotes only.",
    )
    group.add_argument(
        "--sigma_lowres_span",
        type=str,
        default=None,
        metavar="MODE[:FRAC]",
        help="step-span gate on top of the σ gate (E16 placement probe): "
        "demote only inside a span of training progress. MODE early = first "
        "FRAC of train steps, late = last FRAC, spread = seed-keyed per-step "
        "coin with p=FRAC (deterministic in --seed + step index, touches no "
        "RNG stream — CRN pairing holds). FRAC defaults to 0.5. Steps outside "
        "the span train native; the σ draw itself is untouched. NB configs/"
        "base.toml ships this ON at late:0.75 (the combolate recipe) — pass an "
        "empty string to clear it back to the unscheduled combo arm.",
    )
    group.add_argument(
        "--sigma_lowres_route2",
        type=str,
        default=None,
        metavar="NATIVE:DEMOTE",
        help="secondary demote rule (E16 stacked router), PRIORITY over the "
        "primary: when set, steps passing --sigma_lowres_threshold2/_max "
        "(and --sigma_lowres_span2) demote on THIS route instead — e.g. "
        "1024:768 inside its measured window (0.65, 0.95) stacked on the "
        "shipped σ>0.5 1024:896 rule. yarnsig applies to primary-rule "
        "demotes only. Sibling latents for BOTH routes must be emitted.",
    )
    group.add_argument(
        "--sigma_lowres_threshold2",
        type=float,
        default=None,
        help="lower σ bound for the secondary rule (--sigma_lowres_route2). "
        "REQUIRED with route2 — the secondary rule has priority, so an "
        "unbounded gate here would shadow the primary rule at every σ (and "
        "silence yarnsig, which is primary-only).",
    )
    group.add_argument(
        "--sigma_lowres_threshold2_max",
        type=float,
        default=None,
        metavar="SIGMA",
        help="upper σ bound for the secondary rule — window semantics as "
        "--sigma_lowres_threshold_max. REQUIRED with route2: the deep route's "
        "safe region is a WINDOW, so a half-line gate here demotes below the "
        "window where the measured gap is +0.25…+0.38 (badly off-map).",
    )
    group.add_argument(
        "--sigma_lowres_span2",
        type=str,
        default=None,
        metavar="MODE[:FRAC]",
        help="step-span gate for the secondary rule — semantics as "
        "--sigma_lowres_span.",
    )


def _add_cond_diff_loss_arguments(parser: argparse.ArgumentParser) -> None:
    """cond↔target difference weighting for paired EasyControl tasks
    (`library/training/losses.py`)."""
    group = parser.add_argument_group("experimental: cond_diff_loss")
    group.add_argument(
        "--cond_diff_loss",
        action="store_true",
        help="Weight the per-pixel FM loss by the cond↔target latent difference "
        "(library/training/losses.py::compute_cond_diff_weight). For paired "
        "cond≠target tasks (cond_cache_dir subsets: sanitize / near-twin pose / "
        "hair-color twins) where the pair differs only in a narrow edit region — "
        "concentrates gradient there instead of on the copy-through behavior the "
        "extended attention already provides. Per-image mean-normalized (pure "
        "gradient reallocation, loss scale unchanged). No-op on batches without "
        "cond_latents. NOT for colorize (gray→color differs everywhere; the map "
        "degenerates to ~uniform).",
    )
    group.add_argument(
        "--cond_diff_loss_floor",
        type=float,
        default=0.2,
        help="Minimum (pre-normalization) weight outside the edit region. Keeps "
        "the copy-everything-else anchor; 0 would license drift outside the "
        "bubble. Default 0.2.",
    )
    group.add_argument(
        "--cond_diff_loss_blur",
        type=float,
        default=1.5,
        help="Gaussian sigma (latent px) applied to the diff map so the weight "
        "covers bubble interiors plus a halo, not just strokes/outlines. "
        "Default 1.5.",
    )
    group.add_argument(
        "--cond_diff_loss_quantile",
        type=float,
        default=0.9,
        help="Per-image robust scale for the diff map: values at/above this "
        "quantile saturate to full weight. Default 0.9.",
    )


def _add_vr_loss_arguments(parser: argparse.ArgumentParser) -> None:
    """Variance-reduced flow-matching loss, AsymFlow §5.2, arXiv:2605.12964
    (`docs/anima/experimental/vr_loss.md`)."""
    group = parser.add_argument_group("experimental: vr_loss")
    group.add_argument(
        "--vr_loss_weight",
        type=float,
        default=0.0,
        help="Weight of the VR control-variate correction on the FM loss. "
        "0 = standard FM (default). 1.0 = paper recipe. When > 0, the trainer "
        "runs one extra no-grad forward per step on the FEI-low-passed latent "
        "through the *same* trainable DiT with the adapter zeroed "
        "(network.set_multiplier(0)) — equivalent to a frozen base DiT for "
        "LoRA-family runs, without holding a second model copy in VRAM.",
    )
    group.add_argument(
        "--vr_fei_sigma_low_div",
        type=float,
        default=4.0,
        help="Divisor for the FEI low-pass kernel used to build x_0^L "
        "(σ_low = min(H_lat, W_lat) / div). Matches live FEI default (4.0).",
    )
    group.add_argument(
        "--vr_lambda_beta",
        type=float,
        default=0.01,
        help="EMA rate for the online λ estimator: "
        "λ_ema ← (1−β)·λ_ema + β·λ_batch. Default 0.01 over typically B=4.",
    )


def _add_mem_reweight_arguments(parser: argparse.ArgumentParser) -> None:
    """Memorization-aware training: per-sample low-σ Δ-gap reweight. LoRA-family
    ``train.py`` only, ``blocks_to_swap=0`` (`library/training/mem_reweight.py`)."""
    group = parser.add_argument_group("experimental: mem_reweight")
    group.add_argument(
        "--mem_reweight_mode",
        type=str,
        default="",
        choices=["", "measure", "reweight"],
        help="'' = off (default). 'measure' = track the per-item online Δ-gap "
        "(log-MSE base − adapted on the same (x_t, ε, σ), adapter zeroed via "
        "set_multiplier(0)) and dump <output_name>_memgap.json — no loss "
        "change. 'reweight' = additionally downweight flagged items' FM loss "
        "on σ ≤ mem_sigma_max draws (Arm A).",
    )
    group.add_argument(
        "--mem_sigma_max",
        type=float,
        default=0.7,
        help="σ band for both measurement and reweighting (the MIA signal "
        "lives at σ ≤ 0.7 — bench/memorization/loss_gap.py). High-σ draws are "
        "never touched.",
    )
    group.add_argument(
        "--mem_measure_every",
        type=int,
        default=1,
        help="Measure on every K-th train batch. Small datasets at bs=1 need "
        "K=1 for enough per-item coverage; raise to bound overhead on long "
        "runs (each measurement is one extra no-grad forward).",
    )
    group.add_argument(
        "--mem_ema_beta",
        type=float,
        default=0.3,
        help="Per-item Δ-gap EMA rate (bias-corrected, Adam-style — per-item "
        "measurement counts are tiny).",
    )
    group.add_argument(
        "--mem_z_threshold",
        type=float,
        default=1.5,
        help="Flag items whose Δ-EMA z-scores above this against the dataset "
        "distribution.",
    )
    group.add_argument(
        "--mem_weight_temp",
        type=float,
        default=0.5,
        help="Softness of the logistic downweight gate "
        "w = floor + (1−floor)·sigmoid((z_thr − z)/temp).",
    )
    group.add_argument(
        "--mem_weight_floor",
        type=float,
        default=0.0,
        help="Minimum loss weight for a fully-flagged item (0 = its low-σ "
        "loss can be suppressed entirely).",
    )
    group.add_argument(
        "--mem_warmup_updates",
        type=int,
        default=100,
        help="No reweighting until this many total per-item measurements have "
        "been folded in (the z-score needs a populated distribution first).",
    )
    group.add_argument(
        "--mem_delta",
        type=float,
        default=1e-3,
        help="log offset δ in Δ = log(mse_base+δ) − log(mse_adapted+δ); "
        "matches loss_gap.py's --delta so online and offline stats are "
        "commensurable.",
    )
    group.add_argument(
        "--mem_snapshot_every",
        type=int,
        default=50,
        help="Record the flagged-item set every N measurements into the "
        "memgap JSON (for flag-churn analysis; 0 disables).",
    )
    group.add_argument(
        "--mem_extra_sigmas",
        type=float,
        nargs="*",
        default=[],
        help="Multi-draw measurement σ grid (e.g. 0.5 0.7). When set, each "
        "measurement step scores every batch item at these σ × mem_extra_noise "
        "antithetic ε draws (mirrors loss_gap.py's statistic; ~3× per-item "
        "counts, ~4× lower variance) instead of the single train-draw pair. "
        "Costs 2·len(grid)·n_noise extra no-grad forwards per step. Plain-LoRA "
        "stacks only — grid forwards reuse the train step's per-step adapter "
        "conditioning, so σ-conditioned state (use_timestep_mask, σ/FEI "
        "routers) would be evaluated at the wrong σ.",
    )
    group.add_argument(
        "--mem_extra_noise",
        type=int,
        default=2,
        help="Noise draws per grid σ in multi-draw measurement (antithetic "
        "±ε pairs, matching the offline probe).",
    )


def _add_palette_loss_arguments(parser: argparse.ArgumentParser) -> None:
    """VAE-calibrated loss
    (`library/training/palette_loss.py`, `docs/anima/experimental/vae_calibrated_loss.md`)."""
    group = parser.add_argument_group("experimental: palette_loss")
    group.add_argument(
        "--palette_loss_weight",
        type=float,
        default=1.0,
        help="[EXPERIMENTAL] Loss weight on the latent's four palette / light directions at "
        "sigma >= 0.5; 1.0 = off, 0.3 is the tested value. "
        "docs/anima/experimental/vae_calibrated_loss.md.",
    )
    group.add_argument(
        "--palette_loss_schedule",
        choices=("constant", "cosine"),
        default="constant",
        help="[EXPERIMENTAL] cosine = --palette_loss_weight rises to 1.0 (the plain loss) over "
        "the run on a half cosine; constant = the same weight throughout.",
    )


def _add_decoder_loss_arguments(parser: argparse.ArgumentParser) -> None:
    """Decoder-feature loss
    (`library/training/decoder_loss.py`, `docs/anima/experimental/decoder_loss.md`)."""
    group = parser.add_argument_group("experimental: decoder_loss")
    group.add_argument(
        "--decoder_loss_weight",
        type=float,
        default=0.0,
        help="[EXPERIMENTAL] Weight of a loss on the VAE decoder's features of the predicted "
        "picture at sigma <= 0.5; 0.0 = off, 1.0 is the tested value. --vae has to be the VAE that "
        "made the latent cache. docs/anima/experimental/decoder_loss.md.",
    )


def _add_functional_loss_arguments(parser: argparse.ArgumentParser) -> None:
    """Functional MSE against inverted embeddings
    (`library/training/forward/inversion_forward.py`)."""
    group = parser.add_argument_group("experimental: functional_loss")
    group.add_argument(
        "--inversion_dir",
        type=str,
        default=None,
        help="Directory containing <stem>_inverted_run{i}.safetensors files. If set, "
        "inversions are loaded alongside each sample for functional-loss supervision.",
    )
    group.add_argument(
        "--functional_loss_weight",
        type=float,
        default=0.0,
        help="Weight for functional MSE loss: MSE between cross_attn output_proj captures "
        "from (t5+postfix) forward and (inversion) forward, summed over functional_loss_blocks. "
        "0 disables (default).",
    )
    group.add_argument(
        "--functional_loss_blocks",
        type=str,
        default="8,12,16,20",
        help="Comma-separated DiT block indices at which to capture cross_attn.output_proj "
        "outputs for functional MSE loss.",
    )
    group.add_argument(
        "--functional_loss_num_runs",
        type=int,
        default=3,
        help="Number of inversion runs expected per image (aggregate_by of make invert). "
        "Each training step samples one run stochastically. Default: 3.",
    )


def add_experimental_arguments(parser: argparse.ArgumentParser) -> None:
    _add_sigma_lowres_arguments(parser)
    _add_cond_diff_loss_arguments(parser)
    _add_vr_loss_arguments(parser)
    _add_mem_reweight_arguments(parser)
    _add_palette_loss_arguments(parser)
    _add_decoder_loss_arguments(parser)
    _add_functional_loss_arguments(parser)
