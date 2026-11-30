---
name: soup
description: Run or modify the uncond-init soup pipeline (make soup, scripts/soup/, configs/soup/soup.toml) — selection globs, uncond-init reuse and naming, env knobs, sigma_lowres interaction, and constraints. Load before running a soup, changing its knobs, or editing scripts/soup/.
---

# Uncond-init soup pipeline

`make soup` runs the uncond-init soup pipeline (`scripts/soup/`; GUI: Experimental tab →
soup). Recipe from `bench/memorization/report.md`; deep-dive: `docs/anima/experimental/soup.md`.

## What it does

Up to three stages, submitted as one daemon command job (attach-by-default; `--queue` detaches,
`--inline` bypasses the daemon):

1. **Uncond inter-train** (off by default: `no_uncond`, § Knobs) — a short `caption_dropout_rate 1.0` train on a **diluted pool**: `POOL_PATH_PATTERN` (default `*` = whole dataset), diluted by `--sample_ratio`, with the fine-tune set always unioned in. The checkpoint name is deterministic and the checkpoint is **reused if it exists** — one shared uncond init serves every soup drawing the same pool.
2. **Fine-tunes** — 3 seeded fine-tunes on `PATH_PATTERN` starting from that init (or from `down_init` when stage 1 is off).
3. **Soup** — exact ΔW average, SVD-truncated back to `network_dim` → `anima_soup_<slug>.safetensors` + snapshot (slug derived from the pattern or `NAME`).

## Ingredient check

`python -m scripts.soup.dw_cos a.safetensors b.safetensors [c ...]` (CPU, plain-LoRA
files) prints each ingredient's ΔW energy share and the pairwise ΔW cos. Run it before a
manual `scripts.soup.build`: the shares should be roughly even. A low cos alone is not a
gate — a MOSS 3-seed soup at cos ~0.17 kept the style, while an LR-diverse soup with one
ingredient at ~82 % of the energy washed out (`finished/moss_lora/done/soup.md` in the private
research checkout).

## Selection

`make soup PATH_PATTERN="<glob>"`, or the `TARGET=<dir>` shorthand ⇒
`PATH_PATTERN="<dir>/*" NAME=<dir>`. **Selection is an fnmatch `path_pattern`, not an
artist dir** (`|` = alternatives) — a soup can span any glob slice.

## Knobs

env: `NAME`, `POOL_PATH_PATTERN`, `UNCOND_RATIO`, `UNCOND_EPOCHS`, `UNCOND_INIT`,
`NUM_SOUP`, `RANK`, `ARTISTS_SHARD`, `CUSTOM`, plus `LR_POOL`/`LR_INTERVAL` for opt-in
per-ingredient LR diversity. By default ingredients vary by **seed only**; the soup is a
uniform average with **no greedy-selection gate**, so a bad LR draw is averaged in, not
dropped.

`NO_UNCOND=1` / `[soup] no_uncond = true` (the `soup.toml` default; `false` restores Phase 1) skips Phase 1 — ingredients init from
`down_init` (`weight_svd` [+ top-level `svd_slice`]); **required** for `svd_slice != 0`
(the uncond `--network_weights` warm-start would overwrite the slice; the pipeline
refuses). All ingredients of one soup share one slice; the slug gets
`_nouncond[_k<slice>]`.

`ARGS` reaches the fine-tunes — **except `--sigma_lowres*`**, a whole-pipeline routing
knob that is also replayed onto the uncond run and folded into its name as an
`_sl<digest>` tag, so a σ-demoted soup can't silently reuse a natively-trained init (and
vice versa). Names are unchanged when σ-demote is off.

## Config

Ingredients train `--method soup` → `configs/soup/soup.toml`, a dedicated plain-LoRA
stack. Its `[soup]` table holds the pipeline knob defaults (incl. `pool_path_pattern`)
and is stripped from the train.py merge.

## Constraints

- Plain-LoRA checkpoints only — Hydra (and any non-plain-LoRA key shape) refused.
- Quality win + seed-lottery insurance, **NOT a memorization fix**.
