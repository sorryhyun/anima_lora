# Anima docs

Index of the Anima line's docs (`train.py`, `inference.py`, `library/anima/`, `networks/`). Read the linked doc before working on the thing it describes. Shared docs and the other lines: [../README.md](../README.md).

## Methods

Shipped training methods, losses and model assets.

| Doc | Description |
|-----|-------------|
| [methods/svd-down-lora.md](methods/svd-down-lora.md) | SVD-Down LoRA — down-projection seeded from the pretrained weight's own singular vectors instead of random init; default down-init for plain LoRA |
| [methods/hydra-lora.md](methods/hydra-lora.md) | HydraLoRA — MoE multi-head routing (shared-A experts), one cell of the three-axis routing surface in `configs/methods/lora.toml` |
| [methods/timestep_mask.md](methods/timestep_mask.md) | T-LoRA — timestep-dependent rank masking (full rank at noise, rank 1 at clean) |
| [methods/turbo.md](methods/turbo.md) | Turbo (DP-DMD) — diversity-preserved few-step distillation of the CFG=4 teacher into an N-step LoRA student (`make turbo`; published 4-step student on HF) |
| [methods/adaln.md](methods/adaln.md) | AdaLN LoRA — adapting the per-block AdaLN modulation MLPs, and shipping them ComfyUI-compatible |
| [methods/anima-2.9b.md](methods/anima-2.9b.md) | Anima-2.9B — the 40-block community depth expansion; loading, depth-specific LoRAs, regeneration recipes |
| [methods/cjk_vocab_pack.md](methods/cjk_vocab_pack.md) | CJK vocab pack — extra T5-side embedding rows for JA / KO / ZH prompts (text-encoder asset, not a LoRA) |

## Inference

Training-free runtime stacks (acceleration, sampler-boundary corrections, representation edits, the resident server) — indexed in [inference/README.md](inference/README.md). Spectrum, CNS and DAVE, shared with MOSS, are in [../inference/](../inference/README.md).

## Experimental

Wired and runnable, but not part of the default stack — may break or change.

| Doc | Description |
|-----|-------------|
| [experimental/easycontrol.md](experimental/easycontrol.md) | EasyControl — extended self-attn image conditioning; frozen DiT, per-block cond LoRA + scalar gate |
| [experimental/vr_loss.md](experimental/vr_loss.md) | Variance-reduced FM loss — AsymFlow §5.2 control-variate correction at the loss level |
| [experimental/vae_calibrated_loss.md](experimental/vae_calibrated_loss.md) | VAE-calibrated loss — `palette_loss_weight`: a lower loss on the latent's four palette / light directions at σ ≥ 0.5 |
| [experimental/decoder_loss.md](experimental/decoder_loss.md) | Decoder-feature loss — `decoder_loss_weight`: the predicted picture against the training image in the VAE decoder's features at σ ≤ 0.5, for finer cloth and hair |
| [experimental/fp16_training.md](experimental/fp16_training.md) | fp16 LoRA training — `block_dtype = "fp16"`: the frozen blocks in fp16 with fp32 accumulation, its cost and what it changes |
| [experimental/pixel_decoder.md](experimental/pixel_decoder.md) | Pixel decoder — 25M ConvNeXt head on the DiT's last features in place of the VAE: structure, training, phases, the ×2 output in progress |
| [experimental/easycontrol_region.md](experimental/easycontrol_region.md) | EasyControl · Region — paint-to-character inpainting task on the EasyControl stack |
| [experimental/soup.md](experimental/soup.md) | Soup — uncond-init ΔW LoRA soup (`make soup`) |
| [experimental/cjk_ext_vocab_coverage.md](experimental/cjk_ext_vocab_coverage.md) | CJK ext-vocab row coverage — measured reachable/unreachable rows and the symbol block |
| [experimental/anima_cjk_vocab_ext.md](experimental/anima_cjk_vocab_ext.md) | CJK vocab ext rows — how the preview5 / preview51 rows (the base of the shipped jp_v1) are made: per-glyph routing + fold, self-generated canvas, per-band data mix, in-box loss, the run chain, the shared direction × 0.8 |

## Structure

Architecture walkthroughs — how a component is built.

| Doc | Description |
|-----|-------------|
| [structure/anima.md](structure/anima.md) | The Anima model end to end — text conditioning, VAE, DiT block stack, training-step flow |
| [structure/anima-optimizations.md](structure/anima-optimizations.md) | Non-obvious perf/compile decisions and the *why* behind each |
| [structure/lora.md](structure/lora.md) | Plain LoRA inside Anima — the scaffolding every variant stacks on |
| [structure/hydralora.md](structure/hydralora.md) | HydraLoRA — layer-local MoE over LoRA up-heads |
| [structure/timestep-mask.md](structure/timestep-mask.md) | T-LoRA — the one-line timestep→rank masking change |
| [structure/modulation.md](structure/modulation.md) | Pooled-text modulation — max-pooled caption summary into the AdaLN stack |
| [structure/spectrum.md](structure/spectrum.md) | Spectrum — Chebyshev feature forecasting at inference (run-or-predict per step) |
| [structure/turbo.md](structure/turbo.md) | Turbo (DP-DMD) — structural walkthrough of the diversity-preserved distillation |

## Optimizations

Compiler, kernel, hardware setup, and training-time optimizer geometry.

| Doc | Description |
|-----|-------------|
| [optimizations/for_compile.md](optimizations/for_compile.md) | Changes from sd-scripts for torch.compile / dynamo |
| [optimizations/int8.md](optimizations/int8.md) | int8 base — ConvRot int8 GEMMs on the frozen DiT's large linears (`--int8`, opt-in, 1.37x per step) |
| [../moss/optimization/fa2_sm120.md](../moss/optimization/fa2_sm120.md) | FlashAttention build for sm_120 — forward tile and fp16-accumulate backward, shared with MOSS (the `fa2-sm120` stack of `make sync`) |
| [optimizations/channel_scaling.md](optimizations/channel_scaling.md) | Channel Scaling — SmoothQuant-style per-channel LoRA gradient rebalance (on by default, α=0.5) |
| [optimizations/sigma_lowres.md](optimizations/sigma_lowres.md) | σ-demoted training (`--sigma_lowres`) — route each step's latent grid by noise level; stacked 768 router + placement spans (opt-in, ~−14% wall) |
| [optimizations/fa4.md](optimizations/fa4.md) | Flash Attention 4 — why it was evaluated and removed |
| [optimizations/adamw_fused.md](optimizations/adamw_fused.md) | AdamW8bit → fused AdamW — why bitsandbytes was dropped |
| [optimizations/hydra_analysis.md](optimizations/hydra_analysis.md) | HydraLoRA — nsys-driven optimization pass (2026-05-03) |

## Guidelines

User-facing references. The end-to-end guidebooks live in the shared [../guidelines/](../guidelines/).

| Doc | Description |
|-----|-------------|
| [guidelines/training.md](guidelines/training.md) | Training reference — LoRA variants, caption shuffle, masked loss, dataset config |
| [guidelines/inference.md](guidelines/inference.md) | Inference reference — flags, prompt files, LoRA format conversion |
| [guidelines/base-config.md](guidelines/base-config.md) | `configs/base.toml` reference — the bottom layer of the config merge chain |
| [guidelines/difference_between_comfy.md](guidelines/difference_between_comfy.md) | Anima: anima_lora vs ComfyUI implementation differences |

## Proposals

Active design docs for unbuilt work — see [proposal/](proposal/) for the live
list. Closed proposals move to the gitignored `_archive/proposals/` with a
closure note explaining the verdict.
