# Documentation

Index of the `docs/` tree. Each model line has its own folder; docs that apply to more
than one line sit at this level. Read the linked doc before working on the thing it
describes.

## Lines

| Folder | Line |
|--------|------|
| [moss/](moss/README.md) | MOSS-Image (primary) — setup, GUI, CLI, defaults; i2i, proposals, the model walkthrough ([moss/structure.md](moss/structure.md)) |
| [anima/](anima/README.md) | Anima (experimental) — methods, inference stacks, experimental methods, structure walkthroughs, optimizations, proposals |

Qwen-Image-2.1 has no docs folder; its reference is `library/qwen21/CLAUDE.md`.

## MOSS-Image

| Doc | Description |
|-----|-------------|
| [moss/README.md](moss/README.md) | MOSS-Image LoRA — setup, GUI, CLI, defaults and what to expect |
| [moss/structure.md](moss/structure.md) | The MOSS-Image model end to end — Qwen3.5 text pass, FLUX.2 latent boundary, single-stream DiT, training step and sampler |
| [moss/methods/i2i.md](moss/methods/i2i.md) | i2i — tasks, reference flags, status (design and probes from private experiments) |
| [moss/methods/tone_loss.md](moss/methods/tone_loss.md) | i2i tone term — keeps the input's brightness and colour outside the edit (`--tone_weight`), sanitize v3 |
| [moss/methods/clause_hw.md](moss/methods/clause_hw.md) | clause_hw — position-clause tokens on RoPE h / w in training, on in the t2i recipe |
| [moss/experimental/self_distill.md](moss/experimental/self_distill.md) | Self-distilled LoRA (experimental) — flow loss plus an EMA teacher with the image in the TE at σ ≥ 0.9; steadier on general and multi-character prompts |
| [moss/experimental/outline_loss.md](moss/experimental/outline_loss.md) | Outline loss weight (experimental) — a lower loss weight on the latent's outline and shading directions, rising to 1 over the run (`--outline_loss_weight`) |
| [moss/optimization/int8.md](moss/optimization/int8.md) | int8 base — GPTQ file, speed, VRAM, accuracy |
| [moss/optimization/fa2_sm120.md](moss/optimization/fa2_sm120.md) | FlashAttention build for sm_120 — 128×32 forward tile, fp16-accumulate backward, selection, numbers (both lines) |
| [moss/optimization/training_step.md](moss/optimization/training_step.md) | What makes the training step fast — int8 ConvRot both ways, `wq_t` streaming, FA2 in the budget's knapsack, batched Muon, EMA on the card |
| [moss/methods/fp32_stream.md](moss/methods/fp32_stream.md) | fp32 residual stream — fp32 around the block GEMMs: why, cost, what it changes |
| [moss/proposal/](moss/proposal/) | Active MOSS design docs |
| [proposal/](proposal/) | Design docs shared across lines (e.g. the OCR reader's line breaks) |

## Shared

| Doc | Description |
|-----|-------------|
| [installation/README.md](installation/README.md) | Installation — requirements, the one-line installer, Hugging Face sign-in, updating, manual install and CUDA; also [설치](installation/설치.md), [インストール](installation/インストール.md), [安装](installation/安装.md) |
| [installation/rocm.md](installation/rocm.md) | Windows ROCm — the AMD Radeon install path |
| [guidelines/guidebook.md](guidelines/guidebook.md) | Anima comprehensive guide (English); also [가이드북](guidelines/가이드북.md), [ガイドブック](guidelines/ガイドブック.md), [指南书](guidelines/指南书.md) |
| [guidelines/moss-guidebook.md](guidelines/moss-guidebook.md) | MOSS-Image GUI guidebook (English); also [가이드북](guidelines/moss-가이드북.md), [ガイドブック](guidelines/moss-ガイドブック.md), [指南书](guidelines/moss-指南书.md) |
| [inference/README.md](inference/README.md) | Sampler methods on both lines, each with a MOSS-Image section — [Spectrum](inference/spectrum.md) (feature forecasting), [CNS](inference/cns.md) (colored-noise ER-SDE, the MOSS γ files), [DAVE](inference/dave.md) (same-prompt seed variety) |

Curation docs — Anima Tagger, position captions, multiview audit, grouping,
masking — live with their code in the sibling
[`anime_tools`](https://github.com/sorryhyun/anime_tools) repo, under
[`docs/`](https://github.com/sorryhyun/anime_tools/tree/main/docs)
(`../anime_tools/docs/`).
