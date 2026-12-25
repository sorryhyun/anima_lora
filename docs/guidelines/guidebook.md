# Anima LoRA Guidebook

A complete guide to the Anima LoRA training/inference pipeline: install → dataset → preprocessing → training → inference → ComfyUI deployment. It assumes Windows and the GUI; every terminal command is collected in [Appendix A](#appendix-a-cli-reference). For WSL, Linux, and training optimization, see the other docs.

---

## Table of Contents

1. [System Requirements](#1-system-requirements)
2. [Installation](#2-installation)
3. [Hugging Face Sign-in and Model Download](#3-hugging-face-sign-in-and-model-download)
4. [Dataset Preparation](#4-dataset-preparation)
5. [Preprocessing](#5-preprocessing)
6. [Using the GUI](#6-using-the-gui)
7. [Training](#7-training)
8. [Adapter Variant Selection Guide](#8-adapter-variant-selection-guide)
9. [Inference](#9-inference)
10. [Deploying to ComfyUI](#10-deploying-to-comfyui)
11. [Updating](#11-updating)

- [Appendix A. CLI Reference](#appendix-a-cli-reference)
- [Appendix B. Manual Install (uv · git)](#appendix-b-manual-install-uv--git)
- [Appendix C. Manual CUDA Install](#appendix-c-manual-cuda-install)
- [Appendix D. Other Settings](#appendix-d-other-settings)

---

## 1. System Requirements

> Moved to the shared [installation guide](../installation/README.md#1-system-requirements).

---

## 2. Installation

> Moved to the shared [installation guide](../installation/README.md#2-installation).

> **New feature:** Try caption with Japanese text in the image — e.g. `1girl, solo, speech bubble. Japanese text reads as "何言ってるの?".` ([§4.1](#41-caption-writing-tips))
>
> **v2.0.0** — Anima with the [CJK vocab pack](../anima/methods/cjk_vocab_pack.md): it renders Japanese text natively, and you can train LoRAs on it. The pack is on by default and installed with the models in §3; English prompts are unchanged.

Once installed, continue in the GUI with §3 → §4 → §5.

---

## 3. Hugging Face Sign-in and Model Download

### 3.1 Sign in

> Moved to the shared [installation guide](../installation/README.md#3-hugging-face-sign-in).

### 3.2 Download models

The Models dialog in the GUI lists every weight grouped into packs; Download the first-run set fetches everything a first training run needs with one button.

| File | Path |
|---|---|
| Anima DiT (the diffusion model itself) | `models/diffusion_models/anima-base-v1.0.safetensors` |
| Qwen3 0.6B text encoder | `models/text_encoders/qwen_3_06b_base.safetensors` |
| QwenImage VAE | `models/vae/qwen_image_vae.safetensors` |
| CJK vocab pack (Japanese / Korean / Chinese captions and prompts; on by default) | `models/vocab_packs/anima_cjk_vocab_pack_jp_v2.{safetensors,json}` |

The set also pulls the PE vision encoders, the Anima Tagger checkpoint and the Danbooru tag DB, which preprocessing uses. The vocab pack is enabled by default since v2 (`vocab_pack` in `configs/base.toml`; set it to `""` to turn it off — English captions are identical either way).

SAM3 and the OCR models are on the Curation tab. Preprocessing uses both: SAM3 finds the characters for position clauses, OCR reads the text in images. The OCR reader and the tagger's backbone download by themselves on the first preprocessing run (~3.6 GB together); SAM3 (~3.4 GB) needs approval first, and without it preprocessing skips only the position clauses. SAM3 also makes the masks for the optional masked-loss feature ([§7.4](#74-masked-loss-excluding-text-bubbles)), which is off by default.

> SAM3 is a gated model. Go to <https://huggingface.co/facebook/sam3>, click Request access, and wait for approval (minutes to days); until then the SAM3 download fails with a 403. Nothing in the first-run set is gated, so you can train while waiting for SAM3 approval.
>
> If downloads keep breaking, fetch them individually with the targets in [Appendix A](#appendix-a-cli-reference).

---

## 4. Dataset Preparation

The structure is image + same-name `.txt` caption sidecar. Put originals in `image_dataset/` (subfolders are free).

```
image_dataset/
├─ 00001.png
├─ 00001.txt
├─ 00002.jpg
├─ 00002.txt
└─ subfolder/
   ├─ 00010.webp
   └─ 00010.txt
```

### 4.1 Caption Writing Tips

Following Anima's official guidelines, tag order is always `[meta] [character] [series] [artist] [general]`.

```
absurdres, safe, 1girl, chitanda eru, hyouka, @channel (caststation), full body, serafuku, She is saying hi.
```

- Omit quality tags such as `absurdres`, `highres`, and `masterpiece`, or keep them to a minimum. (Once the officially released mod guidance is available, you can skip them entirely.)
- Don't want to caption by hand? Open the anime_tools panel (the **anime_tools** tab) and run Autotag — the built-in Anima Tagger fills captions in the correct order ([§6.3](#63-curation-the-anime_tools-panel)). Treat the result as a starting point: review the tags, especially character/series/artist names, before training.
- Want Japanese text drawn in the image? Keep the tags in English and put the text in double quotes inside an English clause: `1girl, solo, speech bubble. Japanese text reads as "はい".` LoRA captions use the same form, so a LoRA can learn to render that text. Write Japanese as text to draw, not as tags (`猫耳` → `cat ears`). Details: [CJK vocab pack](../anima/methods/cjk_vocab_pack.md#intended-use).

---

## 5. Preprocessing

Everything training reads is prepared in advance: images are resized, captions completed, and the VAE latents and text embeddings cached. The GUI's Preprocess tab runs every step with one button.

| Step | What it does | Output |
|---|---|---|
| Resize | Resizes to the pixel alignment the VAE requires, assigns each image a fixed token bucket, and excludes images that are too small (default: below 0.25 MP) | `post_image_dataset/resized/` |
| Caption steps | Tags images that have no caption, adds position clauses to captions with several characters (`On the left, <tags>.`, SAM3), and quotes the text read in each image (OCR) | `post_image_dataset/resized/*.txt`, `post_image_dataset/ocr/` |
| VAE latent caching | Runs the VAE once and saves the result — the VAE is never loaded onto the GPU during training | `post_image_dataset/lora/{stem}_{WxH}_anima.npz` |
| Text embedding caching | Pre-computes Qwen3 0.6B + LLM adapter outputs (including comma-shuffled caption variants) | `post_image_dataset/lora/{stem}_anima_te.safetensors` |

Caption steps never change the captions in `image_dataset/`. Each has a checkbox in the Preprocess tab and a key in `configs/preprocess.toml` (`caption_autotag`, `caption_position_clauses`, `caption_ocr`). A step whose model cannot be downloaded is skipped and listed at the end of the log. A re-run gives position clauses and OCR only the images and captions that are new or have changed. If your images have no text, turning OCR off saves the first pass.

PE vision feature caching (`{stem}_anima_pe.safetensors`) is an optional step needed only for CMMD validation.

> ⚠️ Caches are reused and never automatically deleted.
> Re-running preprocessing never overwrites or deletes existing `.npz` / `_te.safetensors` / `_pe.safetensors` files — only missing entries are processed. That makes re-runs very fast and safe to interrupt.
>
> - Added images → just run it again.
> - Edited captions → edit the file in `post_image_dataset/resized/` (or delete it after editing the one in `image_dataset/`), then run it again. The text cache re-encodes captions newer than their cache. Position clauses and quoted text you wrote or edited yourself are kept.
> - To rebuild every caption → `make preprocess-te`. Quoted text you edited is read again; the previous caption stays in the `.history.txt` beside it.
> - Changed tokenizer or resize options → a plain re-run will not pick the change up. Delete the cache directory (`post_image_dataset/lora/`) manually, then re-run. For the text cache alone, `make preprocess-te ARGS="--only te"` re-encodes everything.

---

## 6. Using the GUI

Edit configs, preprocess, start/monitor training, and merge LoRA — all in one window.

- Training Config: pick a variant from the dropdown (recommended: `tlora`) and your card in the Hardware dropdown (Default 16GB+ / Low VRAM 8GB), edit the training keys, then start training. Data scope (`sample_ratio`, `artists_shard`) is a plain form field in the Basic section.
- Preprocess: resize, caption steps, and VAE + text embedding caching in one shot.
- Curation — captions, Autotag, masks, Grouping, excluding images — happens in the anime_tools panel, opened from the Preprocess tab ([§6.3](#63-curation-the-anime_tools-panel)).
- Merge: bake a trained LoRA into the base DiT to produce a standalone ComfyUI checkpoint (base LoRA / T-LoRA only).

The GUI reads `configs/gui-methods/<variant>.toml` (one clean file per variant) and calls `train.py` internally, so any GUI setup is reproducible from the CLI ([Appendix A](#appendix-a-cli-reference)).

### 6.1 Form Editing and Save Behavior

Training/preprocess subprocesses re-read the variant TOML from disk, so edits you don't save never reach training. The GUI handles this two ways:

- Change detection: editing any field (or the `+ Extra args` box) turns the `Save` button orange and marks it `Save *` — the signal that the screen and the disk differ.
- Auto-save: if you forget and press `Train` / `Preprocess` anyway, the current form values are written to the variant file first, then the subprocess starts. (`Test` infers from the last checkpoint, so it is not auto-saved.)

> To discard edits, switch to another variant and back — the file is reloaded from disk.

### 6.2 Stopping Training and Closing the GUI

Training does not run inside the GUI window — pressing `Train` hands the job to a background training daemon that runs `train.py` as a detached process.

- `Stop` cancels the current job only. The daemon stays up and moves on to the next queued job.
- Closing the GUI does not stop training. Reopen it and it automatically re-attaches to the running job (`Re-attached to running job …`), with the progress bar and logs resuming live.
- Exceptions: `Test` and `Preprocess` run as in-window subprocesses, so closing the GUI cancels them.
- To shut training down completely and release the GPU, use the CLI's `make daemon-terminate` ([Appendix A](#appendix-a-cli-reference)).

### 6.3 Curation: the anime_tools panel

Preprocessing already tags uncaptioned images and adds position clauses and image text. To edit captions by hand, re-tag captioned images, draw masks, group or exclude images, use the anime_tools panel in the GUI's **anime_tools** tab. The panel starts the first time you open the tab and stops when you close the GUI. If it fails to start, switch to another tab and back to retry.

The panel never edits the images in `image_dataset/`. It works in its own `workspace/` folder and publishes only its decisions:

1. Curate in the panel.
2. Run **Export** in the panel. The GUI sets Export to *sidecars only*: captions go to `post_image_dataset/resized/`, masks to `post_image_dataset/masks/`, and the revised master caption back next to the image in `image_dataset/`. No images are copied.
3. Run preprocessing in the Preprocess tab. Resize skips the images you excluded, and the text cache re-encodes every caption that is newer than its cache.

The Preprocess tab's status line says when the panel has edits newer than its last Export.

**Resize preview** (Preprocess tab) lists each source image with the bucket and tier it lands in under the current resize settings, and draws the crop on the selected image.

---

## 7. Training

The config merge order is `configs/base.toml → configs/presets.toml[<preset>] → configs/methods/<method>.toml → CLI args`, and method settings win over preset settings.

Start with the `tlora` variant (T-LoRA; see [§8](#8-adapter-variant-selection-guide)): in the GUI, pick `tlora` in the variant dropdown plus your Hardware preset.

### 7.1 Commonly Adjusted Settings (LoRA defaults)

| Parameter | Default | Description |
|---|---|---|
| `network_dim` | `32` | LoRA rank. Higher = more expressive, more parameters |
| `network_alpha` | `128` (methods, gui-methods LoRA) / `32` (gui-methods T-LoRA, Hydra) | LoRA scale |
| `learning_rate` | `5e-5` (methods, gui-methods LoRA / T-LoRA) / `2e-5` (gui-methods Hydra) | Learning rate. The two LoRA files pair it with a constant schedule, gradient accumulation 2 and the median clip, kept per σ band (`clip_mode`, `clip_per_micro`, `clip_sigma_bands`). Hydra can go lower |
| `max_train_epochs` | `8` (methods, gui-methods LoRA) / `4` (other gui-methods) | Smaller dataset → more epochs |
| `save_every_n_epochs` | `2` (gui-methods) / `8` (methods) | Cumulative adapter-weight save interval |
| `checkpointing_epochs` | `2` (gui-methods) / `8` (methods) | Resume-state save interval (single file, overwritten) |
| `caption_dropout_rate` | `0.1` | Replaces some captions with an empty string (helps CFG) |
| `use_shuffled_caption_variants` | `true` | Use comma-shuffled caption variants |

Variant toggles (`use_timestep_mask`, `use_moe_style`, `router_source`, …) are already set in each variant file.

### 7.2 Auto-Resume (checkpointing_epochs)

If training is interrupted (power loss, OOM, closed window), it resumes from the last saved point. It is on by default: press `Train` again, and `auto-resuming from checkpoint at step N` in the log confirms it worked.

This is a different job from `save_every_n_epochs`:

| Key | What it saves | Cumulative? | Purpose |
|---|---|---|---|
| `save_every_n_epochs` | Adapter weights (`anima_lora-000004.safetensors`, …) | Cumulative (cap with `save_last_n_epochs`) | Run inference on intermediate results, compare overfitting points |
| `checkpointing_epochs` | Full resume state (optimizer / scheduler / RNG / weights) | Overwrites a single file (disk doesn't grow) | Continue after an interruption |

- When training finishes normally the resume files are deleted automatically, leaving only the final output.
- If you changed the dataset or core settings (rank, LR, epoch count, …), don't resume from the old state: delete `output/ckpt/<output_name>-checkpoint-state/` manually and start fresh.

### 7.3 Outputs

- Trained weights: `output/ckpt/<output_name>.safetensors` (named per variant — `anima`, `anima_tlora`, `anima_hydra`, `anima_postfix`, …)
- Intermediate checkpoints: `output/ckpt/` (with a `.snapshot.toml` sidecar, plus a `_moe` companion file for Hydra)
- Validation samples: `output/ckpt/sample/` · inference images: `output/tests/`

### 7.4 Masked Loss (Excluding Text Bubbles)

For manga/comic-style data, excluding speech bubbles and text regions from the loss gives cleaner results. This is optional and off by default:

1. Download SAM3 ([§3.2](#32-download-models)) and generate masks with `make mask` ([Appendix A](#appendix-a-cli-reference)). The PNGs are black-and-white: white (255) = trained on, black (0) = excluded.
2. Turn on `masked_loss` in the training config (`--masked_loss` from the CLI). Without it, masks on disk are ignored.

Images without a mask are trained on in full. Mask lookup details are in [`training.md`](../anima/guidelines/training.md#masked-loss-sam3).

---

## 8. Adapter Variant Selection Guide

> **🌟 Recommended**: if this is your first run or an ordinary character/style LoRA, start with `tlora` (T-LoRA).

| Variant | GUI variant name | When to use |
|---|---|---|
| T-LoRA ⭐ | `tlora` | Recommended. SVD-Down LoRA stacked with per-timestep rank masking (T-LoRA). Produces `anima_tlora.safetensors` |
| Plain LoRA | `lora` | Simplest baseline, for comparison runs |
| HydraLoRA | `hydralora` | MoE multi-head routing, many concepts in one adapter |

For 8–12 GB VRAM, don't switch variants — pick Low VRAM in the Hardware dropdown instead (`PRESET=low_vram` from the CLI). The current list of variants is whatever is in `configs/gui-methods/`.

> Compatibility notes
> - Adapter variants such as HydraLoRA require `cache_llm_adapter_outputs = true` (on by default).
> - `tlora` can be baked into the base DiT with `make merge` to produce a standalone ComfyUI checkpoint.

For per-variant options see [`docs/anima/guidelines/training.md`](../anima/guidelines/training.md) and the individual documents under `docs/anima/methods/`.

---

## 9. Inference

To sample from the adapter you just trained, press Test in the GUI — it automatically picks the most recent checkpoint in `output/ckpt/` and writes results to `output/tests/`. For batch generation and fine-grained flag control the CLI is easier ([Appendix A](#appendix-a-cli-reference)).

Commonly used options:

| Option | Description |
|---|---|
| `--lora_weight` | Path to the trained adapter (multiple allowed) |
| `--lora_multiplier` | Adapter strength (0.0–1.5) |
| `--image_size H W` | Output resolution (e.g. `1024 1024`, `1024 1536`) |
| `--infer_steps` | Denoising steps (typically 20–50) |
| `--guidance_scale` | CFG strength (3.0–5.0 recommended) |
| `--sampler` | `er_sde`, `euler`, `lcm` |
| `--seed` | Seed for reproducibility |
| `--spectrum` | Enable Spectrum acceleration |
| `--pgraft` | P-GRAFT (LoRA cutoff late in denoising) — the base model handles late detail |

The full option list is in [`docs/anima/guidelines/inference.md`](../anima/guidelines/inference.md).

---

## 10. Deploying to ComfyUI

ComfyUI core supports the Anima base DiT natively (load it with `UNETLoader` / `CLIPLoader`). Deployment differs by adapter type.

### 10.1 Classic LoRA / T-LoRA

Copy the `.safetensors` from `output/ckpt/` into `ComfyUI/models/loras/` and use ComfyUI's stock LoraLoader node.

For a cleaner standalone checkpoint, bake it into the base DiT from the GUI's Merge tab (or `make merge`, [Appendix A](#appendix-a-cli-reference)). The resulting `*_merged.safetensors` loads as a standalone model in `UNETLoader`.

### 10.2 HydraLoRA / Postfix

These carry routing and token insertion rather than a plain weight delta, so the stock LoraLoader cannot load them — they need dedicated nodes:

- Anima Adapter Loader — <https://github.com/sorryhyun/ComfyUI-Anima_lora-Adapter> (unified LoRA / Hydra / postfix handling)
- Spectrum KSampler / Mod Guidance / DCW nodes — <https://github.com/sorryhyun/ComfyUI-Spectrum-KSampler>

---

## 11. Updating

> Moved to the shared [installation guide](../installation/README.md#4-updating).

---

## Appendix A. CLI Reference

Everything the GUI does is also available from the CLI. `make <target>` and `python tasks.py <target>` are equivalent, and since the one-line install does not install `make`, use `python tasks.py` if `make` is missing (or `winget install ezwinports.make`).

> Getting `ModuleNotFoundError`? Prefix commands with `uv run` or activate the venv — see [manual installation](../installation/manual.md#1-install-from-a-clone-uv--git).

Model download

```bash
hf auth login                        # Same token cache as the GUI sign-in
make download-models                 # First-run set: DiT + text encoder + VAE + PE-Spatial + CJK vocab pack + tagger + tag DB
make download-model                  # What is installed and what is missing, grouped by pack (offline, no network)
make download-model ARGS=anima       # Retry pieces individually if a download breaks
make download-model ARGS=sam3        # Position clauses and masks — run this once SAM3 access is approved
make download-model ARGS=ocr         # Anything else, by pack (anima pe cjk tagger tags masking ocr grouping) or catalog id
```

Preprocessing

```bash
make preprocess                              # Every step: resize, captions, caches (a missing model skips its own step)
make preprocess ARGS="--only vae,te"         # Only these steps
make preprocess ARGS="--skip ocr,position"   # Everything but these
make preprocess ARGS="--only pe --encoder pe"  # (Optional) PE vision features — CMMD validation only
make preprocess-te                           # Rebuild all captions and re-encode every text embedding
make preprocess-te ARGS="--only te"          # Re-encode the text embeddings, captions untouched
make mask                                    # Generate masks for masked loss (SAM3)
make mask ARGS=--clean                       # Delete post_image_dataset/masks/
python -m anime_tools.tagger.cli.autotag --image <path>   # Print the predicted caption for one image
make curate-group                            # Group similar images → workspace/groups/groups.json
```

Training

```bash
make lora-gui GUI_PRESETS=tlora                  # Recommended combo (same per-variant files as the GUI)
PRESET=low_vram make lora-gui GUI_PRESETS=tlora  # 8–12 GB VRAM
make lora-gui GUI_PRESETS=lora                   # Plain LoRA
make lora-gui GUI_PRESETS=hydralora              # MoE multi-head

make lora                                        # Method config (configs/methods/lora.toml)
PRESET=half make lora                            # Half the dataset, for quick experiments

make lora ARGS="--network_dim 32 --max_train_epochs 24"   # Override any key
make daemon-terminate                            # Kill the running job + stop the daemon (frees the GPU)
```

Inference

```bash
make test                        # Plain LoRA / T-LoRA
make test SPECTRUM=1             # Spectrum acceleration
make test MOD=1                  # Modulation guidance (composes with SPECTRUM=1)
make test NOLORA=1               # Base DiT only
make test HYDRA=1                # HydraLoRA (router-live)
make test MERGED=1               # Inference with a baked standalone DiT
```

Manual inference:

```bash
python inference.py \
    --dit models/diffusion_models/anima-base-v1.0.safetensors \
    --text_encoder models/text_encoders/qwen_3_06b_base.safetensors \
    --vae models/vae/qwen_image_vae.safetensors \
    --lora_weight output/ckpt/anima_lora.safetensors \
    --lora_multiplier 1.0 \
    --prompt "masterpiece, best quality, an anime girl in a sunlit forest" \
    --negative_prompt "worst quality, low quality, blurry" \
    --image_size 1024 1024 \
    --infer_steps 30 \
    --guidance_scale 4.0 \
    --sampler er_sde \
    --flow_shift 1.0 \
    --seed 42 \
    --save_path output/tests
```

Merge · GUI · update

```bash
make merge ADAPTER_DIR=output/ckpt                 # Bake the latest weights into the base DiT
make merge ADAPTER_DIR=output/ckpt MULTIPLIER=0.8  # Adjust strength
make gui                                           # Launch the GUI
make gui-shortcut                                  # Create a Windows desktop shortcut
make update                                        # = python tasks.py update
```

`make help` lists every target.

---

## Appendix B. Manual Install (uv · git)

> Moved to the shared [manual installation guide](../installation/manual.md#1-install-from-a-clone-uv--git).

---

## Appendix C. Manual CUDA Install

> Moved to the shared [manual installation guide](../installation/manual.md#2-manual-cuda-install).

---

## Appendix D. Other Settings

### `num_repeats`

A kohya-ss style option in `configs/base.toml`'s `[[datasets.subsets]]`: how many times each image is used per epoch.

- Leave it at `1`. With all images in one folder, raising it has the same effect as raising `max_train_epochs`, and every preset and method config assumes `num_repeats = 1`.
- It only makes sense as a balancing tool when a run has multiple subsets (folders) with very different image counts (e.g. Character A with 1000 images + B with 50: set only the B subset to `num_repeats = 20`).
- It's a dataset setting, so it is not exposed in the GUI or method files. If you really need it, edit `configs/base.toml` (or the TOML given via `--dataset_config`) directly.

---

## Further Reading

- [`docs/anima/guidelines/base-config.md`](../anima/guidelines/base-config.md) — per-key reference for `base.toml` (model paths, noise schedule, caching, compile, memory knobs, dataset blueprint)
- [`docs/anima/guidelines/training.md`](../anima/guidelines/training.md) — adapter variants, caption shuffling, masked loss, dataset config details
- [`docs/anima/guidelines/inference.md`](../anima/guidelines/inference.md) — inference workflow, flags, Spectrum, prompt file format
- [`docs/anima/guidelines/difference_between_comfy.md`](../anima/guidelines/difference_between_comfy.md) — anima_lora ↔ ComfyUI core implementation differences
- [`docs/anima/methods/timestep_mask.md`](../anima/methods/timestep_mask.md) — T-LoRA timestep mask
- [`docs/anima/methods/svd-down-lora.md`](../anima/methods/svd-down-lora.md) — SVD-Down LoRA (weight-seeded down-projection init)
- [`docs/inference/spectrum.md`](../inference/spectrum.md) — how Spectrum acceleration works and its options
- [`docs/anima/inference/mod-guidance.md`](../anima/inference/mod-guidance.md) — modulation guidance
- [`docs/anima/methods/hydra-lora.md`](../anima/methods/hydra-lora.md) — HydraLoRA multi-head routing

Questions and bug reports are welcome on GitHub Issues. Happy training!
