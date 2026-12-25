# Training Reference

Every training run resolves a method + hardware preset through the config
merge chain (order and override rules: [`base-config.md`](base-config.md)).
Method TOMLs live in `configs/methods/`; the per-variant files in
`configs/gui-methods/` run with `make lora-gui GUI_PRESETS=<variant>`.

```bash
make lora                                      # methods/lora.toml + presets[default]
make lora PRESET=low_vram                      # any preset can be swapped in
make lora-gui GUI_PRESETS=tlora                # one self-contained variant file
make print-config METHOD=lora PRESET=default   # dump the merged config
```

Run `ls configs/gui-methods/` for the live variant list.

Model paths, noise schedule, caching, compile, memory knobs and the dataset
blueprint are covered key by key in [`base-config.md`](base-config.md); this doc
covers method/variant selection and training-specific options.

## LoRA family — the three-axis surface

LoRA / T-LoRA / HydraLoRA share one routing surface:

```toml
use_moe_style    = false | "shared_A"
route_per_layer  = true | false
router_source    = "none" | "input" | "sigma" | "fei"
```

`configs/methods/lora.toml` leaves the routing keys unset (plain LoRA, `down_init =
"weight_svd"`, T-LoRA and REPA off). `use_moe_style = "shared_A"` +
`router_source = "sigma"` is HydraLoRA (`configs/gui-methods/hydralora.toml`);
`router_source = "fei"` on shared-A is FEI-routed Hydra.

Older checkpoints carrying `ss_use_hydra` / `ss_use_fei_router` metadata no
longer load.

### T-LoRA (timestep-dependent rank masking)

High-noise steps train few ranks; low-noise steps train all of them.
Composes with every variant in the family. Off in `configs/methods/lora.toml`
(on in the `tlora` GUI variant). Inference runs full rank unless
`inference.py --lora_timestep_mask` applies the same mask per step, as the T-LoRA
paper does.

```toml
use_timestep_mask = true
min_rank = 1
alpha_rank_scale = 1.0
```

Schedule: `r(t) = floor((1 - t)^alpha_rank_scale * (network_dim - min_rank)) + min_rank`.
See [`../methods/timestep_mask.md`](../methods/timestep_mask.md).

### HydraLoRA / Hydra+FEI

See [`../methods/hydra-lora.md`](../methods/hydra-lora.md). The
`balance_loss_weight` ceiling is ~5e-5 on Anima — above that the Switch loss
saturates.

## Other adapter families

| Family | Config | Train target |
|--------|--------|--------------|
| EasyControl | `easycontrol/easycontrol.toml` | `make easycontrol` |

Deep dives in `docs/anima/methods/` (shipped) and `docs/anima/experimental/`.

## FP32 accumulation

Unconditional. LoRA / Hydra bottleneck matmuls run in fp32 regardless
of autocast; stored parameters stay bf16. `--lora_fp32_accumulation` is ignored.

## Caption shuffle variants

Pre-cached caption permutations, one drawn per batch item per epoch.

```toml
caption_shuffle_variants = 4         # written by make preprocess
use_shuffled_caption_variants = true # picked at train time
cache_text_encoder_outputs = true
```

The shuffle preserves `@artist` tags and section markers (`On the ...`,
`In the ...`); only intra-section tags rotate. Regenerate the cache after
changing tokenizer or padding.

## Masked loss (SAM3)

Exclude regions like text bubbles from the training loss. **Opt-in since v2**:
`masked_loss = false` in `base.toml`, and masks on disk are ignored (one log
line) until you set `masked_loss = true` in the method TOML or pass
`--masked_loss`. Run `make download-model ARGS=sam3` first — SAM3 is not in the first-run
set (gated).

```bash
make mask        # SAM3 (via tempdir) → post_image_dataset/masks/
make mask ARGS=--clean  # rm -rf post_image_dataset/masks/
```

These read `post_image_dataset/resized/` (the output of `make preprocess`).
With `masked_loss = true`, subsets use `post_image_dataset/masks/` if present,
otherwise the legacy `masks/{merged,sam}/` layout. Lettering and balloons are
SAM3 prompts in `configs/sam_mask.yaml`.

## Dataset configuration

The dataset blueprint (`[general]` / `[[datasets]]` in `base.toml`), per-subset
`cache_dir`, method-TOML overrides, and the `[half]` preset's `sample_ratio` are
documented in [`base-config.md`](base-config.md#the-dataset-blueprint-general--datasets).

## Validation

Off by default. Enable it with `validation_split_num` (count) or
`validation_split` (fraction); `use_cmmd = true` selects the paired CMMD² signal.
See [`base-config.md`](base-config.md#loss--validation).

## Multi-GPU

Training is single-GPU. The trainer has no DDP gradient sync (the `--ddp_*`
flags and manual all-reduce were removed). If multi-GPU is re-added: leave the
network out of `accelerator.prepare`, all-reduce the adapter grads once per
`sync_gradients` step, and clip only after that all-reduce.
