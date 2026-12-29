# Outline loss weight on MOSS

`outline_loss_weight` lowers the flow-matching loss on the four directions of the latent that hold outline
and shading, early in the run, and lets it rise to the plain loss by the end. On by default for t2i since
2026-12-27. In blind picks on two artists' sets it led the plain loss 16 : 2, with 6 ties.

```toml
# a config for scripts/moss/train.py
outline_loss_weight = 0.3
outline_loss_schedule = "cosine"   # 0.3 at the first step, 1.0 at the last | "constant"
```

`1.0` is off, and `0.3` is the only value tested. The weight applies at every σ. `cosine`, the default
schedule, is the one that led; `constant` holds the weight for the run and read level. The run logs the
plain loss as `loss`, so it compares with a run without the weight, and the weighted one as
`loss_weighted`. A sample with a reference latent (i2i) trains on the plain loss whatever the weight; on a set
of such samples alone the run sets the key to 1, says so in the log, and the GUI's i2i form has no field for it. The
LoRA records both keys where the weight applied and loads like any other. It costs one small projection a
step.

It is the MOSS side of Anima's [VAE-calibrated loss](../../anima/experimental/vae_calibrated_loss.md), but the
directions hold something else here.

## What the directions hold

A MOSS token is 128 values. Its principal directions over a training corpus, and how well a linear read of
each group gives a 16 px cell's lightness and colour (R², 14 images):

| directions | variance | lightness | colour | decoded alone |
|---|--:|--:|--:|---|
| 1 – 4 | 0.38 | 0.39 | 0.04 | a grey picture: outlines, soft shading |
| 5 – 16 | 0.31 | 0.50 | 0.60 | flat coloured cells |
| 17 – 32 | 0.13 | 0.10 | 0.01 | |
| 33 – 128 | 0.18 | 0 | 0 | |

On Anima's VAE directions 1 – 4 are the coloured cells (lightness 0.94, colour 0.58), which is why the knob
there is called palette.

At the base weights, directions 1 – 4 take 0.42 and 0.59 of the LoRA gradient's energy on two sets, nearly all of
it at σ ≥ 0.9 (below σ 0.45 their share is 0.03).

## How it works

With `e` the velocity error of a token and `P` the projection on directions 1 – 4, the loss is

```
|e|² − (1 − w) |P e|²      w = 0.3 → 1 on a half cosine over the run
```

`damp_outline` in `library/moss/training/losses.py` scales the projected part of `e` by `√w` before it is
squared, so the edit-region weights act as before. The tone term is left alone. A positive weight does not
move the optimum of the loss, only which errors a small LoRA fixes first. The directions ship in
`library/moss/calibration/outline_dirs.safetensors`; they describe the VAE's latents over our corpus, not a
style.

## Results

LoRAs on blocks 21 – 41, `sigma_mu` −2.0, rank 32, Muon at 5e-5, 700 – 1,280 steps; matched LoRA strength, same
data order and noise. The picks are one person's, blind, against the plain loss:

| weight | sets | weighted : plain : tie |
|---|--:|---|
| 0.3 → 1, cosine | 2 | 16 : 2 : 6 (7 : 1 : 4 and 9 : 1 : 2) |
| 0.3, constant | 4 | 24 : 16 : 8 (from 9 : 1 to 2 : 8 a set) |

One of the two sets under the schedule is the one the constant weight lost 2 : 8.

- One training seed a set, so how far the lead moves between trainings is not known.
- The two schedules were not picked against each other.
- The training losses do not explain the lead: the gaps to the plain run are about 0.005 dB.
- Not read on the plain recipe (`lora.toml`: every block, `sigma_mu` −1.09), on SFT, LoKr / LoHa, or with
  self-distillation, whose teacher term takes the weight too.
- Off on i2i by design: outside the edit the outline is copied from the reference, and a trained
  swap_text or colorize LoRA has little loss left on these directions.
