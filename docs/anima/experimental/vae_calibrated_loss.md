# VAE-calibrated loss

`palette_loss_weight` lowers the flow-matching loss on the few directions of the VAE latent that
hold palette and light, at high noise only, so a LoRA spends less of its gradient on them. LoRA
training has it on by default: it evens out a loss those directions fill, and blind picks read level
with the plain loss.

```toml
# configs/base.toml
palette_loss_weight = 0.3
palette_loss_schedule = "cosine"   # 0.3 at the first step, 1.0 at the last | "constant"
```

```bash
make lora ARGS="--palette_loss_weight 1.0"                # off
make lora ARGS="--palette_loss_schedule constant"         # 0.3 for the whole run
```

`1.0` is off and `0.3` is the only value tested. The weight applies at σ ≥ 0.5 on training steps;
validation loss is unchanged. On `cosine` it rises to 1.0 on a half cosine, so the run ends on the
plain loss; a resumed run goes on from its own step. The LoRA records `ss_palette_loss_weight` and
`ss_palette_loss_schedule` and loads like any other. It costs one small projection a step.

EasyControl turns it off in its own config: the loss is untested on condition training, where a task
can be about colour. `train.py` reads the keys; turbo has its own loop and does not.

## Why

A DiT token is a 2 × 2 patch of the 16-channel latent, 64 values. The principal directions of those
patches over a training corpus split by what they draw:

| directions | variance | what they hold |
|---|--:|---|
| 1 – 4 | 0.78 | colour, light, layout: the token's mean |
| 5 – 16 | 0.16 | faces, shading, where lines stand |
| 17 – 64 | 0.055 | strokes, texture, small glyphs |

The plain loss weighs all 64 values alike, so directions 1 – 4 give about half of a LoRA's gradient.
We split the gradient by direction on three artist sets and measured B, the batch size at which the
part the images agree on equals the noise of one sample. Lower is cleaner.

| directions 1 – 4 | σ < 0.4 | 0.4 – 0.7 | σ ≥ 0.7 |
|---|--:|--:|--:|
| set 1, flat colours | 24 | 103 | 720 |
| set 2, between the two | 69 | 302 | 290 |
| set 3, painterly | 339 | 301 | 584 |

At σ ≥ 0.7 they take 0.74 to 0.86 of the gradient's energy, and the part the images share changes
sign when the images are split another way. On sets 1 and 2 they are much cleaner at low σ, so the
loss is left alone there.

## How it works

With `e` the velocity error of a token and `P` the projection on directions 1 – 4, the loss becomes

```
|e|² − (1 − w) |P e|²      w = the scheduled palette_loss_weight at σ ≥ 0.5, else 1
```

`library/training/palette_loss.py` scales the projected part of `e` by `√w` before the loss squares
it, so masks and sample weights act as before. A positive weight does not move the optimum of the
loss, only which errors a small LoRA fixes first. The directions ship in
`networks/calibration/latent_dirs.safetensors`; they describe the VAE's latents over our corpus, not
a style, and need no recalibration for a new set. `bench/grad_init/probe_latent_dirs.py` measures
both the directions and B.

## Results

At matched LoRA strength. The errors and the pictures below are of the constant 0.3: one 12-artist
soup an arm, 344 images, 8 epochs, three seeds merged. The schedule was read by blind picks only.

**Error on training images.** PSNR of the one-step x̂₀, 0.3 less the plain loss, in dB ± standard
error, 173 images:

| σ | all | 1 – 4 | 5 – 16 | 17 – 64 |
|---|--:|--:|--:|--:|
| < 0.4 | +0.011 ± 0.001 | +0.011 ± 0.002 | +0.011 ± 0.001 | +0.011 ± 0.001 |
| 0.4 – 0.7 | +0.019 ± 0.002 | +0.017 ± 0.003 | +0.023 ± 0.002 | +0.016 ± 0.002 |
| ≥ 0.7 | −0.001 ± 0.010 | −0.011 ± 0.016 | +0.004 ± 0.006 | +0.004 ± 0.002 |

The plain soup is +0.090 dB over the base, so the weight adds about a seventh to that. With 0.3 at
every σ, directions 1 – 4 lost 0.003 dB at σ < 0.4; starting at 0.5 removes that loss.

**Blind picks**, 0.3 : plain : tie:

| | trained | weight at | picks |
|---|---|---|---|
| two artists, two seeds each | 8 epochs | every σ | 14 : 9 : 1 |
| the same | 24 epochs | every σ | 15 : 8 : 1 |
| 12-artist soup | 8 epochs | every σ | 11 : 13 |
| 12-artist soup | 8 epochs | σ ≥ 0.5 | 12 : 10 : 2 |
| **schedule**, caststation, two seeds | 24 epochs | σ ≥ 0.5 | 14 : 9 : 1 |
| **schedule**, sweetonedollar, two seeds | 24 epochs | σ ≥ 0.5 | 11 : 13 |

None of the six clears chance on its own, and the schedule was not compared with the constant weight. The reader's impression with the labels visible was that
the plain loss tended to win close pairs and 0.3 to win clear ones; margins were not recorded.

**Night scenes come out darker.** In the σ ≥ 0.5 set all 12 night pairs are darker with 0.3, by
3.8 ± 0.7 in mean Lab L; the 12 daylight pairs do not differ (+0.6 ± 0.6). The picks on night scenes
were 5 : 5 : 2. There is one trained soup an arm, so how much of this is the weight and how much is
the training run is not known.

### Fireworks

Every pair of this prompt in the blind set, two styles, the same seed across a row.

![Fireworks at night, plain loss on the left and 0.3 on the right](assets/vae_calibrated_loss_fireworks.jpg)

### Sky and clouds

Every pair of the beach prompt. Three of the four have more cloud with 0.3; the prompt asks only for a blue sky.

![Beach under a blue sky, plain loss on the left and 0.3 on the right](assets/vae_calibrated_loss_sky.jpg)

## When to change it

- Turn it off when a set's look is mainly its palette. That case is untested at σ ≥ 0.5; with the
  weight at every σ, the painterly set learnt directions 1 – 4 about a tenth less.
- Turn it off if night scenes come out too dark.
- `constant` is the form the error table was measured on.
