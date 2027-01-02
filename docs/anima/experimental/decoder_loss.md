# Decoder-feature loss

`decoder_loss_weight` adds a second loss to LoRA training: the picture that the model is heading for
and the training image both go through the VAE decoder, and their features are compared there. Cloth,
hair and woven patterns come out finer. It is off by default, because it makes training longer and has
been tested on one set of artists.

```toml
# configs/base.toml, or a method file
decoder_loss_weight = 1.0
vae = "models/vae/anima_vae_sorry.safetensors"   # the VAE that your latents were cached with
```

```bash
make lora METHOD=lpl_loss                    # configs/methods/lpl_loss.toml: the LoRA recipe with the loss
make lora ARGS="--decoder_loss_weight 1.0"   # the key alone
```

`0.0` is off and `1.0` is the only value tested. `vae` has to be the file that made your latent cache,
since the decoder has to belong to the latents; the cache does not record it, so training cannot check.
The LoRA records `ss_decoder_loss_weight`, loads like any other and needs nothing at inference.

![A tweed coat, without the loss on the left and with it on the right](assets/decoder_loss_tweed.webp)

*"A close-up of the lapel of a grey tweed coat, flecks of coloured yarn in a herringbone weave". Left
without the loss, right with it, the same prompt and seed. Without it the cloth looks knitted; with it
the herringbone is there.*

## Why

The usual loss counts every value of the latent alike. Most of a latent's variance is colour, light
and layout, and fine strokes are a small part of it, so an error in the weave of a cloth hardly shows in
the loss although the eye sees it at once. The VAE decoder turns the same latent into a picture, and
inside it that error is large. Of a close variant's gradient, three quarters went to the fine-stroke
part of the latent, which held 15 to 38 % of the plain error.

The idea is from [LPL (arXiv 2411.04873)](https://arxiv.org/abs/2411.04873), which trains whole models
with it. Here it is a term in a LoRA's training.

## How it works

On training steps at σ ≤ 0.5, about half of them (`library/training/decoder_loss.py`):

1. From the model's prediction, take the clean latent it implies, and cut two 512 px crops.
2. Run each crop and the same crop of the training latent through the frozen decoder, and take the
   features at five depths.
3. Divide both by the spread of the prediction's own features, leave out outliers, and take the
   squared difference.
4. Add its gradient to the usual loss.

Above σ 0.5 the picture is still being laid out, and the loss is left alone there; validation does not
have it either. `masked_loss`, alpha masks and sample weights act on it as on the usual loss. An image
with a side under 512 px is taken whole along that side.

## Results

Blind pairs, the same prompt and seed, LoRAs at matched strength, one reader. 11 artists, 480 images,
8 epochs; latents and decoder of `anima-vae-sorry`; [`palette_loss_weight`](vae_calibrated_loss.md) 0.3,
rising to 1, on both sides.

| | with the loss | without | tie |
|---|--:|--:|--:|
| one seed, close-ups of hair and cloth | **11** | 1 | 0 |
| one seed, whole pictures | 6 | 3 | 3 |
| three seeds merged, close-ups | **8** | 2 | 2 |
| three seeds merged, whole pictures | 6 | 6 | 0 |

- **Texture:** 19 to 3 over the two sets of close-ups. The merged set alone falls just short of
  significance (p 0.055).
- **Faces and composition:** on one seed some faces came out odd with the loss and the framing was off.
  Merging three seeds, the whole pictures were even.
- **Strength of fine detail,** training images redrawn from σ 0.5 and measured against the original:
  0.94 without the loss, 0.99 with it.

These LoRAs were trained with a slower form of the same loss. On 20 crops the shipped form's gradient
has a cosine of 0.9999 or more with that one's from σ 0.05 to 0.5, and a norm within 0.1 %.

More pairs; the three shown are the best of the one-seed set:

![A denim jacket, without the loss on the left and with it on the right](assets/decoder_loss_denim.webp)

*Worn blue denim, "the diagonal weave, faded seams and orange stitching".*

![A straw hat, without the loss on the left and with it on the right](assets/decoder_loss_strawhat.webp)

*"A wide straw hat's brim held by a hand, the plaited straw in fine even rows".*

The layout differs between the two sides: they are two LoRAs drawing the same prompt from the same
noise, not one picture sharpened.

## What it costs

A training step takes about a tenth longer: 1.03 → 1.14 s on an RTX 5070 Ti, over 60 steps of
`make lora`. The decoder is compiled at the first use, which adds about 25 s once.

It needs about 1 GB more VRAM at the peak, 14.2 → 15.3 GB with the settings of `base.toml`. On a 16 GB
card that only just fits, so lower the activation budget with it, as `lpl_loss.toml` does: the peak is then 13.7 GB, for 4 % of
a step.

```toml
activation_memory_budget = 0.45
```

## What to know before using it

- **Pictures may come out darker.** In the merged set 20 of 24 were darker with the loss, by 3.4 in mean
  Lab L. One training a side, so how much is the loss and how much the training run is not known.
- **The artist's other habits may come through more strongly too,** such as speech bubbles where the
  set has many.
- **On the original Qwen-Image VAE, the default of `base.toml`, the gain is not read.** Training runs on
  its latents and the term has about the same size there, 1.1 times; the results above are all on
  `anima-vae-sorry`.
- **Not tested:** other values of the weight, EasyControl, and whether a plain heavier weight on the
  fine-stroke directions does the same without a decoder. Turbo has a loop of its own and does not read
  the key.

## When to try it

- A set whose point is material: cloth, knitwear, lace, hair drawn strand by strand.
- With a [soup](soup.md) of several seeds, where faces and composition held.
- Leave it off for flat-colour sets with little texture, where there is nothing for it to add. That is
  a guess; it was not tested.
