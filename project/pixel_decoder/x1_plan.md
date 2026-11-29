# ×1 output — plan (opened 2026-11-26)

The ×1 head over a wider decode range, σ 0.75 – 0. One of the line's two open tracks (the other:
`rgba_plan.md`). What was found on ×1: `README.md`, Findings, "×1 training" and "What the head
loses". Records: [reports/x1_recipe_2026_11_22.md](reports/x1_recipe_2026_11_22.md),
[reports/x1_fit_2026_11_24.md](reports/x1_fit_2026_11_24.md).

## Goal

### Facts

- The user (2026-11-29): the range's other purpose is a gradient at cjk_rl's σ 0.75 → 0.5
  step (the loss read on that step's own page).

- The user (2026-11-26): "당분간은 rgba가 crisp하게 혹은 x1이 좀 더 넓은 0.75 - 0 범위를 커버하도록
  학습하는 데 집중하려고 해".
- What the files on the Hub cover (`configs/pixel_head/base_x1.toml`,
  `points = "0.0577-0.1364:real 0.5:adapter"`): the base `x1dll_1123_0821` and the sharp
  `x1dgan512_1123_1214` were trained at σ 0.0577 – 0.1364 on the base DiT against the original
  image, and at σ 0.5 with the turbo LoRA against VAE(x̂0). The RGBA preview has the base points
  only.
- The last σ of shift-3 Euler at N steps is 3 / (N + 2): 0.75 at 2 steps, 0.6 at 3, 0.5 at 4,
  0.25 at 10, 0.1364 / 0.1 / 0.0577 at 20 / 28 / 50, 0.029 at 100.
- The head takes no σ input: it reads f (after the final layer's LayerNorm + adaLN) and x_t's
  patch.

### Not set yet (the user's)

- What is decoded above σ 0.14: the last step of a 2 – 10-step sampler (with the turbo LoRA, on
  the base DiT, or both), or a preview in the middle of sampling. This sets the DiT at those
  points (`:adapter` or not) and their target (`:real`, or VAE(x̂0) as on the turbo point).
- Whether the wide head replaces the base file or sits beside it.

## What the records say about the range

### Facts

- Below the range, on the base DiT (`x1sig_1124_1250` / `x1sig_1124_1252`, 3 images, the mean of 2
  noise draws, dB against the original; VAE(x̂0) / `x1dll`):

  | σ | 9482149 `win2` | 12692758 `win0` | 6378235, whole image |
  |---|---|---|---|
  | 0 | 27.24 / 22.93 | 34.99 / 30.43 | 37.59 / 32.22 |
  | 0.01 | 26.94 / 24.79 | 34.83 / 31.96 | 37.13 / 33.69 |
  | 0.03 | 26.01 / 25.30 | 33.58 / 32.41 | 36.28 / 35.14 |
  | 0.0577 | 24.96 / 24.94 | 31.75 / 31.45 | 35.20 / 35.04 |
  | 0.1364 | 22.96 / 23.54 | 28.63 / 28.79 | 32.76 / 32.97 |

- A trained range of σ 0.03 – 0.25 (`x1wide_1121_2230`, 3,000 rollouts, the LPIPS term) against
  the parent recipe's twin `x1twin_1121_2230`, test 30, dB / LPIPS against the original:

  | σ | `x1twin` | `x1wide` | VAE(x̂0) |
  |---|---|---|---|
  | 0.03 | 33.88 / 0.0777 | 34.00 / 0.0799 | 37.04 / 0.0412 |
  | 0.0577 | 33.78 / 0.0794 | 33.54 / 0.0837 | 35.11 / 0.0560 |
  | 0.1364 | 31.18 / 0.1038 | 31.08 / 0.1063 | 31.33 / 0.0916 |
  | 0.25 | 27.92 / 0.1531 | 28.12 / 0.1469 | 27.88 / 0.1378 |

  The `realr` / `x1twin` gap inside the range is at most 0.06 dB / 0.0013; at σ 0.03 and 0.25
  the spread is unknown. On generated renders against the VAE decode: 28 steps 31.47 against
  31.87, 10 steps (σ 0.25) 29.75 against 30.25, 100 steps 30.32 against 30.36; `realr` and
  `x1twin` differ by 0.03, 0.03 and 0.15 dB on those rows.
- The 12,000-rollout base at LR 5e-5 (`x1ll_1122_1000`) at the two σ it was not trained on, test:
  34.68 / 0.0684 at 0.03, 27.95 / 0.1481 at 0.25.
- Far above: a head trained at σ 0.0577 reads 13.73 dB on the turbo's σ 0.5 colour renders, 34.58
  after a warm-started training at σ 0.5 (`archive/p4_t2_2026_11_19.md`, local). One head over
  the base range and the turbo point: `mixr_1119_1455` (`archive/p4_mix_2026_11_19.md`, local).
- With the turbo LoRA at σ 0.6, 0.75 and 0.9, on merged15 + the turbo v1.1 delta (the
  cjk_rl policy's DiT), dB against VAE(x̂0), test / text / manga:

  | σ | `x1dll_1123_0821` | `x1s75d_1129_1804` |
  |---|---|---|
  | 0.5 | 37.65 / 31.06 / 30.57 | 37.14 / 30.75 / 30.20 |
  | 0.6 | 34.27 / 29.26 / 28.77 | 36.23 / 30.08 / 29.56 |
  | 0.75 | 27.16 / 24.45 / 23.88 | 34.70 / 29.11 / 28.61 |
  | 0.9 | 18.90 / 17.38 / 16.96 | 29.99 / 26.72 / 25.94 |

  `x1s75d_1129_1804` is a 3,000-rollout finetune of `x1dll` at σ 0.5 and 0.75 with the
  LoRA on, both against VAE(x̂0) with the DINO term on that target (the `:dino` point
  tag), no base point; σ 0.6 and 0.9 were read and not trained. On the policy's own
  four-step states (288 renders) it is 34.09 dB from the VAE at σ 0.75 and 35.36 at the
  last step, `x1dll` 27.41 and 35.74. Record:
  `project/cjk_rl/reports/x0_page_2026_11_29.md`. It is a file for that line's loss, not
  the wide-range head: its base points are not read.
- No head has been read above σ 0.14 on the base DiT.

### Interpretation

- For the turbo's steps the first open point above is answered by the use: the LoRA on,
  VAE(x̂0) as target, the sampler's own σ. One head held σ 0.5 within 0.5 dB while it
  learned σ 0.75, and σ 0.9 came with it untrained, so a head over all four turbo steps
  looks like this recipe with two more points. What the base points lose under those
  points is not read.
- The 2026-11-22 report did not take the wide range up: `x1wide` lost more than the twin gap
  inside the range and gained 0.1 – 0.2 dB off it. That was a 3,000-rollout arm up to σ 0.25; it
  does not say what a full-length run or a range up to 0.75 gives.
- Below 0.0577 VAE(x̂0) goes on to VAE(z0) and the head peaks near σ 0.03 and falls: those σ are
  outside what it was trained on. The low end is where the fine-stroke gap to the VAE sits
  (`README.md`, "What the head loses").
- Above 0.25 on the base DiT a one-step x̂0 is far from the image, so the target there decides
  what the head is asked to write; that is the first open point above.

## Next

Nothing is queued.

### The recon head (the next item, not started)

Facts:

- `x1pxh_1127_2135` (the pages' target at the base points, the page → VAE(x̂0), a 3,000-rollout
  finetune of `x1dll_1123_0821`): [reports/x1_page_target_2026_11_27.md](reports/x1_page_target_2026_11_27.md).
  Only the 3,000 pages of `post_image_dataset/pixel_pages` changed target; the 2,981 cached
  images kept the original.
- The user (2026-11-27, on its sheets): "방향은 맞는데"; then: "실제 아니마가 만드는 데이터나 0.5
  터보까지 가면 어때? vae를 충실히 따르는 쪽으로... 근데 바로 하기 보다는 일단 다음 아이템으로
  넣어놓자. pixel decoder recon 정도로 네이밍할 생각이야 (vae 대체용)".
- On `x1pxhb28_1127_2135`'s 32 renders the head against the VAE decode, sampled with the CFG
  feature / teacher-forced on the same generated latent against VAE(x̂0): `x1pxh` colour 33.92 /
  33.97 dB, mono 26.45 / 26.60; `x1dll` 33.76 / 33.83 and 25.69 / 25.80. Held-out real pages at σ
  0.097, teacher-forced against VAE(x̂0): 31.67 (`x1pxh`), 31.04 (`x1dll`).
- The trainer as it is: one cached latent + TE per rollout, noised to the point's σ; `:adapter`
  switches the turbo LoRA on; `target` / `page_target` pick VAE(x̂0). It has no source of
  generated latents.

Interpretation:

- The item as read from the user's words: a head named recon whose target is the VAE's decode at
  every point, trained on what Anima renders as well as on dataset images, over the base points
  and the turbo point at σ 0.5. It is the VAE's replacement; the head against the original (the
  `:real` recipe) is another file.
- Generated mono renders read 5 dB under real pages at the same kind of point, and the sampled
  and teacher-forced reads of one render agree within 0.15 dB. So what the head lacks is Anima's
  own content, not the sampler's last step: a cache of generated latents with their TE, noised
  like any other item, would serve every decode point from one render, the turbo point included.
- Not set yet (the user's): the prompts and sampler settings of the generated set and its size;
  whether dataset images and pages stay in the mix; whether σ between 0.14 and 0.5 is covered
  (the range question above); whether recon replaces the base file on the Hub or sits beside it;
  whether a sharp finish follows it.
- Proposed with the item, not taken: the `page_target = "real"` control of `x1pxh` (about
  36 min), which says how much of its gain is the extra rollouts.

### The wide range

1. Proposed, not taken: a forward-only read of `x1dll_1123_0821` over the whole range, σ 0, 0.01,
   0.03, 0.0577, 0.1364, 0.25, 0.5, 0.6, 0.75, on the held-out test / text / manga sets, on the
   base DiT and with the turbo LoRA, against the original and VAE(x̂0). It says where the
   released head falls off and how far VAE(x̂0) itself is from the original at each σ, which is
   the ceiling a `:real` target is read against. No script does this as it is:
   `bench/pixel_readout/experiments/decode_point.py` reads named images on the base DiT, and the
   trainer reads `eval_points` inside a run. Minutes of forwards; cost not measured.
2. The training arm (points, targets, length, the file it becomes) is written after the two
   points under "Not set yet" and the read of 1. Its bar inside the old range is the
   `realr` / `x1twin` gap above, measured on the LPIPS recipe; no twin exists on the DINO recipe.
