# int8 base for MOSS-Image

The 252 block linears (`layers.N.proj.{q,k,v,o,ffn_up_gate,ffn_down}`) of the frozen DiT run
as ConvRot int8 GEMMs instead of bf16. Attention, norms, modulation, the residual stream
and the LoRA's own GEMMs stay in float. Each block's `q`, `k` and `v` run as one GEMM with their
rows concatenated, `block.qkv`, which saves about 24 ms of a training step
(private experiment).

It is the default for training (`--int8 stream`) and for generation (`int8 on`). Generation on
it takes 6.3 GiB against 10.7 GiB at 1024². In training, `--int8 full` gains speed and saves no
VRAM; `--int8 stream` also saves about 4 GB ([VRAM](#vram)).

Training is `TrainRequest.int8`, generation `GenerateRequest.int8`, code in
`library/moss/dit_int8/` and, shared with Anima, `library/int8/`. The GPTQ build script is
`scripts/moss/dit_gptq.py` (GPTQ itself: `library/int8/gptq.py`). The GPTQ file is the catalog row `moss_dit_int8`
([`sorryhyun/MOSS-Image-Base-int8`](https://huggingface.co/sorryhyun/MOSS-Image-Base-int8)).
Base only; SFT has no file and trains on round-to-nearest weights.

## Running it

Train: the defaults are `--int8 stream --ema_card --stream fp32 --blocks_to_swap 30
--activation_memory_budget 0.4` (the table below was measured at swap 0). How the step gets there:
[training_step.md](training_step.md). The fp32 stream:
[methods/fp32_stream.md](../methods/fp32_stream.md).

    make daemon-run ARGS="--stall-timeout 900 scripts/moss/train.py --cache post_image_dataset/moss/<set>"

The file downloads to `models/moss_image/moss_image_base_int8_gptq.safetensors` on first
use (5.04 GiB: 4.43 GiB int8, 0.60 GiB bf16), or via `make download-model
ARGS=moss-dit-int8`. A fingerprint ties it to the DiT it was made from, and both entry
points refuse any other. It is rebuilt with `scripts/moss/dit_gptq.py` (64.6 min, peak
14.1 GB; 233 images across t2i and i2i sets).

Generation runs on it by default (`int8 on`, `stream fp32`, t2i and i2i; the GUI's
`(int8)` items in the `model` dropdown). `--int8 off --stream bf16` is the bf16 DiT:

    make daemon-run ARGS="scripts/moss/generate.py --lora <path> --out_dir output/tests/int8"

- `--int8_file rtn`: round-to-nearest (RTN) weights, quantized at load. Empty is the
  catalog's file on Base, RTN on SFT.
- Both refuse `algo loha` (it builds `W + ΔW`). `lora` and `lokr` run.
  `configs/moss/lora_bf16.toml` is the plan for it.
- Training takes `--blocks_to_swap`: `wq` (and `wq_t` in `full`) sit in `HeldCopy` children,
  whose `.weight` the offloader moves. A swapped block is about 0.11 GB against bf16's 0.21
  GB. Generation refuses `--blocks_to_swap`.
- i2i trains on `stream` (swap 36, budget 0.07, `int8_save` off: sanitize's largest sample peaks at
  10.8 GB over six steps, and runs out of memory with it on); sanitize's bf16 config is the old v3 recipe.
- A LoRA trained this way carries `int8_base` and `int8_base_id`. A bf16-trained LoRA
  loads on the int8 base.

## Speed and VRAM

`hews_layout`, `stream`, `--ema_card`, one run per row, stock FlashAttention, bf16 kernel input
(the [sm_120 build](fa2_sm120.md) takes the default to 1.02 s/step; the
[fp32 kernel input](#kernel-input) adds about 0.02 s/step on stock `comfy_kitchen`):

| plan | s/step | peak |
|---|---|---|
| swap 0, budget 0.3 | 1.05 | 12.88 GB |
| swap 0, budget 0.2 | 1.06 | 11.83 GB |
| swap 0, budget 0.1 | 1.07 | 10.78 GB |
| swap 0, budget 0.05 | 1.16 | 9.98 GB |
| swap 20, budget 0.1 | 1.08 | 8.67 GB |
| swap 0, checkpointing | 1.24 | 9.61 GB |
| bf16 plan (`lora_bf16.toml`) | 1.59 | 12.92 GB |

`ama_mitsuki_layout`, same plan, median of steps 11–40, one run per arm:

| budget | s/step | peak |
|---|---|---|
| 0.1 | 1.09 | 10.95 GB |
| 0.2 | 1.07 | 11.92 GB |
| 0.3 | 1.05 | 12.98 GB |
| 0.4 | OOM at step 3 | 14.39 GB allocated |

Generation, one render per arm (ER-SDE 50 steps + Spectrum, CFG 3, seed 7, compiled, all
blocks resident):

| job | arm | denoise | peak |
|---|---|---|---|
| t2i 1024² | bf16 | 21.6 s | 10.7 GiB |
| t2i 1024² | bf16, fp32 stream | 21.9 s | 12.3 GiB |
| t2i 1024² | int8 RTN | 15.0 s | 6.3 GiB |
| t2i 1024² | int8 GPTQ | 11.3 s | 6.3 GiB |
| t2i 1024² | int8 GPTQ, fp32 stream | 15.1 s | 7.8 GiB |
| i2i 1216×864, full-size reference | bf16 | 29.1 s | 13.0 GiB |
| i2i 〃 | int8 GPTQ | 27.7 s | 8.6 GiB |
| i2i 〃 | int8 GPTQ, fp32 stream | 27.7 s | 11.2 GiB |

RTN and GPTQ run the same kernels, so their 3.7 s gap is run-to-run noise: read int8
generation as 11–15 s. In use i2i gains about as much as t2i; its rows here are one render each
and understate it. A full-size reference on an fp32 stream fits resident on int8; on bf16 it
OOMs and needs `blocks_to_swap 10`.

### VRAM

Generation drops about 4.4 GiB because mode `infer` keeps only the forward copy `wq`
(4.43 GiB against ~8.9 GiB of bf16 weights). Mode `full` also holds `wq_t` for the
backward, and two int8 copies are the bytes of one bf16 weight, so its peak matches bf16's
on the same plan. The fp32 stream adds about 1.5 GB on top. Mode `fwd` is worse: it keeps
`wq` and the bf16 weight.

Mode `stream` is `full` with `wq_t` in pinned host memory (4.4 GiB): at equal plans the peak
drops 4.2 GB, for at most 0.03 s/step more
([mechanism](training_step.md#backward-copy-on-the-host)).

**The budget needs 0.1 to hold FA2's output; past that each 0.1 costs about 1 GB for
0.01–0.02 s/step.** At swap 0, 0.3 is the fastest budget that runs on 16 GB on both sets
above, 2–4% faster than 0.1. Below 16 GB run 0.1. At swap 0 budget 0.4 OOMs on `ama_mitsuki_layout`, and
0.5 does not fit even with `stream`. The default is 0.4 at swap 30: with fp16 blocks 12.70 GB on a 4,551-token
sample and 1.4 GB free, against 13.80 GB and 0.3 GB at swap 20, at the same speed (wheel `261222`; `261229`
takes about 1.1 GB off a run with fp16 blocks).

`--act_offload_blocks N` keeps the saved activations of the first N blocks in pinned host RAM. It pays on
i2i pairs with a full-size reference, whose activations force a low budget. swap_text at rank 64 on
PCIe 4.0 x16 (fp16 blocks, `int8_save` off, at most about 4,100 image, 4,100 reference and 1,742 text tokens), steps 4–24,
one run per arm:

| budget | offloaded blocks | swap | s/step | peak | host RAM |
|---|---|---|---|---|---|
| 0.03 | 0 | 36 | 2.49 | 12.7 GB | – |
| 0.1 | 0 | 36 | OOM at step 1 | | |
| 0.1 | 20 | 36 | 2.42 | 11.3 GB | 4.2 GiB |
| 0.2 | 36 | 36 | 2.33 | 8.1 GB | 12.6 GiB |
| 0.2 | 36 | 0 | 2.30 | 12.2 GB | 12.6 GiB |
| 0.4 (before the staging slots left the card in the forward) | 36 | 36 | 2.43 | 10.4 GB | 19.4 GiB |

`--ema_card` and the swap are the other levers:
[EMA](training_step.md#ema-shadow-on-the-card),
[swap](training_step.md#block-swap-over-the-int8-copies). The bf16 plan turns `--ema_card`
off, since it leaves only 0.85 GB free on 16 GB.

## Accuracy

Prediction error, `‖v − v_fp32‖ / ‖v_fp32‖` in %, on images outside calibration, bf16 kernel
input (the fp32 input lowers the GPTQ fp32-stream column a further 5–10%, [below](#kernel-input)).
t2i: six images, 30 for the marked row. i2i: 12 `i2i_sanitize_idt` pairs, centre-cropped to 48×48
because the full size OOMs in the fp32 reference.

| | σ | bf16 | int8 RTN | int8 GPTQ | RTN, fp32 stream | GPTQ, fp32 stream | bf16, fp32 stream |
|---|---|---|---|---|---|---|---|
| t2i | 0.1 | 4.81 | 6.99 | 5.93 | 5.31 | **3.85** | 1.64 |
| t2i | 0.5 | 1.93 | 2.82 | 2.43 | 2.24 | **1.71** | 0.81 |
| t2i | 0.9 | 2.08 | 2.58 | 2.30 | 1.69 | **1.34** | 0.59 |
| t2i, 30 images | 0.5 | 1.92 | 2.75 | 2.38 | 2.16 | **1.65** | – |
| i2i | 0.1 | 3.61 | 5.36 | 4.50 | 4.52 | **3.52** | 2.13 |
| i2i | 0.5 | 2.30 | 3.32 | 2.84 | 2.78 | **2.17** | 1.34 |
| i2i | 0.9 | 2.05 | 2.44 | 2.24 | 1.53 | **1.19** | 0.78 |

- GPTQ cuts int8's excess over bf16, in quadrature, by 28–35% (t2i) and 31–32% (i2i).
- Int8 GPTQ on an fp32 stream sits below plain bf16 at every σ tested. bf16 on an fp32
  stream stays well below it.

LoRA gradient, each image's distance from the fp32 gradient over bf16's, per group of
seven blocks, median over images [p90], σ = 0.5:

| arm | 0–6 | 7–13 | 14–20 | 21–27 | 28–34 | 35–41 |
|---|---|---|---|---|---|---|
| t2i (30), RTN | 1.07 [1.89] | 1.04 [2.07] | 1.04 [2.06] | 1.03 [1.92] | 1.56 [1.64] | 2.59 [2.78] |
| t2i (30), GPTQ | 1.04 [2.13] | 1.10 [2.08] | 1.08 [2.26] | 1.05 [2.36] | 1.23 [1.42] | 1.20 [1.29] |
| t2i (30), GPTQ, fp32 stream | 1.01 [1.48] | 1.05 [1.57] | 1.07 [1.79] | 0.98 [1.69] | 1.12 [1.38] | 0.92 [1.04] |
| i2i (12), RTN | 1.02 [4.28] | 1.03 [3.09] | 1.41 [3.36] | 1.41 [3.16] | 1.47 [2.43] | 1.65 [2.73] |
| i2i (12), GPTQ | 1.00 [1.56] | 0.98 [1.72] | 0.98 [1.72] | 1.07 [1.62] | 1.06 [1.65] | 1.00 [1.88] |

GPTQ fixes the late blocks, where bf16 is accurate and int8's excess is the weight term.
Blocks 0–27 stay at bf16's level with either: bf16's own gradient is already far from fp32
there (private experiment).

Generation: all arms render cleanly. On the i2i page, mean |Δ| from bf16 is 0.73/255
(GPTQ) and 0.68/255 (with an fp32 stream). One t2i seed is chaotic (12.4–13.9/255 against
11.7 between bf16 and its own fp32 stream), so it orders nothing.

## Input means

The int8 kernel rounds each token at its largest value over 127, and a good part of a linear's input is
one vector every token shares. `--int8_mean` (generation on Base, on by default) subtracts a fixed mean
`μ` per linear before the rounding and adds `W μ`, computed from the float weight at load, back: `W x =
W (x − μ) + W μ` for any `μ`. The means are `library/moss/calibration/channel_mean.safetensors`, measured
on Base. The prediction error is 0.81 – 0.86 of the bf16 kernels' on t2i and i2i, with a LoRA and
without, least gained at σ 0.9, at level time a forward (2 – 3 % more with a LoRA). Over 16
renders the pictures come out no nearer the unquantized DiT's (9.3/255 against 9.0, nearer on 7). It runs
with `--stream fp32`; SFT, where it has not been measured, goes without.

## Kernel input

On a bf16 input, `comfy_kitchen` 0.2.40's `int8_linear` quantizer (`quant_div_to_float` and
`quant_div_float_to_float` in `ops/int8_linear.cu`) rounds to bf16 three times around the
activation division; the rotation itself runs in fp32.

- The rotated value is rounded to bf16 before the division.
- The scale is rounded to bf16 for the division, while the dequant multiplies by the fp32
  scale. Each token keeps a gain error of up to about 0.4%.
- The quotient is rounded to bf16 before `nearbyintf`, so values of 64 and above are on a 0.5
  step when they reach the int8 rounding.

An fp32 input skips all three, so `Int8TrainLinear.forward` passes one on a stock kernel. Our build,
pinned for every card, divides a 16-bit input in fp32 too, and generation gives it fp16. The
backward's `dY` stays bf16, and `wq` is unchanged, so `int8_id` and LoRAs are not affected.

Prediction error on the fp32 stream, %, GPTQ, the same held-out images and seeds, 18 of 18
(image, σ) pairs better on the six-image rows:

| σ | bf16 input | fp32 input | change |
|---|---|---|---|
| 0.1 | 3.849 | 3.637 | −5.5% |
| 0.5 | 1.711 | 1.618 | −5.4% |
| 0.5, 30 images | 1.654 | 1.568 | −5.2% |
| 0.9 | 1.336 | 1.201 | −10.1% |

LoRA gradient on the fp32 stream, as in the table above, σ = 0.5, 30 images:

| input | 0–6 | 7–13 | 14–20 | 21–27 | 28–34 | 35–41 |
|---|---|---|---|---|---|---|
| bf16 | 1.01 [1.48] | 1.05 [1.57] | 1.07 [1.79] | 0.98 [1.69] | 1.12 [1.38] | 0.92 [1.04] |
| fp32 | 1.03 [1.37] | 1.04 [1.40] | 1.02 [1.28] | 0.97 [1.23] | 1.07 [1.38] | 0.89 [0.97] |

i2i was not scored. Measured in our private experiments.

**Fixed kernel.** [comfy-kitchen#289](https://github.com/Comfy-Org/comfy-kitchen/issues/289)
reports this upstream. [`sorryhyun/comfy-kitchen`](https://github.com/sorryhyun/comfy-kitchen/tree/anima)
divides in fp32, so a bf16 input gives the fp32 input's output. Its v0.2.43 wheels (sm_75 to
sm_120) are on the
[`v0.2.43-anima.5`](https://github.com/sorryhyun/comfy-kitchen/releases/tag/v0.2.43-anima.5)
(Linux x86_64 and aarch64) and
[`v0.2.43-anima.6`](https://github.com/sorryhyun/comfy-kitchen/releases/tag/v0.2.43-anima.6)
(Windows x64) releases, and every install takes them (`[tool.uv.sources]` in `pyproject.toml`).
`library.int8.linear.kernel_divides_fp32()` probes the kernel once on the card. On a fixed one
`Int8TrainLinear.forward` passes its input through (an fp32 input stays fp32, so the forward
output is unchanged), the compile signature reads `int8_in=native`, and the backward's bf16 `dY`
and the int8 TE's bf16 input are divided in fp32 too. A MOSS step runs 1.006 s on the fixed kernel
against 1.026 s with the fp32 cast on stock (`ama_mitsuki_layout`, budget 0.3, one run each),
peak 12.96 GB on both.

On stock `comfy_kitchen`, ComfyUI, the MOSS Toolkit and the int8 TE feed the kernel bf16.

**Fast quantizer.** comfy-kitchen's newer ConvRot quantizer
([#333](https://github.com/Comfy-Org/comfy-kitchen/pull/333)) is 1.6–2.7x faster on bf16 rows of
3072 to 16384 columns. As upstream ships it, it rounds the rotated row, the scale and the
quotient in bf16 again:

| | forward on it | backward's `dY` on it |
|---|---|---|
| prediction error, σ 0.1 / 0.5 / 0.9 | +6.0 / +5.7 / +13.1% | unchanged |
| LoRA gradient's distance from fp32 | not ranked by the probe | 1.008 / 0.996 / 1.001x |

On an RTX 50 the fork's kernel holds the rotated row in fp32 and converts fp32 pairs straight
to int8 bytes, in the same number of registers. `int8_linear` then gives the output of fp32
division on bf16 and fp16 rows of 2048 to 16384 columns (activation-like and gradient-like
rows, and rows with a NaN or an infinity), so the forward and the backward's `dY` both run it.
Rows of 2048 columns, Anima's width, run a one-warp variant. Quantizer time for 4105 bf16 rows,
µs a call:

| columns | fp32 division, old kernel | fast kernel, fp32 pack |
|---|---|---|
| 2048 | 30 – 35 | 11 – 22 |
| 3072 | 58 – 61 | 34 – 36 |
| 6144 | 121 | 77 |
| 8192 | 172 | 102 |
| 9216 | 303 | 114 |
| 16384 | 398 | 215 |

A MOSS step's backward is 15.5 ms shorter with `dY` on the fast kernel (940 → 926 ms a step,
`ama_mitsuki_layout`, budget 0.4, 200 steps alternating in one process, measured on the build
before the fp32 pack). In an Anima step the 112 `dY` quantizer calls at 2048 columns take
1.8 ms against 7.9 ms on that build. On an RTX 50 the upstream kernel's
bulk copy compiles to a device syscall and its first launch takes 1.39 GB for thread stacks;
the fork's sm_120 image loads rows with `cp.async.cg` at the same speed and output. Measured in
our private experiments.

**LoRA down from the quantizer's read.** On the fork's build one kernel quantizes a block
linear's input and computes the LoRA down from the same read (`ANIMA_INT8_PROJ=0` turns it
off). The q|k|v op then carries the downs, and at budget 0.4 whether the partitioner saves that
GEMM or recomputes it in the backward turns on the token count of the sample a block is compiled
on. Training marks the op saved (`--no-int8_save` drops the mark: 1.1 GB less peak, the
step level with the separate down). A MOSS step is 17 ms shorter (890 → 872 ms a step,
`ama_mitsuki_layout`, budget 0.4, two runs an arm) at the same peak. Generation with a LoRA takes
the same read: a seed keeps its composition and its details move against the separate down.
Since the fast quantizer gives fp32 division's codes, a 16-bit row it takes goes through that
kernel and one bf16 GEMM instead of the fused kernel (the plain int8 forward's output and a
separate down's, equal to the fused kernel's to a rounding tie): a MOSS step's
forward is about 5 ms shorter and an Anima step's about 3 ms (200 steps alternating in one
process). An fp32 row stays on the fused kernel, where one read serves both.
Measured in our private experiments.

## Single-token gradient outliers

A few (image, arm) pairs carry one token whose gradient dominates. `src/grad_spike.py`
traced the largest, `channel4` at σ = 0.5:

- That token's `dY` grows about 1.3x per block going back from block ~25 to 0, and holds
  up to 98% of the energy, entering through `q`.
- Every arm has a hot token, fp32 included, and which token it is changes from arm to arm.
  Its share of `‖dY_o‖²` is 0.11–0.24 in the fp32 and fp32-stream arms, up to 0.35 in bf16
  and up to 0.93 in `gptq_w8a16`.
- It is not `_RMSNorm`'s ε: the smallest per-token input RMS is 0.15, a gain of about 7.

Over 30 images the medians tie and the p90s are close, so this is a tail and not a GPTQ
cost. An fp32 stream lowers the GPTQ p90s in t2i but not in i2i at σ = 0.5, on 12 images.

The gradient norm also moves between runs of one seed, in bf16 as well as int8: 0.077
against 0.378 at step 2 for bf16 on an fp32 stream, eager, with the loss within 1e-5. So
the outliers are not an int8 effect and are not reproducible run to run.

## Records

The step splits, activation-scale and GPTQ checks, `wq_t` streaming sweeps and gradient-error
gates behind this page were run as private experiments and are not published.
