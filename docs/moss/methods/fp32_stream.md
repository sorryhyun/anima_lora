# fp32 residual stream

`--stream fp32` runs everything around the block GEMMs in fp32: the residual stream `x`,
modulation, gates, norms, embedders and head. In training the GEMMs themselves, FA2 and the LoRA
run in fp16 on the int8 base ([below](#fp16-blocks-in-training)) and in bf16 off it; in generation
they run in fp16 ([below](#fp16-blocks-in-generation)).
On the int8 base it is what brings prediction error below bf16.

**Status:** on by default in training (`TrainRequest.stream`) and generation
(`GenerateRequest.stream`, with `int8 on`). `configs/moss/lora_bf16.toml` and
`configs/moss/i2i/sanitize/train.toml` run bf16.
It reads better on text rendering and finger placement (private experiment).

## Why

MOSS runs bf16 end to end and nothing runs under autocast, so each block's
`x = x + gate·proj(...)` rounds to an 8-bit mantissa, twice per block over 42 blocks. That
rounding is most of bf16's error, more than the GEMMs. Turning off cuBLAS's reduced-precision
reduction does not move the prediction.

The expensive kernels, the GEMMs and attention, stay narrow; the fp32 work is elementwise
adds, norms and modulation.

## How it works

`loader.stream_fp32_` casts every parameter except the 252 block linears' weights to fp32,
before `compile_blocks`. Nothing else changes: the block forward casts to the linears' dtype
on the way in (`y.to(self.proj["q"].weight.dtype)`), and their bf16 or fp16 output promotes
back to fp32 at the add. An int8 base keeps an empty `weight` buffer of that dtype for the read.

```bash
# training: already the default
make daemon-run ARGS="--stall-timeout 900 scripts/moss/train.py --cache post_image_dataset/moss/<set>"

# generation: opt in
make daemon-run ARGS="scripts/moss/generate.py --lora <path> --stream fp32 …"
```

`--stream` in training is stamped in the LoRA as `stream`, as a record: `generate` does not read
it, and a LoRA loads under either stream. The ComfyUI MOSS Toolkit loader has the same knob.

## fp16 blocks in generation

With the stream in fp32, what the block GEMMs, FA2 and the LoRA round to is the next error in line.
Generation runs them in fp16, 3 mantissa bits more than bf16 at the same speed: the largest input or
output of a block linear is near 1,300, against fp16's 65,504 (the stream, at 61,000, would not fit).
On the int8 base the kernels take and give fp16 (`dit_int8.base.blocks_fp16_`), off it the weights are
cast (`loader.block_fp16_`). There is no flag; `--stream bf16` keeps bf16 throughout. Training
runs them in fp16 on the int8 base alone ([fp16 in training](#fp16-blocks-in-training)).

Prediction error against fp32, over the same blocks in bf16 (CFG velocity, σ 0.1 – 0.9, private
experiment; one LoRA each for t2i and i2i):

| | t2i | i2i | t2i, LoRA | i2i, LoRA |
|---|---|---|---|---|
| int8 off | 0.30 | 0.35 | 0.30 | 0.30 |
| int8, `--int8_mean off` (and SFT) | 0.95 | 0.94 | 0.97 | 0.93 |
| int8 (Base's default) | 0.84 | 0.84 | 0.86 | 0.81 |

`--int8_mean`: [int8.md](../optimization/int8.md#input-means).

## fp16 blocks in training

`--block_dtype fp16`, the default, trains a LoRA on the int8 base generation runs: the kernels, FA2's
output and the LoRA's forward GEMMs in fp16, with the input means on Base. It needs the int8 base and
`--stream fp32`; without either the run prints that it trains in bf16, and does. The LoRA records
`block_dtype` and loads anywhere a bf16 one does.

The prediction sits at 0.82 of the bf16 blocks' distance from fp32. A step took 10 % longer before the
LoRA up's backward moved to bf16, which halved the extra time of a pass. The peak is level:
12.8 GB against 12.7 on bf16 (`lora.toml`, 12 steps, FlashAttention wheel `261229`). On an older wheel it is 1.2 GB higher, since
a compiled block saved FA2's output twice. Whether the trained LoRA is better has not been compared.

A gradient takes its output's dtype, and a small one is zero in fp16. So each fp16 value is handed on in
fp32 and kept for the backward in fp16 (`dit_int8.base.train_blocks_fp16_`, `library/runtime/fp16_linear.py`,
`library/runtime/flash16.py`). The LoRA's up goes over its largest value before its GEMM, since it starts at
zero. The backward's int8 kernels, FA2 and the LoRA's up read their gradient in bf16, as before.

## Accuracy

Prediction error per σ, t2i and i2i: [int8.md](../optimization/int8.md#accuracy). Around bf16
GEMMs the stream cuts the error 2.4–3.5x, and around int8 GPTQ it lands below bf16 at every σ
tested. LoRA gradients improve only in blocks 28–41.

## Cost

| | bf16 stream | fp32 stream |
|---|---|---|
| generate, bf16 GEMMs, 1024² | 21.6 s, 10.7 GiB | 21.9 s, 12.3 GiB |
| generate, int8 GPTQ, 1024² | 11.3 s, 6.3 GiB | 15.1 s, 7.8 GiB |
| generate, int8 GPTQ, i2i 1216×864 | 27.7 s, 8.6 GiB | 27.7 s, 11.2 GiB |
| train, bf16 GEMMs (`ama_mitsuki`, 848 steps) | 1.80 s/step, 13.73 GB reserved | 1.85 s/step, 13.98 GB reserved |

One run per arm. The int8 generate rows sit inside that arm's run-to-run noise on time (11–15
s). The parameters themselves take about 0.6 GB. The training run needed swap 38 / budget 0.45
where bf16 ran 36 / 0.5, after a first run ran 72 MB short on the largest sample.

**i2i is where it costs the most**, because the reference rows ride the fp32 stream too. On
`swap_text`'s largest sample (8.9k joint tokens) the bf16 GEMM plan OOMs at swap 38 with budget
0.17, 0.15 and 0.10. It fits at swap 36 / budget 0.05 with 1.34 GB free, 4.30 s/step against 4.18. Generation
with a full-size reference and bf16 GEMMs needs `--blocks_to_swap 10`; on the int8 base it fits
resident.

## What it changes

- **A trained LoRA, more than a render.** With the same request and seed, changing the training
  stream moves a render about 3x more than changing the inference stream. Matching the two
  shows no extra effect.
- **Renders, in detail.** On Base accessories, eyes and small marks change and the composition
  holds; on SFT the composition can change. Read as whole images, neither stream wins across the
  24 cells of our private A/B. Read on text and fingers, fp32 wins (no blind count yet).
- **Loss, slightly.** 0.0002–0.0004 lower from step 1 on, before any update, so this is the
  forward's own error and not better learning.

The hands and `swap_text` leads come from our private experiments and carry caveats.
