# fp16 LoRA training

`block_dtype = "fp16"` trains a LoRA with the frozen block linears and FlashAttention's output in fp16
instead of bf16. fp16 keeps 3 more bits at the same size, so the LoRA's gradient lands closer to what
fp32 would give, and the LoRA trains on the blocks that generation runs. It is the default for LoRA
training (`configs/base.toml`); blind picks between trained LoRAs read level with bf16. To go back:

```bash
make lora ARGS="--block_dtype bf16"    # the same step within about 1 %, 0.5 GB more
```

| needs | why |
|---|---|
| `stream = "fp32"` (default) | fp16 values are handed on in fp32 around the blocks |
| `attn_mode = "flash"` on our FlashAttention wheel | the wheel can write its output in fp16; `make sync` installs it on RTX 30 to 50 |

If one is missing, the blocks train in bf16 and the log says so. Turbo takes the same key, `fp16` by default too. The LoRA records
`ss_block_dtype` and loads anywhere a bf16 one does. Generation already runs fp16 blocks by default
([fp32_stream.md](../optimizations/fp32_stream.md)); this page is about training only.

## How it works

fp16 has more precision than bf16 and far less range. The forward is safe: the largest value in a
block is under 750, against fp16's 65,504. The backward is not, because autograd hands a gradient back
in its output's dtype and a small one becomes zero in fp16.

So each fp16 value is rounded, handed on in fp32 so that its gradient arrives in fp32, and kept for
the backward in fp16:

| part | in fp16 | where |
|---|---|---|
| block linears | the weight, input and output; sums accumulate in fp32 | `library/runtime/fp16_linear.py` |
| their input gradient | an fp16 GEMM on the output gradient times 2^16 | same file |
| LoRA down | reads the linear's fp16 input | `networks/lora_modules/base.py` |
| LoRA up | stays bf16; base plus LoRA is rounded to fp16 once | `networks/lora_modules/base.py` |
| q / k norms | keep their input in fp16 | `library/runtime/fp16_linear.py` |
| FlashAttention | the output, and the copy of it that the backward reads (wheel `261229` on; bf16 before); its gradient is in bf16 | `library/runtime/flash16.py` |

The constant 2^16 (`DY_EXP`; `block_fp16_train_(dit, dy_exp)` takes another) assumes a loss that is a mean over the latent, as the trainer's is. A summed loss
would overflow it and show as NaN.

## On the int8 base

With `int8 = "stream"` (or `full`, `fwd`) the int8 kernels take and give fp16, and each rounds its input
minus a calibrated mean, as generation does ([int8.md](../optimizations/int8.md)): the LoRA trains on the
base it is generated on. `kv_proj`, the norms and FlashAttention are as above, and the backward's int8
kernel reads its gradient in bf16 with a scale per row, so it needs no 2^16.

Distance from fp32 at the first step, median of 18 states, a rank 32 LoRA (peaks on a wheel before `261229`):

| | prediction | gradient, blocks 0 – 6 | 7 – 13 | 14 – 20 | 21 – 27 | step | peak |
|---|--:|--:|--:|--:|--:|--:|--:|
| int8 | 0.0048 | 0.843 | 0.695 | 0.085 | 0.051 | 340 ms | 11.5 GB |
| int8, fp16 and means | 0.0035 | 0.653 | 0.399 | 0.072 | 0.043 | 344 ms | 12.0 GB |

The prediction is nearer on all 18 and the gradient of blocks 14 – 27 on 17; in blocks 0 – 13 the states
are split. No trained LoRA has been compared yet.

## Results

These are with int8 off.

**Cost**, RTX 5070 Ti, plain LoRA at the default recipe:

| | bf16 | fp16 |
|---|--:|--:|
| step | 509 ms | 518 ms |
| peak VRAM, wheels before `261229` | 13.4 GB | 13.9 GB |
| peak VRAM, `261229`, default preset | 14.7 GB | 14.1 GB |
| the same with `blocks_to_swap = 20` | 11.9 GB | 11.4 GB |

Up to `261222` the backward cast the fp16 output to bf16, and a compiled block then saved both copies.

**Gradient.** Distance of the LoRA gradient at the first step from fp32's, median of 18 states:

| | all blocks | 0 – 6 | 7 – 13 | 14 – 20 | 21 – 27 |
|---|--:|--:|--:|--:|--:|
| bf16 | 0.341 | 0.813 | 0.558 | 0.036 | 0.021 |
| fp16 | 0.232 | 0.516 | 0.317 | 0.016 | 0.009 |

fp16 is nearer on 13 of the 18. In blocks 0 – 13 one sample's gradient is partly rounding noise in
either dtype; in 14 – 27 fp16 has less than half of bf16's error. Over repeated draws of 12 states,
fp16's error is 0.63 of bf16's.

**Trained LoRAs.** One artist, six training seeds an arm, at matched LoRA strength:

- Blind picks over 36 pairs: bf16 21, fp16 14, 1 tie. Over the six seeds that is p 0.19 towards bf16, so level.
- PSNR of the one-step x̂₀ on 44 training images: fp16 0.015 ± 0.004 dB higher, on all six seeds. Both
  arms were read with fp16 inference, which may favour the arm trained on it.

The arithmetic error does fall, and it does not show in the pictures.

## When to turn it off

It does no harm we could measure and keeps the numerics as close to fp32 as the card allows. On a wheel
before `261229` bf16 takes 0.5 GB less. For speed or VRAM, take [int8](../optimizations/int8.md).
