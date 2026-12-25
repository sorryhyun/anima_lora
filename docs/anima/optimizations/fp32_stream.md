# fp32 residual stream

`--stream fp32` runs everything around the block GEMMs in fp32: the residual stream `x`, the
modulation, the q / k norms and RoPE, the embedder and the head, and the `llm_adapter`.
The block linears and FA2 run in bf16 in training (or fp16, `--block_dtype fp16`), in fp16 in
generation on FA2, or in int8. It is the default for generation and training.

```bash
make test                # fp32
make test STREAM=bf16    # bf16 throughout
make lora                # fp32 (`stream` in configs/base.toml)
make lora ARGS="--stream bf16"
```

`GenerationRequest(stream=...)` is the same switch. EasyControl stays on bf16, with a warning in
generation and training; its `.snapshot.toml` still reads `fp32`, the configured value. Turbo ships
`stream = "fp32"` in `configs/methods/turbo.toml`, teacher included. In ComfyUI, `Anima Adapter Loader` has a `stream` input and `Anima fp32 Stream` patches a
MODEL with no adapter. `Anima INT8 Loader` loads an INT8 file.

**The same seed gives a different image from `bf16`.** The noise is the same, since an fp32 draw
rounds to the bf16 one. Final latents moved 12–24% in five 6–12 step runs at 768².

## How it works

`library/anima/stream.py::stream_fp32_` runs where int8 converts, before the adapters attach and
`compile_blocks`. It swaps the embedder, head and modulation linears to `Fp32Linear`, which casts
the weight for the call and leaves autocast, swaps the q / k norms to `Fp32RMSNorm`, and enters
bf16 autocast in `forward_mini_train_dit`, so a block linear's input rounds to bf16 and an int8
linear keeps its fp32 kernel input. The sampler state and σ follow the latent's dtype, which also
removes the per-step rounding of the sampler state.

The `llm_adapter`, which turns the prompt into the cross-attention embedding once a prompt, computes
in fp32 as well (`llm_adapter_fp32_`): its weights stay bf16, its attention runs on SDPA, and the
embedding stays fp32 up to each block's `kv_proj`. The text-embedding cache and the uncond sidecar store
its output in fp16, which an fp16 `kv_proj` reads as it would the fp32 one, and training hands it to the
DiT unrounded. Caches written before 2026-12-25 hold the bf16 adapter's output and still load; re-encode
them with `make preprocess-te ARGS="--only te"`. EasyControl's caches keep the bf16 adapter.

### fp16 blocks in generation

With `--int8` off and `--attn_mode flash` on our FlashAttention wheel (build 261222 on, what `make
sync` installs on RTX 30 to 50), `load_dit_model` also runs `block_fp16_`: the seven linears of each
block hold their weight in fp16 and take and give fp16, and FA2 writes its output in fp16. On any
other attention the blocks stay bf16. GEMMs accumulate in fp32, torch's default. fp16 keeps
3 bits more than bf16 at the same size and time (182 ms a compiled forward at 1024² on an RTX
5070 Ti), and the largest value in a block is under 750, against fp16's 65,504.

A LoRA merge runs in fp32 and is rounded once, into fp16 for the block linears. A merged weight the
stream casts to fp32 a call (the modulation, the embedder, the head) stays in fp32, and one read from
an fp16 file stays in fp16 (`fp16_block_dtype`). `merge_to_dit.py` writes fp16 by default; `--dtype
bf16` gives the older file. The VAE decode of `inference.py` runs in fp16 too (`DECODE_DTYPE` in
`library/models/qwen_vae.py`).

Prediction error over the bf16 blocks', 18 states, cond (private experiment):

| | fp16 blocks / bf16 blocks |
|---|---|
| base | 0.38 |
| a LoRA as hooks | 0.38 |
| a LoRA merged in fp32 | 0.36 |
| a LoRA merged in bf16 | 0.62 |

With `--int8` the same conditions put the int8 kernels' input and output, `kv_proj` and FA2's output in
fp16: [input means](int8.md#fp16-and-input-means-in-generation).

### fp16 blocks in training (experimental)

`make lora ARGS="--block_dtype fp16"` trains on the same fp16 blocks, off by default; trained LoRAs
read level with bf16 in a blind A/B. Requirements, the backward and the numbers:
[`fp16_training.md`](../experimental/fp16_training.md).

Training converts at the same point, after int8 and before `apply_to`. The noisy input and σ stay
fp32 and previews sample in fp32. A LoRA on an fp32 output keeps bf16 weights and records
`ss_stream`, a record only. The compile cache gets a `;stream=fp32` suffix. `Fp32Linear`'s autocast
exit stays inside the compiled block: one graph, no break. The stream's saved set is larger, so the
budget table in [`int8.md`](int8.md) does not carry over.

ComfyUI (`~/ComfyUI-Anima_lora-Adapter/stream.py`) fuses the norm and RoPE into one kernel that
follows its input's dtype. Forward hooks widen what `q_proj` and `k_proj` return, and an `attn_op`
object patch rounds q and k back on entry to FA2.

## Accuracy

Prediction error, `‖v − v_fp32‖ / ‖v_fp32‖` in %, mean over six images, no LoRA
(`_archive/bench/anima_stream/comfy_check.py`):

| σ | `library` bf16 | `library` fp32 | ComfyUI bf16 | ComfyUI fp32, no RoPE | ComfyUI fp32 | ComfyUI to `library` |
|---|---|---|---|---|---|---|
| 0.1 | 1.76 | 0.52 | 1.74 | 0.54 | **0.53** | 0.59 |
| 0.5 | 0.85 | 0.22 | 0.85 | 0.23 | **0.22** | 0.24 |
| 0.9 | 1.15 | 0.23 | 0.94 | 0.23 | **0.23** | 0.22 |

One 8-step trajectory at 768² and two images (`_archive/bench/anima_stream/run_bench.py`, a smoke, one draw
per cell; the full run was stopped, so these are not a result):

| | σ 0.5 / 0.9 | final latent, % from fp32 | ms/step | peak GiB |
|---|---|---|---|---|
| bf16 | 0.89 / 1.15 | 13.5 | 261 | 4.11 |
| fp32 | 0.25 / 0.27 | 8.5 | 280 | 4.17 |
| fp32, no RoPE | 0.27 / 0.29 | 11.1 | 268 | 4.15 |
| int8 | 1.01 / 1.18 | 15.4 | 164 | 2.64 |
| int8 fp32 | 0.51 / 0.56 | 12.8 | 179 | 2.68 |

ComfyUI on the INT8 file, same images. Its kernel reads bf16 unpatched, which rounds around the
activation division ([comfy-kitchen#289](https://github.com/Comfy-Org/comfy-kitchen/issues/289)):

| σ | stock | fp32 kernel input | fp32 stream | `library` int8 fp32, no RoPE |
|---|---|---|---|---|
| 0.1 | 2.29 | 2.13 | **1.32** | 1.32 |
| 0.5 | 0.99 | 0.95 | **0.48** | 0.48 |
| 0.9 | 1.07 | 1.05 | **0.50** | 0.51 |

RoPE moved the INT8 stream by less than 0.01 at every σ. Forward time was 155, 193 and 228 ms in
the same order, one run each with the model load included, so read it as a rough cost.

The attribution and the gradient were measured in our private experiments.
