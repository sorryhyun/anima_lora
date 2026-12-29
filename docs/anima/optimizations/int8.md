# int8 base for Anima

The frozen DiT's large linears run as ConvRot int8 GEMMs instead of bf16: six per block
(`self_attn.{qkv_proj,output_proj}`, `cross_attn.{q_proj,output_proj}`,
`mlp.{layer1,layer2}`), 168 on the 28-block base. Cross-attention `k` / `v`, adaLN,
attention, norms, the residual stream and the LoRA's own GEMMs stay in float.

Opt-in (`int8 = "off"` in `configs/base.toml`). The linears are `library/int8/`, shared with
MOSS-Image; Anima's targets and conversions are `library/anima/int8.py`.

## Running it

Train through the usual targets, with `--int8` on the CLI or in a method TOML:

    make lora ARGS="--int8 full"

| `--int8` | forward | input gradient `dX` | base weight |
|---|---|---|---|
| `off` | bf16 | bf16 | kept |
| `fwd` | int8 | bf16 | kept |
| `full` | int8 | int8, second copy of `Wᵀ` | dropped |
| `stream` | int8 | as `full`, the copy on the host and streamed per block | dropped |

Generate with `inference.py --int8`, or `INT8=1` on `make test` / `make gen`. LoRAs then attach as
P-GRAFT hooks whatever `--pgraft` says, because a static merge would fold them into the bf16
weight the conversion drops. The base runs `int8(x, W_q) + B·A·x`, the function the trainer
trained. Each LoRA's `ss_int8_base` / `ss_int8_base_id` are logged against the base in use.

## Forward copies

In order:

1. `--int8_file <path>`.
2. The DiT itself, when `dit_path` names an int8 checkpoint.
3. `<dit>_int8_gptq.safetensors` beside the DiT. On the catalog's `anima-base-v1.0` that is
   `models/diffusion_models/anima-base-v1.0_int8_gptq.safetensors`, row `anima_dit_int8`,
   downloaded on first use (2.37 GiB) or via `make download-model ARGS=anima-dit-int8`.
4. Round to nearest, also forced by `--int8_file rtn`.

The GPTQ file is a full DiT: block linears int8, everything else bf16. As `dit_path` it needs
`dit_nonquant_path`, the bf16 DiT, for the float weights `wq_t` and `weight_svd` / `grad_svd` init
read; `make turbo` ships both. Without it the loader rebuilds them from the int8 copies, 1.1% from
the true weight, which moves `wq_t` 1.6%. Generation needs neither. A static LoRA merge on a rebuilt
base (`lora_weights_list` in `load_anima_model`) is refused; `merge_to_dit.py --dit <GPTQ file>` is not: it
warns and bakes onto the weights restored from int8.

The GPTQ file is made by `scripts/toolkits/dit_gptq.py` (calibration on the cached
`post_image_dataset/lora` images, a few per artist, one σ each; about 18 min) and published as
[sorryhyun/anima-base-v1.0-int8](https://huggingface.co/sorryhyun/anima-base-v1.0-int8):

    make daemon-run ARGS="--stall-timeout 1800 scripts/toolkits/dit_gptq.py --dit <checkpoint>"

A fingerprint (the first and last block linears only) refuses a file made from a checkpoint
that differs in those, so the 40-block Anima-2.9B needs its own file or round to nearest.

## fp16 and input means in generation

On the fp32 stream and `--attn_mode flash` (FlashAttention build 261222 on), `--int8` generation runs the
int8 kernels' input and output, cross-attention `kv_proj` and FA2's output in fp16. Each kernel also rounds
`x − μ` instead of `x` and adds `W μ`: `W x = W (x − μ) + W μ` for any `μ`, and the smaller input takes a
smaller int8 step. `--int8_mean off` leaves the means out.

The means are `networks/calibration/channel_mean.safetensors`, one per linear of the 28-block DiT; a DiT with
more blocks goes without. `W μ` comes from the int8 copy at load, so the int8 file is all it needs.

Prediction error against fp32, over int8 with neither, 18 states on the base (private experiment):

| | cond | CFG 4 velocity |
|---|---|---|
| fp16 | 0.94 | 0.92 |
| fp16 and means | 0.81 | 0.77 |

A seed renders slightly differently from before. LoRA training takes the same base with `block_dtype = "fp16"`, its
default ([fp16_training.md](../experimental/fp16_training.md#on-the-int8-base)).

## Limits

- `inference.py` has no block swap on any base, so generation stays resident.
- Training takes `LoRANetwork` only, and only method `lora` has been measured. `EasyControl` and
  the soup loop train on bf16 or are refused.
- `make turbo` ships `int8 = "stream"`, teacher included. Warm start, budget 0.99: 6.28 s/step
  and 11.87 GB peak on the bf16 stream, 6.7–7.0 s/step and 12.39 GB on fp32, against 9.65 s/step
  on the bf16 base.
- `--base_weights` with forward copies is refused: they were calibrated on the unmerged weights.
  `--int8_file rtn` quantizes the merged weights instead.
- `--lora_cutoff_step` and `--lora_sigma_range` are refused in generation.

## `stream` and the budget

`ama mitsuki`, one run per arm, 5070 Ti (private experiment):

| arm | samples | median | peak |
|---|---|---|---|
| `full`, budget 0.99 | all 106 | 482 ms | 12.38 GB |
| `stream`, budget 0.99 | all 106 | 499 ms | 10.96 GB |
| `stream`, budget 1.0 | all 106 | OOM at step 0 | – |
| `stream`, budget 0.99 | 13 at ~3000 tokens | 333 ms | 8.84 GB |
| `stream`, budget 1.0 | 13 at ~3000 tokens | 333 ms | 12.90 GB |

Keep budget 0.99 on 16 GB. 1.0 saves 1.75x the activations for no speed, and needs about 16.5 GB at
4200 tokens.

Below 16 GB, lower the budget first: it takes more off the peak than block swap does. FA2 and
the int8 linears are in the partitioner's knapsack (`set_activation_memory_budget`), so these are
the calls each budget recomputes on purpose. `stream`, one run per arm, median of 23–25 steps over
the set's first 30, peak over those steps; two runs of one partition differed by 20 ms:

| budget | ms/step | peak | FA2 forwards | int8 forwards |
|---|---|---|---|---|
| 0.99 | 427 | 10.87 GB | 56 | 168 |
| 0.4 | 434–439 | 10.00 GB | 56 | 168 |
| 0.3 | 472 | 6.87 GB | 84 | 280 |
| 0.2 | 476–495 | 6.16 GB | 56 | 280 |
| 0.1 | 511 | 5.32 GB | 56 | 336 |

Budgets from about 0.48 to 0.99 are one partition. No full LoRA has run below 0.99.

**LoRA down from the quantizer's read.** On the fork's build a LoRA module on an int8 linear takes
its down from the kernel that quantizes the linear's input, in training forwards (LoRA and the
turbo student's step-expert modules; Hydra and eval forwards keep the separate down;
`ANIMA_INT8_PROJ=0` turns it off). An op that carries a down is marked saved, as is q|k|v
(`ANIMA_INT8_QKV_SAVE=0` drops the marks): unmarked, turbo at budget 0.4 recomputed two of a
block's three square linears in every grad forward (1.5 GB less peak, the iteration level to 2%
slower). Marked, a turbo iteration has no int8 forward in the backward and reads between two runs
of the separate down (4.25 s against 4.17 and 4.34 s, peak 12.15 against 12.17 GB, one run). The
table above was measured with the separate down: a marked op is not recomputed at any budget, so
the int8 forwards a budget below 0.4 hands to the backward stay saved unless `ANIMA_INT8_PROJ=0`.
The fp32 inputs (q|k|v, cross-attention q, MLP layer 1) are read by the fused kernel; the bf16
ones (the two output projections, MLP layer 2) go through the fast quantizer and one bf16 GEMM
(the plain int8 forward's output and a separate down's), about 3 ms of a step shorter.
Measured in our private experiments.

## Block swap

`--blocks_to_swap` works in every mode. `wq` and `wq_t` sit in `HeldCopy` children, whose `.weight`
the offloader moves; `stream` keeps `wq_t` on the host either way. Output and `dX` on a swapped
stack equal the resident stack, eager and compiled, on both attach orders
(`test_swapped_step_is_the_resident_step`). Turbo's sequence, a student forward whose graph outlives
teacher and fake forwards, matches too, CDM's second student forward (since removed from the loop) included
(`test_turbo_step_on_swap_is_the_resident_step`). Those tests skip without `ANIMA_TEST_GPU=1`.

`ama mitsuki`, 106 steps, budget 0.99, GPTQ forward copies, fp32 stream, one run per arm, 5070 Ti:

| arm | median | peak |
|---|---|---|
| `stream`, swap 0 | 451 ms | 11.47 GB |
| `stream`, swap 14 | 475 ms | 10.44 GB |
| `stream`, swap 24 | 524 ms | 9.70 GB |
| `full`, swap 14 | 526 ms | 11.10 GB |
| `fwd`, swap 14 | 667 ms | 11.92 GB |

Turbo, 30 steps, CDM on, GAN off (both since removed from the loop), fp32 stream: 5.8 s/step and 12.36 GB at swap 0, 8.4 s/step and
11.32 GB at swap 14. Every forward there rewinds the swap, so a step moves each swapped block
several times. With the GAN on, 20 steps at swap 14 read 9.6 s/step and 11.35 GB.

A seed draws different samples with swap on: losses across swap and resident runs are not
comparable step by step, and `loss/epoch_average` read 0.0749 against 0.0733 for that reason. A
swapped plan on `full` or `fwd` converts on the host, where round to nearest flips 0–3 entries per
linear by 1 LSB against the card.

## Measurements

`ama mitsuki`, 848 steps, method `lora`, 5070 Ti (private experiments):

| | bf16 | int8 `full`, bf16 kernel input | int8 `full`, fp32 kernel input |
|---|---|---|---|
| step | 593 ms | 433 ms (1.37x) | 424 ms, first compile included |
| final `avr_loss` | 0.0737 | 0.0737 | 0.0739 |

Samples from the two LoRAs, both generated on the bf16 base, were of the same quality. Swapping the
bf16 base for the int8 base moves generated pixels by about 4/255.

Accuracy:

- The GPTQ base cuts per-prediction error by about 10% and CFG velocity error by 2–7% against
  round to nearest.
- The fp32 kernel input cuts prediction error 6–8% against a bf16 one. `comfy_kitchen` 0.2.40 rounds to bf16 around
  its activation division on a bf16 input, so `Int8TrainLinear.forward` passes fp32
  ([kernel input](../../moss/optimization/int8.md#kernel-input)). On the fixed build it passes its
  input through instead: `qkv_proj`, cross `q_proj` and `mlp.layer1` get fp32 from adaLN either way,
  the two `output_proj` and `mlp.layer2` get bf16, and the output is the same bits.
- An fp32 stream ([`--stream fp32`](fp32_stream.md)) cuts the int8 base's error a further 21–36%;
  the gradient effect is mixed (private experiment).
