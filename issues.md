# Issues

Problems found that are not fixed and that no plan covers yet. One entry each: what was seen,
where it was counted, what it touches. An entry leaves this file when it is fixed or when a plan
takes it up.

The first three entries below are about one setting: the accumulation of S = QKᵀ in the sm_120
FlashAttention build ([docs/moss/optimization/fa2_sm120.md](docs/moss/optimization/fa2_sm120.md)).
`s_acc=1` sums QKᵀ in two fp16 accumulators of 64 head dims, `s_acc=0` in fp32. The kernels do
what they are built to do; the entries are about which calls of which model can take `s_acc=1`.
Numbers are the error against fp32 SDPA over stock FlashAttention's on the same tensors, from
private measurements of 2026-12-02 and 2026-12-05 (`fa2_sm120/reports/fa2_anima_all.md`,
`fa2_qks2.md` and `fa2_anima_issues.md` in the private research checkout).

## Anima: the 40-block Anima-2.9B has no `s_acc` table (2026-12-02)

What the repo does: `S_ACC_FP32_SELF_BLOCKS = {28: (6, 25)}` in `networks/attention_dispatch.py`
keeps the self-attention of blocks 6 and 25 of the 28-block base on `s_acc=0` and gives every
other call `s_acc=1`. A depth that is not a key of the table gets no `s_acc` on any call, so the
40-block Anima-2.9B runs without the 3 – 4% this setting takes off a step.

What the 28-block table rests on, for the same read on 40 blocks:

- The kernel error by block on the calls of turbo iterations: block 25 at dK 2.2 – 7.4x stock
  under `s_acc=1`, every other block's median within 0.81 – 1.37x. `anima_merged15` reads the same
  as the base (block 25 dK 3.69x by median, the others 0.91 – 1.24x).
- q and k leave an RMSNorm with unit RMS, so a block's raw |q·k| is at most
  D · max|w_q · w_k| over its norm weights: 2,503 for block 25 (2,451 measured), 23 – 450 for the
  other blocks (21 – 352 measured). The norm weights are equal in the base and the merged
  checkpoints and a LoRA does not train them. This reads a checkpoint without a capture.
- The LoRA gradient against an fp32 pass (four images, σ 0.3, 0.7, 1.0) put block 6 in the table:
  with its S in fp16 the targets of blocks 0 – 5 read 1.33 / 1.65 / 2.59 of the distance they
  have with every call on `s_acc=0`, and 1.05 / 1.13 / 0.96 with block 6 on `s_acc=0`, where a
  rounding-only change of the keys reads 0.82 – 2.13. Block 23 on `s_acc=0` changes nothing there.
  The same meter does not see block 25.

Open: the read on the 40-block checkpoint (the bound from its norm weights first, then the
kernel error on the blocks it singles out).

## Anima: a cross-attention call whose gradient sits in one query row (2026-12-02, cause found 2026-12-05)

What was seen: of the 140 cross-attention calls with gradients in a turbo measurement run, one
reads over 1.5x stock, in the student's forward at σ 1.0 (the forward whose loss is the anchor
regression), in block 13 (once also block 10). The three runs of 2026-12-02 shared a seed and an
image, so it is one draw. On the saved tensors, dQ / dK over stock:

| call | `s_acc=1` | `s_acc=0` |
|---|---|---|
| base, block 13 | 4.70 / 3.66 | 1.17 / 1.08 |
| base, block 10 | 0.55 / 0.71 | 1.38 / 1.11 |
| `anima_merged15`, block 13 | 0.80 / 0.93 | 1.26 / 1.33 |
| `anima_merged15`, block 10 | 0.82 / 1.04 | 1.16 / 1.11 |

The cause: one query row of 4,200 holds 97 – 99% of one head's dQ, and that head 30 – 47% of the
call's. The row's attention sits on one key (largest P 0.68 – 0.81), so no sum over keys averages
its rounding, and the call reads whatever that row drew: its own dQ error is 0.0027 / 0.0040 /
0.0180 under stock / `s_acc=0` / `s_acc=1` in block 13 at σ 1.0, 0.0076 / 0.0104 / 0.0037 in block
10, 0.0084 / 0.0028 / 0.0019 in block 13 at σ 0.75. O is at stock's level on these calls.

A second call of that forward, block 15 at dK 1.5 – 1.6x under both modes, came from the
backward's dO scale and is at 0.96 – 0.98x on the `261205` wheel.

Open: nothing in `s_acc` addresses it; `s_acc=0` on the cross calls reads lower on one of the four
calls above and higher on three. Whether that row belongs to the image or to the model is not
known (one image), and a plain LoRA step at σ near 1 was not read. It touches the anchor term's
gradient of turbo distillation through one block's cross-attention queries and keys.

## MOSS: blocks 0 – 39 run `s_acc=1` above stock's error (2026-12-02)

What was seen, on 62 captured self-attention calls of t2i LoRA steps:

- Under `s_acc=1` the error grows with depth, as the logits do: dK at 1.18x stock by median in
  blocks 1 – 24, 1.57x in blocks 25 – 39, 6.7x in block 40 and 4.0x in block 41, where O is at
  4.0x too. The raw q·k reaches 3,538 in block 40 and 6,745 in block 41.
- With blocks 40 and 41 on `s_acc=0`: O 1.11x, dQ 1.04x, dK 1.36x, dV 1.19x stock by median,
  2.06x on the worst call's dK. A compiled LoRA step on it runs at 910 ms, where fp32
  accumulation runs 939 – 947 and `s_acc=1` on every block 907 – 915 (medians of four and of three runs).
- With blocks 25 – 41 on `s_acc=0`: dK at 1.11x by median; by the kernel times each block left on
  `s_acc=0` gives back about 0.7 ms of a step.
- Taking the mean key off K brings blocks 1 – 39 to 1.1 – 1.2x on dK and block 40 to 1.7x. The
  mean computed inside the step costs 27 ms of the gain; a fixed tensor subtracted costs nothing,
  and the mean of another image at another σ centers as well on blocks 14 and 28.
- Block 41 stays at 3.2x on O with the mean off: four head dims carry 86% of its logit.

What the repo does: `S_ACC_FP32_BLOCKS = {42: (40, 41)}` in `library/moss/model.py` keeps blocks
40 and 41 on `s_acc=0` and gives blocks 0 – 39 `s_acc=1`, in training and generation, t2i and i2i
(the user's choice of blocks, 2026-12-02). `FLASH_ATTN_FP16ACC_FWD=` (empty) in the job's
environment puts every block back on fp32 accumulation.

Open:

- Blocks 25 – 39 run at 1.4 – 1.9x stock on dK. What that does to a trained LoRA is not measured:
  no LoRA gradient against fp32 and no training comparison under the setting.
- i2i calls are not measured: their keys include the reference tokens, and the reference rows
  have calls of their own.
- A constant held per block and subtracted from the keys (a calibrated file, or a tensor carried
  from earlier steps): not built; an outside constant is unread on blocks 29 – 40.
- The LoRA gradient cannot rank S's modes on MOSS: on the bf16 base a rounding-only change of the
  keys moves the early blocks' gradient error as far as a change of mode does. The meter is the
  kernel error on captured calls, or a training A/B.

## CJK vocab pack: no pack carries `join_t5` or `space_t5` yet (2026-12-13)

`HybridT5Encoder` takes two pack json keys since 2026-12-13
([docs/anima/methods/cjk_vocab_pack.md](docs/anima/methods/cjk_vocab_pack.md)):

- `join_t5`: a T5 span right after a routed run is tokenized without SentencePiece's leading
  `▁`, so a quote of rows closes on `".` as stock T5 closes an English quote.
- `space_t5`: a run of whitespace between two routed characters is T5's `▁` among the ids,
  where the pack's tokenizer otherwise leaves no id for it.

No pack has been baked with either, so training and inference still write `▁"` `.` and drop
the space.

Open:

- Bake a pack with `scripts/toolkits/bake_vocab_pack.py --join_t5 --space_t5` and re-encode
  the TE caches (`make preprocess-te ARGS=--overwrite`; each key changes the pack digest).
- Before such a pack ships: the ComfyUI node tokenizes with a run loop of its own and applies
  neither key, and older code reads such a pack as if the keys were absent, with no warning
  (the mapping has no field that refuses it).
- `space_t5` covers every kind of whitespace between routed characters, a line feed
  included, and leaves a space beside a Hangul character alone. Captions that spell a line
  break as a literal backslash-n are not whitespace until `process_escape` runs (inference
  prompts only).
