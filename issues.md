# Issues

Problems found that are not fixed and that no plan covers yet. One entry each: what was seen,
where it was counted, what it touches. An entry leaves this file when it is fixed or when a plan
takes it up.

The three entries below are about one setting: the accumulation of S = QKᵀ in the sm_120
FlashAttention build ([docs/moss/optimization/fa2_sm120.md](docs/moss/optimization/fa2_sm120.md)).
`s_acc=1` sums QKᵀ in two fp16 accumulators of 64 head dims, `s_acc=0` in fp32. The kernels do
what they are built to do; the entries are about which calls of which model can take `s_acc=1`.
Numbers are the error against fp32 SDPA over stock FlashAttention's on the same tensors, from
private measurements of 2026-12-02 (`finished/int8_train/reports/fa2_anima_all.md` and
`fa2_qks2.md` in the private research checkout).

## Anima: which self-attention blocks take `s_acc=1` (2026-12-02)

What was seen, on the attention calls of int8 turbo iterations on `anima-base-v1.0` (9 forwards:
student, fake and teacher, σ 0.34 – 1.0; 9 self calls a block, 5 with gradients):

- Block 25's self-attention under `s_acc=1`: dK at 2.2 – 7.4x stock on every forward, O at 1.1 –
  1.7x, dV at 1.2 – 2.7x. Its raw q·k reaches 2,450 before the 1/√128 scale; every other block
  stays under 350. On `s_acc=0` it reads 0.93 – 1.00x on dK.
- Blocks 6 and 23 are the next ones up, by median: block 6 dK 1.22x and dV 1.36x, block 23 O 1.37x
  and dK 1.23x. The other blocks' medians are within 0.81 – 1.23x on every output.

What the repo does: `S_ACC_FP32_SELF_BLOCKS = {28: (25,)}` in `networks/attention_dispatch.py`
keeps block 25's self-attention on `s_acc=0` and gives every other call of the 28-block base
`s_acc=1`. A depth that is not a key of the table gets no `s_acc` on any call.

Open:

- Blocks 6 and 23 stay on `s_acc=1`. Each block moved to the table costs about 0.55 ms of a LoRA
  step. What their error does to a LoRA's gradient on real steps is not measured.
- The 40-block Anima-2.9B is not measured, so it runs without the 4% this setting takes off a
  step. Its table entry needs the same read on every block.
- The table was read on the base weights. A merged checkpoint or a trained LoRA could move another
  block's logits to block 25's size; not measured.
- A LoRA step and a render under the setting are not measured: the LoRA step A/B (393 → 377 ms)
  and the renders ran with block 25 on `s_acc=1` too.

Measured since: a turbo iteration under the setting is 152.0 ± 11.8 ms shorter than with every
call on `s_acc=0` (about 4.3 s an iteration, 80 iterations, the two alternated in one process),
where `s_acc=1` on every call, block 25 included, read 158.0 ± 9.5. Leaving block 25 out costs
nothing the two runs can show.

## Anima: one cross-attention call at σ 1.0 reads far from stock (2026-12-02)

What was seen, in the same measurement: of the 140 cross-attention calls that carry gradients, one
a run reads over 1.5x stock, each time in the turbo student's forward at σ 1.0 (the forward whose
loss is the anchor regression), in block 13 (once also block 10):

| run | `s_acc=1`, dQ / dK | `s_acc=0`, dQ / dK |
|---|---|---|
| first | 3.95 / 3.50 | 1.31 / 1.22 |
| second | 1.70 / 1.35 (block 10: 1.83 / 1.33) | 1.70 / 1.35 (block 10: 3.86 / 2.34) |
| third | 5.29 / 4.27 | 1.91 / 1.55 |

- Repeating each arm on the same tensors gives the same ratios, and the fp32 `dq_accum`
  (`FLASH_ATTN_FP16ACC_DQ=32`) reads 1.82 / 1.55 where the default reads 1.91 / 1.55.
- O is at 0.94 – 1.01x on these calls, and the cross calls' raw q·k stays under 100 in every block.
- Block 13's cross calls of the other four gradient forwards (σ 0.34 – 0.75) read 0.65 – 1.27x.
- Stock's own error on that dQ is 2.6 – 3.3e-3 (relative L2).

Open: the cause. It is not S's mode alone, since `s_acc=0`, the wheel's default, is
1.2 – 3.9x stock on the same calls; the logits are small and the fp16 `dq_accum`
changes nothing. Not checked: the shape of dO at that forward against the backward kernel's
per-head scale of dO, and whether a plain LoRA step at σ near 1 shows it.

It touches the anchor term's gradient of turbo distillation through one block's cross-attention
queries and keys. Renders are not affected (O).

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
