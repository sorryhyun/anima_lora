# DP-DMD (Turbo Anima) — diversity-preserved few-step distillation

Distills the CFG=4 Anima teacher into a few-step LoRA student via
Diversity-Preserved Distribution Matching Distillation (Wu, Li, Zhang, Ma —
arXiv:2602.03139). The output is a plain LoRA: load it through the normal LoRA path
and run `--infer_steps` matched to `student_steps` (currently 4) with `--cfg 1.0`
(CFG is baked in).

Structure and math: `docs/anima/structure/turbo.md`.

- Training: `library/anima/turbo/` (`loop.py`; entry `scripts/distill_turbo/distill.py`) — bespoke single-GPU loop
  (bypasses `train.py`/accelerate).
- Harness: `networks/methods/turbo_dmd.py::TurboDMDNetwork` — two `LoRANetwork`
  stacks (student + fake) view-toggled on one frozen DiT.
- Config: `configs/methods/turbo.toml` — bespoke sectioned schema read only
  by the script. Don't `print-config METHOD=turbo` (the flat method+preset merge
  doesn't apply here). CLI flags override TOML values.

## Quick start

```bash
make turbo                                       # configs/methods/turbo.toml defaults
make turbo ARGS="--int8 off --stream bf16"       # bf16 base
make turbo ARGS="--student_rank 128 --iterations 5000"
make turbo ARGS="--single_prompt_idx 0"          # single-prompt overfit
make turbo PRESET=graft                           # a preset's blocks_to_swap / sample_ratio / gradient_checkpointing carry over
make turbo ARGS="--no-band --p_last 0"           # the loop before the 2026-12-08 recipe

make test TURBO=1                                   # infer latest student LoRA @ 4 steps, cfg=1.0
```

A ready-made 4-step student is published at
[huggingface.co/sorryhyun/anima-turbo-4step](https://huggingface.co/sorryhyun/anima-turbo-4step);
point `--lora_weight` (or `make test TURBO=1`'s `output/ckpt/`) at its `.safetensors`.
The published student was trained with terms the loop no longer has (the GAN, L_CDM, MFD, the
transition-aware fake and the dynamic schedule); `make turbo` now runs the base DP-DMD loop only.
A TOML that sets a removed key to a non-default value is refused (`library/anima/turbo/config.py::_REMOVED_KEYS`).

`make turbo` honors `PRESET` (translates `blocks_to_swap` /
`gradient_checkpointing` / `sample_ratio` from `configs/presets.toml` into CLI
flags) and appends `ARGS` last so user overrides win. The output is
`output/ckpt/<output_name>.safetensors` plus the standard `.snapshot.toml` (and a
per-run resolved-config snapshot in the TB log dir). The student composes with
concept LoRAs linearly (ranks add), like LCM-LoRA with a style LoRA.

## Per training step

Three views share one frozen DiT, toggled per forward by `TurboDMDNetwork.set_view`:
teacher (both LoRA stacks off), student (student on), fake (fake on).

1. Teacher K-step CFG anchor (no grad): `k_anchor` Euler steps on the
   `teacher_anchor_steps` grid from a shared `ε` give `v_target = (ε − z_tk) / (1 − t_k)`.
   With `anchor_cache` set, `ε` and `v_target` are read from the cache instead.
2. Student rollout. Step 0 (from `ε`, σ = 1) regresses on `v_target`; that term
   is backwarded at once and the graph severed. The loop draws a grad step g: the last
   step with probability `p_last`, otherwise uniform over 1..N−2 (`p_last = 0`: g ~
   U{1..N−1}). Steps 1..g−1 run under no_grad, and only step g's x0-prediction
   `x_g − σ_g·v_g` carries grad.
3. DMD on `x_θ`: CFG-guided teacher against the cond-only fake at a query level τ_DM,
   applied as `loss = (grad_signal · x_θ).mean()`. With `band` on, τ_DM ~ U(σ_{g+1}, σ_g),
   the grad step's own interval; with it off, τ_DM ~ U[0, 1). `grad_clip` runs once on the
   accumulated student grad.
4. Fake update: `fake_steps_per_student_step` flow-matching steps on `x_θ.detach()`,
   each on fresh (τ, ε), τ in the same interval when `band` is on.

Derivation, sign convention and the view chain: `docs/anima/structure/turbo.md`.

The teacher's CFG unconditional input, for the anchor and the DMD real score, is
`teacher_negative` encoded at startup through Qwen3 and the DiT's LLM adapter (the text
encoder is freed before the DiT loads). `turbo.toml` sets `make test`'s negative prompt.
Empty, it is the T5("") sidecar (`library/anima/uncond.py`). It is never a zero tensor: a
zero crossattn is out of distribution, and its `v_real_uncond` amplified at (α−1)=3× drives
the student off-manifold (saturated white output). The fake stays cond-only.

### The 2026-12-08 recipe: band, last step, negative prompt

`turbo.toml` turns on three settings that came out of private runs on a merged-soup teacher,
warm-started from the v1.2b delta (below), 1 000 iterations each, judged on blind pairs:

- `teacher_negative` and `p_last = 0.5` came in together, so their separate effects have not
  been measured. The run with both read 12 of 12 over its untrained warm start.
- `band = true` (AnyFlow 2.0's local band, arXiv 2612.05524): a grad step's DM query and its
  fake updates both stay inside the σ interval that step covers at inference, so each grad
  step's fake tracks the student's output only at the levels it is queried on. Added to
  the run above, it read 22 of 23 over that run. It raises step 1's gradient (σ 0.9 → 0.75):
  the mean pre-clip norm went from 0.26 to 0.59, and 22 of 235 iterations went over
  `grad_clip` against 1. Steps 2 and 3 barely moved. Which of the two, the levels or that push,
  makes the gain has not been separated.

The fake head-start (`fake_warmup_steps`) keeps drawing over the whole range.

A fake (critic) head-start runs `fake_warmup_steps` fake-only updates before the main
loop, so the critic is calibrated before the student LR warmup ends; it removes the
early `grad_signal_rms` spike (~step 50). The student is untouched during it.

## Warm start from an extracted delta (optional)

The shipped recipe cold-starts from `weight_svd`. `[network] student_init_weights` /
`fake_init_weights` instead seed the stacks from a plain LoRA checkpoint (Hub v3 was
trained this way; on merged14 a warm start from Hub v3 regressed under the v1 recipe in
a private experiment). `warm_start_plain_lora`
(`networks/methods/turbo_dmd.py`) reconstructs the file's exact ΔW per runtime module
(re-fusing defused q/k/v), SVD-truncates it to the stack's rank, and writes
`lora_down`/`lora_up`. File rank may differ from the network's in either direction.
Modules absent from the file keep their constructed init.

The usual seed is the official turbo v1.2b release delta, extracted against the base
DiT with every weight group the release moves (attention and MLP linears, both adaln
projections, `final_layer.linear`):

```bash
python scripts/toolkits/extract_delta_lora.py \
    --tuned models/diffusion_models/anima-turbo-v1.2b.safetensors \
    --rank 96 --act_scales networks/calibration/act_scales_base_4step.safetensors \
    --include_adaln --include_adaln_down --include_final \
    --out models/extracted/anima_turbo_v1.2b_delta_r96_asvd_all.safetensors
```

The stacks take all of it at `student_rank = 96` / `fake_rank = 96` (alpha 220.45, so
alpha / √rank is 22.5), `adaln_rank = 96`, `adaln_alpha = 220.45`, `train_adaln_down = true`
and `train_final = true`; without the last two the adaln down-projections and the final layer
stay at the base's. At rank 96 with these targets the loop fits a 16 GB card only with the
partitioner recomputing and `int8_save = false`: on fp16 blocks and fp32 stacks it peaks at 12.4 GB,
3.0 s an iteration, at `activation_memory_budget` 0.2, and at 0.3 (`turbo.toml`'s) a run peaked at
15.0 GB over 7 500 iterations on a FlashAttention wheel before `261229`, which takes about 0.5 GB more.
`--grad_ckpt` fits in 6.9 GB at a second forward per grad pass.

Prefer the `_asvd` file (activation-whitened extraction, `--act_scales`): same rank and
size as the plain SVD extraction, and a rank-96 ASVD delta reconstructs about as well as
a plain rank-128 one. The official turbo is a working few-step map but mode-collapsed;
DP-DMD's anchor has to re-expand the modes.

### The 10k warm-start recipe

The recipe of our present student, on a merged-soup teacher (`dit_path` / `dit_nonquant_path`), against
`turbo.toml`:

| Key | Value |
|---|---|
| `iterations` / `save_every` | `10000` / `2500` |
| `student_init_weights`, `fake_init_weights` | the v1.2b file above |
| `student_down_init`, `fake_down_init` | `kaiming` |
| `adaln_rank`, `adaln_alpha` | `96`, `220.45` |
| `train_adaln_down`, `train_final` | `true` |
| `student_lr`, `fake_lr` | `2.5e-5` |
| `dm_palette_weight`, `dm_palette_schedule` | `0.3`, `cosine` |
| `anchor_cache` | a cache of the whole set, 2 draws (below) |
| `validate_every_n_steps` | `0` |

It takes about 8 h 30 min on a 16 GB card. The lr belongs to the length and the warm start: `turbo.toml`'s
`5e-5` is for its 1 000 iterations from the `weight_svd` cold start.

`fake_init_weights` normally points at the same file, so the critic starts calibrated to
the warm-started student.

Constraints. Warm start is mutually exclusive with `*_down_init = "weight_svd"`
(config validation rejects it; set `student_down_init = "kaiming"`). It runs after
`.to(device)` (SVD on-device) and before `compile_dit_blocks` traces the forwards. A
MoE checkpoint is refused. Rank warm-started checkpoints by rendered
4-step grids, not `fm_mse`.

## Config surface (`configs/methods/turbo.toml`)

Sectioned, bespoke. Every key is also a CLI flag named after its `TurboConfig` field
(`--student_steps` for `dmd.student_steps`; `library/anima/turbo/config.py`), and
the flag wins over the TOML. A key the TOML leaves out takes the same value from the code. The exceptions are
`DERIVED_DEFAULTS` there: the DiT paths, the alphas and the adaln rank (they follow the rank), and the down inits. The shipped defaults:

| Section | Key | Default | Notes |
|---|---|---|---|
| top | `output_name` | `anima_turbo` | output stem under `output/ckpt/` |
| top | `iterations` | `1000` | the v1 length (private experiment); Hub v3 ran 10k from a warm start |
| top | `dit_path` / `dit_nonquant_path` | int8 GPTQ file / bf16 DiT | forward copies and bf16 weights (`docs/anima/optimizations/int8.md` § Forward copies) |
| top | `activation_memory_budget` | `0.3` | compile partitioner's saved-activation fraction; below 1 it recomputes in the backward. Ignored under `--grad_ckpt` |
| top | `int8` / `stream` | `stream` / `fp32` | teacher, student and fake forwards on the int8 base and the fp32 residual stream (`docs/anima/optimizations/int8.md`, `fp32_stream.md`). The output is a normal LoRA either way |
| `[network]` | `student_rank` / `fake_rank` | `96` / `96` (alpha `220.45` / `220.45`) | `fake_rank ≥ student_rank` (fake is a score tracker, capacity ceiling on DM strength); a warm start takes the r96 delta whole, and a lower rank SVD-truncates it |
| top | `block_dtype` | `fp16` | The frozen blocks hand on fp16 values, and the int8 kernels take calibrated input means off, as generation does (`docs/anima/experimental/fp16_training.md`). It needs the fp32 stream and our FlashAttention wheel; without them the blocks run in `bf16` and the log says so. `bf16` peaks about 0.5 GB lower |
| top | `int8_save` | `false` | `true` keeps every int8 output that carries a LoRA down for the backward; `activation_memory_budget` does not reach those. `false` lets the budget recompute some. Rank 96 with every target on and `lora_dtype = "fp32"` runs out of 16 GB with it on |
| `[network]` | `lora_dtype` | `fp32` | dtype of both stacks' trained weights and AdamW moments. In `bf16` an update under half a weight's last bit is lost and the second moment hardly decays, so `fp32` steps further at the same `student_lr` / `fake_lr`. `fp32` takes about 3 GB more at rank 96 with every target on. The file is saved in bf16 either way. Runs before 2026-12-26 were bf16 |
| `[network]` | `train_adaln` / `adaln_rank` / `adaln_alpha` | `true` / `16` / `90` | adaln LoRA on student + fake (`docs/anima/methods/adaln.md` §Turbo) |
| `[network]` | `train_adaln_down` / `train_final` | `false` / `false` | also target the fused adaln down-projection (at the adaln rank and alpha; needs `train_adaln`) and `final_layer.linear` (rank `min(rank, 64)`), on both stacks. The student ships them as `adaln_modulation_{branch}_1` and `final_layer_linear` |
| `[network]` | `student_down_init` / `fake_down_init` | `weight_svd` / `weight_svd` | cold start: LoRA down from the base weight's top singular directions (code default `kaiming`, as a warm start needs) |
| `[network]` | `student_init_weights` / `fake_init_weights` | `""` (off) | warm start from an extracted delta (below); excludes `weight_svd` |
| `[dmd]` | `student_steps` (N) | `4` | Euler steps the student rolls; inference matches (`--infer_steps 4`) |
| `[dmd]` | `teacher_cfg` (α) | `4` | CFG scale baked into the teacher anchor + DMD real score (Anima prod CFG=4) |
| `[dmd]` | `dm_x0_norm` | `true` | per-sample x0-space magnitude normalization of the DM grad |
| `[dmd]` | `norm_floor` | `0.05` | clamp_min for the `dm_x0_norm` denominator (latent scale) |
| `[dmd]` | `dm_palette_weight` | unset (code default `1`) | weight of the DM gradient on the latent's four palette / light / layout directions (those of [`palette_loss_weight`](../experimental/vae_calibrated_loss.md)), at every grad step, after `dm_x0_norm`; the step-0 anchor keeps its whole loss. `1` is off. Stamped as `ss_turbo_dm_palette_weight` |
| `[dmd]` | `dm_palette_schedule` | unset (code default `"constant"`) | `cosine` raises `dm_palette_weight` to `1` over `iterations` on a half cosine (`0.3`: 0.40 at a quarter of the run, 0.65 at half); `constant` holds it. Stamped as `ss_turbo_dm_palette_schedule` when `cosine` |
| `[dmd]` | `teacher_negative` | `make test`'s negative prompt | the teacher's CFG unconditional input, for the anchor and the DMD real score; `""` is the T5("") sidecar. Stamped as `ss_turbo_teacher_negative` |
| `[dmd]` | `p_last` | `0.5` | probability that an iteration's grad step is the last step; the others draw uniformly from 1..N−2. `0` draws g ~ U{1..N−1} |
| `[dmd]` | `band` | `true` | DM query and fake renoise levels drawn inside the grad step's interval (σ_{g+1}, σ_g) instead of over [0, 1); the fake head-start keeps the full range |
| `[dpdmd]` | `k_anchor` (K) | `7` | teacher steps rolled to the diversity anchor; must end on the student's σ₁ (below) |
| `[dpdmd]` | `teacher_anchor_steps` | `28` | teacher σ-grid the K is counted against |
| `[dpdmd]` | `div_weight` (λ) | `0.1` | weight on the first-step diversity MSE; `0` skips the teacher anchor (its `2·k_anchor` teacher forwards per step) and the diversity term |
| `[dpdmd]` | `anchor_only` | `false` | train step 0 on the anchor regression alone: no rollout, no DM, no fake update or warmup |
| `[dpdmd]` | `anchor_cache` | `""` | directory of cached anchor targets (below); the run then trains on the cached samples only |
| `[optim]` | `student_lr` / `fake_lr` | `5e-5` / `5e-5` | under the cosine (to 0.1×) from the `weight_svd` cold start; 2e-4 rendered worse (private experiment, `1112_1110`). `fm_mse` is anti-correlated with quality; rank by rendered 4-step samples |
| `[optim]` | `fake_steps_per_student_step` | `4` | keep the fake ahead of the moving x_θ |
| `[optim]` | `fake_warmup_steps` | `200` | fake (critic) head-start before the main loop — kills the early grad_signal_rms spike (~step 50); `0` = off |
| `[optim]` | `grad_clip` | `1.0` | grad-norm cap (both nets) |
| `[optim]` | `lr_schedule` / `grad_accum` | `cosine` / `1` | shape after the 2 % linear warmup (student, fake); iterations per student optimizer step |
| `[ema]` | `window` | `0.2` | student EMA span as a fraction of the run (0 = off); the EMA is the checkpoint that ships. Under `lr_schedule = "constant"` it is a fraction of the updates; under `cosine`, of the summed LR (each update decays the shadow by `decay ** (lr / mean lr)`; 0.2 reaches back about 45 % of the updates) |
| `[sampling]` | `t_distribution` | `uniform` | τ sampling for the fake update + warmup (or `sigmoid`) |
| `[sampling]` | `flow_shift` | `3.0` | σ-schedule shift for the student/teacher Euler grids (matches inference; the `k_anchor` σ is shift-coupled, so change both together) |

Validation enforces `student_steps ≥ 2` and `1 ≤ k_anchor < teacher_anchor_steps`.
`div_weight = 0` leaves step 0 with no loss (a warning, not
a refusal: step 0 then stays at its init).

`k_anchor / teacher_anchor_steps` sets the σ the diversity anchor lands at; the step
count sets only how finely the teacher integrates to it, and its cost. The anchor target
is the teacher's mean velocity over σ [σ_K, 1], and step 0 applies it over [σ_1, 1], so K
has to end on the student's first boundary σ_1: at 4 steps and shift 3 the grid is σ 1 → 0.9
→ 0.75 → 0.5 → 0, so 7 of 28 lands on σ 0.9 (the earlier 6 of 12 and 14 of 28 both ended at
σ 0.75 while step 0 covered only 1 → 0.9). `setup.build_run` logs a warning when σ_K ≠ σ_1. `div_loss` measures how well the student hits the anchor, not
how diverse the anchor is — pose diversity shows only in sample grids (the
PE-pooled metric is blind to pose).

### Anchor target cache

The anchor target depends only on the prompt, the noise and the frozen teacher, so it can be
rolled once instead of costing `2·k_anchor` teacher forwards every iteration. Build it from the
run's own TOML, so its teacher is the run's:

```bash
make daemon-run ARGS="--queue -m scripts.distill_turbo.anchor_cache \
    --config configs/methods/turbo.toml --out post_image_dataset/turbo_anchor_cache/<name> \
    --prompts 500 --draws 2"
```

The builder reads the teacher settings (`dit_path`, `dit_nonquant_path`, `int8`, `int8_file`,
`stream`, `teacher_cfg`, `flow_shift`, `k_anchor`, `teacher_anchor_steps`, `teacher_negative`),
`data_dir` and `seed` from `--config`. A flag of the same name overrides each one. An int8 teacher
runs with `--int8_mean` as in generation (`optimizations/int8.md`; on for a new cache, fixed by its
first build), as the training teacher does on fp16 blocks. It writes
`--draws` targets for each of `--prompts` samples of `data_dir` (0: all of them). It resumes
where it stopped, and `--grow` / a larger `--draws` extend a cache in place. The noise of a pair
is regenerated from a seed hashed from (seed, sample key, draw), so only the target is stored,
and a cache built at another `k_anchor` with the same seed uses the same noise.

A run reads it with `dpdmd.anchor_cache = "<dir>"` and then trains only on the cached samples
of its `data_dir`; epoch e reads draw e mod `draws`. `manifest.json` records the teacher. A cache
rolled at another `k_anchor`, `teacher_anchor_steps`, `flow_shift` or `teacher_cfg` is refused.
Another DiT, int8 mode, stream or negative prompt only gets a warning, because the run's DMD real
score still uses the run's own teacher. With `anchor_only`, an iteration is then one student
forward and backward, and the fake stack is not built.

## Inference: step count

The student is trained at `student_steps` (currently 4), so
`--infer_steps 4 --cfg 1.0` is the matched schedule. An under-trained
student behaves like a continuous velocity field (the DMD loss is trained at random
τ; only step 0 is grid-anchored), so it can integrate better at more Euler steps
than it was trained for. At 2 steps a single `0.75→0` Euler jump crosses the entire
detail-forming band below σ≈0.5 (where Anima's x0 prediction goes from
recognisable at σ≈0.75 to essentially final at σ≈0.45, per our own probes); 4 steps get function
evaluations at σ 0.75 and σ 0.5. If a
checkpoint looks better at more steps than its trained grid, that's the tell that
distillation hasn't reached a true N-step map yet — train longer or raise
`student_steps`. Keep `--cfg 1.0` at any step count (CFG is baked in).

## Reading the metrics

Trigger fake interventions on `dm_rel_gap` ↑ / `dm_cos` ↓, not on `fake_loss` ↑ (a
rising fake loss against a sharpening student is the expected equilibrium). The DMD
surrogate loss value is a gradient vehicle with a random sign, not a loss to read. The
live TB scalars:

| TB scalar | Read |
|---|---|
| `div_loss` | `‖v_first − v_target‖²` — first-step diversity MSE (pre-weight). Falling = step-1 velocity converging on the diverse teacher anchor. |
| `dm_rel_gap` | `rms(τ·Δ_dm)/rms(τ·v_real_dm)` — fraction of the teacher score the gap still is. ↑ = fake lagging. |
| `dm_cos` | `cos(v_fake_dm, v_real_dm)` — →1 healthy; ↓ = fake pointing the wrong way (worse than a magnitude miss). |
| `dm_mag_ratio` | `rms(v_fake)/rms(v_real)` — ≈1 healthy. |
| `x_pred_std` / `v_student_rms` | collapse → 0 or runaway up = student exploding (`v_student_rms` leads). |

### Where to read them from

- `make run-status` — `step N/total`, it/s, ETA, last losses, last checkpoint,
  and whether the run is `RUNNING` / `OK` / `ERROR` / `DEAD` (no `run_end` and the
  pid is gone). Defaults to the newest run; `RUN=<output_name|job id>` picks one,
  `ARGS="--list"` reports all, `ARGS="--json"` for a machine-readable digest. The
  stream is `output/daemon/jobs/<id>/progress.jsonl` for a daemon job (`make turbo
  --queue`, `make daemon-run`) and `output/logs/progress/<output_name>.progress.jsonl` for an
  inline run (`--no_log` disables it).
- The console — the tqdm postfix on a TTY; redirected or daemon-headless, the
  same numbers come out as a greppable `step N/total … it/s … ETA` line at
  `log_interval` cadence (`grep '^.*step ' run.log`).
- `make export-logs RUN=output/logs/<run> SUMMARY=1` — max step + last value
  per TB tag, when you want every scalar rather than the loop's headline set.
- `grad_steps.jsonl` in the TB run dir — one row per iteration: pre-clip grad norms
  (student, fake) beside that iteration's DM query σ_a, grad-step σ and `g`. The TB `grad_norm_*` scalars are interval means and cannot be
  paired with the draw.

## Loop gotchas

- **A key in the wrong TOML section falls back to the shipped value.** The log names it at startup
  (`turbo config: not read by the loop`). Verify every arm via the `ss_turbo_*` safetensors metadata or the `.snapshot.toml`, and
  read the snapshot's `# source config:` line — GUI/daemon runs read
  `configs/gui-methods/custom/turbo.toml`, not `configs/methods/turbo.toml`.
- **Resume.** `--resume auto` picks up `<output_name>_resume.pt`: both stacks, their optimizers and
  schedules, the RNG and the EMA. A bundle written before 2026-12-30 holds no EMA, so the EMA starts again
  from the resumed weights (the log says so).
- **Diversity can plateau with every DM scalar healthy** — pose diversity shows only in grids.

## Limitations & composition

- Plain-LoRA bake is the hard constraint. Anything needing a step-size or
  per-t input at inference (Shortcut / MeanFlow Δt-conditioning, timestep-conditioned
  T-LoRA — its mask is training-only)
  gives nothing after the bake.
- Spectrum: incompatible by construction — Spectrum's Chebyshev cache assumes
  ≥16 steps. Don't stack.
- Mod guidance: not characterized on turbo students (they also move the adaln
  modulation pathway the guidance steers through).
- Block swap. The student rolls `N` forwards and the teacher `K` anchor
  forwards per step, with graphs alive across them. Each forward calls
  `rewind_block_swap()`, which undoes the last forward's moves on the same device
  slots, and a backward first seeks to where it starts
  (`library/runtime/offloading.py::ModelOffloader`, `rewindable`). The default
  config keeps swap off: it costs about 1.5x step time for 1 GB of peak. No full
  student has trained on it.

## References

- Wu, Li, Zhang, Ma — arXiv:2602.03139, *Diversity-Preserved Distribution Matching
  Distillation*. Reference impl: `dpdmd/train_sd35_dpdmd.py` (SD3.5-M, flow-matching).
- `_archive/proposals/dpdmd.md` — the DP-DMD proposal.
- `docs/anima/structure/turbo.md` — structural walkthrough: the diversity-anchor / DMD
  gradient split, the flow-matching velocity↔x0 conversion, and the sign convention.
- `_archive/proposals/dmd2_decoupled_improvements.md` — CA-era decision log.
