# Spectrum — Inference Acceleration

Training-free diffusion sampling acceleration via Chebyshev polynomial feature forecasting.
Anima first; the MOSS-Image implementation and its defaults: [MOSS-Image](#moss-image).

Paper: [Adaptive Spectral Feature Forecasting for Diffusion Sampling Acceleration](https://arxiv.org/abs/2603.01623) (Han et al., CVPR 2026, Stanford/ByteDance)

## Quick start

```bash
make test SPECTRUM=1   # same as make test but with Spectrum enabled
```

Or add `--spectrum` to any `inference.py` invocation:

```bash
python inference.py --spectrum \
    --spectrum_window_size 2.0 --spectrum_flex_window 0.25 \
    --spectrum_w 0.3 --spectrum_m 3 --spectrum_lam 0.1 \
    ...  # other inference args
```

## How it works

Standard diffusion runs the full DiT (28 transformer blocks) at every denoising step. Spectrum observes that block outputs are smooth functions of the timestep, so most steps can be predicted instead of computed.

### Per-step decision

```
step i
├─ actual forward?
│  YES → run full DiT, capture block output via hook, update Chebyshev fit
│  NO  → predict block output from polynomial, run only final_layer + unpatchify
```

### Adaptive window schedule

The window size N starts at `window_size` and grows by `flex_window` after each actual forward:

1. Warmup (steps `0 .. warmup-1`): always run full forward to seed the forecaster.
2. Adaptive: actual forward every `floor(N)` cached steps; N += α after each forward.

With 30 steps and defaults (N=2, α=0.25, warmup=6): more actual forwards for quality, moderate speedup.

### SEA schedule (content-adaptive when-to-skip)

The growing window is content-blind — it skips on a fixed cadence regardless of what the prompt is doing at each step. The optional SEA schedule (`--spectrum_schedule sea`) replaces *only the when-to-skip decision* with [SeaCache](https://arxiv.org/abs/2602.18993)'s Spectral-Evolution-Aware metric, while keeping everything else (Chebyshev forecasting, head reconstruction, warmup/stop forcing) identical:

```
once per step, before deciding (x_t is available pre-forward):
  d        = ‖ SEA_σ(x_t) − SEA_σ(x_prev) ‖   (SEA-filtered relative-L1)
  accum   += d
  if accum ≥ δ:  actual forward, reset accum ← 0
  else:          cached step (forecast as usual)
```

`SEA_σ` is a σ-dependent Wiener-like low-pass (`networks/spectrum_sea.py`) that downweights the high-frequency noise component, so the accumulated distance tracks the content the trajectory is moving rather than stochastic detail. On Anima, this filtered input distance predicts the true skip-cost (ρ +0.51) whereas raw latent distance *anti*-predicts it (−0.36) in our own measurements.

Because only the decision changes — the per-step `noise_pred` reconstruction (forecast + head) still runs every step — the sampler-boundary plug-ins (SMC-CFG / mod-guidance) compose unchanged. CFG is irrelevant to the decision: `x_t` is shared across cond/uncond, so one accumulator drives both branches at the cost of a single FFT/iFFT per step (negligible, zero extra DiT forwards).

**The δ knob.** By default (`--spectrum_delta auto`) it self-calibrates on the first generate: the runner dry-runs the growing-window schedule while recording the SEA-distance trace, then binary-searches δ so the SEA arm's post-warmup refresh fraction *matches the window's own* — a like-for-like swap at matched compute, not a free speed re-pick. The calibrated δ is cached in-process and mirrored to `output/spectrum_sea_delta.json`, keyed on the schedule geometry (steps / warmup / stop / refresh_ratio / cfg / sampler / H×W — not the prompt). Pin it explicitly with `--spectrum_delta <float>` for sweeps, or retarget the auto fraction with `--spectrum_refresh_ratio`.

The SEA filter's power-law exponent β is fixed at 2 (the natural-image prior, untuned). The window schedule remains the default; `sea` is opt-in.

### Chebyshev forecasting

For each cached step, features are predicted by:

1. Mapping step indices to τ ∈ [-1, 1].
2. Building Chebyshev basis [T₀(τ), T₁(τ), ..., Tₘ(τ)] via recurrence.
3. Ridge regression: (XᵀX + λI)C = XᵀH (solved via Cholesky).
4. Prediction: h* = [T₀(τ*), ..., Tₘ(τ*)] · C.

Optionally blended with first-order Taylor (Newton forward difference) via weight `w`.

### Cached step fast path

On a cached step, only these layers run:

- `t_embedder` — timestep MLP (tiny)
- `final_layer` — LayerNorm + AdaLN + linear projection
- `unpatchify` — reshape to pixel space

All 28 transformer blocks (self-attn, cross-attn, MLP × 28) are skipped.

## Parameters

| Flag | Default | Description |
|------|---------|-------------|
| `--spectrum` | off | Enable Spectrum acceleration |
| `--spectrum_window_size` | 2.0 | Initial window N |
| `--spectrum_flex_window` | 0.25 | Window growth α per forward |
| `--spectrum_warmup` | 6 | Steps that always run full forward |
| `--spectrum_w` | 0.3 | Chebyshev/Taylor blend (1.0 = pure Chebyshev) |
| `--spectrum_m` | 3 | Number of Chebyshev basis functions |
| `--spectrum_lam` | 0.1 | Ridge regression regularization λ |
| `--spectrum_stop_caching_step` | -1 | Force actual forwards from this step onward (-1 = auto: total_steps - 3) |
| `--spectrum_calibration` | 0.0 | Residual calibration strength (0.0 = disabled) |
| `--spectrum_low_hold` | 0.5 | On a cached step, the low band of the guided x̂0 comes from the last actual forward (0 = forecast only) |
| `--spectrum_remove_noise` / `--no-spectrum_remove_noise` | on | On a cached step, the noise ER-SDE injected is taken out of the forecast's x̂0 |
| `--spectrum_schedule` | window | When-to-skip rule: `window` (growing window) or `sea` (SEA-filtered input-distance trigger) |
| `--spectrum_delta` | auto | SEA threshold for `--spectrum_schedule sea`. `auto` self-calibrates to the refresh ratio; a float pins it |
| `--spectrum_refresh_ratio` | -1.0 | Target post-warmup refresh fraction for SEA auto-δ (≤0 = match the window's own fraction) |

### Residual calibration

On each actual forward, the forecaster's prediction error is measured: `residual = actual_output - predicted_output`. On subsequent cached steps, this residual is added back as a bias correction: `prediction + residual * calibration_strength`.

This captures systematic prediction error that the polynomial fit misses. Inspired by ComfyUI-Spectrum-sdxl's calibrated node. Try `--spectrum_calibration 0.5` as a starting point.

### Low-band hold

A cached step hands the sampler the guided `x̂0 = z − σ·v̂` of the forecast. With `--spectrum_low_hold f` (default 0.5) the low DCT block of that x̂0, the first `f` of the coefficients along each side, is replaced by the same block of the last actual forward's guided x̂0; the forecast supplies the rest. `--spectrum_low_hold 0` gives the forecast alone.

Between two neighbouring steps the low band of x̂0 moves by less than the forecast's error in it. RMS error of a cached step's low band (5 prompts, 28 steps, CFG 4), forecast / held: 0.113 / 0.082 on Euler at σ 0.75, 0.193 / 0.081 on ER-SDE + CNS at σ 0.75, 0.096 / 0.050 at σ 0.33.

The user's read (2026-12-16; 8 captions on Euler, ER-SDE and ER-SDE + CNS, one seed): nearest to the forecast-only render, with body structure kept best (finger counts, a chessboard). Image detail (Laplacian RMS) with the hold is 0.98 / 0.96 / 0.95 of the forecast-only render's (Euler / ER-SDE / ER-SDE + CNS).

On one seed the hold moves the render by image RMS 0.084 to 0.092 (mean over the 8 captions), and a rounding-size change of the latent moves it by 0.072 to 0.081: one pair of renders does not show what the hold did.

The ComfyUI node does the same on each conditioning branch's x̂0, always on (`KSampler (Spectrum)`, `DiT Spectrum Patch`, SPEED; on MOSS-Image `KSampler (Spectrum for MOSS)` and `Spectrum Model Patch (MOSS)`, from 2.15.0).

MOSS-Image (`scripts/moss/generate.py`) has the same flag and default. The band is taken on the un-patchified `(B, 32, 2h, 2w)` grid. RMS error of a cached step's x̂0 against the step's own forward (5 prompts, one seed, 50 steps, CFG 3), hold 0 / 0.5 / 1: 0.168 / 0.148 / 0.145 on Euler, 0.191 / 0.168 / 0.162 on ER-SDE with the injected noise removed.

### Injected noise under ER-SDE

ER-SDE adds noise to the latent at every step. An actual forward sees that noise and its x̂0 leaves it out. A cached step's `x̂0 = z − σ·v̂` takes `v̂` from features stored before the noise was drawn, so the noise stays in x̂0; and because the stored features differ by the noise swapped in between their own forwards, the forecast extrapolates that too.

Both parts are known. The sampler keeps `E`, the part of the latent that came from injected noise, carried through its own step; every actual forward j stores `E_j/σ_j`, its share of the velocity. With the forecast's weights `c_j` over the stored features, normalised to sum to one, a cached step subtracts `E − σ·Σ c_j·E_j/σ_j` from the forecast's x̂0 (`SpectrumPredictor.noise_error`), and the low-band hold is applied after it. No forward is added and nothing is fitted or calibrated per schedule.

It acts under `--sampler er_sde`, with or without `--cns`, and is skipped with `--spectrum_calibration`. Euler renders are unchanged. Image detail is level with the removal off; the default rests on the user's read of paired renders (2026-12-17; 8 captions, 3 seeds, ER-SDE + CNS).

The ComfyUI node does the same, always on, under its own `er_sde_cns` and ComfyUI's `er_sde` (from 2.14.1; it records the sampler's noise draws and leaves the sampler as it is), and on MOSS-Image from 2.15.0. MOSS's `generate.py` has `--spectrum_remove_noise` too, on by default.

### Tuning for more aggressive speedup

```bash
# ~5x speedup (fewer forwards, may reduce quality)
--spectrum_window_size 2.0 --spectrum_flex_window 3.0 --spectrum_w 0.7
```

Higher `flex_window` → faster window growth → fewer forwards. Increase `w` toward 1.0 when pushing more aggressive acceleration to rely more on the Chebyshev fit.

## Implementation

| File | Role |
|------|------|
| `networks/spectrum.py` | Anima integration: `SpectrumPredictor`, `spectrum_denoise()`, `_spectrum_fast_forward()` |
| `networks/spectrum_sea.py` | SEA-schedule helpers: `sea_filter` (σ-dependent Wiener low-pass), `l1rel` distance, `solve_delta_for_refresh_ratio` |
| [ComfyUI-Spectrum-KSampler](https://github.com/sorryhyun/ComfyUI-Spectrum-KSampler) | ComfyUI custom node: drop-in KSampler replacement |
| `networks/spectrum_forecast.py` | Core algorithm (vendored from upstream `src/utils/basis_utils.py`): `ChebyshevForecaster`, ridge regression, polynomial evaluation |

The integration uses `register_forward_pre_hook` on `Anima.final_layer` to capture block outputs without modifying the model class. Separate forecasters are maintained for conditional and unconditional (CFG) passes.

### ComfyUI custom node

The `SpectrumKSampler` node (`KSampler (Spectrum)`) is a drop-in KSampler replacement. It works with any ComfyUI sampler (er_sde, euler, dpm, etc.) because the caching logic is transparent to the sampling loop.

Wiring: The node installs a `model_function_wrapper` on a cloned model. ComfyUI's sampling pipeline calls this wrapper once per step with both cond and uncond batched together (via `calc_cond_batch`). The wrapper decides actual vs cached per step by tracking sigma changes:

```
ComfyUI sampling loop (any sampler)
  └─ model(x, sigma)
       └─ sampling_function()  — handles CFG
            └─ calc_cond_batch()  — batches cond+uncond into one forward
                 └─ model_function_wrapper(apply_model, args)  ← our hook
                      ├─ actual step: apply_model() → hook captures features → update forecasters
                      └─ cached step: predict features → t_embedder + final_layer + unpatchify → calculate_denoised
```

- `args["cond_or_uncond"]` tells us which batch elements are cond (0) vs uncond (1) — separate forecasters per type.
- Step transitions are detected by sigma value changes.
- `calculate_denoised(sigma, v_pred, x)` converts the fast-forward velocity output to denoised x, matching the normal model path.
- Chains with existing wrappers (FlashAttention4, TorchCompile) since those operate at different levels (`transformer_options` and `WrappersMP.APPLY_MODEL` respectively).

## MOSS-Image

On by default in `scripts/moss/generate.py` (`--no-spectrum` runs every step in full): 2.6× at
50 steps with the default `flex_window 0.5`. Code: `library/moss/spectrum.py`, test
`tests/test_moss_spectrum.py`.

- **Forecast target**: the image-token hidden state after the last of the 42 blocks, before
  `final_norm_video`. A forecast step runs only `time_conditioning` and `head`, skipping the
  blocks and the text refiner.
- **Same estimator and schedule as Anima**, re-implemented without importing `networks/`:
  `SpectrumPredictor`'s Chebyshev ridge fit blended with a first-order Taylor step, and the
  growing window, precomputed from the step count. No SEA schedule.
- **Cond and uncond are separate trajectories**: rows are stacked `[cond…, uncond…]` and each
  row is forecast from its own history, so the skip-22 uncond stays apart.
- **Defaults** (`GenerateRequest`): window 2.0, `flex_window` 0.5 (0.25 / 0.5 / 1.0 = 22 / 19 /
  16 full forwards of 50 steps), warmup 6, full forwards from `steps − 3` on, `w` 0.3, degree
  3, λ 0.1.
- DAVE lands on full steps only (forecast steps run no blocks); see [dave.md](dave.md#moss-image).
- MOSS sets its layout at σ 0.87–0.80 (steps 22–28 of 50); the default schedule puts four of
  its 19 full forwards in that band and held up against the alternatives in private runs.
- ComfyUI: **KSampler (Spectrum for MOSS)** in the Spectrum node pack.
