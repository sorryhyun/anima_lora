"""Turbo Anima — DP-DMD distillation.

Trains an N-step LoRA student against the CFG=4 Anima teacher with Diversity-Preserved
DMD (arXiv:2602.03139) and a co-LoRA fake score model: step 0 regresses on the teacher's
mean velocity over its own interval (the anchor), the later steps take the DMD gradient.
``dpdmd.anchor_only`` trains step 0 alone, from a target cache if one is given. Knobs and ops:
``docs/anima/methods/turbo.md``; structure and math: ``docs/anima/structure/turbo.md``.

Config:   ``configs/methods/turbo.toml`` (CLI flags override TOML values).
Entry:    ``python -m scripts.distill_turbo.distill`` (``make turbo``); the anchor cache's builder is
``python -m scripts.distill_turbo.anchor_cache``.

Module map:

* :mod:`library.anima.turbo.loop`         — main loop (``run_loop``) and the
  per-iteration orchestration, logging, checkpoints.
* :mod:`library.anima.turbo.setup`      — ``build_run``: model, stacks, compile,
  optimizers, data, logging.
* :mod:`library.anima.turbo.context`    — ``RunContext`` (the built run state).
* :mod:`library.anima.turbo.steps`      — per-step DP-DMD loss terms and updates.
* :mod:`library.anima.turbo.config`     — ``TurboConfig`` field table → argparser,
  CLI/TOML resolver, validation.
* :mod:`library.anima.turbo.primitives` — LR scheduler.
* :mod:`library.anima.turbo.warmup`     — fake (critic) head-start
  (``fake_warmup_steps``) before the main loop.
* :mod:`library.anima.turbo.anchor_cache` — anchor target cache: builder and
  dataset.
* :mod:`library.anima.turbo.metrics`    — GPU-side accumulators + single-sync
  log flush.
* :mod:`library.anima.turbo.resume`     — crash-resume state.
* :mod:`library.anima.turbo.diversity`  — same-prompt diversity validation.

Output: ``<output_dir>/<output_name>.safetensors``, a plain LoRA (``make test TURBO=1``).
"""
