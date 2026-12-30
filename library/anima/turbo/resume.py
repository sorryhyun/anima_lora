"""Crash-resume state for the turbo distillation loop.

``save_student`` ships only the student LoRA. Restarting from a step-tagged
checkpoint would re-warm a *cold* critic against an *already trained* student and
reset the LR cosine to its peak, the regime the critic runaway lives in. This
module checkpoints the critic and both optimizer/scheduler pairs as well.

The bundle is a single rolling ``{output_name}_resume.pt`` next to the step-tagged
students, rewritten atomically each ``save_every``. Only the latest is kept: it is
~10x a student checkpoint (AdamW moments over both LoRA stacks, in ``network.lora_dtype``).

Not restored: the dataloader's position within its epoch (sample order only).
"""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1

# Fields that set a tensor shape or the module topology: a mismatch is refused.
_STRICT_FIELDS = (
    "student_rank",
    "fake_rank",
    "channel_scaling_alpha",
)

# Fields that change the objective or schedule but not the shapes: a change is
# allowed with a warning, and the schedulers replay onto the NEW curve
# (``_restore_scheduler``).
_WARN_FIELDS = (
    "iterations",
    "student_lr",
    "fake_lr",
    "student_alpha",
    "fake_alpha",
    "student_steps",
    "flow_shift",
    "k_anchor",
    "teacher_anchor_steps",
    "div_weight",
    "anchor_only",
    "fake_steps_per_student_step",
    "teacher_cfg",
    "dm_palette_weight",
    "dm_palette_schedule",
    "stream",
    "block_dtype",
    "lora_dtype",
)


class ResumeMismatchError(RuntimeError):
    """A resume bundle is incompatible with the config being resumed into."""


def resume_path_for(output_dir: str, output_name: str) -> Path:
    """Canonical rolling-bundle path for a run (sibling of its step-tagged ckpts)."""
    return Path(output_dir) / output_name / f"{output_name}_resume.pt"


def _fingerprint(cfg) -> dict[str, Any]:
    fields = _STRICT_FIELDS + _WARN_FIELDS
    return {k: getattr(cfg, k) for k in fields if hasattr(cfg, k)}


def _state(obj) -> dict[str, Any] | None:
    return None if obj is None else obj.state_dict()


def save_resume_state(
    path: str | Path,
    *,
    step: int,
    cfg,
    turbo,
    student_opt,
    fake_opt,
    student_sched,
    fake_sched,
    ema=None,
) -> None:
    """Atomically write the full mutable loop state after ``step`` completed steps. On a
    run without the fake its three entries are None."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "step": int(step),
        "output_name": cfg.output_name,
        "fingerprint": _fingerprint(cfg),
        "student": turbo.student.state_dict(),
        "fake": _state(turbo.fake),
        "student_opt": student_opt.state_dict(),
        "fake_opt": _state(fake_opt),
        "student_sched": student_sched.state_dict(),
        "fake_sched": _state(fake_sched),
        "ema": ema.state_dict() if ema is not None and ema.started else None,
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "python": random.getstate(),
            "numpy": np.random.get_state(),
        },
    }

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_resume_state(path: str | Path) -> dict[str, Any]:
    """Read a bundle written by :func:`save_resume_state`."""
    # weights_only=False: the bundle holds RNG tuples, not just tensors.
    state = torch.load(path, map_location="cpu", weights_only=False)
    fmt = state.get("format")
    if fmt != FORMAT_VERSION:
        raise ResumeMismatchError(
            f"resume bundle {path} has format {fmt!r}, expected {FORMAT_VERSION}"
        )
    return state


@dataclass
class ResumeArg:
    """A resolved ``--resume`` request."""

    path: Path | None  # None → start fresh (only legal for `auto` with no bundle)
    explicit: bool  # user named a path (vs `auto`)


def resolve_resume_arg(value: str, output_dir: str, output_name: str) -> ResumeArg:
    """``auto`` → the run's rolling bundle, or start fresh when there is none
    yet; an explicit path must exist."""
    if value == "auto":
        p = resume_path_for(output_dir, output_name)
        return ResumeArg(path=p if p.exists() else None, explicit=False)
    p = Path(value)
    if not p.exists():
        raise FileNotFoundError(f"--resume: {p} not found")
    return ResumeArg(path=p, explicit=True)


def _check_fingerprint(state: dict[str, Any], cfg) -> None:
    saved = state.get("fingerprint", {})
    now = _fingerprint(cfg)

    broken = [
        (k, saved[k], now[k])
        for k in _STRICT_FIELDS
        if k in saved and k in now and saved[k] != now[k]
    ]
    if broken:
        detail = "\n".join(f"  {k}: bundle={s!r} → config={n!r}" for k, s, n in broken)
        raise ResumeMismatchError(
            "resume bundle was written under a different model topology, so its "
            "tensors do not fit this stack:\n"
            f"{detail}\n"
            "Re-run with the original values, or start a fresh run."
        )

    drifted = [
        (k, saved[k], now[k])
        for k in _WARN_FIELDS
        if k in saved and k in now and saved[k] != now[k]
    ]
    for k, s, n in drifted:
        logger.warning(
            f"resume: {k} changed since the bundle was written: {s!r} → {n!r}"
        )
    if drifted:
        logger.warning(
            "resume: the objective/schedule differs from the interrupted run. The "
            "schedulers resume their step counter onto the NEW curve — intended when "
            "you are deliberately reshaping the run, a mistake otherwise."
        )


def _restore_scheduler(sched, saved: dict[str, Any]) -> None:
    """Put a freshly-built scheduler at the bundle's step count on the NEW curve.

    ``load_state_dict`` would restore the OLD curve (``T_max`` / ``eta_min`` /
    ``base_lrs`` / ``SequentialLR`` milestones live in the state dict): a resume
    that changes ``iterations`` / ``student_lr`` would keep the bundle's schedule,
    and extending ``iterations`` steps the cosine past its old ``T_max``, driving
    the LR negative. Replaying ``step()`` on the new instance lands at the same
    position on the current config's curve.
    """
    import warnings

    # The optimizer's load_state_dict already set each group's "lr" to the
    # bundle's value, and the cosine's recursive step() reads it: reset it to the
    # fresh scheduler's position so the replay walks the new curve from its start.
    for group, lr in zip(sched.optimizer.param_groups, sched.get_last_lr()):
        group["lr"] = lr

    replay = int(saved.get("last_epoch", 0)) - sched.last_epoch
    with warnings.catch_warnings():
        # The "lr_scheduler.step() before optimizer.step()" order warning is a
        # false positive here: the optimizer's state was already load_state_dict'd.
        warnings.simplefilter("ignore", UserWarning)
        for _ in range(replay):
            sched.step()


def apply_resume_state(
    state: dict[str, Any],
    *,
    cfg,
    turbo,
    student_opt,
    fake_opt,
    student_sched,
    fake_sched,
) -> int:
    """Restore the loop state in place; returns the number of completed steps
    (the index the loop resumes at)."""
    _check_fingerprint(state, cfg)

    # Bundles from removed features carry state this loop has no place for: a
    # second stack, a disc, or a fake trained with the transition embed.
    for key, what in (
        ("student_div", "dual-pool"),
        ("fake_hi", "τ-split critic"),
        ("disc", "GAN"),
        ("fake_transition", "transition-aware fake"),
    ):
        if state.get(key) is not None:
            raise ResumeMismatchError(
                f"resume bundle was written by a {what} run (removed); start fresh."
            )
    if turbo.fake is not None and state["fake"] is None:
        raise ResumeMismatchError(
            "resume bundle was written by a run without the fake (dpdmd.anchor_only), and "
            "this run trains one. Start fresh, with the student's checkpoint as "
            "network.student_init_weights."
        )
    turbo.student.load_state_dict(state["student"])
    student_opt.load_state_dict(state["student_opt"])
    _restore_scheduler(student_sched, state["student_sched"])
    if turbo.fake is not None:
        turbo.fake.load_state_dict(state["fake"])
        fake_opt.load_state_dict(state["fake_opt"])
        _restore_scheduler(fake_sched, state["fake_sched"])

    rng = state.get("rng") or {}
    try:
        if "torch" in rng:
            torch.set_rng_state(rng["torch"])
        if torch.cuda.is_available() and rng.get("cuda"):
            torch.cuda.set_rng_state_all(rng["cuda"])
        if "python" in rng:
            random.setstate(rng["python"])
        if "numpy" in rng:
            np.random.set_state(rng["numpy"])
    except Exception as e:  # noqa: BLE001 — RNG restore is best-effort, never fatal
        logger.warning(f"resume: could not restore RNG state ({e}); continuing.")

    return int(state["step"])
