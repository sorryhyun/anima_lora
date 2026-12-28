"""The ``Job`` record + its on-disk persistence.

One JSON file per job under ``output/daemon/jobs/<id>/job.json``. The
in-memory table is authoritative while running; ``persist()`` mirrors each
state change to disk, and ``load_all()`` rebuilds it on boot. See
``anima_daemon/README.md`` for the job lifecycle and retention policy.
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timedelta
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from . import config
from .record import RECORD_NAME, STATE_QUEUED, TERMINAL_STATES, read_record


def new_job_id() -> str:
    """Sortable, collision-resistant id: ``YYYYmmdd-HHMMSS-<6hex>``."""
    import secrets

    return f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"


def parse_at(value) -> Optional[float]:
    """A start time as epoch seconds. ``HH:MM`` is its next occurrence (today, or
    tomorrow once it has passed); ``YYYY-MM-DD HH:MM`` is that moment, local time;
    a number is taken as epoch seconds. ``None`` / ``""`` → ``None``. Raises
    ``ValueError`` on anything else."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip()
    try:
        clock = datetime.strptime(text, "%H:%M")
    except ValueError:
        try:
            return datetime.fromisoformat(text).timestamp()
        except ValueError:
            raise ValueError(
                f"bad start time {text!r}: use HH:MM or 'YYYY-MM-DD HH:MM'"
            ) from None
    now = datetime.now()
    at = now.replace(hour=clock.hour, minute=clock.minute, second=0, microsecond=0)
    if at <= now:
        at += timedelta(days=1)
    return at.timestamp()


@dataclass
class Job:
    id: str
    method: str
    preset: str
    methods_subdir: Optional[str] = None
    config_file: Optional[str] = None
    overrides: dict = field(default_factory=dict)
    extra: list[str] = field(default_factory=list)

    # "train" (a train.py run) or "command" (plain ``python <argv>``). Default
    # "train" keeps legacy job.json records without this field loading.
    kind: str = "train"
    argv: list[str] = field(default_factory=list)
    extra_env: dict = field(default_factory=dict)

    # Whitelisted env snapshot of the submitter's shell (config.capture_env),
    # layered daemon-env ← captured_env ← extra_env at spawn. See README.
    captured_env: dict = field(default_factory=dict)

    # Auto-chain (README "Two job kinds"): chain_train is enqueued on success;
    # chained_job_id records the follow-on.
    chain_train: Optional[dict] = None
    chained_job_id: Optional[str] = None

    # Per-job stall-watchdog budget in seconds, overriding the per-kind default.
    # 0 disables the watchdog for this job; None means "use the default".
    stall_timeout: Optional[float] = None

    # Scheduled start (epoch seconds): the job stays `queued` outside the queue
    # until then, and joins its tail when the time comes.
    not_before: Optional[float] = None

    # Set on a chain-spawned follow-on train job to skip the pre-launch GPU
    # guard: the daemon just ran the preceding step on this same serial queue,
    # so guarding here would only race that step's not-yet-released VRAM.
    from_chain: bool = False

    state: str = STATE_QUEUED
    submitted_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    ended_at: Optional[float] = None
    # Wall-clock of the last running->paused tree-freeze; cleared on resume.
    # Observability only.
    paused_at: Optional[float] = None

    # Release-pause (README `POST /jobs/{id}/pause`): `release_requested`
    # is set while train.py is asked to save + exit; `released` marks a paused
    # job with no process (GPU free, queue advances past it); `resume_state_dir`
    # is what `resume` appends as `--resume` on relaunch; `resume_count` counts
    # relaunches.
    release_requested: bool = False
    released: bool = False
    resume_state_dir: Optional[str] = None
    resume_count: int = 0

    # Train tree spawned under `accelerate launch` (multi-GPU); pause_job refuses
    # these. Command jobs and the single-GPU direct-invoke path are False.
    accelerate_launched: bool = False

    # (pid, create_time) identifies the spawned process so a reused PID is
    # never mistaken for our job (see gpu_guard.wait_for_free_gpu).
    pid: Optional[int] = None
    create_time: Optional[float] = None

    progress_path: Optional[str] = None
    stdout_path: Optional[str] = None
    ckpt_path: Optional[str] = None

    # OS exit code, mirrored on terminal transition. None until the process
    # exits, or for an adopted orphan (psutil liveness gives no code).
    returncode: Optional[int] = None

    # Result-envelope lift (README "Result envelopes"): a GPU job that
    # writes a bench envelope drops a `result_path.json` pointer; the monitor
    # follows it and records the absolute path here plus a {label, metrics}
    # digest in result_summary. Both None for a job that wrote no envelope.
    result_path: Optional[str] = None
    result_summary: Optional[dict] = None

    error: Optional[str] = None
    # Free-text hint ("orphaned", "launched despite busy GPU", …).
    status_detail: Optional[str] = None
    # Set by an explicit stop request so the monitor records `stopped`, not
    # `error`, when it sees the process vanish. Runtime + persisted.
    stop_requested: bool = False

    @property
    def dir(self) -> Path:
        return config.job_dir(self.id)

    def persist(self) -> None:
        d = self.dir
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"{RECORD_NAME}.tmp"
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        tmp.replace(d / RECORD_NAME)  # atomic on POSIX + Windows

    @classmethod
    def from_dict(cls, data: dict) -> "Job":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})

    def public(self) -> dict:
        """The dict shape returned over HTTP (all fields, stable order)."""
        return asdict(self)


def load_all() -> dict[str, Job]:
    """Rebuild the job table from ``jobs/*/job.json`` (boot reconciliation)."""
    out: dict[str, Job] = {}
    if not config.JOBS_DIR.exists():
        return out
    for d in sorted(config.JOBS_DIR.iterdir()):
        data = read_record(d)
        if data is None:
            continue
        try:
            out[d.name] = Job.from_dict(data)
        except TypeError:
            continue
    return out


def _dir_size(d: Path) -> int:
    """Bytes under ``d`` (best-effort — a file that vanishes mid-walk is 0)."""
    total = 0
    for f in d.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            continue
    return total


def prune_jobs(
    *,
    max_age_days: Optional[float] = None,
    keep_recent: Optional[int] = None,
    dry_run: bool = False,
) -> dict:
    """Delete the job dirs of terminal jobs older than ``max_age_days``, keeping
    the ``keep_recent`` newest (README "Retention").

    Called at boot from ``JobManager._reconcile`` and by
    ``python -m anima_daemon prune``. ``max_age_days=0`` disables pruning. Returns
    ``{scanned, pruned: [ids], kept, freed_bytes, errors}``; never raises.
    """
    days = config.JOB_RETENTION_DAYS if max_age_days is None else max_age_days
    keep = config.JOB_RETENTION_KEEP if keep_recent is None else keep_recent
    summary: dict = {
        "scanned": 0,
        "pruned": [],
        "kept": 0,
        "freed_bytes": 0,
        "errors": 0,
        "max_age_days": days,
        "keep_recent": keep,
        "dry_run": dry_run,
    }
    if days <= 0 or not config.JOBS_DIR.exists():
        return summary

    now = time.time()
    cutoff = now - days * 86400.0
    candidates: list[tuple[float, Path]] = []  # (age-key timestamp, dir)
    for d in sorted(config.JOBS_DIR.iterdir()):
        f = d / RECORD_NAME
        if not f.is_file():
            continue
        summary["scanned"] += 1
        data = read_record(d)
        if data is None or data.get("state") not in TERMINAL_STATES:
            continue
        ts = data.get("ended_at") or data.get("submitted_at")
        if not isinstance(ts, (int, float)):
            try:
                ts = f.stat().st_mtime
            except OSError:
                continue
        candidates.append((float(ts), d))

    # Newest first, then drop the protected head (terminal jobs only).
    candidates.sort(key=lambda t: t[0], reverse=True)
    for ts, d in candidates[keep:] if keep > 0 else candidates:
        if ts >= cutoff:
            continue
        size = _dir_size(d)
        if not dry_run:
            try:
                shutil.rmtree(d)
            except OSError:
                summary["errors"] += 1
                continue
        summary["pruned"].append(d.name)
        summary["freed_bytes"] += size
    summary["kept"] = len(candidates) - len(summary["pruned"])
    return summary
