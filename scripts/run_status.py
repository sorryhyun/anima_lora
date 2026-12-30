"""How a run is doing: the digest of its ``progress.jsonl``, or, for a job that
writes none, its state, command and last log lines.

Usage:
    python scripts/run_status.py                  # the running job, else the newest run
    python scripts/run_status.py anima_turbo      # by run name or daemon job id
    python scripts/run_status.py path/to/x.progress.jsonl
    python scripts/run_status.py --list           # every run with a stream, newest first
    python scripts/run_status.py --json           # machine-readable digest

Prints step N/total, rate, ETA, last losses, last checkpoint, and whether the
run is still alive (``running``), finished (``ok``), or died (``error`` /
``stopped`` / ``dead``), for any run that emits the sink. A daemon job is named as
``daemon-jobs`` names it, and its command is printed too.

An inline run writes ``output/logs/progress/<output_name>.progress.jsonl``; a daemon job
writes ``output/daemon/jobs/<id>/progress.jsonl``, a bare filename, so a run name
there is matched against the ``run_start`` event inside the stream and against the
job record. Everything is read off disk, so it works with the daemon down.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shlex
import sys
import time
from pathlib import Path

from anima_daemon.mcp import _tail_lines
from anima_daemon.record import (
    ACTIVE_STATES,
    STATE_QUEUED,
    TERMINAL_STATES,
    read_record,
    scheduled_for,
)
from library.env import resolve_under_home
from library.runtime.progress import _pid_alive, read_status
from scripts.tasks.daemon import _job_line, _job_run_name, find_jobs, job_log_path

_SUFFIX = ".progress.jsonl"
# The daemon points every train job's sink here (launch.build_cmd), one dir
# per job id, so the filename is bare — no `<run>` prefix to match on.
_DAEMON_NAME = "progress.jsonl"
# The log tail in a job's report: how many lines, and how much of each.
_LOG_LINES = 5
_LOG_WIDTH = 240


def _find_streams(logs_dir: Path, jobs_dir: Path | None = None) -> list[Path]:
    """Every progress stream under ``logs_dir`` + the daemon job dirs, newest first."""
    streams: list[Path] = []
    if logs_dir.is_dir():
        streams += [p for p in logs_dir.rglob(f"*{_SUFFIX}") if p.is_file()]
    if jobs_dir is not None and jobs_dir.is_dir():
        # Train jobs always get a sink; a command job has one only when its
        # loop writes it (``command_job_path``), so is_file() is the filter.
        streams += [p for p in jobs_dir.glob(f"*/{_DAEMON_NAME}") if p.is_file()]

    def _mtime(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:  # pruned between the glob and the stat
            return 0.0

    return sorted(streams, key=_mtime, reverse=True)


def _stream_run_name(path: Path) -> str | None:
    """The run (``output_name``) a stream belongs to, or ``None``.

    A flat ``logs/`` stream carries it in the filename; a daemon job's stream is
    always ``<job dir>/progress.jsonl``, so the only copy of the name is the
    ``run`` field of the ``run_start`` event — the first line of the file.
    """
    if path.name.endswith(_SUFFIX):
        return path.name[: -len(_SUFFIX)]
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in itertools.islice(fh, 20):
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("ev") == "run_start":
                    return rec.get("run")
    except OSError:
        return None
    return None


def _job_id_for(path: Path) -> str | None:
    """The daemon job id owning this stream (its dir name), for flat-named files."""
    return path.parent.name if path.name == _DAEMON_NAME else None


def _recent_jobs(jobs_dir: Path | None, scan: int = 50) -> list[dict]:
    """The newest ``scan`` job records, newest first."""
    if jobs_dir is None or not jobs_dir.is_dir():
        return []
    # Job ids start with their submit time, so name order is submit order.
    dirs = sorted(jobs_dir.iterdir(), reverse=True)[:scan]
    return [rec for rec in map(read_record, dirs) if rec is not None]


def _streamless_running_job(jobs_dir: Path | None) -> dict | None:
    """The daemon's running (or frozen) job while it has no stream (a train loop
    still loading its model, or a command job that writes none), so a bare
    ``run-status`` reports it instead of the previous run's stream."""
    for rec in _recent_jobs(jobs_dir):
        if rec.get("state") not in ACTIVE_STATES or rec.get("released"):
            continue
        if _pid_alive(rec.get("pid")) is False:
            continue
        return None if _job_stream(rec, jobs_dir) else rec
    return None


def _job_stream(rec: dict, jobs_dir: Path) -> Path | None:
    path = jobs_dir / str(rec.get("id")) / _DAEMON_NAME
    return path if path.is_file() else None


def _named_jobs(target: str, jobs_dir: Path | None) -> list[dict]:
    """The daemon jobs named ``target`` (job id, or run name), oldest first."""
    if jobs_dir is None or not jobs_dir.is_dir():
        return []
    records = (read_record(d) for d in sorted(jobs_dir.iterdir()))
    return find_jobs(target, (r for r in records if r is not None))


def job_command(rec: dict) -> str:
    """What the job runs: a command job's argv, a train job's recipe."""
    if rec.get("kind") == "command":
        return shlex.join(str(a) for a in rec.get("argv") or [])
    parts = ["train.py"]
    if rec.get("config_file"):
        parts += ["--config_file", rec["config_file"]]
    else:
        parts += ["--method", rec.get("method"), "--preset", rec.get("preset")]
        if rec.get("methods_subdir"):
            parts += ["--methods_subdir", rec["methods_subdir"]]
    for key, val in (rec.get("overrides") or {}).items():
        parts += [f"--{key}={val}"]
    return shlex.join(str(p) for p in [*parts, *(rec.get("extra") or [])])


def job_status(rec: dict, jobs_dir: Path) -> dict:
    """A job's state, command and log tail as one dict, from its record alone."""
    now = time.time()
    state = rec.get("state")
    if state in ACTIVE_STATES and _pid_alive(rec.get("pid")) is False:
        state = "dead"  # the record outlived the process (daemon killed, reboot)
    log = job_log_path(rec, jobs_dir)
    try:
        log_age = max(now - log.stat().st_mtime, 0.0)
    except OSError:
        log_age = None
    started = rec.get("started_at")
    end = rec.get("ended_at") or (now if state in ACTIVE_STATES else None)
    return {
        "status": state,
        "job": rec.get("id"),
        "run": _job_run_name(rec)[0],
        "label": rec.get("method"),
        "returncode": rec.get("returncode"),
        "error": rec.get("error"),
        "elapsed": end - started if started and end else None,
        "command": job_command(rec),
        "job_dir": str(jobs_dir / str(rec.get("id"))),
        "log_path": str(log) if log_age is not None else None,
        "log_age": log_age,
        "log_tail": _tail_lines(str(log), _LOG_LINES),
        "global_step": None,
    }


def _ago(seconds: float) -> str:
    for size, unit in ((86400, "d"), (3600, "h"), (60, "min")):
        if seconds >= 2 * size:
            return f"{seconds / size:.0f} {unit} ago"
    return f"{seconds:.0f} s ago"


def _log_block(st: dict) -> list[str]:
    if st["log_age"] is None:
        return ["  log:   none yet"]
    head = f"  log:   {st['log_path']}  (last written {_ago(st['log_age'])})"
    return [head, *(f"    {ln[:_LOG_WIDTH]}" for ln in st["log_tail"])]


def format_job(rec: dict, jobs_dir: Path) -> str:
    """The report of a job without a progress stream."""
    st = job_status(rec, jobs_dir)
    head = f"{st['run'] or '?'} (job {st['job']}) {str(st['status']).upper()}"
    if st["elapsed"] is not None:
        head += f"  elapsed {_fmt_dur(st['elapsed'])}"
    if rec.get("state") == STATE_QUEUED:
        at = scheduled_for(rec)
        head += (
            time.strftime("  starts at %m-%d %H:%M", time.localtime(at))
            if at
            else f"  submitted {_ago(time.time() - (rec.get('submitted_at') or 0))}"
        )
    if st["returncode"] is not None:
        head += f"  rc={st['returncode']}"
    lines = [f"{head}  no progress stream", f"  cmd:   {st['command']}"]
    if st["error"]:
        lines.append(f"  error: {st['error'].splitlines()[0]}")
    return "\n".join(lines + _log_block(st))


def format_stream(path: Path, st: dict, *, detail: bool = True) -> str:
    """``format_status`` plus, for a daemon job, its command (and the log tail when
    the run died, which its stream does not explain)."""
    text = format_status(st)
    rec = read_record(path.parent) if detail and _job_id_for(path) else None
    if rec is None:
        return text
    lines = [text, f"  cmd:   {job_command(rec)}"]
    if st["status"] in ("error", "dead", "unknown"):
        lines += _log_block(job_status(rec, path.parent.parent))
    return "\n".join(lines)


class _NoStream(SystemExit):
    """A target (or a checkout) with no progress stream; ``main`` then tries the
    job records."""


def _is_stream_path(target: str) -> bool:
    """True for a stream's own path. A script path is a run name, not a stream."""
    return target.endswith(".jsonl") and resolve_under_home(target).is_file()


def _resolve(target: str | None, logs_dir: Path, jobs_dir: Path | None) -> Path:
    """Resolve a path / run name / job id / nothing-at-all to one stream file."""
    streams = _find_streams(logs_dir, jobs_dir)
    if target:
        if _is_stream_path(target):
            return resolve_under_home(target)
        for named in (
            logs_dir / "progress" / f"{target}{_SUFFIX}",
            logs_dir / f"{target}{_SUFFIX}",
        ):
            if named.is_file():
                return named
        # A run name that doesn't sit flat in logs_dir: a nested logs/<run>/ dir,
        # or a daemon job dir (matched on the in-stream run name, or the job id).
        # Streams are newest-first, so the first hit is the latest run of a name
        # that has been trained more than once.
        hit = next(
            (
                p
                for p in streams
                if _job_id_for(p) == target or _stream_run_name(p) == target
            ),
            None,
        )
        if hit is not None:
            return hit
        where = f"{logs_dir}" + (f" and {jobs_dir}" if jobs_dir else "")
        raise _NoStream(f"no progress stream for {target!r} (looked under {where})")
    if not streams:
        raise _NoStream(
            f"no progress stream under {logs_dir}"
            + (f" or {jobs_dir}" if jobs_dir else "")
            + " — no run has started, or the sink is disabled "
            "(--no_log / --progress_jsonl off)."
        )
    return streams[0]


def _pick(
    target: str | None, logs_dir: Path, jobs_dir: Path | None
) -> tuple[Path | None, dict | None, str | None]:
    """``(stream, job, note)``: the stream to digest, or the record of a job that
    has none. ``note`` is a line on what else could have been meant."""
    if not target:
        running = _streamless_running_job(jobs_dir)
        if running is not None:
            return None, running, None
        last = next((r for r in _recent_jobs(jobs_dir) if r.get("started_at")), None)
        if last is not None and _job_stream(last, jobs_dir):
            last = None  # its stream is in the running for the newest one
        try:
            path = _resolve(None, logs_dir, jobs_dir)
        except _NoStream:
            if last is None:
                raise
            return None, last, None
        newer = (
            last is not None
            and last.get("state") in TERMINAL_STATES
            and (last.get("ended_at") or 0) > path.stat().st_mtime
        )
        note = (
            f"a job without a stream ended later: {_job_line(last)}" if newer else None
        )
        return path, None, note

    if _is_stream_path(target):
        return _resolve(target, logs_dir, jobs_dir), None, None
    jobs = _named_jobs(target, jobs_dir)
    note = (
        f"{len(jobs)} jobs have this name: make daemon-jobs RUN={target}"
        if len(jobs) > 1
        else None
    )
    newest = jobs[-1] if jobs else None
    try:
        path = _resolve(target, logs_dir, jobs_dir)
    except _NoStream:
        if newest is None:
            raise
        path = None
    if newest is not None:
        since = newest.get("started_at") or newest.get("submitted_at") or 0
        # a later job of the same name that has not written a stream (yet)
        if path is None or since > path.stat().st_mtime:
            path = _job_stream(newest, jobs_dir)
    return path, (newest if path is None else None), note


def _fmt_dur(seconds: float | None) -> str:
    if not seconds or seconds < 0:
        return "?"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _fmt_metrics(metrics: dict, limit: int) -> str:
    out = []
    for key, val in list(metrics.items())[:limit]:
        out.append(f"{key}={val:.4g}" if isinstance(val, float) else f"{key}={val}")
    return " ".join(out)


def format_status(st: dict, *, metric_limit: int = 6) -> str:
    step = st["global_step"] if st["global_step"] is not None else "?"
    total = st["total_steps"] or "?"
    pct = f" ({st['pct']:.1f}%)" if st["pct"] is not None else ""
    rate = f"{st['rate']:.2f} it/s" if st["rate"] else "? it/s"
    job = _job_id_for(Path(st["path"]))
    rec = read_record(Path(st["path"]).parent) if job else None
    # a daemon job goes by its daemon-jobs name; the stream may hold another one
    name = (_job_run_name(rec)[0] if rec else None) or st["run"]
    also = f", run {st['run']}" if st["run"] and st["run"] != name else ""
    where = f" (job {job}{also})" if job else ""
    head = (
        f"{name or st['path']}{where} [{st['method'] or '?'}] "
        f"{st['status'].upper()}  step {step}/{total}{pct}  {rate}  "
        f"elapsed {_fmt_dur(st['elapsed'])}  ETA {_fmt_dur(st['eta'])}"
    )
    lines = [head]
    if st["metrics"]:
        lines.append(f"  last:  {_fmt_metrics(st['metrics'], metric_limit)}")
    if st.get("vram_peak_gb") is not None:
        lines.append(f"  vram:  peak {st['vram_peak_gb']:.1f} GB")
    # the eval history, oldest first, the last five
    for rec in (st.get("vals") or [])[-5:]:
        fields = {k: v for k, v in _strip_ev(rec).items() if k != "epoch"}
        step = fields.pop("global_step", "?")
        lines.append(f"  eval @ {step}: {_fmt_metrics(fields, metric_limit)}")
    if st["ckpt"]:
        lines.append(
            f"  ckpt:  {st['ckpt']['path']} (step {st['ckpt']['global_step']})"
        )
    if st["error"]:
        lines.append(f"  error: {st['error']}")
    if st["warnings"]:
        lines.append(f"  {st['warnings']} warning/error log event(s) in the stream")
    return "\n".join(lines)


def _strip_ev(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in ("ev", "ts")}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "target",
        nargs="?",
        help="run name, daemon job id or .progress.jsonl path; omit for the daemon's "
        "running job, else the most recently updated run.",
    )
    p.add_argument(
        "--logs-dir",
        default="output/logs",
        help="where to look up run names (default: output/logs).",
    )
    p.add_argument(
        "--jobs-dir",
        default="output/daemon/jobs",
        help="daemon job dirs, each holding a per-job progress.jsonl "
        "(default: output/daemon/jobs). Pass '' to skip them.",
    )
    p.add_argument(
        "--list", action="store_true", help="report every run found, newest first."
    )
    p.add_argument("--json", action="store_true", help="emit the status dict as JSON.")
    args = p.parse_args(argv)

    logs_dir = resolve_under_home(args.logs_dir)
    jobs_dir = resolve_under_home(args.jobs_dir) if args.jobs_dir else None
    note = None
    if args.list:
        streams = _find_streams(logs_dir, jobs_dir)
        if not streams:
            raise SystemExit(
                f"no progress stream under {logs_dir}"
                + (f" or {jobs_dir}" if jobs_dir else "")
            )
    else:
        path, job, note = _pick(args.target, logs_dir, jobs_dir)
        if job is not None:
            if args.json:
                json.dump(job_status(job, jobs_dir), sys.stdout, indent=2)
                sys.stdout.write("\n")
            else:
                print(format_job(job, jobs_dir))
                if note:
                    print(f"  ({note})")
            return 0
        streams = [path]

    statuses = []
    for path in streams:
        try:
            statuses.append(read_status(str(path)))
        except (OSError, ValueError) as exc:
            if not args.list:
                raise SystemExit(f"{path}: {exc}")
            print(f"{path}: {exc}", file=sys.stderr)

    if args.json:
        json.dump(statuses if args.list else statuses[0], sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        texts = (
            format_stream(Path(st["path"]), st, detail=not args.list) for st in statuses
        )
        print("\n\n".join(texts))
        if note:
            print(f"  ({note})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
