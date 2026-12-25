"""Misc utility entry-points: merge, test-unit, update,
export-logs, print-config."""

from __future__ import annotations

import os

from ._common import PY, _preset, run


def cmd_merge(extra):
    """Bake latest LoRA in ADAPTER_DIR (env, default 'output/ckpt') into the base DiT."""
    adapter_dir = os.environ.get("ADAPTER_DIR", "output/ckpt")
    multiplier = os.environ.get("MULTIPLIER", "1.0")
    run(
        [
            PY,
            "scripts/toolkits/merge_to_dit.py",
            "--adapter_dir",
            adapter_dir,
            "--multiplier",
            multiplier,
            *extra,
        ]
    )


def cmd_test_unit(extra):
    """Run smoke/unit tests, split for speed. ``ARGS="-m core"`` runs the
    line-level invariants (the map is tests/README.md).

    The ``slow`` suites (daemon job queue) are sleep/subprocess-bound and run
    faster under xdist since their waits overlap; the fast unit tests run
    faster serially (xdist's per-worker startup dominates their short
    runtime). Falls back to a single serial run when xdist is missing
    (``pip install pytest-xdist`` / the ``dev`` extra) or the caller passes
    their own args (``ARGS=…``), which take full control.
    """
    import importlib.util

    if extra or importlib.util.find_spec("xdist") is None:
        run([PY, "-m", "pytest", "-q", "tests/", *extra])
        return
    run([PY, "-m", "pytest", "-q", "-m", "not slow", "tests/"])
    run([PY, "-m", "pytest", "-q", "-m", "slow", "-n", "auto", "tests/"])


def cmd_update(extra):
    """Update anima_lora from a GitHub release (preserves datasets/output/models;
    prompts on configs/methods/ + configs/gui-methods/ conflicts; runs uv sync)."""
    run([PY, "scripts/update.py", *extra])


def cmd_sync(extra):
    """``uv sync`` with the torch stack saved in ``.anima_torch``, detected from the
    hardware on first use (scripts/update.py::_detect_torch_stack)."""
    run([PY, "scripts/update.py", "--sync-only", *extra])


def cmd_vendor_sync(extra):
    """Refresh the custom nodes' ``_vendor/`` trees from the live library.* sources.

    The vendor copies are how the ComfyUI nodes (trainer, Adapter,
    Spectrum, pixel decoder) import their inference subset when not running
    inside the anima_lora repo. Targets: ``scripts/release/sync_vendor.py``.
    """
    run([PY, "scripts/release/sync_vendor.py", *extra])


def cmd_export_logs(extra):
    """Dump TB scalar logs to JSON. RUN=<dir> (default output/logs), ALL=1, JSONL=1.

    ``SUMMARY=1`` skips the full series and prints max-step + last value per tag
    (the "where is this run at" digest — see also ``make run-status``).
    """
    run_path = os.environ.get("RUN", "output/logs")
    cmd = [PY, "scripts/toolkits/export_logs_json.py", run_path]
    if os.environ.get("ALL"):
        cmd.append("--all")
    if os.environ.get("JSONL"):
        cmd.append("--jsonl")
    if os.environ.get("SUMMARY"):
        cmd.append("--summary")
    run([*cmd, *extra])


def cmd_run_status(extra):
    """One-line status for a training run, read from its progress.jsonl.

    ``RUN=<output_name|path>`` picks the run (default: the most recently updated
    stream under ``output/logs``). Reports step/total, it/s, ETA, last losses and
    last checkpoint for train.py runs and the bespoke ``make turbo`` loop alike.
    ``ARGS="--list"`` reports every run; ``ARGS="--json"`` for the raw dict.
    """
    target = os.environ.get("RUN")
    run([PY, "scripts/run_status.py", *([target] if target else []), *extra])


def cmd_print_config(extra):
    """Print the merged config of ``METHOD=<name> PRESET=<name>`` (lora, default),
    each value with the file it came from."""
    method = os.environ.get("METHOD", "lora")
    preset = _preset()
    run(
        [
            PY,
            "train.py",
            "--method",
            method,
            "--preset",
            preset,
            "--print-config",
            "--no-config-snapshot",
            *extra,
        ]
    )
