"""Misc utility entry-points: merge, comfy-batch, test-unit, update,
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


def _in_workflows(name: str) -> str:
    """A bare file name is one of ``workflows/``; a path stays as given."""
    return name if os.sep in name or "/" in name else f"workflows/{name}"


def cmd_comfy_batch(extra):
    """Run a ComfyUI workflow as a batch (ComfyUI must be running).

    Workflow via ``W=`` (a bare name resolves under ``workflows/``, ``.json``
    optional) or the first of ``ARGS``. One job per artist.txt x chara.txt pair:

        make comfy-batch W=modhydra-anima

    A workflow with a ``LoadImage`` node runs one job per image of
    ``IMAGES=<dir>`` (default ``../comfy/input/to_colorize4``):

        make comfy-batch W=colorize IMAGES=/path/to/imgs

    ``PROMPTS=<file>`` (bare names resolve under ``workflows/``) iterates the
    prompt text as a third axis alongside artist.txt / chara.txt:

        make comfy-batch W=modhydra-simple PROMPTS=preferred.txt

    ``RANDOMS=<file>`` (default ``workflows/randoms.yaml``, bare names resolve
    under ``workflows/``) is the grouped pool the ``__random__`` placeholders
    draw from: ``__random:<group>__`` picks one group, bare ``__random__`` the
    file's ``default:`` groups. Re-rolled per job, not an axis.
    """
    remaining = list(extra)
    workflow = os.environ.get("W") or (
        remaining.pop(0) if remaining else "modhydra-simple"
    )
    workflow = _in_workflows(workflow)
    if not workflow.endswith(".json"):
        workflow += ".json"

    prompts = os.environ.get("PROMPTS")
    if prompts and "--prompts" not in remaining:
        remaining = ["--prompts", _in_workflows(prompts), *remaining]

    randoms = os.environ.get("RANDOMS")
    if randoms and "--randoms" not in remaining:
        remaining = ["--randoms", _in_workflows(randoms), *remaining]

    images_dir = os.environ.get("IMAGES", "../comfy/input/to_colorize4")
    if images_dir and "--images_dir" not in remaining:
        remaining = ["--images_dir", images_dir, *remaining]

    run([PY, "scripts/toolkits/comfy_batch.py", workflow, *remaining])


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
    """How a run is doing (``scripts/run_status.py``).

    ``RUN=<run name|job id|path>`` (or ``JOB=<id>``) picks it; the default is the
    daemon's running job, else the most recently updated stream. Step/total, it/s,
    ETA, last losses and last checkpoint for a run that writes ``progress.jsonl``;
    state, command and the last log lines for a job that writes none.
    ``ARGS="--list"`` reports every run; ``ARGS="--json"`` for the raw dict.
    """
    target = os.environ.get("RUN") or os.environ.get("JOB")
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
