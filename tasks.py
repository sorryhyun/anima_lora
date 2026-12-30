#!/usr/bin/env python3
"""Cross-platform task runner; the Makefile forwards every target here.

Usage:
    python tasks.py <command> [extra args...]

Examples:
    python tasks.py lora
    python tasks.py lora --network_dim 32 --max_train_epochs 64
    python tasks.py preprocess --only vae,te
    python tasks.py preprocess --help        # the long help of one command

Command implementations live under ``scripts/tasks/``. This file is the name →
callable table, and ``MOVED``: what to type instead of a name that is gone.
"""

import importlib
import inspect
import shlex
import sys


class _LazyCmd:
    """A command callable that imports its module only when first invoked, so a
    single ``python tasks.py <cmd>`` imports only the one module it runs."""

    def __init__(self, modpath: str, name: str):
        self._modpath = modpath
        self._name = name

    def resolve(self):
        return getattr(importlib.import_module(self._modpath), self._name)

    def __call__(self, extra):
        return self.resolve()(extra)


class _LazyModule:
    """``<alias>.cmd_x`` in the COMMANDS table → a _LazyCmd, with no import yet."""

    def __init__(self, modpath: str):
        self._modpath = modpath

    def __getattr__(self, name: str) -> _LazyCmd:
        return _LazyCmd(self._modpath, name)


curate = _LazyModule("scripts.tasks.curate")
daemon = _LazyModule("scripts.tasks.daemon")
downloads = _LazyModule("scripts.tasks.downloads")
gui = _LazyModule("scripts.tasks.gui")
inference = _LazyModule("scripts.tasks.inference")
masking = _LazyModule("scripts.tasks.masking")
preprocess = _LazyModule("scripts.tasks.preprocess")
training = _LazyModule("scripts.tasks.training")
utilities = _LazyModule("scripts.tasks.utilities")

# name → (callable, one line for --help). The long help is the callable's docstring.
COMMANDS = {
    # Everyday
    "gui": (gui.cmd_gui, "Open the GUI (LINE=moss | qwen: that model's own window)"),
    "download-models": (
        downloads.cmd_download_models,
        "Download the models a first run needs",
    ),
    "preprocess": (
        preprocess.cmd_preprocess,
        "Build captions and every training cache from image_dataset/",
    ),
    "lora": (training.cmd_lora, "Train a LoRA (configs/methods/lora.toml)"),
    "test": (
        inference.cmd_test,
        "Render with the newest LoRA (TURBO=1, HYDRA=1, MERGED=1, EASYCONTROL=1, …)",
    ),
    # Dataset
    "preprocess-te": (
        preprocess.cmd_preprocess_te,
        "Rebuild the captions in full and re-encode all text embeddings",
    ),
    "caption-autotag": (
        preprocess.cmd_caption_autotag,
        "Tag images; --mode merge | overwrite also rewrites captions that exist",
    ),
    "mask": (masking.cmd_mask, "Write SAM3 loss masks (--clean removes them)"),
    "curate-group": (
        curate.cmd_curate_group,
        "Group similar images for the GUI Dataset tab",
    ),
    "preprocess-config": (
        preprocess.cmd_preprocess_config,
        "Preprocess the folders of a --dataset_config TOML (ComfyUI trainer node)",
    ),
    # Training
    "lora-gui": (
        training.cmd_lora_gui,
        "Train from configs/gui-methods/<variant>.toml (e.g. tlora, hydralora)",
    ),
    "turbo": (training.cmd_turbo, "Distill a 4-step LoRA student"),
    "soup": (
        training.cmd_soup,
        "Average several fine-tunes into one LoRA (TARGET=<artist>)",
    ),
    "easycontrol": (
        training.cmd_easycontrol,
        "Train image conditioning (EASYADAPTER=<i2i task>)",
    ),
    "i2i-stage": (
        training.cmd_i2i_stage,
        "Generate an i2i task's image pairs (TASK=<task>)",
    ),
    "i2i-preprocess": (
        training.cmd_i2i_preprocess,
        "Cache an i2i task for training (TASK=<task> MODEL=anima | moss)",
    ),
    # Inference
    "gen": (
        inference.cmd_gen,
        "Batch generation on the GPU queue; same options as test",
    ),
    "comfy-batch": (
        utilities.cmd_comfy_batch,
        "Queue a workflow of workflows/ on ComfyUI as a batch (W=<name>)",
    ),
    "merge": (utilities.cmd_merge, "Bake the newest LoRA into the base DiT"),
    # Runs and logs
    "run-status": (
        utilities.cmd_run_status,
        "How a run or job is doing: step, ETA, last log lines (RUN=<name|id>)",
    ),
    "export-logs": (
        utilities.cmd_export_logs,
        "TensorBoard scalars to JSON (RUN=<dir>, SUMMARY=1)",
    ),
    "print-config": (
        utilities.cmd_print_config,
        "Merged training config with where each value came from",
    ),
    # GPU queue
    "daemon": (daemon.cmd_daemon, "Start the job daemon"),
    "daemon-status": (
        daemon.cmd_daemon_status,
        "Health, then running, paused and queued jobs",
    ),
    "daemon-jobs": (
        daemon.cmd_daemon_jobs,
        "Job history, newest last (--full, --failed, RUN=<name>)",
    ),
    "daemon-log": (
        daemon.cmd_daemon_log,
        "A job's output (JOB=<id>, RUN=<name>; default the active job)",
    ),
    "daemon-attach": (daemon.cmd_daemon_attach, "Follow a job's output live"),
    "daemon-wait": (daemon.cmd_daemon_wait, "Wait for a job and exit with its code"),
    "daemon-run": (
        daemon.cmd_daemon_run,
        'Queue any script: ARGS="<script.py> [flags]"',
    ),
    "daemon-pause": (
        daemon.cmd_daemon_pause,
        "Pause the running job (RELEASE=1 also frees the GPU)",
    ),
    "daemon-resume": (daemon.cmd_daemon_resume, "Resume a paused job"),
    "daemon-kill": (daemon.cmd_daemon_kill, "Stop one job; the queue goes on"),
    "daemon-terminate": (
        daemon.cmd_daemon_terminate,
        "Stop the daemon, its job and its queue",
    ),
    "daemon-prune": (
        daemon.cmd_daemon_prune,
        "Delete old job folders (lists them unless --apply)",
    ),
    "runpod": (daemon.cmd_runpod, "Rent and manage RunPod pods"),
    # Setup
    "download-model": (
        downloads.cmd_download_model,
        "Download models by name; no name lists them all",
    ),
    "update": (utilities.cmd_update, "Update to the newest release"),
    "sync": (utilities.cmd_sync, "Install the Python packages for this GPU"),
    "gui-shortcut": (gui.cmd_gui_shortcut, "Windows desktop shortcut for the GUI"),
    # Development
    "test-unit": (utilities.cmd_test_unit, "Run the tests"),
    "vendor-sync": (
        utilities.cmd_vendor_sync,
        "Refresh the custom nodes' copies of library/",
    ),
}

# Heading printed above this command in --help.
_HEADINGS = {
    "gui": "Everyday",
    "preprocess-te": "Dataset",
    "lora-gui": "Training",
    "gen": "Inference",
    "run-status": "Runs and logs",
    "daemon": "GPU queue",
    "download-model": "Setup",
    "test-unit": "Development",
}

# Names that are gone → the command to run instead. Calling one prints it and
# exits non-zero; nothing runs.
MOVED = {
    "preprocess-resize": 'make preprocess ARGS="--only resize"',
    "preprocess-vae": 'make preprocess ARGS="--only vae"',
    "preprocess-demote": 'make preprocess ARGS="--only demote"',
    "preprocess-captions": 'make preprocess ARGS="--only captions"',
    "preprocess-pe": 'make preprocess ARGS="--only pe --encoder pe"',
    "preprocess-pe-spatial": 'make preprocess ARGS="--only pe --encoder pe_spatial"',
    "preprocess-reconcile": 'make preprocess ARGS="--reconcile"',
    "caption-index": 'make preprocess ARGS="--only index"',
    "caption-position": 'make preprocess ARGS="--only position"',
    "caption-full": 'make preprocess-te ARGS="--no_te"',
    "autotag": "python -m anime_tools.tagger.cli.autotag --image <path>",
    "tagger": "python -m anime_tools.tagger.cli.main --mode build_vocab",
    "test-tagger": "python -m anime_tools.tagger.cli.main --mode predict --image <path>",
    "tagger-build": "python -m anime_tools.tagger.cli.build_ckpt",
    "test-hydra": "make test HYDRA=1",
    "test-turbo": "make test TURBO=1",
    "test-merge": "make test MERGED=1",
    "test-smc-cfg": "make test SMC_CFG=1",
    "test-easycontrol": "make test EASYCONTROL=1 REF_IMAGE=<path>",
    "easycontrol-staging": "make i2i-stage TASK=<task>",
    "easycontrol-preprocess": "make i2i-preprocess TASK=<task>",
    "mask-clean": 'make mask ARGS="--clean"',
    "gui-qwen": "make gui LINE=qwen",
    "gui-moss": "make gui LINE=moss",
    "download-list": "make download-model",
    "download-anima": 'make download-model ARGS="anima"',
    "download-anima-variant": 'make download-model ARGS="<variant>"',
    "download-sam3": 'make download-model ARGS="sam3"',
    "download-pe": 'make download-model ARGS="pe"',
    "download-pe-spatial": 'make download-model ARGS="pe-spatial"',
    "download-tagger": 'make download-model ARGS="tagger"',
    "download-tagger-model": 'make download-model ARGS="tagger-model"',
    "download-danbooru-tags": 'make download-model ARGS="danbooru-tags"',
    "download-vocab-pack": 'make download-model ARGS="vocab-pack"',
    "test-core": 'make test-unit ARGS="-m core"',
}


def _force_utf8_stdio():
    """Reconfigure stdout/stderr as UTF-8 with ``errors="replace"``.

    Status glyphs (``✓``/``✗``) otherwise raise ``UnicodeEncodeError`` on a
    non-UTF-8 Windows console (e.g. cp949). Streams without ``reconfigure``
    (pytest capture, some pipes) are skipped.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _print_help() -> None:
    print("Usage: make <target> [-- --flag value]")
    print('       make <target> [ARGS="--flag value"]')
    print("       python tasks.py <target> [--flag value]")
    for name, (_, line) in COMMANDS.items():
        if name in _HEADINGS:
            print(f"\n{_HEADINGS[name]}")
        print(f"  {name:18s} {line}")
    print("\nMore on one target: python tasks.py <target> --help")


def _print_moved(name: str, extra: list[str]) -> None:
    command = MOVED[name]
    print(f"`{name}` is now:\n\n  {command}\n", file=sys.stderr)
    if extra:
        where = "in the same ARGS" if command.startswith("make ") else "after it"
        print(f"Put your flags {where}: {shlex.join(extra)}", file=sys.stderr)


def main():
    _force_utf8_stdio()
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        _print_help()
        sys.exit(0)

    command, extra = sys.argv[1], sys.argv[2:]
    if command in MOVED:
        _print_moved(command, extra)
        sys.exit(2)
    if command not in COMMANDS:
        print(f"Unknown command: {command}", file=sys.stderr)
        print("Run 'python tasks.py --help' for available commands", file=sys.stderr)
        sys.exit(1)

    fn, line = COMMANDS[command]
    if extra and extra[0] in ("-h", "--help"):
        print(f"{command}: {line}\n")
        print(inspect.getdoc(fn.resolve()) or "(no detailed help)")
        sys.exit(0)
    fn(extra)


if __name__ == "__main__":
    main()
