#!/usr/bin/env python3
"""The GPU daemon from Python: submit → follow → read the result.

`anima_daemon` is a local FIFO queue that runs one GPU job at a time and outlives the
process that submitted it. This script drives it with `anima_daemon.client`; the HTTP
API and the CLI are in `anima_daemon/README.md`.

There are two kinds of job, and this script submits one of each:

  * **train**   — `client.submit(method=…, preset=…, overrides=…)`, a `train.py` run
  * **command** — `client.submit_command(label=…, argv=[…])`, any `python <argv>`

    # print what would be submitted (no daemon, no GPU)
    python examples/13_daemon_jobs.py

    # train a LoRA, then render with it
    python examples/13_daemon_jobs.py --submit --max_train_epochs 8

    # any script as a command job, e.g. an experiment
    python examples/13_daemon_jobs.py --command examples/14_minimal_train_loop.py --steps 200

The queue has no dependencies between jobs, so `submit_and_wait` raises on a failed
job and the next one is never submitted. Closing this script leaves the running job
alone and drops the steps after it. (A command job can carry `chain_train`, which has
the daemon itself queue a training run on success.)

Prereqs for --submit: `make download-models` and `make preprocess`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from anima_daemon.client import DaemonClient, ensure_daemon
from anima_daemon.config import job_dir

# A command job is killed after 120 s without output by default; a model load plus
# the first compile can be quieter than that.
STALL_TIMEOUT = 600.0
POLL_SECONDS = 30.0


def progress_line(job_id: str) -> str:
    """The job's step / loss from its `progress.jsonl`, as `make run-status` reads it.
    Empty while it loads, and for a script that writes no such file."""
    from library.runtime.progress import read_status

    try:
        status = read_status(str(job_dir(job_id) / "progress.jsonl"))
    except (OSError, ValueError):
        return ""
    if status["global_step"] is None:
        return ""
    loss = (status["metrics"] or {}).get("loss")
    loss_note = f"  loss {loss:.4f}" if isinstance(loss, float) else ""
    return f"step {status['global_step']}/{status['total_steps']}{loss_note}"


def submit_and_wait(client: DaemonClient, name: str, response: dict) -> dict:
    """Follow a just-submitted job to its end; return its record or raise."""
    job_id = response["job_id"]
    print(f"{name}: queued as {job_id}  (live log: make daemon-attach JOB={job_id})")
    while True:
        try:
            record = client.wait(job_id, timeout=POLL_SECONDS)
            break
        except TimeoutError:
            state = (client.job_record(job_id) or {}).get("state")
            print(f"{name}: {state}  {progress_line(job_id)}".rstrip())
    if record["state"] != "done":
        raise SystemExit(
            f"{name} ended {record['state']}: {record.get('error')}\n"
            f"log: make daemon-log JOB={job_id}"
        )
    print(f"{name}: done")
    return record


def train_payload(opts: argparse.Namespace) -> dict:
    """Keyword arguments of `client.submit`. `overrides` become `--key value` on top of
    the base → preset → method merge."""
    return {
        "method": opts.method,
        "preset": opts.preset,
        "overrides": {
            "output_name": opts.output_name,
            "max_train_epochs": opts.max_train_epochs,
        },
    }


def generate_argv(opts: argparse.Namespace, lora: str) -> list[str]:
    """`inference.py` argv from the same typed request examples/01 uses."""
    from anima_lora import GenerationRequest

    request = GenerationRequest(
        prompt=opts.prompt,
        seed=opts.seed,
        lora_weight=[lora],
        lora_multiplier=1.0,
        save_path="output/tests",
    )
    return ["inference.py", *request.to_argv()]


def final_checkpoint(job_id: str, output_name: str) -> str:
    """The run's own `<output_name>.safetensors`, from its progress stream. The last file
    saved can be a side copy (`-raw`, `-ema…`), written after it."""
    with open(job_dir(job_id) / "progress.jsonl", encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]
    for event in reversed(events):
        if event["ev"] == "ckpt" and Path(event["path"]).stem == output_name:
            return event["path"]
    raise SystemExit(f"job {job_id} finished without saving {output_name}")


def train_then_generate(client: DaemonClient, opts: argparse.Namespace) -> None:
    record = submit_and_wait(
        client, "train", client.submit(**train_payload(opts), start=True)
    )
    lora = final_checkpoint(record["id"], opts.output_name)
    print(f"LoRA → {lora}")

    record = submit_and_wait(
        client,
        "generate",
        client.submit_command(
            label="gen",
            argv=generate_argv(opts, lora),
            stall_timeout=STALL_TIMEOUT,
            start=True,
        ),
    )
    # inference.py leaves a manifest for the daemon, which puts its path on the record.
    # A bench script's `write_result` envelope arrives the same way.
    with open(record["result_path"], encoding="utf-8") as f:
        for image in json.load(f)["images"]:
            print(f"image → {image}")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true", help="train, then generate")
    mode.add_argument(
        "--command",
        nargs=argparse.REMAINDER,
        metavar="SCRIPT.py …",
        help="submit this script and its arguments as a command job (goes last)",
    )
    p.add_argument("--method", default="lora")
    p.add_argument("--preset", default="default")
    p.add_argument("--output_name", default="example_13")
    p.add_argument("--max_train_epochs", type=int, default=8)
    p.add_argument("--prompt", default="a red fox sitting in a snowy forest")
    p.add_argument("--seed", type=int, default=42)
    opts = p.parse_args()

    if opts.command:
        client = ensure_daemon()  # starts the daemon when none is up
        response = client.submit_command(
            label=opts.command[0],
            argv=opts.command,
            stall_timeout=STALL_TIMEOUT,
            start=True,
        )
        record = submit_and_wait(client, "command", response)
        if record.get("result_path"):
            print(f"result → {record['result_path']}")
    elif opts.submit:
        train_then_generate(ensure_daemon(), opts)
    else:
        print("train:   ", json.dumps(train_payload(opts)))
        print("generate:", json.dumps(generate_argv(opts, "<the trained LoRA>")))


if __name__ == "__main__":
    main()
