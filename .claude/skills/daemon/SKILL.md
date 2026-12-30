---
name: daemon
description: Submit, monitor, and manage GPU jobs through the anima daemon (make daemon-*, make gen, make run-status, MCP bridge, discovery). Load before launching any GPU process as an agent, checking training-run progress, batch-generating images, or wiring a new daemon client.
---

# Daemon job queue & GPU work

A local FIFO job queue (`anima_daemon/`), auto-started by the first submit. Every flag, the
run-name rule, scheduling, pausing, the HTTP / Python / MCP clients: `anima_daemon/README.md`.

**Agent-launched GPU work must go through the daemon.** A GPU process started from a Claude
Code background Bash is SIGKILLed by the harness sandbox after ~1 min, with no trace or
traceback. A daemon job survives the terminal and queues behind a live run instead of
OOM-colliding with it.

## Submit, wait, read

1. **Submit with `--queue`**: `make daemon-run ARGS="--queue [--stall-timeout S] <script.py> …"`,
   `make lora ARGS="--queue …"`, the same on `make turbo` and `make gen` (`make test`'s flags
   as a batch job; its `result_path` is the `gen_manifest.json`). It prints the job id and
   returns; without `--queue` it blocks the Bash until the job ends.
   `AT=01:00` starts the job at that time.
2. **Wait** with one Bash `run_in_background: true` running `make daemon-wait JOB=<id>`; it
   notifies once, when the job ends, and prints its state and `returncode` (`make` turns every
   nonzero exit into 2). For jobs queued back to back, wait
   on the last one whose result you act on.
3. **Read** `make run-status RUN=<id>`, then `make daemon-log JOB=<id>`. Send step / ETA
   updates only when the user asks for them.

| question | command |
|---|---|
| How is the running job doing? What is it running? | `make run-status` |
| …and job `<id>` / run `<name>`: state, exit code, command, end of its log? | `make run-status RUN=<id or name>` |
| Is anything running or queued? | `make daemon-status` |
| Its output | `make daemon-log [JOB=<id>] ARGS="-n 200"` (`-n 0` = all) |
| Every job of run `<name>`, with its job directory | `make daemon-jobs RUN=<name>` |
| What ran lately / what failed | `make daemon-jobs` / `ARGS="--failed"` (newest last) |
| One full record + its bench `result.json` | `make daemon-status JOB=<id>` |
| The scalars of a train run | `make export-logs RUN=output/logs/<run> SUMMARY=1` |

The read commands take `JOB=<id>` or `RUN=<run name>` (the newest job of that name);
`daemon-kill`, `daemon-pause` and `daemon-resume` take `JOB=<id>` only, and without it act on
the active job.

## Traps that cost a run

- **Stall watchdog**: a command job silent for 120 s is killed. Give a long quiet phase
  `--stall-timeout S` (`0` = off).
- **`daemon-run`'s own flags go before the script path**; after it every token reaches the child.
- **`make daemon-terminate` kills the active job and discards the queue**, scheduled jobs
  included. To stop one job: `make daemon-kill JOB=<id>`.
- **`daemon-pause` keeps the VRAM and holds the queue**; `RELEASE=1` (train.py jobs) saves,
  exits and frees the GPU.
- **A job's env is daemon-env ← `captured_env` ← `extra_env`.** `captured_env` is the submit
  shell's whitelisted vars (`ANIMA_*`, `CUDA_*`, `HF_*`, `PYTORCH_*`, …; README § `POST /jobs`).
  Everything else, and every whitelisted var the submit shell does **not** set, comes from the
  shell that booted the daemon, possibly days ago: a daemon booted with
  `ANIMA_VOCAB_PACK=<preview pack>` trains a later submit without the var on that pack. Set
  every env lever the job depends on in the submit shell, and confirm it from the job:
  `captured_env` in its record, `/proc/<pid>/environ`, or the line the job logs.
- **When the daemon's env is in doubt** (an old session booted it, a lever changed, a run is
  about to take hours) and `make daemon-status` lists no unfinished job, `make
  daemon-terminate` resets it: state is on disk, and the next submit boots a daemon from the
  current shell.
- **Never hardcode port 8765**: it falls back to an ephemeral one. Resolve it from
  `output/daemon/daemon.json` (`DaemonClient()` does).

## Waiting on a job

- `daemon-wait` is CPU-only, so the GPU-process kill does not apply to it, and a background
  command has no time limit in an interactive local session. Do not hand-roll a poll loop.
- Not **Monitor**: its deadline is capped at 30 min and it kills the command at expiry.
- Linux reaps background shells under critical memory pressure once the session has idled
  30 min (`CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1` turns it off), so a waiter can vanish
  during a RAM-heavy run. `make run-status RUN=<id>` still has the answer.
- `ARGS="--timeout S"` bounds the wait (README § Reading the queue).
