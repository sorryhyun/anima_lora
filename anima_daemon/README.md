# Anima training daemon — REST + programmatic interface

A single localhost process owning a **serial job queue**: submit a training run
(or a plain command), one job runs at a time, state survives restarts, observers
poll or stream rather than holding the run open. The GUI Train button, the
ComfyUI trainer node and `make … --queue` all submit here; this doc is the same
surface for direct use from a script, an MCP server, or an agent.

`http://127.0.0.1:<port>`, JSON in / JSON out, no auth, localhost only
(`config.py`). The port is 8765 unless taken, then ephemeral, so resolve it from
the pidfile; `DaemonClient()` and `ensure_daemon()` do. All state is on disk under
`output/daemon/`, so anything that can read files can observe a run with the HTTP
port down.

## Command line

The daemon auto-starts on the first submit. `make <target> ARGS="…"` and
`python tasks.py <target> …` are the same command.

```bash
make daemon-run ARGS="bench/x/run_probe.py --n 5"      # attach + stream; exit = the job's code
make daemon-run ARGS="--queue long_sweep.py"           # detach, print the job id
make daemon-run ARGS="--stall-timeout 0 quiet_loop.py" # no stall watchdog
make daemon                                            # start the daemon without a job
```

- **Run modes.** GPU targets attach by default (ctrl-C detaches, the job lives on);
  `--queue` detaches at once, `--inline` runs the child with no daemon (pdb / py-spy /
  nsys). `ANIMA_RUN_MODE={attach,detach,inline}` sets the default; `PROFILE_STEPS` /
  `ANIMA_ACCELERATE_LAUNCH` force inline unless a mode flag is given.
- **`daemon-run`'s own flags** (`--label`, `--stall-timeout`) are read **only before the
  script path**: after it every token belongs to the child (bench scripts define their own
  `--label`), and a literal `--` passes everything after it verbatim. Without a daemon-side
  label, the child's `--label` joins the display one (`run_bench:ko3_a`).
- **Paths.** A command job runs with the checkout as its cwd. In a submit typed in another
  directory, each relative path that exists there (or whose parent does) is rewritten, and
  each rewrite is printed: relative to the checkout when it lies inside it, through the link
  when a top-level symlink of the checkout leads to it, else absolute (`cjk_rl/run.py` typed
  in a sibling checkout → `/…/anima_research/cjk_rl/run.py`). A Makefile that forwards with
  `make -C <checkout>` passes the typed directory as `ANIMA_DAEMON_SUBMIT_CWD=$(CURDIR)`.
  A path written as `project/…` is refused while the checkout has no `project` link.

For callers that can't import `tasks.py`:

```bash
python -m anima_daemon submit [--label L] [--stall-timeout S] [--at TIME] [--wait] [--hold] -- <argv…>
python -m anima_daemon wait <job_id> [--timeout S]   # exit = job's exit code
python -m anima_daemon status [job_id]               # health + base_url + stale_code, or one record
curl -s 127.0.0.1:8765/health                        # {"ok":true,"pid":…,"active_job":…,"paused":…}
```

### Scheduled start

```bash
make turbo AT=01:00 ARGS="--config …"                    # any target that submits here
make daemon-run AT="2026-12-29 01:00" ARGS="probe.py"
```

`HH:MM` is its next occurrence, local time. The submit detaches (`AT` wins over `--inline`).
The job stays `queued`, out of the queue, and joins the queue's tail when its time comes: an
idle queue starts it at once, otherwise it runs after the running job and those queued before
that moment. Jobs submitted meanwhile pass it. Its line shows `at 12-29 01:00`;
`daemon-kill JOB=<id>` cancels it. A daemon restart keeps the time (`not_before` in
`job.json`), and one that passed while the daemon was down joins the queue at the next boot
(after a reboot nothing starts the daemon until the next submit or `make daemon`). A paused
queue gate holds it like any other job, and `daemon-terminate` discards it with the queue.

### Stall watchdog

A command job is killed when its `stdout.log` and `progress.jsonl` have both been frozen for
120 s; train jobs are not watched. `--stall-timeout S` (`stall_timeout` in the API) sets a
job's budget, `0` turns it off. A quiet tree that still burns CPU is spared up to 8× the
budget. `bench/_common.py::start_heartbeat()` is a one-line stdout keep-alive.

## Reading the queue

| command | answers |
|---|---|
| `make run-status` | how the running job is doing (without one: the newest run). Name, state, elapsed, command, and step / ETA / losses / last checkpoint from its `progress.jsonl`, or its last log lines and their age when it writes none |
| `make daemon-status` | is the daemon up, and what is running, paused or queued (exit 1 = daemon down); with `JOB=`, one full record as JSON, its result envelope under `result` |
| `make daemon-jobs` | the history, one greppable line per job |
| `make daemon-log` | a job's stdout off disk: 100 lines, `ARGS="-n 200"`, `-n 0` = all. Without a job: the active one, else the newest that has a log |
| `make daemon-attach` | a job's stdout live (ctrl-C detaches); the event stream when nothing runs |
| `make daemon-wait` | blocks until a job (default: the active one) ends, prints its record + result envelope, exits with its code |

Each takes `JOB=<id>` or `RUN=<run name>`; a name that several jobs share means its newest job
(`daemon-jobs` lists them). `daemon-kill`, `daemon-pause` and `daemon-resume` take `JOB=<id>`
or act on the active job, and refuse a run name. `run-status`, `daemon-jobs`, `daemon-log`,
`daemon-wait` and `daemon-status JOB=` fall back to the on-disk records with the daemon down.

`run-status` also takes a `.progress.jsonl` path, `ARGS="--list"` (every run with a stream),
`ARGS="--json"` and `ARGS="--jobs-dir ''"` (skip the daemon's jobs).

`daemon-wait ARGS="--timeout S"` gives up after S seconds with exit `124` and a JSON snapshot:
`state`, the last `progress.jsonl` event, its staleness. `make` turns every nonzero exit into 2
(its `Error 124` line keeps the code); `JOB=<id> python tasks.py daemon-wait --timeout S`
returns 124 itself.

### `daemon-jobs`

A line is when · id · state · `rc=` · duration · run name · first error line, **oldest first**
(`| tail -5` = the five newest), closed by `N of M jobs`.

| flag | effect |
|---|---|
| — | the newest 15 |
| `--limit N` / `--full` | another cap / the whole history |
| `--running` / `--failed` / `--done` | running + paused / error + stopped / done |
| `--state s[,s]` | exact states; `queued,running,paused` = everything unfinished. An unknown state exits 2 |
| `--run NAME` (`RUN=<name>`) | the jobs with exactly that run name (or id), whole history, each line ending in the job directory: the newest 5 and the count, `--full` for all; exit 1 = none |

It warns about a flag it does not know and prints the list without it.

### Run names

The run name of a job is the first of:

1. a naming flag in its argv: `--name`, `--path_pattern`, `--output_name`, `--label`, `--run`
   (unless `--run` holds a path);
2. the stem of its `--config` file (`…/x2llgf1024_1122_1919.toml` → `x2llgf1024_1122_1919`,
   followed by the script). A config under `configs/` is a shipped recipe many jobs share, so
   there it is what the job writes (the stem of `--output`, the last folder of `--out_dir` /
   `--out`), else the config's last two path parts (`swap_text/train`);
3. the `-m` module or script path.

A train job uses its `output_name` (followed by the method), else the method. A later job that
only passes `--init <name>` is another run.

## Two job kinds

| kind | what it runs | how it finalizes |
|------|--------------|------------------|
| `train` (default) | a `train.py` run built from `method` + `preset` + `overrides` + `extra` | `progress.jsonl` stream + exit code |
| `command` | a plain `python <argv>` task (preprocess, mask, a distill loop) | exit code; a loop that writes `$ANIMA_DAEMON_JOB_DIR/progress.jsonl` (moss train, via `library.runtime.progress.command_job_path`) is read like a train job's, but a nonzero exit outranks its `run_end` "ok" |

A train job's record keeps `method`/`preset`/`overrides`/`extra` and builds its
launch argv at spawn, so its `argv` field stays empty; a command job's `argv` is
literally what runs (`jobs/<id>/job.json`).

A `command` job can carry a **`chain_train`** spec — `{method, preset,
methods_subdir, overrides}` — and the daemon auto-enqueues that training job when
the command succeeds, even if the submitter has exited. The follow-on id lands in
the command job's `chained_job_id`.

## REST endpoints

Bodies are plain JSON dicts; no schema validation. Field reference for the `Job`
record is in `jobs.py`.

### `GET /` · `GET /tools` — self-description

`GET /` (alias `/readme`) serves this README. `GET /tools` returns the operation
manifest (`[{name, description, method, path, input_schema}, …]`, JSON-Schema
inputs), which is what the MCP bridge registers.

### `POST /jobs` — submit

Training job:
```json
{
  "method": "lora",
  "preset": "default",
  "methods_subdir": "gui-methods",
  "overrides": {"network_dim": 32, "max_train_epochs": 64},
  "extra": ["--some_flag"],
  "config_snapshot": null,
  "config_file": null,
  "start": true
}
```
Only `method` is required. `overrides` become `--key value`; `extra` is appended
verbatim. `config_snapshot` (a merged config dict) or `config_file` (a path) pin
the exact config; without one the daemon re-runs the `base → preset → method →
overrides` merge at launch, so a config edit made while the job is queued reaches
it. Optional `captured_env` is a whitelisted snapshot of the submitter's shell (`ANIMA_*`,
`CUDA_*`, `HF_*`, `PYTORCH_*`, `TORCH_*`, `NCCL_*`, `FLASH_ATTN_*`, `TORCHINDUCTOR_*`, `TRITON_*`) layered under the job's env at
spawn (**daemon-env ← captured_env ← extra_env**). The Python client and MCP
bridge fill it automatically; pass `{}` to opt out.

Command job:
```json
{
  "kind": "command",
  "label": "preprocess",
  "argv": ["tasks.py", "preprocess-config", "..."],
  "extra_env": {"FOO": "bar"},
  "chain_train": {"method": "lora", "preset": "default", "methods_subdir": "gui-methods", "overrides": {}},
  "stall_timeout": 600,
  "start": true
}
```
`argv` is required (non-empty list); `chain_train` is optional.

`stall_timeout` (seconds, `0` = off): § Stall watchdog.

`not_before` (either kind: `"HH:MM"`, `"YYYY-MM-DD HH:MM"` or epoch seconds) schedules the
job (§ Scheduled start); a string it cannot read is a 400.

`start` gates the queue: `true` → run now (resumes the gate), `false` → pause
the gate only if nothing else is queued or running (otherwise the job advances
behind them), omitted/`null` → leave the gate as-is.

Response: `201 {"job_id": "20260611-142233-a1b2c3", "state": "queued"}`.

### `GET /jobs` — list

`[job, …]` (full records, submission order). `state` ∈ `queued | running |
paused | done | error | stopped`.

### `GET /jobs/{id}` — status

The job record plus two live fields:
- `latest` — last event from `progress.jsonl` (`null` for a command job that writes none)
- `stale_for` — seconds since the last progress tick

plus `result_path` / `result_summary` once terminal.

### `GET /jobs/{id}/progress` — query the structured progress stream

Filtered view of the job's `progress.jsonl` (train jobs, and command jobs that write one): loss/lr/metric
curves (`step`), validation CMMD (`val`), checkpoint saves (`ckpt`), mirrored
WARNING+ log records (`log`), run outcome (`run_start`/`run_end`). Query params,
all optional:

| param | meaning |
|-------|---------|
| `events` | comma-separated `ev` kinds to keep, e.g. `events=step,val` |
| `since_step` | keep events at/after this `global_step` (step-less events inherit the preceding step) |
| `every_nth` | thin `step` events to every n-th (the latest step is always kept) |
| `last_n` | trailing cap on returned events (default 200) |

Returns `{job_id, state, progress_path, count, events}`.

```
GET /jobs/{id}/progress?events=step,log&every_nth=50
```

### `POST /jobs/{id}/stop` — abort

Tree-kills a running or queued job. Returns `{job_id, state}`. The client's
`stop()` with no id resolves the active job from `/health`.

### `POST /jobs/{id}/pause` · `POST /jobs/{id}/resume` — tree-freeze

`pause` SIGSTOPs the job's whole process tree (dataloader workers included);
`resume` SIGCONTs it. Works on any job with no cooperation from the child. The
CUDA context and VRAM survive, so resume is instant. Returns
`{job_id, state, error?}` (`error` on a refusal; 404 only for an unknown id).
`pause_job`/`resume_job` with no id resolve the active job.

- **The queue does NOT advance past a paused job** — it still owns its VRAM slot.
- **Refused** for anything not `running`, and for a multi-GPU `accelerate launch`
  run (a frozen NCCL rank trips the collective heartbeat).
- `stale_for` freezes while paused. Wall-clock throughput/ETA inside the run
  includes the pause.
- The freeze outlives a daemon restart. `stop`/`shutdown` thaw the tree first.
- A paused run holds only its allocated VRAM, so a small `--inline` job fits in
  the remainder.

**`{"release_model": true}`** in the body (`make daemon-pause RELEASE=1`,
`client.pause_job(id, release_model=True)`) frees the GPU instead, for **train.py jobs
only** (a command job has no cooperative checkpoint and is refused). The daemon drops
`pause.request` in the job dir; at its next optimizer step the trainer
(`library/runtime/pause.py`) writes the resumable `<output_name>-checkpoint` weights +
`-checkpoint-state` dir (the files auto-resume uses, regardless of `checkpointing_epochs`)
and `pause.ack.json`, and exits with `run_end status="paused"` carrying `state_dir`. The
call returns `{job_id, state: "running", release_requested: true}` at once: the job stays
`running` until the trainer has exited (`status_detail` says so), then is `paused` with
`released: true`, `pid: null` and `resume_state_dir` set. A frozen job is thawed first.

- **The GPU is fully released and the queue DOES advance** past a released job.
- `resume` re-enqueues it at the **front** of the queue with `--resume <state_dir>
  --skip_until_initial_step` appended to `extra` (`resume_count` increments). It relaunches
  when the slot frees: model reload + recompile, **not** instant. The resumed run removes
  the state dir on completion.
- `stop` finalizes it `stopped`. A released job survives a daemon restart as it is.
- `accelerate launch` runs can be released: every rank reaches the save collective together.

### `POST /queue/pause` · `POST /queue/start`

Hold / resume the queue gate. A paused queue keeps accepting submissions but
launches nothing.

### `GET /jobs/{id}/logs` — SSE log tail

Each `data:` line is a line of the job's combined stdout+stderr, from the start
of the file. Emits a final `{"ev":"eof","state":…}` once the job is terminal and
the log is drained.

### `GET /events` — SSE daemon lifecycle

Job start/finish and friends, plus `: keepalive` comments while idle.

### `GET /health`

`{"ok", "pid", "port", "root", "fingerprint", "active_job", "paused",
"worker_alive", "worker_idle_for"}`. `root` is the checkout the daemon belongs to
(`daemon_matches_root` in `client.py`). `fingerprint` is the content hash of
`anima_daemon/*.py` the daemon booted with (§ Restarts). `worker_idle_for` is seconds
since the job worker last advanced — large while a job sits `queued` means the worker
is behind a long run, or, with `worker_alive` false, has died.

### `POST /shutdown`

`{"kill_jobs": true}` → stop the daemon, kill the running job and finalize every queued
job `stopped` on disk. `{"kill_jobs": false}` leaves both for the next boot to re-adopt
and re-enqueue.

## Python client (`anima_daemon.client`)

`urllib`-based, no `library.*` / torch imports. Runnable version:
[`examples/13_daemon_jobs.py`](../examples/13_daemon_jobs.py).

```python
from anima_daemon.client import DaemonClient, ensure_daemon   # `Client` is an alias

client = ensure_daemon()          # start-if-needed, returns a live client
# or: client = DaemonClient()     # attach only; assumes one is up

r = client.submit(
    method="lora",
    preset="default",
    methods_subdir="gui-methods",
    overrides={"network_dim": 32, "max_train_epochs": 64},
    start=True,
)
job_id = r["job_id"]

job = client.wait(job_id)                     # optional: poll=…, timeout=…
print(job["state"], job.get("error"), job.get("result_path"))

for line in client.stream_logs(job_id):       # ends once the job is terminal
    print(line)

client.pause_queue(); client.start_queue()           # queue gate
client.pause_job(job_id); client.resume_job(job_id)  # tree-freeze (no id → active)
client.stop(job_id)                                  # or stop() for the active job
client.list_jobs()
```

`submit_command(label=…, argv=[…], chain_train=…, stall_timeout=…)` submits a
command job. Methods map 1:1 onto the endpoints, with two client-side extras:

- **`wait(job_id, poll=5.0, timeout=None)`** — block to terminal, return the final
  record. Interval ramps 0.25s → `poll`. Raises `LookupError` for an unknown id
  and `TimeoutError` on `timeout`.
- **`job_record(job_id)`** — one record, falling back to the on-disk `job.json`
  when HTTP fails, so `wait` survives a restart mid-poll.

`ensure_daemon(expected_root=…)` refuses to attach to another checkout's daemon
while that daemon has live jobs.

## Result envelopes

A GPU job that produces an artifact record gets it lifted onto the job record on
the terminal transition. Producers:

| producer | writes | typical job |
|----------|--------|-------------|
| `bench/_common.py::write_result` | `bench/<m>/results/<ts>[-label]/result.json` | any bench / probe script |
| `inference.py::write_gen_manifest` | `<job_dir>/gen_manifest.json` | `make gen` batch generation |

One pointer file: the daemon exports `ANIMA_DAEMON_JOB_ID` /
`ANIMA_DAEMON_JOB_DIR` into every job's env, a producer that sees `JOB_DIR` drops
`<job_dir>/result_path.json` → `{"path": "<abs path>"}`, and the monitor records
`result_path` plus `result_summary` (`{label, metrics}`, lifted opaquely — the
schema is bench-owned). Both stay `null` for a job that wrote no envelope; the
artifacts never move. `write_result(run_dir, script=__file__, args=args,
metrics={…})` drops the pointer under the daemon and is a plain envelope write
otherwise. `python -m anima_daemon status <id>` and `daemon-wait` inline the
envelope under `result`.

## Observing without HTTP

```
output/daemon/
  daemon.json            pidfile: {pid, create_time, port, root, fingerprint}
  daemon.log             the detached daemon's own stdout/stderr
  current -> jobs/<id>/  the running job (last launched when idle); relative
  current.log -> jobs/<id>/stdout.log    symlinks, retargeted at launch/adopt,
                         so `tail -f output/daemon/current.log` follows whatever
                         the queue is driving. Best-effort (skipped where the
                         host refuses symlinks).
  jobs/<id>/
    job.json             the full Job record (atomic-replaced on each change;
                         carries `returncode` once the job process exits)
    stdout.log           the subprocess's captured stdout+stderr
    progress.jsonl       structured training progress (train jobs; command jobs that write one)
```

`state` in `job.json` is the fast check; the GUI reads these files directly
(`gui/jobs/daemon.py`).

### Retention

`jobs.prune_jobs()` runs at **daemon boot**, before `load_all()`. A dir is a
candidate only when its `job.json` parses, its state is terminal, it is older
than `ANIMA_DAEMON_JOB_RETENTION_DAYS` (by `ended_at`, else `submitted_at`, else
dir mtime), and it is not among the `ANIMA_DAEMON_JOB_RETENTION_KEEP` newest
terminal jobs. Queued / running / paused dirs and unreadable records are left
alone; the sweep is best-effort and never blocks boot.

```bash
make daemon-prune                              # dry-run preview
make daemon-prune ARGS="--apply"               # actually delete
make daemon-prune ARGS="--days 7 --keep 50 --apply --verbose"
```

Pure filesystem (`python -m anima_daemon prune`), works daemon up or down. With
one up, pruned jobs linger in its in-memory table until its next restart.

## Environment

| var | default | effect |
|-----|---------|--------|
| `ANIMA_DAEMON_PORT` | `8765` | preferred bind port |
| `ANIMA_DAEMON_PIDFILE` | `~/.anima/daemon.json` | per-user pidfile mirror (cross-checkout discovery) |
| `ANIMA_LORA_ROOT` | — | explicit repo root for pidfile discovery |
| `ANIMA_DAEMON_GPU_BUSY_FRAC` | `0.85` | pre-launch GPU guard: card busy above this used/total fraction |
| `ANIMA_DAEMON_GPU_RETRIES` / `_DELAY` | `1` / `2.0` | guard wait before launching anyway |
| `ANIMA_DAEMON_CMD_STALL_TIMEOUT` / `ANIMA_DAEMON_JOB_STALL_TIMEOUT` | `120` / `0` | stall budget of command / train jobs in seconds; `0` = off |
| `ANIMA_DAEMON_JOB_RETENTION_DAYS` | `30` | boot prune: age above which a *terminal* job dir is deleted; `0` disables |
| `ANIMA_DAEMON_JOB_RETENTION_KEEP` | `200` | newest terminal job dirs always kept, whatever their age |

## Restarts

Each daemon fingerprints its own `anima_daemon/*.py` at boot; every submit goes through
`ensure_daemon()`, which compares it to the on-disk source and on a mismatch does
`POST /shutdown {kill_jobs:false}` → respawn. Boot reconcile re-adopts the running job and
queued jobs persist, so the restart is lossless (~1–2s). `python -m anima_daemon status`
shows `stale_code`.

The daemon package never imports `library` / `networks` / `torch` and never
holds a model (`tests/test_daemon.py` enforces the imports).

## Gotchas

- **No blocking wait endpoint.** Poll `GET /jobs/{id}` or stream
  `/jobs/{id}/logs`; blocking lives on the client (`DaemonClient.wait()` /
  `make daemon-wait JOB=<id>`).
- **SSE responses are one-per-connection** (`Connection: close`); the socket
  closing is the client's EOF signal.

## MCP bridge (`mcp.py`)

A stdio MCP server over the same surface, newline-delimited JSON-RPC. Register it
as a command: the bridge resolves the daemon via the pidfile, so it survives port
changes and restarts.

```bash
# absolute paths; any cwd works. Other clients: the same command/args as JSON.
claude mcp add anima-daemon -- <repo>/.venv/bin/python <repo>/anima_daemon/mcp.py
```

The tool catalog is the `GET /tools` manifest (`tools.TOOLS`), with three
deviations:

- `tail_logs` (SSE) is replaced by **`tail_log`** `{id, lines=80}` — last N lines
  + current state in one call, reading the on-disk `job.json` + `stdout.log` as
  fallback. tqdm `\r`-redraws collapse to their final rendering.
- **`get_progress`** is served from the on-disk `progress.jsonl` (same filters as
  the HTTP endpoint), so it answers with the daemon down.
- Only `submit_training` / `submit_command` auto-start the daemon; every other
  tool is passive (`health` returns `{"up": false}` instead of erroring).

RunPod pods (`python -m anima_daemon.runpod`, `make runpod`) are rented by hand and are not
part of the queue: `anima_daemon/runpod/README.md`.
