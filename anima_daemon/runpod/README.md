# RunPod pods (`anima_daemon.runpod`)

Not wired into the daemon's queue: a stdlib REST client (`api.RunPodClient`) and a
CLI for renting a pod by hand, on the v2 REST API (`api.runpod.io/v2`;
reference `docs.runpod.io/api-reference-v2/`): create, get, list, start / stop
(`POST /pods/{id}/action`), terminate (`DELETE /pods/{id}`) and the GPU catalog
(`/catalog/gpus`). `--spot` and `volumes` call the retired v1 API
(`rest.runpod.io/v1`, which does not resolve) and fail. Key: `RUNPOD_API_KEY` from
the environment, then the repo `.env`, then `apikey` in `~/.runpod/config.toml`.
Requests send their own User-Agent — Cloudflare in front of `api.runpod.io` 403s
urllib's default `Python-urllib/x`.

```bash
make runpod ARGS="gpus --min-vram 24"                  # price + stock, cheapest first
make runpod ARGS="create --gpu 'NVIDIA A40' --gpu 'NVIDIA L4' --dry-run"
make runpod ARGS="create --gpu … --wait"               # billing starts; blocks until ssh answers
make runpod ARGS="ls"                                  # anima-* pods (--all for every pod)
make runpod ARGS="ssh <pod_id> -- nvidia-smi"
make runpod ARGS="terminate <pod_id> --yes"            # pod and its disks deleted
```

`create` defaults to `sorryhyun96/anima_lora:latest` (`docker/Dockerfile`) on a
200 GB container disk with no pod volume, on a host with CUDA ≥ 13.2 (the
image's torch is cu132; `--min-cuda V`, `any` = no filter — `gpus` takes the same
flag, so its stock column matches). A driver-580 (CUDA 13.0) host has run the
image's `torch.compile` and FA2. The container disk is wiped on stop, so a pod
is terminated after its job rather than stopped. v2 takes one GPU type per
request; `--gpu` repeats and `create` tries each in order until one is placed.
`create` prefixes the name with
`anima-` and sets `PUBLIC_KEY` from `~/.ssh/id_*.pub`, replacing the account's
keys for that pod. `create --wait` and `wait` print the pod's ssh `ip` and `port`
(v2's `ssh.direct`, filled on a single-pod read only, so `ls` shows none);
`ssh` pins no host key (pod IP:port pairs are recycled).

The image carries the CUDA toolchain, `openssh-server` / `rsync`, `libraqm0` and the
Noto CJK fonts; its entrypoint sets `OMP_NUM_THREADS` from the container's CPU quota.
With `PUBLIC_KEY` set it authorizes the key, starts sshd and writes the image env (PATH / `ANIMA_*` / `HF_*` / `OMP_*` …) to
`/etc/environment` (pam_env overrides `~/.ssh/environment`). It then fetches the
first-run models into `/app/models` unless `ANIMA_SKIP_DOWNLOAD=1`, and idles on
`sleep infinity` (no TTY on a pod — a bare `bash` would exit and restart the
container). An ssh session lands with `/app/.venv/bin/python` on PATH; `cd /app`
for `tasks.py`.

Operating a pod — staging a run, moving data, launching, waiting, terminating:
the `runpod` skill (`.claude/skills/runpod/SKILL.md`).
