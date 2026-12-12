#!/usr/bin/env python3
"""The ×2 set's VAE targets: each ``x2flex`` 2× image through the Anima VAE (encode → decode).
GPU, through the daemon.

The ×2 head reads the DiT on the ×1 latent (the 2× image halved) and, under
``train_x2.py --x2_target vae``, is trained against the 2× image as the VAE reconstructs it:
the ×1 base v2's target (VAE(x̂0)) taken to the 2× size, where no 2× VAE exists. The VAE runs
as the pixel-head trainers load it (bf16, folded to 2D), the latent is the posterior's mode.
Writes ``x2flex/x2vae/<artist>/<stem>.png`` (:func:`x2vae_path`) for the rows of ``--splits``;
re-running skips files already on disk.

Usage::

    make daemon-run ARGS="--queue scripts/pixel_head/x2_vae.py"
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from library.env import default_checkpoints, resolve_under_home


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--x2flex", default="post_image_dataset/x2flex/manifest.json")
    ap.add_argument("--splits", default="train,test,text")
    ap.add_argument("--vae", default=default_checkpoints().vae)
    ap.add_argument("--limit", type=int, default=0, help="first N rows only (smoke)")
    args = ap.parse_args()

    import numpy as np
    import torch
    from PIL import Image

    from library.models import qwen_vae
    from scripts.pixel_head.train._x2_trainer import x2vae_path

    Image.MAX_IMAGE_PIXELS = None
    splits = set(args.splits.split(","))
    rows = json.loads(Path(resolve_under_home(args.x2flex)).read_text())
    rows = [r for r in rows if r["split"] in splits]
    if args.limit:
        rows = rows[: args.limit]
    jobs = []
    for r in rows:
        src = Path(resolve_under_home(r["x2"]))
        dst = x2vae_path(src)
        if not dst.exists():
            jobs.append((src, dst))
    print(f"{len(rows)} rows of {sorted(splits)}, {len(jobs)} to write", flush=True)
    if not jobs:
        return

    device = torch.device("cuda")
    vae = qwen_vae.load_vae(
        args.vae, device="cpu", dtype=torch.bfloat16, eval=True, vae_2d=True
    ).to(device)
    vae.requires_grad_(False)

    def save(px: np.ndarray, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.png")
        Image.fromarray(px).save(tmp, compress_level=1)
        tmp.rename(dst)

    pool = ThreadPoolExecutor(4)
    load = ThreadPoolExecutor(1)
    pending = []
    gaps: list[float] = []
    t0 = time.perf_counter()
    ahead = load.submit(lambda p: np.array(Image.open(p).convert("RGB")), jobs[0][0])
    for i, (src, dst) in enumerate(jobs):
        px = ahead.result()
        if i + 1 < len(jobs):
            ahead = load.submit(
                lambda p: np.array(Image.open(p).convert("RGB")), jobs[i + 1][0]
            )
        h, w = px.shape[:2]
        assert h % 8 == 0 and w % 8 == 0, (src, h, w)
        x = torch.from_numpy(px).to(device).permute(2, 0, 1)[None].float() / 127.5 - 1
        with torch.no_grad():
            lat = vae.encode_pixels_to_latents(x.to(torch.bfloat16))
            y = vae.decode_to_pixels(lat).float()
        assert tuple(y.shape[-2:]) == (h, w), (src, tuple(y.shape), (h, w))
        gaps.append((y - x).abs().mean().item() * 127.5)
        out = ((y[0].permute(1, 2, 0) + 1) * 127.5).round().clamp(0, 255)
        pending.append(pool.submit(save, out.to(torch.uint8).cpu().numpy(), dst))
        if (i + 1) % 50 == 0 or i + 1 == len(jobs):
            dt = time.perf_counter() - t0
            print(
                f"{i + 1}/{len(jobs)}  {dt / (i + 1):.2f} s/img  mean |VAE - real| "
                f"{np.mean(gaps):.2f} levels  peak "
                f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
                flush=True,
            )
    for f in pending:
        f.result()
    print(f"done: {len(jobs)} written under {x2vae_path(jobs[0][0]).parent.parent}")


if __name__ == "__main__":
    main()
