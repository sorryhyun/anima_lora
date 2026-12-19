#!/usr/bin/env python3
"""Train a ×2 pixel head on the ``x2flex`` set (pieces: ``_x2_trainer.py``, ``_train.py``).

A frozen Anima DiT gives the features; the head (a released ×1 head plus a second 2×
stage, or a ×2 file to continue from) is trained against the real 2× image with the
recipe loss + the DINO feature term + the tone term, and from ``pegan_start``
the PE-Spatial GAN term.

Every flag is an :class:`X2TrainRequest` field; ``--config <file.toml>`` takes a flat TOML
of field names (field default → ``--config`` → CLI). Shipped defaults:
``configs/pixel_head/x2.toml``. The run's name is ``output_name`` in the config.

    make daemon-run ARGS="--queue --stall-timeout 900 scripts/pixel_head/train_x2.py \
        --config configs/pixel_head/x2.toml"

Writes ``<output_dir>/<output_name>/``: ``head_x2.safetensors``, ``result.json`` (the
request, the eval history, per-image rows) and ``original 2x | x2 head`` sheets.
"""

from __future__ import annotations

import dataclasses
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from library.env import default_checkpoints, resolve_under_home
from library.lines.requests import Request
from scripts.pixel_head.train._setup import DINO_REPO, load_models, open_sink

_CKPTS = default_checkpoints()


@dataclass
class X2TrainRequest(Request):
    """Train a ×2 pixel head on the x2flex set."""

    output_name: str = "x2"
    output_dir: str = "output/pixel_head"
    x2flex: str = "post_image_dataset/x2flex/manifest.json"
    # real: the real 2× image; vae: that image through the VAE (encode → decode,
    # x2flex/x2vae/, built by scripts/pixel_head/x2_vae.py). The read reports both under vae
    x2_target: str = "real"
    init: str = ""  # a ×1 head file for a new second stage; "" = the catalog's head
    resume: str = ""  # a ×2 head file to continue from (replaces init / depth2)
    depth2: int = 2  # ConvNeXt blocks of the second stage
    # Gaussian channels per position fed to each second-stage block, a fresh draw per
    # forward (0 = none); added zero-init to a --resume file that has none
    noise: int = 0
    # out2 writes 16×16 patches at stride 8, summed under a window (no patch or token
    # border step); a --resume file with the 8×8 layer is converted (edge-repeat init)
    overlap: bool = False
    # > 0: the head is frozen and a LoRA of this rank on its linear layers is trained
    # (train/_lora.py); the file is written with it folded in, the factors beside it
    lora_rank: int = 0
    lora_alpha: float = 0.0  # 0 = lora_rank (scale 1)
    # > 0: the head is frozen and a convolution tail on its ×2 image is trained
    # (PixelTail: tail_depth 3×3 convolutions at this width, zero-init); a --resume file
    # that already holds a tail keeps training it. 0 with such a file: all of it trains
    tail_width: int = 0
    tail_depth: int = 3
    sigma: str = "0.0577-0.1364"  # decode-point range, drawn per rollout
    # the loop (_x2_trainer.X2TrainConfig)
    rollouts: int = 4000
    opt_steps: int = 16
    replay: int = 64
    window: int = 24
    margin: int = 3
    lr: float = 2e-4
    warmup: int = 200
    # DINOv3 repo, ViT or ConvNeXt (gated on the Hub), of the DINO term and of the
    # read's dino column
    dino: str = DINO_REPO
    lambda_dino: float = 245.2  # DINO feature term's weight
    # > 0: the DINO weight set each update to this ratio of rec2's mean |gradient| into
    # the ×2 output (the ×1 trainer's rule); lambda_dino unused then
    dino_ratio: float = 0.0
    dino_tiles: int = 4  # 224-px tiles per update
    lambda_dc: float = 1.0
    dc_block: int = 32
    pegan_ratio: float = 2.0  # 0 = no GAN term
    pegan_start: int = 1000
    pegan_lambda_max: float = 1.0
    pegan_crop: int = 512
    pegan_crops: int = 1  # crops per update
    pegan_unpaired: bool = False  # the real crop from another replay window
    pegan_flat_level: float = 0.0  # > 0: no GAN gradient into flat-target cells
    seed: int = 0
    # the discriminator
    pegan_tower: str = "pe"  # pe (PE-Spatial-B16, conv heads) | dino (DinoDisc)
    pegan_layers: str = "3,7,11"  # the tower's blocks tapped, 0-based
    pegan_lr: float = 1e-4
    pegan_r: float = 0.1
    pegan_r_sigma: float = 0.01
    # the read
    eval_every: int = 500  # rollouts
    n_test: int = 12  # test images read
    n_sheets: int = 4  # sheets per set (every text image gets one)
    crop: int = 768  # zoom sheet side, ×2 px
    # runtime
    dit: str = _CKPTS.dit
    vae: str = _CKPTS.vae
    stream: str = "fp32"  # fp32 | bf16
    attn_mode: str = "flash"
    compile: bool = True  # DiT blocks, head, the DINO term, the disc's tower
    device: str = "cuda"


def run(req: X2TrainRequest) -> Path:
    import numpy as np
    import torch

    from library.anima.pixel_head import (
        PATCH,
        PixelHeadX2,
        drop_x1_output,
        load_pixel_head,
        resolve_pixel_head_path,
    )
    from library.datasets.buckets import cluster_token_bands
    from library.runtime.progress import run_scope
    from scripts.pixel_head.train._common import (
        DinoFeat,
        DiTRollout,
        DinoDisc,
        PEDisc,
        densest_window,
        pair_sheet,
        psnr,
        tone_stats,
    )
    from scripts.pixel_head.train._x2_trainer import (
        X2TrainConfig,
        X2Trainer,
        load_x2flex,
        pick_window,
        save_x2_head,
        x2vae_path,
    )

    assert req.x2_target in ("real", "vae"), req.x2_target
    vae_target = req.x2_target == "vae"
    cfg = X2TrainConfig(
        **{f.name: getattr(req, f.name) for f in dataclasses.fields(X2TrainConfig)}
    )
    device = torch.device(req.device)
    torch.manual_seed(req.seed)
    lo, _, hi = req.sigma.partition("-")
    sig_lo, sig_hi = float(lo), float(hi or lo)
    sig_eval = (sig_lo + sig_hi) / 2
    out_dir = Path(resolve_under_home(req.output_dir)) / req.output_name
    out_dir.mkdir(parents=True, exist_ok=True)
    sink = open_sink(req, out_dir, "pixel_head_x2")

    # --- data ---
    data = load_x2flex(req.x2flex)
    train, test, text = data["train"], data["test"][: req.n_test], data["text"]
    seq_bands = cluster_token_bands([it.tokens for it in train + test + text])
    print(
        f"train {len(train)}  test {len(test)}  text {len(text)}  bands {seq_bands}  "
        f"sigma {sig_lo}-{sig_hi} (eval {sig_eval:.4g})",
        flush=True,
    )

    # --- models: VAE + frozen DiT ---
    vae, anima, _ = load_models(req, device, seq_bands)
    rollout = DiTRollout(anima, vae, device, seed=req.seed)

    def feats(item, idx: int, sigma: float):
        """(features, x_t patches) of one DiT forward. The target is the real 2× image,
        so VAE(x̂0) is not decoded."""
        f, lat, _ = rollout.forward(*rollout.load(item), idx, sigma)
        return f, lat

    def decode_x2(item, real: bool = False) -> np.ndarray:
        """The 2× target file (``x2_target``; the real 2× image with ``real``) as uint8
        (H, W, 3); runs in the prefetch thread."""
        from PIL import Image

        path = item.x2 if real or not vae_target else x2vae_path(item.x2)
        return np.array(Image.open(path).convert("RGB"))

    def real2(item, px: np.ndarray, f: torch.Tensor) -> torch.Tensor:
        """``decode_x2``'s pixels on the device in [-1, 1], checked against the grid."""
        t = torch.from_numpy(px).permute(2, 0, 1).to(device).float() / 127.5 - 1
        want = (2 * PATCH * f.shape[0], 2 * PATCH * f.shape[1])
        assert tuple(t.shape[-2:]) == want, (item.stem, tuple(t.shape), want)
        return t

    # --- head ---
    if req.resume:
        src = Path(resolve_under_home(req.resume))
        head = load_pixel_head(src, device, anima.final_layer.hidden_size)
        assert isinstance(head, PixelHeadX2), f"--resume {src}: not a ×2 head file"
    else:
        src = resolve_pixel_head_path(req.init or None)
        base = load_pixel_head(src, device, anima.final_layer.hidden_size)
        assert not isinstance(base, PixelHeadX2), f"--init {src}: a ×1 head file"
        head = PixelHeadX2(base, req.depth2, overlap=req.overlap).to(device)
    # the ×1 loss is off in this recipe: the file carries no ×1 output (scales = 2)
    drop_x1_output(head)
    if req.noise and not head.noise:
        head.add_noise(req.noise)
    if req.overlap and not head.overlap:
        head.to_overlap()
    assert head.overlap == req.overlap, f"{src}: overlap {head.overlap}"
    assert head.noise == req.noise, f"{src}: noise {head.noise}, asked {req.noise}"
    head.train()
    print(
        f"head {sum(q.numel() for q in head.parameters()) / 1e6:.1f}M params from {src}",
        flush=True,
    )
    if req.lora_rank:
        from scripts.pixel_head.train._lora import add_lora, lora_state

        n_lora = add_lora(head, req.lora_rank, req.lora_alpha)
        print(
            f"LoRA rank {req.lora_rank} on the linear layers: {n_lora / 1e6:.2f}M "
            "trainable, the head frozen",
            flush=True,
        )
    if req.tail_width:
        assert not req.lora_rank, "tail_width and lora_rank: one of them"
        if head.tail is None:
            head.add_tail(req.tail_width, req.tail_depth)
        assert head.tail.shape == (req.tail_width, req.tail_depth), head.tail.shape
        head.requires_grad_(False)
        head.tail.requires_grad_(True)
        n_tail = sum(q.numel() for q in head.tail.parameters())
        print(
            f"tail {req.tail_width} x {req.tail_depth}: {n_tail} trainable, "
            "the head frozen",
            flush=True,
        )
    dn = DinoFeat(device, req.dino, compile=req.compile)
    disc = None
    assert req.pegan_tower in ("pe", "dino"), req.pegan_tower
    if cfg.pegan_ratio > 0 and req.pegan_tower == "dino":
        from transformers import AutoModel

        disc = DinoDisc(  # the reference's tower, DINOv3 ViT-S/16, its own copy
            device,
            AutoModel.from_pretrained(DINO_REPO),
            layers=tuple(int(v) for v in req.pegan_layers.split(",")),
            lr=req.pegan_lr,
            r_weight=req.pegan_r,
            r_sigma=req.pegan_r_sigma,
            compile=req.compile,
        )
    elif cfg.pegan_ratio > 0:
        disc = PEDisc(
            device,
            layers=tuple(int(v) for v in req.pegan_layers.split(",")),
            lr=req.pegan_lr,
            r_weight=req.pegan_r,
            r_sigma=req.pegan_r_sigma,
            compile=req.compile,  # one crop size: a graph per batch size (1 and 2)
        )
    trainer = X2Trainer(head, cfg, dino=dn, disc=disc, compile=req.compile)

    # --- held-out: whole-image features and the 2× target, kept on the CPU ---
    held = []  # (item, set, f, x_t patches, the 2× target, the real 2× under vae | None)
    for j, (item, key) in enumerate(
        [(it, "test") for it in test] + [(it, "text") for it in text]
    ):
        f, lat = feats(item, 10_000 + j, sig_eval)
        ref = real2(item, decode_x2(item), f)
        # under the vae target, the real 2× image as well: the columns *_real
        ref_r = (
            real2(item, decode_x2(item, real=True), f).to("cpu").half()
            if vae_target
            else None
        )
        held.append(
            (
                item,
                key,
                f.to("cpu", torch.bfloat16),
                lat.cpu(),
                ref.to("cpu").half(),
                ref_r,
            )
        )
    sets = list(dict.fromkeys(h[1] for h in held))

    @torch.no_grad()
    def predict(f, lat) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x2 = head(f.to(device).float(), lat.to(device), 2)
        return x2.float().clamp(-1, 1)

    def null_of(x2: torch.Tensor, ref: torch.Tensor, j: int) -> torch.Tensor:
        """The real image plus the head's residual with its pixels permuted: a residual
        of the same norm (before the clamp) and no structure."""
        g = torch.Generator(device="cpu").manual_seed(20_000 + j)
        perm = torch.randperm(ref.shape[-2] * ref.shape[-1], generator=g).to(device)
        res = (x2 - ref).flatten(1)[:, perm].view_as(ref)
        return (ref + res).clamp(-1, 1)

    def read(nulls: bool = False) -> list[dict]:
        """Per held-out image: ×2 output against the 2× target (and the real 2× image under vae); ``nulls`` adds the
        permuted-residual null of each feature distance."""
        head.eval()
        rows = []
        for j, (item, key, f, lat, ref, ref_r) in enumerate(held):
            x2, ref = predict(f, lat), ref.to(device).float()
            luma, dark = tone_stats(x2, ref)
            row = {
                "stem": item.stem,
                "set": key,
                "kind": item.kind,
                "psnr": psnr(x2, ref),
                "dino": dn.image(x2, ref),
                "luma": luma,
                "dark": dark,
            }
            if ref_r is not None:
                ref_r = ref_r.to(device).float()
                row["psnr_real"] = psnr(x2, ref_r)
                row["dino_real"] = dn.image(x2, ref_r)
            if head.noise:  # mean |difference| of two draws, 8-bit levels
                row["draw_gap"] = 127.5 * (predict(f, lat) - x2).abs().mean().item()
            if nulls:
                row["dino_null"] = dn.image(null_of(x2, ref, j), ref)
            rows.append(row)
        head.train()
        return rows

    def by_set(rows: list[dict]) -> dict[str, float | None]:
        out = {}
        for st in sets:
            for col in (k for k in rows[0] if k not in ("stem", "set", "kind")):
                v = [r[col] for r in rows if r["set"] == st and r[col] is not None]
                out[f"{st}_{col}"] = float(np.mean(v)) if v else None
        return out

    def fmt(ev) -> str:
        return "  ".join(
            f"{st} {ev[f'{st}_psnr']:.2f} dB dino {1e3 * ev[f'{st}_dino']:.3f}e-3 "
            f"dark {ev[f'{st}_dark'] or 0:+.2f}"
            + (
                f" | real {ev[f'{st}_psnr_real']:.2f} dB dino "
                f"{1e3 * ev[f'{st}_dino_real']:.3f}e-3"
                if vae_target
                else ""
            )
            + (f" draw gap {ev[f'{st}_draw_gap']:.2f}" if head.noise else "")
            for st in sets
        )

    # --- the file: written at every read and at the end ---
    head_path = out_dir / "head_x2.safetensors"
    stamp = {
        "sigma": req.sigma,
        "stream": req.stream,
        "source": Path(src).name,
        "x2_target": req.x2_target,
        "pegan_ratio": req.pegan_ratio,
        "pegan_start": req.pegan_start,
        **({"pegan_unpaired": 1} if req.pegan_unpaired else {}),
        **({"pegan_tower": req.pegan_tower} if req.pegan_tower != "pe" else {}),
        **({"pegan_flat_level": req.pegan_flat_level} if req.pegan_flat_level else {}),
        "rollouts": req.rollouts,
        "run": req.output_name,
    }
    if req.tail_width:
        stamp |= {"tail_only": 1}
    if req.lora_rank:
        stamp |= {
            "lora_rank": req.lora_rank,
            "lora_alpha": req.lora_alpha or req.lora_rank,
        }
    if cfg.lambda_dino > 0 or cfg.dino_ratio > 0:
        stamp |= {
            "dino": req.dino,
            **(
                {"dino_ratio": cfg.dino_ratio}
                if cfg.dino_ratio > 0
                else {"lambda_dino": cfg.lambda_dino}
            ),
            "dino_tiles": cfg.dino_tiles,
        }

    # --- train ---
    order: list = []
    order_rng = random.Random(req.seed + 1)
    sig_rng = random.Random(req.seed + 4)
    win_rng = random.Random(req.seed + 5)
    ema: dict[str, float] = {}
    history: list[dict] = []
    done = 0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    def draw():
        """The next train item with its 2× image decoding in the background: a 4 MP
        PNG on the main thread leaves the card idle once per rollout."""
        nonlocal order
        if not order:
            order = train[:]
            order_rng.shuffle(order)
        item = order.pop()
        return item, pool.submit(decode_x2, item)

    pool = ThreadPoolExecutor(1)
    ahead = draw()
    with run_scope(sink, final_step=lambda: done):
        for r in range(cfg.rollouts):
            item, px = ahead
            if r + 1 < cfg.rollouts:
                ahead = draw()
            sg = sig_lo if sig_hi == sig_lo else sig_rng.uniform(sig_lo, sig_hi)
            f, lat = feats(item, r, sg)
            win = pick_window(*f.shape[:2], cfg.window, cfg.margin, win_rng)
            trainer.push(f, lat, real2(item, px.result(), f), win)
            if r == cfg.pegan_start and disc is not None:
                tower = "DINOv3" if req.pegan_tower == "dino" else "PE"
                print(f"GAN term ({tower} tower) on from rollout {r}", flush=True)
            for k, v in trainer.update(r).items():
                ema[k] = v if k not in ema else 0.98 * ema[k] + 0.02 * v
            done = r + 1
            sink.step(ema, global_step=done)
            if done % req.eval_every == 0 or done == cfg.rollouts:
                ev = by_set(read())
                history.append({"rollout": done, "step": trainer.step, **ev})
                sink.val(ev, global_step=done, text=fmt(ev))
                save_x2_head(head, head_path, stamp | {"rollouts_done": done})
                sink.ckpt(global_step=done, path=str(head_path))
    sec_per_rollout = (time.perf_counter() - t0) / max(1, cfg.rollouts)
    if req.lora_rank:
        from safetensors.torch import save_file

        save_file(
            lora_state(head),
            str(out_dir / "head_x2_lora.safetensors"),
            metadata={k: str(v) for k, v in stamp.items()},
        )

    # --- read: rows, sheets, the file ---
    rows = read(nulls=True)
    head.eval()
    counters: dict[str, int] = {}
    sheets = []
    for item, key, f, lat, ref, _ in held:
        n = counters.get(key, 0)
        counters[key] = n + 1
        if n >= req.n_sheets and key != "text":
            continue
        x2, ref = predict(f, lat), ref.to(device).float()
        cols = [("VAE 2x" if vae_target else "original 2x", ref), ("x2 head", x2)]
        stem = f"{key}_{n:02d}_{item.stem}"
        pair_sheet(cols, out_dir / f"{stem}_full.png")
        cx, cy = densest_window(ref, req.crop)
        pair_sheet(cols, out_dir / f"{stem}_crop.png", at=(cx, cy, req.crop))
        sheets += [f"{stem}_full.png", f"{stem}_crop.png"]
    result = {
        "request": dataclasses.asdict(req),
        "n_train": len(train),
        "patch": PATCH,
        "sec_per_rollout": sec_per_rollout,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        "final": by_set(rows),
        "eval_history": history,
        "per_image": rows,
        "sheets": sheets,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(f"final: {fmt(result['final'])}", flush=True)
    print(
        f"{sec_per_rollout:.2f} s / rollout, peak {result['peak_vram_gb']:.1f} GB; "
        f"head {head_path}",
        flush=True,
    )
    return head_path


def main() -> None:
    req = X2TrainRequest.from_argv()
    # read when the CUDA allocator initializes: before torch is imported in run()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    run(req)


if __name__ == "__main__":
    main()
