#!/usr/bin/env python
"""x̂₀ read — whether a page is legible at an earlier step's own x̂₀ (forward only).

The line reads its loss on the last step's page (σ 0.5 → 0, the pixel head). A loss on
the page of the step before it (σ 0.75 → 0.5) needs that step's x̂₀ = x_t − σ·v to hold
the string. This renders val strings on the read scenes and reads four pages of each
render:

- ``final_head``: the pixel head at the last step, the page every run reads;
- ``final_vae``: the VAE's decode of the same last step's x̂₀;
- ``early_vae``: the VAE's decode of step ``step``'s x̂₀;
- ``early_head``: the pixel head on step ``step``'s feature and x_t, as the file stands
  (not trained at that σ).

Each page is read as any page is (detector, reader, every box). ``early_vae`` is read a
second time on ``final_head``'s boxes (``early_vae@final``): the glyphs apart from the
detector, and the box a loss on that page could take from the final page.

Per arm and length bin, counted as ``s1.string_table`` counts a run's read: positions
hit over asked on the box closest to the string, the glyphs drawn over asked, the pages
that read the whole string, the pages with no box; and the pages paired against
``final_head``. Sheets: ``final_head | early_vae | early_head`` a page, labelled.

Config: ``rows``, ``hira`` / ``kata``, ``frame``, ``read_scenes``, ``strings_file``,
``[start]``, ``[read]`` (``val_per_bin``, ``seeds``), ``step``, ``sigma`` (checked
against the schedule), ``conf_min``, ``reader_stream``, ``pixel_head`` (a head file in
place of the catalog's, for both head arms).

    make daemon-run ARGS="--queue --stall-timeout 900 project/cjk_rl/probes/x0_read.py --config project/cjk_rl/configs/<name>.toml"
"""

from __future__ import annotations

import argparse
import json
import time
import tomllib
from pathlib import Path

import glyph_g0 as G
import glyph_scenes as S
import turbo_read as T

import g1  # noqa: E402
import gd  # noqa: E402
import s1  # noqa: E402

LINE = Path(__file__).resolve().parents[1]
ARMS = ("final_head", "final_vae", "early_vae", "early_head", "early_vae@final")
SHEET = ("final_head", "early_vae", "early_head")


def count(string: str, raw: list) -> dict:
    """A page's count from its boxes' reads, as ``s1.string_table`` takes it."""
    ak = s1.keys(string)
    bs = [s1.keys(x) for x in raw]
    hit = drawn = 0
    if bs:
        bk = max(bs, key=lambda x: len(s1.align(ak, x)) / max(len(ak), len(x)))
        hit, drawn = len(s1.align(ak, bk)), len(bk)
    return {
        "asked": len(ak),
        "hit": hit,
        "drawn": drawn,
        "solo": ak in bs,
        "boxes": len(raw),
        "raw": raw,
    }


def psnr(a, b) -> float:
    import torch

    mse = ((a.clamp(-1, 1) - b.clamp(-1, 1)).float() ** 2).mean().clamp_min(1e-12)
    return float(10 * torch.log10(4 / mse))


def table(recs: list) -> dict:
    out = {}
    bins = [f"{lo}-{hi}" for lo, hi in s1.BINS] + ["all"]
    for b in bins:
        rs = [r for r in recs if b in ("all", s1.bin_of(len(s1.units(r["string"]))))]
        if not rs:
            continue
        row = {"pages": len(rs)}
        for arm in ARMS:
            xs = [r[arm] for r in rs]
            asked = sum(x["asked"] for x in xs)
            ref = [r["final_head"]["hit"] for r in rs]
            row[arm] = {
                "pos_hit": round(sum(x["hit"] for x in xs) / asked, 3),
                "drawn_over_asked": round(sum(x["drawn"] for x in xs) / asked, 2),
                "solo": sum(x["solo"] for x in xs),
                "none": sum(x["boxes"] == 0 for x in xs),
                "paired": [  # over / under / level with final_head
                    sum(x["hit"] > h for x, h in zip(xs, ref)),
                    sum(x["hit"] < h for x, h in zip(xs, ref)),
                    sum(x["hit"] == h for x, h in zip(xs, ref)),
                ],
            }
        out[b] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="its stem names the run")
    ap.add_argument("--smoke", action="store_true", help="one string a bin, one scene")
    a = ap.parse_args()
    cfg = tomllib.loads(Path(a.config).read_text("utf-8"))
    name = ("smoke_" if a.smoke else "") + Path(a.config).stem

    import numpy as np
    import torch
    from common.models import load_vae
    from PIL import Image

    sc = S.scenes()
    rd_sc = list(cfg["read_scenes"])[: 1 if a.smoke else None]
    rd = dict(cfg["read"]) | ({"val_per_bin": 1} if a.smoke else {})
    seeds = list(rd["seeds"])
    frame = cfg["frame"]
    pool = json.loads((T.REPO / cfg["strings_file"]).read_text("utf-8"))
    val = [s for b in pool["val"].values() for s in b[: rd["val_per_bin"]]]
    kana = [k for _, k, _ in g1.glyphs(cfg | {"fold_small": False}, False)]

    pol = gd.Policy([G.SHAPE], rows=cfg["rows"], grad_bs=1, head=cfg.get("pixel_head"))
    pol.encode([G.framed(sc[i][frame], s) for s in val for i in rd_sc])
    k = int(cfg["step"])
    assert 0 <= k < pol.steps - 1, k
    sig = [float(v) for v in pol.sig]
    assert abs(sig[k] - cfg["sigma"]) < 1e-4, (sig, cfg["sigma"])
    rdr = gd.Reader(
        "cuda",
        attn=cfg.get("reader_attn", "flash_attention_2"),
        stream=cfg.get("reader_stream"),
    )
    vae = load_vae(pol.dev)
    at, _ = s1.row_map(pol, sc[rd_sc[0]][frame], kana)
    start = pol.raw.detach().clone()
    if cfg.get("start"):
        start = g1.saved_rows(cfg["start"], {c: at[s1.key(c)] for c in kana}, start)
    pol.raw.data.copy_(start)
    print(
        f"{name}: {len(val)} val strings on {rd_sc} × {seeds}; step {k} at σ "
        f"{sig[k]:.4f} of {[round(v, 4) for v in sig]}; reader {rdr.ocr.version}",
        flush=True,
    )

    def vae_px(lat):
        px = vae.decode_to_pixels(lat.to(vae.dtype))
        return (px.squeeze(2) if px.ndim == 5 else px).float()

    def raws(reads: list) -> list:
        return [x["sfx"] for x in reads if not x.get("whole") and x.get("sfx")]

    out = g1.ROOT / name
    recs, t0 = [], time.time()
    for n, s in enumerate(val):
        for si in rd_sc:
            e = pol.embed(G.framed(sc[si][frame], s))
            with torch.no_grad():
                x = pol.noise(seeds, G.SHAPE)
                for i in range(pol.steps):
                    v = pol.forward(i, x, e)
                    x0 = x.float() - sig[i] * v.float()  # the step's own x̂₀
                    if i == k:
                        early_lat, early_head = x0, pol.decode(x)
                    if i < pol.steps - 1:
                        x = pol.euler(i, x, v)
                px = {
                    "final_head": pol.decode(x),
                    "final_vae": vae_px(x0),
                    "early_vae": vae_px(early_lat),
                    "early_head": early_head,
                }
            pol.feat = None
            got = {arm: rdr.read(p) for arm, p in px.items()}  # (bgrs, reads)
            boxes = [
                [tuple(int(c) for c in r["box"]) for r in rs if not r.get("whole")]
                for rs in got["final_head"][1]
            ]
            same = rdr.ocr.read_pages_scored(list(zip(got["early_vae"][0], boxes)))
            for b, seed in enumerate(seeds):
                rec = {"string": s, "scene": si, "seed": seed}
                for arm in px:
                    rec[arm] = count(s, raws(got[arm][1][b]))
                rec["early_vae@final"] = count(s, [t[0] for t in same[b] if t and t[0]])
                rec["psnr"] = {
                    "final": psnr(px["final_head"][b], px["final_vae"][b]),
                    "early": psnr(px["early_head"][b], px["early_vae"][b]),
                    "early_to_final": psnr(px["early_vae"][b], px["final_vae"][b]),
                }
                stem = f"{n:03d}_sc{si:02d}_s{seed}"
                for arm in px:
                    f = out / arm / f"{stem}.webp"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(got[arm][0][b][:, :, ::-1]).save(f, quality=95)
                rec["stem"] = stem
                if seed == seeds[0]:
                    f = out / "sheets" / f"{stem}.webp"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(
                        np.concatenate(
                            [got[arm][0][b][:, :, ::-1] for arm in SHEET], axis=1
                        )
                    ).save(f, quality=92)
                recs.append(rec)
        if (n + 1) % 6 == 0:
            print(
                f"  {n + 1} / {len(val)} strings ({(time.time() - t0) / 60:.1f} min)",
                flush=True,
            )

    tabs = table(recs)
    print(
        "| bin | pages | arm | positions hit | drawn / asked | whole | no box | over / under / level |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for b, row in tabs.items():
        for arm in ARMS:
            t = row[arm]
            print(
                f"| {b} | {row['pages']} | {arm} | {t['pos_hit']} | "
                f"{t['drawn_over_asked']} | {t['solo']} | {t['none']} | "
                f"{' / '.join(map(str, t['paired']))} |",
                flush=True,
            )
    med = {
        key: round(float(np.median([r["psnr"][key] for r in recs])), 2)
        for key in ("final", "early", "early_to_final")
    }
    print(
        f"dB, median: head against VAE at the last step {med['final']}, at step {k} "
        f"{med['early']}; VAE(step {k}) against VAE(last) {med['early_to_final']}"
    )

    from bench._common import make_run_dir, write_result

    run_dir = make_run_dir("cjk_rl", label=f"x0_read-{name}", root=LINE / "results")
    (run_dir / "records.json").write_text(
        json.dumps(recs, ensure_ascii=False, indent=1), "utf-8"
    )
    write_result(
        run_dir,
        script="project/cjk_rl/probes/x0_read.py",
        args=vars(a) | {"cfg": cfg, "model": T.MODEL, "out": str(out), "sigmas": sig},
        label=name,
        metrics=tabs | {"psnr": med, "minutes": round((time.time() - t0) / 60, 2)},
    )
    print(f"→ {run_dir / 'result.json'}\n  pages and sheets: {out}", flush=True)


if __name__ == "__main__":
    main()
