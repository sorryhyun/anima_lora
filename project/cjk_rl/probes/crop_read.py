#!/usr/bin/env python
"""Crop read — the same detector boxes read on the crop the line cut until 2026-11-29
and on the reader's own (the reader alone, no render).

Until 11-29 the line cut a box with 12 % of its width and height a side
(``common.readers.crop``). The reader from v7 on was trained on ``anime_tools``' tight
margin (``tight_pad_box``, 4 px at most), which ``OcrReader.read_pages_scored`` cuts
and the line cuts from 11-29 (``gd.Reader.rect``). This reads the kept string pages of a
``bank_scenes.py`` run (every ``scene_every``-th scene, the boxes its records hold) both
ways: ``wide`` and ``tight``. Both arms read the saved page, so the run's stored read
(made on the page before it was saved) is a third column and not an arm.

Per bin and arm: positions hit over asked (``s1.score`` on ``gd.pick``'s box), pages
with a box at ``conf_min`` or over, the picked box's mean confidence; and the pages
paired, ``tight`` over / under / level with ``wide``.

Config: ``source`` (the run's config stem), ``scene_every``, ``conf_min``.

    make daemon-run ARGS="--queue --stall-timeout 900 project/cjk_rl/probes/crop_read.py --config project/cjk_rl/configs/<name>.toml"
"""

from __future__ import annotations

import argparse
import json
import time
import tomllib
from collections import defaultdict
from pathlib import Path

import turbo_read as T  # noqa: F401  (the paths)

import gd  # noqa: E402
import s1  # noqa: E402

LINE = Path(__file__).resolve().parents[1]
PAGES = 32  # pages a read


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="its stem names the run")
    ap.add_argument("--smoke", action="store_true", help="64 pages")
    a = ap.parse_args()
    cfg = tomllib.loads(Path(a.config).read_text("utf-8"))
    name = ("smoke_" if a.smoke else "") + Path(a.config).stem

    from common.readers import crop, load_bgr

    runs = sorted((LINE / "results").glob(f"*-bank_scenes-{cfg['source']}"))
    assert runs, f"no run of {cfg['source']}"
    recs = json.loads((runs[-1] / "records.json").read_text("utf-8"))
    scenes = list(dict.fromkeys(r["scene"] for r in recs))[:: cfg["scene_every"]]
    recs = [r for r in recs if r["string"] is not None and r["scene"] in set(scenes)]
    recs = recs[: 64 if a.smoke else None]
    ocr = gd.Reader("cuda").ocr
    assert ocr.tight, ocr.version
    print(
        f"{name}: {len(recs)} pages of {len(scenes)} scenes, reader {ocr.version}",
        flush=True,
    )

    def reads(boxes: list, got: list) -> list:
        return [
            {
                "box": list(b),
                "whole": False,
                "sfx": None if g is None else g[0],
                "sfx_conf": None if g is None else float(g[1]),
            }
            for b, g in zip(boxes, got)
        ]

    def count(r: dict, rd: list) -> dict:
        case, p = gd.pick(r["string"], rd, cfg["conf_min"])
        got = (p["sfx"] or "") if p else ""
        hit, _, _ = s1.score(s1.units(r["string"]), got)
        return {
            "case": case,
            "hit": sum(hit),
            "read": got,
            "conf": (p["sfx_conf"] or 0.0) if p else 0.0,
        }

    out, t0 = [], time.time()
    for k in range(0, len(recs), PAGES):
        part = recs[k : k + PAGES]
        bgrs = [load_bgr(Path(r["file"])) for r in part]
        boxes = [[tuple(int(v) for v in t[0]) for t in r["texts"]] for r in part]
        wide_crops = [crop(g, b) for g, bs in zip(bgrs, boxes) for b in bs]
        wide = iter(ocr.read_scored(wide_crops) if wide_crops else [])
        tight = ocr.read_pages_scored(list(zip(bgrs, boxes)))
        for r, bs, tg in zip(part, boxes, tight):
            w = [next(wide) for _ in bs]
            out.append(
                {
                    "scene": r["scene"],
                    "seed": r["seed"],
                    "string": r["string"],
                    "bin": r["bin"],
                    "asked": r["asked"],
                    "boxes": len(bs),
                    "stored": {"hit": r["hit"], "read": r.get("read", "")},
                    "wide": count(r, reads(bs, w)),
                    "tight": count(r, reads(bs, tg)),
                }
            )
        if (k // PAGES + 1) % 10 == 0:
            print(f"  {len(out)} pages ({(time.time() - t0) / 60:.1f} min)", flush=True)

    tabs: dict = {}
    by = defaultdict(list)
    for r in out:
        by[r["bin"]].append(r)
        by["all"].append(r)
    print(
        "| bin | pages | stored | wide | tight | box ≥ conf: wide / tight | conf: wide / tight | tight over / under / level |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for b, rs in by.items():
        asked = sum(r["asked"] for r in rs)
        t = {
            "pages": len(rs),
            "stored": round(sum(r["stored"]["hit"] for r in rs) / asked, 4),
            "paired": [
                sum(r["tight"]["hit"] > r["wide"]["hit"] for r in rs),
                sum(r["tight"]["hit"] < r["wide"]["hit"] for r in rs),
                sum(r["tight"]["hit"] == r["wide"]["hit"] for r in rs),
            ],
        }
        for arm in ("wide", "tight"):
            t[arm] = round(sum(r[arm]["hit"] for r in rs) / asked, 4)
            t[f"{arm}_box"] = sum(r[arm]["case"] == "box" for r in rs)
            picked = [r[arm]["conf"] for r in rs if r[arm]["case"] != "none"]
            t[f"{arm}_conf"] = round(sum(picked) / max(len(picked), 1), 4)
        tabs[b] = t
        print(
            f"| {b} | {t['pages']} | {t['stored']} | {t['wide']} | {t['tight']} | "
            f"{t['wide_box']} / {t['tight_box']} | {t['wide_conf']} / {t['tight_conf']} | "
            f"{' / '.join(map(str, t['paired']))} |",
            flush=True,
        )

    from bench._common import make_run_dir, write_result

    run_dir = make_run_dir("cjk_rl", label=f"crop_read-{name}", root=LINE / "results")
    (run_dir / "records.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), "utf-8"
    )
    write_result(
        run_dir,
        script="project/cjk_rl/probes/crop_read.py",
        args=vars(a) | {"cfg": cfg, "source_run": str(runs[-1])},
        label=name,
        metrics=tabs | {"minutes": round((time.time() - t0) / 60, 2)},
    )
    print(f"→ {run_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
