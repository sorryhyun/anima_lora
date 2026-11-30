#!/usr/bin/env python
"""Shape read — a run's rows read on pages of other sizes and ratios (forward only).

Every loop and probe of the line renders at ``glyph_g0.SHAPE`` (768², 2 304 tokens).
This reads the glyphs of a config on the read scenes at each ``(W, H)`` of ``shapes``,
with :func:`g1.read` as it stands (the same captions, seeds, head and counts), and sets
the counts beside a finished g1 run's arm at 768² (``control``: its ``records.json``;
its saved pages are read again for the picked box's size, and that read's ``solo`` is
printed beside the record's).

A seed's noise differs with the page's shape, so pages are not paired across shapes.

Per shape: ``solo``, ``on_page``, ``null``, ``none``, ``low``, mean ``extra``, and the
picked box (``gd.pick``, case ``box``) as its side in px (√(w h), median) and its share
of the page. Per glyph and per scene: ``solo`` by shape. A labelled sheet a glyph, a
row a shape.

Config: the keys of a g1 config's read (``rows``, ``hira`` / ``kata`` / ``kanji``,
``frame``, ``read_scenes``, ``read_seeds``, ``conf_min``, ``fold_small``,
``pixel_head``, ``[start]``), ``shapes`` and ``[control]`` (``run``, ``arm``).

    make daemon-run ARGS="--queue --stall-timeout 900 project/cjk_rl/probes/shape_read.py --config project/cjk_rl/configs/<name>.toml"
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tomllib
from pathlib import Path

LINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LINE / "src"))

import glyph_g0 as G  # noqa: E402
import glyph_scenes as S  # noqa: E402
import turbo_read as T  # noqa: E402

import g1  # noqa: E402
import gd  # noqa: E402

ROOT = T.REPO / "output" / "cjk_rl" / "shape_read"


class Tap:
    """A reader that keeps every page's reads (:func:`g1.read` returns the boxes'
    texts only)."""

    def __init__(self, rdr):
        self.rdr, self.seen = rdr, []

    def read(self, px, *a, **k):
        bgrs, reads = self.rdr.read(px, *a, **k)
        self.seen.extend(reads)
        return bgrs, reads

    def __getattr__(self, name):
        return getattr(self.rdr, name)


def tag(shape) -> str:
    return f"{shape[0]}x{shape[1]}"


def box_of(key: str, reads: list, cfg: dict, shape) -> tuple | None:
    """The picked box as ``(side px, share of the page)``, or ``None`` without a box
    read at ``conf_min``."""
    ok = g1.same(key, bool(cfg.get("fold_small")))
    case, r = gd.pick(ok[0], reads, cfg["conf_min"])
    if case != "box":
        return None
    x0, y0, x1, y1 = r["box"][:4]
    area = max(0, x1 - x0) * max(0, y1 - y0)
    return area**0.5, area / (shape[0] * shape[1])


def count(recs: list, boxes: list) -> dict:
    """A shape's row: ``recs`` its pages' records, ``boxes`` their :func:`box_of`."""
    have = [b for b in boxes if b is not None]
    return {
        "n": len(recs),
        "solo": sum(r["solo"] for r in recs),
        "on_page": sum(r["on_page"] for r in recs),
        "null": sum(r["null"] for r in recs),
        "none": sum(r["case"] == "none" for r in recs),
        "low": sum(r["case"] == "low" for r in recs),
        "extra": round(sum(r["extra"] for r in recs) / len(recs), 2),
        "box_pages": len(have),
        "box_side_px": round(statistics.median(b[0] for b in have), 1) if have else None,
        "box_share": round(statistics.median(b[1] for b in have), 4) if have else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="its stem names the run")
    ap.add_argument("--smoke", action="store_true", help="a glyph a class, one scene")
    a = ap.parse_args()
    cfg = tomllib.loads(Path(a.config).read_text("utf-8"))
    name = ("smoke_" if a.smoke else "") + Path(a.config).stem
    shapes = [tuple(s) for s in cfg["shapes"]]
    assert all(w % 16 == 0 and h % 16 == 0 for w, h in shapes), shapes
    sc = S.scenes()
    rd_sc = list(cfg["read_scenes"])[: 1 if a.smoke else None]
    gl = g1.glyphs(cfg, a.smoke)
    frames = g1.frames_of(cfg)
    assert len(frames) == 1, frames
    out = ROOT / name

    from common.readers import contact_sheet, load_bgr
    from PIL import Image

    pol = gd.Policy(shapes, rows=cfg["rows"], grad_bs=1, head=cfg.get("pixel_head"))
    pol.encode([G.framed(sc[i][frames[0]], k) for _, k, _ in gl for i in rd_sc])
    rdr = Tap(gd.Reader("cuda", stream=cfg.get("reader_stream")))
    rows = pol.raw.detach().clone()
    if cfg.get("start"):
        row = {k: pol.row_of(G.framed(sc[rd_sc[0]][frames[0]], k)) for _, k, _ in gl}
        rows = g1.saved_rows(cfg["start"], row, rows)
    print(
        f"{name}: {len(gl)} glyphs × scenes {rd_sc} × seeds {cfg['read_seeds']} "
        f"at {[tag(s) for s in shapes]}",
        flush=True,
    )

    recs, boxes = {}, {}  # shape tag -> its pages' records / picked boxes
    ctl = cfg["control"]
    keys = {k for _, k, _ in gl}
    old = json.loads((g1.ROOT / ctl["run"] / "records.json").read_text("utf-8"))
    old = [
        r
        for r in old
        if r["arm"] == ctl["arm"] and r["key"] in keys and r["scene"] in rd_sc
    ]
    assert old, ctl
    c0 = tag(G.SHAPE)
    recs[c0] = old
    again = []
    for i in range(0, len(old), 16):
        again += rdr.rdr.rd.read_images([load_bgr(Path(r["file"])) for r in old[i : i + 16]])
    boxes[c0] = [box_of(r["key"], rs, cfg, G.SHAPE) for r, rs in zip(old, again)]
    fold = bool(cfg.get("fold_small"))
    re_solo = sum(
        g1.terms(g1.same(r["key"], fold), rs)["solo"] for r, rs in zip(old, again)
    )
    print(
        f"  control {ctl['run']} / {ctl['arm']} at {c0}: solo {sum(r['solo'] for r in old)} "
        f"of {len(old)} on record, {re_solo} on its saved pages read again",
        flush=True,
    )

    for shape in shapes:
        rdr.seen.clear()
        one = cfg | {"read_shapes": [list(shape)]}
        rs = g1.read(pol, rdr, one, gl, sc, rd_sc, {"rows": rows}, out / tag(shape))
        assert len(rdr.seen) == len(rs), (len(rdr.seen), len(rs))
        recs[tag(shape)] = rs
        boxes[tag(shape)] = [
            box_of(r["key"], reads, cfg, shape) for r, reads in zip(rs, rdr.seen)
        ]

    tags = list(recs)
    total = {t: count(recs[t], boxes[t]) for t in tags}
    total[c0]["solo_reread"] = re_solo
    per_glyph = {
        k: {t: sum(r["solo"] for r in recs[t] if r["key"] == k) for t in tags}
        for _, k, _ in gl
    }
    per_scene = {
        str(si): {t: sum(r["solo"] for r in recs[t] if r["scene"] == si) for t in tags}
        for si in rd_sc
    }
    print("  shape      n solo on_page null none low extra box_px share", flush=True)
    for t in tags:
        v = total[t]
        print(
            f"  {t:<9} {v['n']:>3} {v['solo']:>4} {v['on_page']:>7} {v['null']:>4} "
            f"{v['none']:>4} {v['low']:>3} {v['extra']:>5} {v['box_side_px']} "
            f"{v['box_share']}",
            flush=True,
        )
    print("  solo by glyph: " + "  ".join(tags), flush=True)
    for k, v in per_glyph.items():
        print(f"  {k}  " + "  ".join(f"{v[t]:>3}" for t in tags), flush=True)

    from bench._common import make_run_dir, write_result

    run_dir = make_run_dir("cjk_rl", label=f"shape_read-{name}", root=LINE / "results")
    seeds = list(cfg["read_seeds"])
    (run_dir / "sheets").mkdir()
    for _, k, _ in gl:  # a row a shape, a scene's seeds side by side
        cells = []
        for t in tags:
            at = {(r["scene"], r["seed"]): r for r in recs[t] if r["key"] == k}
            for si in rd_sc:
                for s in seeds:
                    r = at[(si, s)]
                    cells.append(
                        (
                            Image.open(r["file"]).convert("RGB"),
                            [f"{k} {t} sc{si:02d} s{s}", " / ".join(r["boxes"])[:26]],
                        )
                    )
        contact_sheet(
            cells, run_dir / "sheets" / f"{k}.png", thumb=224, cols=len(rd_sc) * len(seeds)
        )
    (run_dir / "records.json").write_text(
        json.dumps(recs, ensure_ascii=False, indent=1), "utf-8"
    )
    write_result(
        run_dir,
        script="project/cjk_rl/probes/shape_read.py",
        args=vars(a) | {"cfg": cfg, "model": T.MODEL, "out": str(out)},
        label=name,
        metrics={"total": total, "solo_by_glyph": per_glyph, "solo_by_scene": per_scene},
    )
    print(f"→ {run_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
