#!/usr/bin/env python
"""Layout screen — a (scene, seed)'s room for a long string, and the cell lists a
sentence run draws from (forward only).

Step 1 of ``idea.md``. A cell is a (training scene, seed). Every cell renders the same
long strings on the rows of the config's ``[start]``, each page read as any page is; a
page's count is the positions of the string its picked box's read hits (``s1.score``).
The strings are two sets: ``A`` picks cells and ``B`` checks the pick, since a cell
picked on its own count reads too well on it.

Per cell: positions hit over positions asked on ``A`` and on ``B``, glyphs drawn over
asked, the picked box's median share of the page and its way. Over the cells: the
correlation of the ``A`` and ``B`` shares, overall and inside a scene (the scene's mean
taken out).

The lists (``cells.json``): ``bank`` is each scene's ``keep`` cells of the highest ``A``
share (ties by seed), ``control`` is ``keep`` cells a scene drawn at random
(``shuffle_seed``) from all of its cells. ``src/s1.py`` takes either by ``[cells]``.
The ``B`` share of each list is printed beside all cells'.

Config: ``rows``, ``hira``, ``kata``, ``[start]``, ``frame``, ``train_scenes``,
``strings_file``, ``skip``, ``lengths``, ``set_a``, ``set_b``, ``seed0``, ``seeds``,
``keep``, ``conf_min``, ``shuffle_seed``.

Pages and ``cells.json`` → ``output/cjk_rl/layout_screen/<stem>/``, result →
``results/<ts>-layout_screen-<stem>/`` (``records.json``).

    make daemon-run ARGS="--queue --stall-timeout 900 project/cjk_rl/probes/layout_screen.py --config project/cjk_rl/configs/<name>.toml"
    .venv/bin/python project/cjk_rl/probes/layout_screen.py --config <the config> --tabulate project/cjk_rl/results/<ts>-layout_screen-<stem>   # CPU, the tables and cells.json again
"""

from __future__ import annotations

import argparse
import json
import random
import time
import tomllib
from pathlib import Path

import glyph_g0 as G
import glyph_scenes as S
import turbo_read as T

import g1  # noqa: E402  (src/, on the path through turbo_read)
import gd  # noqa: E402
import s1  # noqa: E402

ROOT = T.REPO / "output" / "cjk_rl" / "layout_screen"
LINE = Path(__file__).resolve().parents[1]
EDGE = 1.15  # orient_read's


def corr(xs: list, ys: list) -> float | None:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    if not sx or not sy:
        return None
    return round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy), 3)


def med(xs) -> float | None:
    xs = sorted(xs)
    if not xs:
        return None
    n = len(xs)
    return round(float(xs[n // 2] + xs[(n - 1) // 2]) / 2, 4)


def tabulate(recs: list, cfg: dict) -> tuple[dict, dict]:
    """``(tables, lists)``: the cells' numbers, and ``cells.json``'s content."""
    cells: dict = {}
    for r in recs:
        c = cells.setdefault(
            (r["scene"], r["seed"]),
            {"A": [0, 0, 0], "B": [0, 0, 0], "area": [], "way": [], "none": 0},
        )
        c[r["set"]][0] += r["hit"]
        c[r["set"]][1] += r["asked"]
        c[r["set"]][2] += r["drawn"]
        c["none"] += r["pick"] is None
        if r["pick"] is not None:
            c["area"].append(r["area"])
            c["way"].append(r["way"])
    rows = []
    for (si, seed), c in sorted(cells.items()):
        rows.append(
            {
                "scene": si,
                "seed": seed,
                "a": round(c["A"][0] / c["A"][1], 4),
                "b": round(c["B"][0] / c["B"][1], 4),
                "drawn": round((c["A"][2] + c["B"][2]) / (c["A"][1] + c["B"][1]), 3),
                "area": med(c["area"]),
                "tall": sum(w == "tall" for w in c["way"]),
                "pages": len(c["way"]) + c["none"],
                "none": c["none"],
            }
        )
    scenes = list(dict.fromkeys(r["scene"] for r in rows))
    mean = {
        s: {
            k: sum(r[k] for r in rows if r["scene"] == s)
            / sum(r["scene"] == s for r in rows)
            for k in ("a", "b")
        }
        for s in scenes
    }
    rng = random.Random(cfg["shuffle_seed"])
    bank, control = [], []
    for s in scenes:
        mine = [r for r in rows if r["scene"] == s]
        top = sorted(mine, key=lambda r: (-r["a"], r["seed"]))[: cfg["keep"]]
        bank += [[r["scene"], r["seed"]] for r in top]
        control += [[r["scene"], r["seed"]] for r in rng.sample(mine, cfg["keep"])]
    at = {(r["scene"], r["seed"]): r for r in rows}

    def of(cs: list, k: str) -> float:
        return round(sum(at[tuple(c)][k] for c in cs) / len(cs), 4)

    every = [[r["scene"], r["seed"]] for r in rows]
    areas = [r for r in rows if r["area"] is not None]
    tabs = {
        "cells": len(rows),
        "pages": len(recs),
        "no_box": sum(r["pick"] is None for r in recs),
        "a_b": corr([r["a"] for r in rows], [r["b"] for r in rows]),
        "a_b_in_scene": corr(
            [r["a"] - mean[r["scene"]]["a"] for r in rows],
            [r["b"] - mean[r["scene"]]["b"] for r in rows],
        ),
        "b_area": corr([r["b"] for r in areas], [r["area"] for r in areas]),
        "a_spread": [min(r["a"] for r in rows), max(r["a"] for r in rows)],
        "share": {
            name: {"cells": len(cs), "a": of(cs, "a"), "b": of(cs, "b")}
            for name, cs in (("all", every), ("bank", bank), ("control", control))
        },
        "bank_in_control": len({tuple(c) for c in bank} & {tuple(c) for c in control}),
        "scene": {
            str(s): {
                "a": round(mean[s]["a"], 4),
                "b": round(mean[s]["b"], 4),
                "bank_b": of([c for c in bank if c[0] == s], "b"),
            }
            for s in scenes
        },
    }
    print(
        f"cells {tabs['cells']}, pages {tabs['pages']} ({tabs['no_box']} with no box); "
        f"A share {tabs['a_spread'][0]} to {tabs['a_spread'][1]} a cell"
    )
    print(
        f"A against B over the cells: {tabs['a_b']}; inside a scene {tabs['a_b_in_scene']}; "
        f"B against the picked box's area {tabs['b_area']}"
    )
    print("| cells | n | A share | B share |")
    print("|---|---|---|---|")
    for name, v in tabs["share"].items():
        print(f"| {name} | {v['cells']} | {v['a']} | {v['b']} |")
    print(f"bank cells that the control also drew: {tabs['bank_in_control']}")
    print("| scene | A, all its cells | B, all its cells | B, its bank cells |")
    print("|---|---|---|---|")
    for s, v in tabs["scene"].items():
        print(f"| {s} | {v['a']} | {v['b']} | {v['bank_b']} |", flush=True)
    return tabs, {"bank": bank, "control": control, "cells": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="its stem names the run")
    ap.add_argument("--smoke", action="store_true", help="two scenes, a string a set")
    ap.add_argument("--tabulate", help="a result folder: the tables again, on the CPU")
    a = ap.parse_args()
    cfg = tomllib.loads(Path(a.config).read_text("utf-8"))
    name = ("smoke_" if a.smoke else "") + Path(a.config).stem
    out = ROOT / name
    if a.tabulate:
        d = Path(a.tabulate)
        tabs, lists = tabulate(json.loads((d / "records.json").read_text("utf-8")), cfg)
        (d / "tables.json").write_text(json.dumps(tabs, indent=1), "utf-8")
        (out / "cells.json").write_text(json.dumps(lists, indent=0), "utf-8")
        return

    import torch
    from PIL import Image

    sc = S.scenes()
    scenes = list(cfg["train_scenes"])[: 2 if a.smoke else None]
    n_a, n_b = (1, 1) if a.smoke else (cfg["set_a"], cfg["set_b"])
    lo, hi = cfg["lengths"]
    pool = json.loads((T.REPO / cfg["strings_file"]).read_text("utf-8"))["train"]
    long = [s for s in pool[cfg["skip"] :] if lo <= len(s1.units(s)) <= hi]
    strings = [(s, "A") for s in long[:n_a]] + [(s, "B") for s in long[n_a : n_a + n_b]]
    assert len(strings) == n_a + n_b, "the pool is short of long strings"
    seeds = [cfg["seed0"] + k for k in range(cfg["seeds"])]
    frame = cfg["frame"]
    out.mkdir(parents=True, exist_ok=True)

    kana = [k for _, k, _ in g1.glyphs(cfg | {"fold_small": False}, False)]
    pol = gd.Policy([G.SHAPE], rows=cfg["rows"], grad_bs=1)
    pol.encode([G.framed(sc[si][frame], s) for s, _ in strings for si in scenes])
    rdr = gd.Reader("cuda")
    at, _ = s1.row_map(pol, sc[scenes[0]][frame], kana)
    start = pol.raw.detach().clone()
    if cfg.get("start"):
        start = g1.saved_rows(cfg["start"], {k: at[s1.key(k)] for k in kana}, start)
    pol.raw.data.copy_(start)
    W, H = G.SHAPE
    print(
        f"{name}: {len(scenes)} scenes × {len(seeds)} seeds × {n_a} + {n_b} strings "
        f"({[s for s, _ in strings]})",
        flush=True,
    )

    recs, t0 = [], time.time()
    for si in scenes:
        for s, which in strings:
            e = pol.embed(G.framed(sc[si][frame], s))
            au = s1.units(s)
            for k in range(0, len(seeds), 4):
                part = seeds[k : k + 4]
                with torch.no_grad():
                    x = pol.noise(part, G.SHAPE)
                    for i in range(pol.steps):
                        v = pol.forward(i, x, e)
                        if i < pol.steps - 1:
                            x = pol.euler(i, x, v)
                    px = pol.decode(x)
                bgrs, reads = rdr.read(px)
                for b, seed in enumerate(part):
                    f = out / f"sc{si:03d}" / f"s{seed}_{which}_{s}.webp"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(bgrs[b][:, :, ::-1]).save(f, quality=90)
                    case, r = gd.pick(s, reads[b], cfg["conf_min"])
                    rec = {
                        "scene": si,
                        "seed": seed,
                        "string": s,
                        "set": which,
                        "asked": len(au),
                        "case": case,
                        "hit": 0,
                        "drawn": 0,
                        "pick": None,
                        "file": str(f),
                    }
                    if r is not None:
                        got = r["sfx"] or ""
                        hit, _, _ = s1.score(au, got)
                        x0, y0, x1, y1 = (int(v) for v in r["box"])
                        w, h = x1 - x0, y1 - y0
                        rec |= {
                            "hit": sum(hit),
                            "drawn": len(s1.read_units(got)[0]),
                            "read": got,
                            "pick": [x0, y0, x1, y1],
                            "area": round(w * h / (W * H), 5),
                            "way": "tall"
                            if h > EDGE * w
                            else "wide"
                            if w > EDGE * h
                            else "square",
                        }
                    recs.append(rec)
        print(
            f"  scene {si}: {len(recs)} pages ({(time.time() - t0) / 60:.1f} min)",
            flush=True,
        )

    tabs, lists = tabulate(recs, cfg | ({"keep": 1} if a.smoke else {}))
    (out / "cells.json").write_text(json.dumps(lists, indent=0), "utf-8")

    from bench._common import make_run_dir, write_result

    run_dir = make_run_dir(
        "cjk_rl", label=f"layout_screen-{name}", root=LINE / "results"
    )
    (run_dir / "records.json").write_text(
        json.dumps(recs, ensure_ascii=False, indent=1), "utf-8"
    )
    write_result(
        run_dir,
        script="project/cjk_rl/probes/layout_screen.py",
        args=vars(a) | {"cfg": cfg, "model": T.MODEL, "out": str(out)},
        label=name,
        metrics=tabs | {"minutes": round((time.time() - t0) / 60, 2)},
    )
    print(f"→ {run_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
