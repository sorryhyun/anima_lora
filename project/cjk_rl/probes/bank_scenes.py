#!/usr/bin/env python
"""Bank scenes — the search for scene prompts the layout bank draws from (forward only).

Step 2 of ``plan.md``'s Next: the bank on a wider scene pool. A cell is a (scene, seed).
Every cell renders the scene's no-clause prompt and the config's strings (a short, a
middle and a long bin, a string a set a bin) on the rows of ``[start]``, each page read
as any page is; a second pass takes SAM3's boxes of ``speech bubble`` on the kept pages.

Candidates come from ``glyph_scenes.free_pool`` (the text-free captions, the ruler's
images and the ``$CHARACTER_REF_EXCLUDE`` tags held out), less the stems an earlier
screen holds and the artist folders of ``read_scenes``: ``per_folder`` a folder in turn
over the shuffled folders, ``pool`` of them. They are written once to
``assets/<config stem>.json`` (local) and read from there afterwards; ids start at
``id0``, and a run takes the first ``n`` (a later run with a larger ``n`` goes on from
the scenes on disk). The scenes of ``also`` (ids ``glyph_scenes.scenes`` knows) run beside them.

    (no flag)   the renders and reads → ``records.json``. A scene's records are also
                appended to the pages folder's ``records.jsonl``, and a second start
                goes on from the scenes it holds.
    --bubbles   SAM3 on every page of the last run → its ``bubbles.json``
                (``{file: [[x0, y0, x1, y1, score, mask share of the box], …]}``).
    --tabulate  (CPU) the tables, ``cells.json`` (a row a cell), ``scenes.json`` (a row
                a scene, its prompt in it) and row sheets of every ``sheet_every``-th
                scene by its bubble's size.
    --cells     (CPU) the list a run draws its cells from, out of the last run's
                ``cells.json`` by ``[bank]``: a cell is in with a bubble of
                ``bubble_min`` of the page or over, at most ``none_max`` string pages
                with no box and at most ``extra_max`` letters a page outside the picked
                box, and its scene's prompt holds no token of the vocab pack
                (``glyph_scenes.pack_tokens``) → the pages folder's ``bank.json`` (``all``: every such
                ``[scene, seed]``; ``large``: those with a bubble of ``large_min`` or
                over), which ``s1.py``'s ``[cells]`` reads. The new scenes in it go to
                ``assets/bank_scenes.json`` (local), where ``glyph_scenes.scenes``
                finds them.

A page: the positions of the string its picked box's read hits (``s1.score``), the
letters read outside the picked box at ``conf_min`` or over, and its bubble: SAM3's box
that holds the picked box's centre, else the box of the highest score. A cell: its
shares by bin and set, whether its no-clause page letters nothing (``clean``), and the
median of its string pages' bubbles (share of the page, height over width).

With ``shapes`` (a list of ``[W, H]``; absent: 768²) a cell is a (scene, seed, shape):
every scene is rendered at each shape, a record and a cell row hold ``shape``, and
``bank.json``'s entries are ``[scene, seed, W, H]``. ``no_clause = false`` leaves the
no-clause page out (a cell's ``clean`` is then ``None``). ``scenes_from`` names an earlier
config whose candidate file this one reads (no draw of its own), ``skip`` scene ids left
out. ``[bank.square]`` (``--cells``: ``file``, ``cells``, ``n``) adds ``n`` cells of an
earlier 768² bank to both sets: of the cells its ``bank.json`` holds, the scene's best by
positions hit over its strings, a cell a scene, the highest first.

Config: ``rows``, ``hira``, ``kata``, ``[start]``, ``frame``, ``read_scenes``, ``also``,
``n``, ``pool``, ``per_folder``, ``pool_seed``, ``id0``, ``seed0``, ``seeds``, ``conf_min``,
``sam_threshold``, ``sheet_every``, ``[strings]`` (a bin a key: ``[set A's, set B's]``),
``[bank]`` (``--cells``).

Pages → ``output/cjk_rl/bank_scenes/<stem>/``, result →
``results/<ts>-bank_scenes-<stem>/``.

    make daemon-run ARGS="--queue --stall-timeout 900 project/cjk_rl/probes/bank_scenes.py --config project/cjk_rl/configs/<name>.toml"
    make daemon-run ARGS="--queue --stall-timeout 900 project/cjk_rl/probes/bank_scenes.py --config project/cjk_rl/configs/<name>.toml --bubbles"
    .venv/bin/python project/cjk_rl/probes/bank_scenes.py --config <the config> --tabulate
    .venv/bin/python project/cjk_rl/probes/bank_scenes.py --config <the config> --cells
"""

from __future__ import annotations

import argparse
import json
import random
import time
import tomllib
from collections import defaultdict
from pathlib import Path

import glyph_g0 as G
import glyph_scenes as S
import plain_scenes as PS
import turbo_read as T
from layout_screen import EDGE, corr, med

import g1  # noqa: E402  (src/, on the path through turbo_read)
import gd  # noqa: E402
import s1  # noqa: E402

ROOT = T.REPO / "output" / "cjk_rl" / "bank_scenes"
LINE = Path(__file__).resolve().parents[1]
SAM_PROMPT = "speech bubble"


# ---------------------------------------------------------------- candidates (CPU)


def candidates(cfg: dict, asset: Path) -> list:
    if asset.exists():
        return json.loads(asset.read_text("utf-8"))[: cfg["n"]]
    from anime_tools.captions.position_clauses import compose_caption

    known = S.scenes()
    rate, free = S.free_pool()
    seen = PS.screened()
    held = {known[i]["artist"] for i in cfg["read_scenes"]}
    rng = random.Random(cfg["pool_seed"])
    folders = sorted(a for a in free if a not in held)
    rng.shuffle(folders)
    per = []
    for a in folders:
        xs = [x for x in free[a] if x[0] not in seen]
        rng.shuffle(xs)
        per.append([(a, x) for x in xs[: cfg["per_folder"]]])
    picks = [p[k] for k in range(cfg["per_folder"]) for p in per if k < len(p)]
    out = []
    for a, (stem, p) in picks[: cfg["pool"]]:
        k, c, t = rate[a]
        out.append(
            {
                "i": cfg["id0"] + len(out),
                "stem": stem,
                "artist": a,
                "clause_rate": round(c / k, 3),
                "textish_rate": round(t / k, 3),
                "plain": compose_caption(list(p.flat_tags), p.clauses),
                "bubble": compose_caption([*p.flat_tags, "speech bubble"], p.clauses),
            }
        )
    asset.parent.mkdir(parents=True, exist_ok=True)
    asset.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print(
        f"{len(out)} candidates of {len({c['artist'] for c in out})} folders → {asset}",
        flush=True,
    )
    return out[: cfg["n"]]


def strings_of(cfg: dict) -> list:
    """``[(string, bin, set)]``; a bin's first string is set A's, its second set B's."""
    return [
        (s, b, which)
        for b, pair in cfg["strings"].items()
        for s, which in zip(pair, "AB")
    ]


def last_run(name: str) -> Path:
    runs = sorted((LINE / "results").glob(f"*-bank_scenes-{name}"))
    assert runs, f"no run of {name}"
    return runs[-1]


# ---------------------------------------------------------------- tables (CPU)


def letters(read: dict, conf_min: float) -> int:
    from common.text import norm

    if read.get("whole") or not read.get("sfx"):
        return 0
    if (read.get("sfx_conf") or 0.0) < conf_min:
        return 0
    return sum(ch.isalnum() for ch in norm(read["sfx"]))


def bubble_of(boxes: list, pick) -> list | None:
    """The page's bubble: the box holding the picked box's centre (the smallest such),
    else the box of the highest score."""
    if not boxes:
        return None
    if pick is not None:
        cx, cy = (pick[0] + pick[2]) / 2, (pick[1] + pick[3]) / 2
        on = [b for b in boxes if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
        if on:
            return min(on, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return max(boxes, key=lambda b: b[4])


def quartiles(rows: list, x: str, y: str) -> list:
    xs = sorted((r for r in rows if r[x] is not None), key=lambda r: r[x])
    n = len(xs)
    return [
        round(G.mean(r[y] for r in xs[n * q // 4 : n * (q + 1) // 4]), 4)
        for q in range(4)
    ]


def tabulate(recs: list, bubbles: dict, cfg: dict, cands: dict) -> tuple:
    """``(tables, cell rows, scene rows)``."""
    bins = list(cfg["strings"])
    new = {c for c in cands}
    cells: dict = defaultdict(lambda: defaultdict(list))
    for r in recs:
        W, H = shape_of(r)
        c = cells[(r["scene"], r["seed"], (W, H))]
        bs = bubbles.get(r["file"])
        b = bubble_of(bs, r["pick"]) if bs is not None else None
        if r["string"] is None:
            c["anchor"].append(r["letters"])
            c["anchor_bubbles"].append(None if bs is None else len(bs))
            continue
        c[f"hit_{r['bin']}_{r['set']}"].append(r["hit"])
        c[f"asked_{r['bin']}_{r['set']}"].append(r["asked"])
        c["drawn"].append(r["drawn"])
        c["asked"].append(r["asked"])
        c["none"].append(r["pick"] is None)
        c["extra"].append(r["extra"])
        if r["pick"] is not None:
            c["text_area"].append(r["area"])
            c["way"].append(r["way"])
        if bs is not None:
            c["bubbles"].append(len(bs))
        if b is not None:
            bw, bh = b[2] - b[0], b[3] - b[1]
            c["bubble_area"].append(bw * bh / (W * H))
            c["bubble_tall"].append(bh / max(bw, 1e-6))

    def share(c, b, which="AB") -> float:
        hit = sum(sum(c[f"hit_{b}_{w}"]) for w in which)
        return round(hit / sum(sum(c[f"asked_{b}_{w}"]) for w in which), 4)

    rows = []
    for (si, seed, shape), c in sorted(cells.items()):
        row = {
            "scene": si,
            "seed": seed,
            "shape": list(shape),
            "new": si in new,
            "clean": sum(c["anchor"]) == 0 if c["anchor"] else None,
            "anchor_bubbles": c["anchor_bubbles"][0] if c["anchor_bubbles"] else None,
            "none": sum(c["none"]),
            "pages": len(c["none"]),
            "drawn": round(sum(c["drawn"]) / sum(c["asked"]), 3),
            "extra": round(G.mean(c["extra"]), 2),
            "text_area": med(c["text_area"]),
            "tall": sum(w == "tall" for w in c["way"]),
            "bubble_area": med(c["bubble_area"]),
            "bubble_tall": med(c["bubble_tall"]),
            "bubbles": med(c["bubbles"]),
            "a": round(
                sum(sum(c[f"hit_{b}_A"]) for b in bins)
                / sum(sum(c[f"asked_{b}_A"]) for b in bins),
                4,
            ),
            "b": round(
                sum(sum(c[f"hit_{b}_B"]) for b in bins)
                / sum(sum(c[f"asked_{b}_B"]) for b in bins),
                4,
            ),
        }
        for b in bins:
            row[f"share_{b}"] = share(c, b)
            row[f"a_{b}"], row[f"b_{b}"] = share(c, b, "A"), share(c, b, "B")
        rows.append(row)

    scenes = list(dict.fromkeys(r["scene"] for r in rows))
    by = {s: [r for r in rows if r["scene"] == s] for s in scenes}
    keys = [
        "a",
        "b",
        "bubble_area",
        "text_area",
        *(f"{k}_{b}" for b in bins for k in ("share", "a", "b")),
    ]
    mean = {
        s: {
            k: G.mean(r[k] for r in by[s] if r[k] is not None)
            if any(r[k] is not None for r in by[s])
            else None
            for k in keys
        }
        for s in scenes
    }

    def pair(x: str, y: str, inside: bool = False, of=rows) -> float | None:
        ok = [r for r in of if r[x] is not None and r[y] is not None]
        if len(ok) < 3:
            return None
        if not inside:
            return corr([r[x] for r in ok], [r[y] for r in ok])
        return corr(
            [r[x] - mean[r["scene"]][x] for r in ok],
            [r[y] - mean[r["scene"]][y] for r in ok],
        )

    def level(of: list) -> dict:
        return {
            "cells": len(of),
            "scenes": len({r["scene"] for r in of}),
            "clean": sum(bool(r["clean"]) for r in of),
            "no_box": round(
                sum(r["none"] for r in of) / sum(r["pages"] for r in of), 4
            ),
            "with_bubble": sum(r["bubble_area"] is not None for r in of),
            "bubble_area": med([r["bubble_area"] for r in of if r["bubble_area"]]),
            "drawn": round(G.mean(r["drawn"] for r in of), 3),
            "extra": round(G.mean(r["extra"] for r in of), 2),
            **{
                f"share_{b}": round(G.mean(r[f"share_{b}"] for r in of), 4)
                for b in bins
            },
        }

    fresh = [r for r in rows if r["new"]]
    tabs = {
        "pages": len(recs),
        "level": {
            "new": level(fresh),
            **(
                {"also": level([r for r in rows if not r["new"]])}
                if len(fresh) < len(rows)
                else {}
            ),
        },
        "a_b": pair("a", "b"),
        "a_b_in_scene": pair("a", "b", True),
        "meters": {
            b: {
                "bubble": pair(f"share_{b}", "bubble_area"),
                "bubble_in_scene": pair(f"share_{b}", "bubble_area", True),
                "text_box": pair(f"share_{b}", "text_area"),
                "a_reads": pair(f"b_{b}", "a"),
                "a_reads_in_scene": pair(f"b_{b}", "a", True),
                "by_bubble_quartile": quartiles(rows, "bubble_area", f"share_{b}"),
                "by_a_quartile": quartiles(rows, "a", f"b_{b}"),
            }
            for b in bins
        },
        "tall_by_bubble_tall_quartile": quartiles(
            [r | {"t": r["tall"] / max(r["pages"] - r["none"], 1)} for r in rows],
            "bubble_tall",
            "t",
        ),
    }
    srows = []
    for s in scenes:
        m = mean[s]
        srows.append(
            {
                "scene": s,
                "new": s in new,
                "cells": len(by[s]),
                "clean": sum(bool(r["clean"]) for r in by[s]),
                "none": sum(r["none"] for r in by[s]),
                "bubble_area": None
                if m["bubble_area"] is None
                else round(m["bubble_area"], 4),
                **{f"share_{b}": round(m[f"share_{b}"], 4) for b in bins},
            }
            | (
                {k: cands[s][k] for k in ("stem", "artist", "bubble")}
                if s in cands
                else {}
            )
        )
    tabs["scene_spread"] = {
        k: [
            round(min(r[k] for r in srows if r[k] is not None), 4),
            round(max(r[k] for r in srows if r[k] is not None), 4),
        ]
        for k in ("bubble_area", *(f"share_{b}" for b in bins))
        if any(r[k] is not None for r in srows)
    }

    for name, v in tabs["level"].items():
        print(f"{name}: {v}")
    print(
        f"A against B over the cells: {tabs['a_b']}; inside a scene {tabs['a_b_in_scene']}"
    )
    print(
        "| bin | share ~ bubble | in scene | ~ text box | B ~ A reads | in scene | by bubble quartile | B by A quartile |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for b, v in tabs["meters"].items():
        print(
            f"| {b} | {v['bubble']} | {v['bubble_in_scene']} | {v['text_box']} | "
            f"{v['a_reads']} | {v['a_reads_in_scene']} | {v['by_bubble_quartile']} | "
            f"{v['by_a_quartile']} |"
        )
    print(
        f"pages lettered tall, by quartile of the bubble's height over width: {tabs['tall_by_bubble_tall_quartile']}"
    )
    print(f"a scene's means, lowest to highest: {tabs['scene_spread']}", flush=True)
    return tabs, rows, srows


def sheets(recs: list, bubbles: dict, srows: list, cfg: dict, out: Path) -> None:
    """Every ``sheet_every``-th scene by its bubble's size, a scene a row: its seeds on
    the long bin's set A string, the bubble's box drawn."""
    from common.readers import contact_sheet
    from PIL import Image, ImageDraw

    key = cfg["strings"][list(cfg["strings"])[-1]][0]
    ranked = sorted(
        (r for r in srows if r["bubble_area"] is not None),
        key=lambda r: r["bubble_area"],
    )[:: cfg["sheet_every"]]
    at = defaultdict(list)
    for r in recs:
        if r["string"] == key:
            at[r["scene"]].append(r)
    out.mkdir(parents=True, exist_ok=True)
    per = len(cfg_seeds(cfg)) * len(g1.shapes_of(cfg))
    for a in range(0, len(ranked), 8):
        rows = []
        for s in ranked[a : a + 8]:
            for r in sorted(at[s["scene"]], key=lambda r: (shape_of(r), r["seed"])):
                im = Image.open(r["file"]).convert("RGB")
                d = ImageDraw.Draw(im)
                for b in bubbles.get(r["file"]) or []:
                    d.rectangle(b[:4], outline=(255, 0, 0), width=4)
                if r["pick"]:
                    d.rectangle(r["pick"], outline=(0, 160, 255), width=3)
                rows.append(
                    (
                        im,
                        [
                            f"sc{r['scene']} s{r['seed']} {g1.shape_tag(shape_of(r))}",
                            (r.get("read") or "-").replace("\n", "/")[:16],
                            f"{r['hit']} of {r['asked']}",
                        ],
                    )
                )
        contact_sheet(rows, out / f"rows_{a:03d}.png", thumb=256, cols=per)


def write_bank(cfg: dict, run: Path, cands: dict, pages: Path, smoke: bool) -> None:
    """``--cells``: ``bank.json`` in ``pages`` and, off a smoke, the bank's scenes in
    ``glyph_scenes.ASSET_BANK`` beside those it holds. The list is in :func:`spread`'s
    order."""
    rule = cfg["bank"]
    rows = json.loads((run / "cells.json").read_text("utf-8"))["cells"]
    known = S.scenes() | cands
    out = sorted(
        s
        for s in {r["scene"] for r in rows}
        if S.pack_tokens(known[s][cfg["frame"]])
    )
    if out:  # a prompt that holds a pack row outside the quote is no scene
        print(f"left out, a pack row in the prompt: scenes {out}", flush=True)
        rows = [r for r in rows if r["scene"] not in out]
    ok = sorted(
        (
            r
            for r in rows
            if r["bubble_area"] is not None
            and r["bubble_area"] >= rule["bubble_min"]
            and r["none"] <= rule["none_max"]
            and r["extra"] <= rule["extra_max"]
        ),
        key=lambda r: (r["seed"], r["scene"]),
    )
    assert ok, "no cell passes [bank]"
    shaped = "shapes" in cfg

    def cell(r: dict) -> list:
        return [r["scene"], r["seed"], *(r.get("shape") or G.SHAPE)][: 4 if shaped else 2]

    sq = square_cells(rule["square"], rule) if rule.get("square") else []
    ok = spread([*sq, *ok])
    large = [r for r in ok if r["bubble_area"] >= rule["large_min"]]
    assert large, "no cell passes [bank]'s large_min"
    by_shape = defaultdict(int)
    for r in ok:
        by_shape[g1.shape_tag(r.get("shape") or G.SHAPE)] += 1
    print(f"cells a shape: {dict(by_shape)}", flush=True)

    def count(of: list) -> str:
        new = [r for r in of if r["new"]]
        return (
            f"{len(of)} cells of {len({r['scene'] for r in of})} scenes "
            f"({len(new)} new of {len({r['scene'] for r in new})})"
        )

    pages.mkdir(parents=True, exist_ok=True)
    (pages / "bank.json").write_text(
        json.dumps(
            {
                "source": run.name,
                "rule": dict(rule),
                "all": [cell(r) for r in ok],
                "large": [cell(r) for r in large],
            }
        ),
        "utf-8",
    )
    print(
        f"all: {count(ok)}; large: {count(large)}; square: {len(sq)} → "
        f"{pages / 'bank.json'}",
        flush=True,
    )
    if smoke:
        return
    held = {}  # the asset keeps an earlier bank's scenes: its cells are still drawn
    if S.ASSET_BANK.exists():
        held = {
            x["i"]: x for x in json.loads(S.ASSET_BANK.read_text("utf-8"))["scenes"]
        }
    held |= {s: cands[s] for s in {r["scene"] for r in ok} if s in cands}
    scenes = [held[s] for s in sorted(held)]
    S.ASSET_BANK.write_text(
        json.dumps(
            {"source": run.name, "scenes": scenes}, ensure_ascii=False, indent=1
        ),
        "utf-8",
    )
    print(f"{len(scenes)} scenes → {S.ASSET_BANK}", flush=True)


def square_cells(spec: dict, rule: dict) -> list:
    """``[bank.square]``: ``n`` cell rows of an earlier 768² bank, a cell a scene. Of the
    cells ``spec["file"]`` holds, a scene's cell with the most positions hit over its
    strings (``a`` and ``b``, then the larger bubble), the scenes by that count."""
    held = {tuple(c[:2]) for c in json.loads((T.REPO / spec["file"]).read_text("utf-8"))["all"]}
    rows = json.loads((T.REPO / spec["cells"]).read_text("utf-8"))["cells"]
    best: dict = {}
    for r in rows:
        if (r["scene"], r["seed"]) not in held:
            continue
        k = (r["a"] + r["b"], r["bubble_area"])
        if r["scene"] not in best or k > best[r["scene"]][0]:
            best[r["scene"]] = (k, r)
    top = sorted(best.values(), key=lambda x: x[0], reverse=True)[: spec["n"]]
    return sorted((r for _, r in top), key=lambda r: (r["seed"], r["scene"]))


def spread(rows: list) -> list:
    """Cell rows in the order a run draws them: the shapes in turn, each shape's cells
    by seed and scene from a start of its own, so strings in a row land on different
    shapes and scenes."""
    by: dict = defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["seed"], r["scene"])):
        by[shape_of(r)].append(r)
    lists = []
    for j, k in enumerate(sorted(by)):
        xs = by[k]
        cut = len(xs) * j // len(by)
        lists.append(xs[cut:] + xs[:cut])
    out = []
    for i in range(max(len(x) for x in lists)):
        out += [x[i] for x in lists if i < len(x)]
    return out


def shape_of(rec: dict) -> tuple:
    """A record's page shape ``(W, H)``; 768² for a record without one."""
    return tuple(rec.get("shape") or G.SHAPE)


def cfg_seeds(cfg: dict) -> list:
    return [cfg["seed0"] + k for k in range(cfg["seeds"])]


# ---------------------------------------------------------------- stages


def run_bubbles(cfg: dict, run: Path) -> None:
    import torch
    from anime_tools.masking import Sam3Grounder
    from PIL import Image

    recs = json.loads((run / "records.json").read_text("utf-8"))
    sam = Sam3Grounder.load(device="cuda", floor=cfg["sam_threshold"])
    out, t0 = {}, time.time()
    for n, r in enumerate(recs):
        im = Image.open(r["file"]).convert("RGB")
        with torch.no_grad():
            dets = sam.ground(im, SAM_PROMPT)
        boxes = []
        for d in dets:
            x0, y0, x1, y1 = d.box
            fill = None  # the mask's area over the box's
            if d.mask is not None:
                fill = round(float(d.mask.sum()) / max((x1 - x0) * (y1 - y0), 1.0), 3)
            boxes.append(
                [
                    round(x0, 1),
                    round(y0, 1),
                    round(x1, 1),
                    round(y1, 1),
                    round(d.score, 4),
                    fill,
                ]
            )
        out[r["file"]] = boxes
        if (n + 1) % 200 == 0:
            print(
                f"  {n + 1} of {len(recs)} pages ({(time.time() - t0) / 60:.1f} min)",
                flush=True,
            )
    (run / "bubbles.json").write_text(json.dumps(out), "utf-8")
    print(
        f"bubbles on {sum(bool(v) for v in out.values())} of {len(out)} pages, "
        f"{(time.time() - t0) / 60:.1f} min → {run / 'bubbles.json'}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="its stem names the run")
    ap.add_argument(
        "--smoke", action="store_true", help="three new scenes and one of `also`"
    )
    ap.add_argument(
        "--bubbles", action="store_true", help="SAM3 on the last run's pages"
    )
    ap.add_argument(
        "--tabulate", action="store_true", help="CPU: the last run's tables"
    )
    ap.add_argument(
        "--cells", action="store_true", help="CPU: the list of [bank]'s cells"
    )
    a = ap.parse_args()
    cfg = tomllib.loads(Path(a.config).read_text("utf-8"))
    name = ("smoke_" if a.smoke else "") + Path(a.config).stem
    out = ROOT / name
    src = cfg.get("scenes_from") or Path(a.config).stem
    cands = candidates(cfg, LINE / "assets" / f"{src}.json")
    cands = [c for c in cands if c["i"] not in set(cfg.get("skip") or [])]
    if a.bubbles:
        run_bubbles(cfg, last_run(name))
        return
    if a.cells:
        write_bank(cfg, last_run(name), {c["i"]: c for c in cands}, out, a.smoke)
        return
    if a.tabulate:
        run = last_run(name)
        recs = json.loads((run / "records.json").read_text("utf-8"))
        f = run / "bubbles.json"
        bubbles = json.loads(f.read_text("utf-8")) if f.exists() else {}
        tabs, rows, srows = tabulate(recs, bubbles, cfg, {c["i"]: c for c in cands})
        (run / "tables.json").write_text(json.dumps(tabs, indent=1), "utf-8")
        (run / "cells.json").write_text(json.dumps({"cells": rows}, indent=0), "utf-8")
        (run / "scenes.json").write_text(
            json.dumps(srows, ensure_ascii=False, indent=1), "utf-8"
        )
        sheets(
            recs,
            bubbles,
            srows,
            cfg | ({"sheet_every": 1} if a.smoke else {}),
            run / "sheets",
        )
        print(f"→ {run}", flush=True)
        return

    import torch
    from PIL import Image

    known = S.scenes()
    sc = {c["i"]: c for c in cands} | {i: known[i] for i in cfg["also"]}
    scenes = [c["i"] for c in cands] + list(cfg["also"])
    if a.smoke:
        scenes = scenes[:3] + scenes[-1:]
    strings = strings_of(cfg)
    seeds = cfg_seeds(cfg)
    frame = cfg["frame"]
    out.mkdir(parents=True, exist_ok=True)
    part = out / "records.jsonl"
    recs = (
        [json.loads(x) for x in part.read_text("utf-8").splitlines()]
        if part.exists()
        else []
    )
    done = {r["scene"] for r in recs}
    todo = [si for si in scenes if si not in done]

    kana = [k for _, k, _ in g1.glyphs(cfg | {"fold_small": False}, False)]
    shapes = g1.shapes_of(cfg)
    many = "shapes" in cfg
    anchor = [(None, None, None)] if cfg.get("no_clause", True) else []
    pol = gd.Policy(shapes, rows=cfg["rows"], grad_bs=1)
    pol.encode(
        [sc[si][frame] for si in todo if anchor]
        + [G.framed(sc[si][frame], s) for s, _, _ in strings for si in todo]
    )
    rdr = gd.Reader("cuda")
    at, _ = s1.row_map(pol, sc[scenes[0]][frame], kana)
    start = pol.raw.detach().clone()
    if cfg.get("start"):
        start = g1.saved_rows(cfg["start"], {k: at[s1.key(k)] for k in kana}, start)
    pol.raw.data.copy_(start)
    print(
        f"{name}: {len(scenes)} scenes ({len(done)} on disk) × "
        f"{[g1.shape_tag(s) for s in shapes]} × {len(seeds)} seeds × "
        f"({'the no-clause page + ' if anchor else ''}{[s for s, _, _ in strings]})",
        flush=True,
    )

    t0 = time.time()
    for n, si in enumerate(todo):
        mine = []
        asks = [*anchor, *strings]
        caps = [sc[si][frame] if s is None else G.framed(sc[si][frame], s) for s, _, _ in asks]
        es = torch.cat([pol.embed(c) for c in caps])  # a caption a batch row
        for shape, seed in [(sh, sd) for sh in shapes for sd in seeds]:
            W, H = shape
            tag = f"{g1.shape_tag(shape)}_" if many else ""
            with torch.no_grad():  # a cell's pages in one batch: one seed, every caption
                x = pol.noise([seed] * len(caps), shape)
                for i in range(pol.steps):
                    v = pol.forward(i, x, es)
                    if i < pol.steps - 1:
                        x = pol.euler(i, x, v)
                px = pol.decode(x)
            bgrs, reads = rdr.read(px)
            for j, (s, b, which) in enumerate(asks):
                au = [] if s is None else s1.units(s)
                f = out / f"sc{si:04d}" / f"{tag}s{seed}_{which or 'N'}_{s or 'none'}.webp"
                f.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(bgrs[j][:, :, ::-1]).save(f, quality=90)
                boxes = [r for r in reads[j] if not r.get("whole")]
                rec = {
                    "scene": si,
                    "seed": seed,
                    **({"shape": list(shape)} if many else {}),
                    "string": s,
                    "bin": b,
                    "set": which,
                    "asked": len(au),
                    "hit": 0,
                    "drawn": 0,
                    "pick": None,
                    "boxes": len(boxes),
                    "letters": sum(letters(r, cfg["conf_min"]) for r in boxes),
                    "texts": [[r["box"], r.get("sfx"), r.get("sfx_conf")] for r in boxes],
                    "file": str(f),
                }
                if s is not None:
                    case, r = gd.pick(s, reads[j], cfg["conf_min"])
                    rec["case"] = case
                    rec["extra"] = rec["letters"]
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
                            "extra": rec["letters"] - letters(r, cfg["conf_min"]),
                            "area": round(w * h / (W * H), 5),
                            "way": "tall"
                            if h > EDGE * w
                            else "wide"
                            if w > EDGE * h
                            else "square",
                        }
                mine.append(rec)
        for c in caps:
            del pol.hid[c]
        with part.open("a", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in mine)
        recs += mine
        if (n + 1) % 8 == 0 or n + 1 == len(todo):
            print(
                f"  {n + 1} of {len(todo)} scenes, {len(recs)} pages "
                f"({(time.time() - t0) / 60:.1f} min)",
                flush=True,
            )

    from bench._common import make_run_dir, write_result

    run_dir = make_run_dir("cjk_rl", label=f"bank_scenes-{name}", root=LINE / "results")
    (run_dir / "records.json").write_text(
        json.dumps(recs, ensure_ascii=False, indent=1), "utf-8"
    )
    asked = [r for r in recs if r["string"] is not None]
    write_result(
        run_dir,
        script="project/cjk_rl/probes/bank_scenes.py",
        args=vars(a) | {"cfg": cfg, "model": T.MODEL, "out": str(out)},
        label=name,
        metrics={
            "scenes": len(scenes),
            "pages": len(recs),
            "no_box": sum(r["pick"] is None for r in asked),
            "lettered_no_clause": sum(
                r["letters"] > 0 for r in recs if r["string"] is None
            ),
            "minutes": round((time.time() - t0) / 60, 2),
        },
    )
    print(f"→ {run_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
