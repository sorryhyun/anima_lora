"""**pool** (CPU): gates the built pages and their groups into ``<root>/pool/``.

Pages past ``--max_resid`` (another scan, not a relettering) or
``--max_uncovered`` drop. Each twin OCR line is assigned to the region whose
label covers most of its box, else the one whose padded box its centre falls in. A Japanese line (``ja_line``) inside a region is a misread of
the translated lettering when its box changed between the editions
(``line_changes`` ≥ ``--retained_ja``); unchanged, it is JA lettering the twin
kept in place (a ``はっ`` beside the translated dialogue), never captioned but
not dropping its group.

A group is *clean* when a non-JA line landed in it, no misread did, every twin
text block (``det``) landing in it is covered by a kept line (pasted, an unread
block is lettering the caption does not name), and it pastes cleanly one of two
ways (``page_metrics``, cached in ``<root>/pool_metrics.json``):

* **text** (``--paste text``, tried first): its diff region cut down to the
  text boxes (both sides' blocks and the twin's OCR lines), with ``seam_text``
  (the tone step on the paper around the box) ≤ ``--max_seam_text`` and
  ``leftover_text`` ≤ ``--max_leftover``. The art stays the JA page's, so a
  twin from another scan does not bring its tone along.
* **region**: the whole diff region, with the build's ``seam`` ≤
  ``--max_seam``, ``leftover`` ≤ ``--max_leftover`` and the twin matching
  outside the text boxes (``nontext`` ≤ ``--max_nontext``: a darker balloon
  fill or screentone, a censor bar or mosaic one edition lacks, a translator's
  end card). As the fallback of ``--paste text`` it also carries at most
  ``--max_free`` non-text pixels: on a twin from another scan the diff region
  spreads over the art, whose redrawn balloons and boxes pass the ``nontext``
  median.

Either way the lettering keeps its colour: ``ink_shift`` ≤
``--max_ink_shift``, and no light ↔ dark flip against the background of ≥
``--flip_contrast`` on both sides with the inks themselves that far apart in
lightness (``colour_gate``).

Last, a clean group's captioned lines have to come over whole (``fit.py``): boxes the
regions leave more than ``--max_unpasted`` of are pasted whole (the group's ``fill``), and
a group that still falls short is not clean. A page with no clean group drops.

Writes ``<root>/pool/<lang>/{stem}`` (``.src.webp`` / ``.tgt.webp`` symlinks to
the built pair, the twin uncomposited), ``pool.jsonl`` (clean groups and how
each pastes, their lines, the text boxes, the metrics) and ``stats.json``;
reruns rewrite the tree.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

from i2i_tasks.swap_text.common import (
    ja_line,
    ok_pages,
    read_cache,
    read_json,
    worker_pool,
    write_jsonl,
    write_stats,
    write_text,
)
from i2i_tasks.swap_text.fit import fit_page
from i2i_tasks.swap_text.metrics import METRICS_VERSION, colour_gate, page_metrics
from i2i_tasks.swap_text.ocr import kept_lines

PAGE_DROPS = ("unread", "undetected", "resid", "uncovered", "uncaptioned", "bg_resid")


@dataclass
class _Tally:
    pages: dict[str, int] = field(default_factory=lambda: dict.fromkeys(PAGE_DROPS, 0))
    misread_lines: int = 0
    retained_ja_lines: int = 0
    unread_groups: int = 0
    colour_gates: dict[str, int] = field(default_factory=dict)
    seam_groups: int = 0
    free_groups: int = 0
    paste_modes: dict[str, int] = field(default_factory=dict)
    filled_groups: int = 0
    unfit_groups: dict[str, int] = field(default_factory=dict)


def text_boxes_of(det: dict, read: list) -> list:
    """The text mask's boxes: both sides' blocks and the twin's kept OCR lines."""
    return det["src"] + det["tgt"] + [[round(v) for v in b] for _, b in read]


def assign_lines(lines: list, regions: list[dict], pad_frac: float) -> list[int | None]:
    """Per OCR line, the index of the smallest padded region box holding its
    centre, else ``None``."""
    out = []
    for _, (x0, y0, x1, y1) in lines:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        best, best_area = None, None
        for k, r in enumerate(regions):
            bx0, by0, bx1, by1 = r["box"]
            p = pad_frac * max(bx1 - bx0, by1 - by0)
            if bx0 - p <= cx <= bx1 + p and by0 - p <= cy <= by1 + p:
                area = (bx1 - bx0) * (by1 - by0)
                if best_area is None or area < best_area:
                    best, best_area = k, area
        out.append(best)
    return out


def _measurable(a, reads: dict, dets: dict, tally: _Tally) -> list[dict]:
    """The built pages within the page gates that both reads reached."""
    pages = []
    for p in ok_pages(a):
        if p["resid"] > a.max_resid:
            tally.pages["resid"] += 1
        elif p["uncovered"] > a.max_uncovered:
            tally.pages["uncovered"] += 1
        elif p["key"] not in reads:
            tally.pages["unread"] += 1
        elif p["key"] not in dets:
            tally.pages["undetected"] += 1
        else:
            pages.append(p)
    return pages


def _measure(a, pages: list[dict], reads: dict, dets: dict) -> dict:
    """``page_metrics`` of ``pages``, through ``<root>/pool_metrics.json``."""
    mpath = a.root / "pool_metrics.json"
    metrics = read_cache(mpath)
    todo = [p for p in pages if metrics.get(p["key"], {}).get("v") != METRICS_VERSION]
    print(f"pool: {len(todo)} pages to measure ({len(metrics)} cached)", flush=True)
    jobs = [
        (
            p["key"],
            p["dir"],
            p["page"],
            p["groups"],
            text_boxes_of(dets[p["key"]], reads[p["key"]]),
            a.dilate_frac,
            a.det_pad,
            reads[p["key"]],
        )
        for p in todo
    ]
    t0 = time.time()
    with worker_pool(a.workers) as pool:
        for k, (key, m) in enumerate(
            pool.imap_unordered(page_metrics, jobs, chunksize=4), 1
        ):
            metrics[key] = m
            if k % 1000 == 0 or k == len(jobs):
                print(f"  measure {k}/{len(jobs)}, {time.time() - t0:.0f}s", flush=True)
    if todo:
        write_text(mpath, json.dumps(metrics))
    return metrics


def _unread_regions(lines: list, tgt_blocks: list, regions: list, pad_frac) -> set:
    """Regions holding a twin text block no kept line covers: pasted, it is
    lettering the caption does not name."""
    from anime_tools.ocr.reread import covered

    blocks = [["", b] for b in tgt_blocks]
    read_boxes = [tuple(b) for _, b in lines]
    return {
        k
        for (_, b), k in zip(blocks, assign_lines(blocks, regions, pad_frac))
        if k is not None and not covered(tuple(b), read_boxes)
    }


def _paste_mode(gi, g, metrics, has_line, bad, unread, a, tally: _Tally) -> str | None:
    """How a group is pasted (``text`` or ``region``, gated as the module
    docstring lays out), None when it is not clean."""
    regions = set(g["regions"])
    if gi not in has_line or bad & regions:
        return None
    if unread & regions:
        tally.unread_groups += 1
        return None
    why = colour_gate(metrics, a, nontext=False)
    if why:
        tally.colour_gates[why] = tally.colour_gates.get(why, 0) + 1
        return None
    if (
        a.paste == "text"
        and metrics.get("text_px", 0) >= 50
        and metrics.get("seam_text", float("inf")) <= a.max_seam_text
        and metrics.get("leftover_text", float("inf")) <= a.max_leftover
    ):
        return "text"
    if a.paste == "text" and metrics.get("free", 0) > a.max_free:
        tally.free_groups += 1
        return None
    if g["seam"] > a.max_seam or g["leftover"] > a.max_leftover:
        tally.seam_groups += 1
        return None
    why = colour_gate(metrics, a)
    if why:
        tally.colour_gates[why] = tally.colour_gates.get(why, 0) + 1
        return None
    return "region"


def _pool_row(p, read, det, pm, a, tally: _Tally) -> dict | None:
    """The ``pool.jsonl`` row of one measured page, None past the gates."""
    if pm["bg_resid"] > a.max_bg_resid:
        tally.pages["bg_resid"] += 1
        return None
    raw = [[t.strip(), b] for t, b in read]
    kept = [i for i, ln in enumerate(raw) if ln[0]]
    lines = [raw[i] for i in kept]
    changed = [pm["lines"][i] >= a.retained_ja for i in kept]
    owned = [pm["owners"][i] for i in kept]

    def owners(pad_frac):
        by_box = assign_lines(lines, p["regions"], pad_frac)
        return [b if k is None else k for k, b in zip(owned, by_box)]

    owner = owners(a.pad_frac)
    ja = [ja_line(t) for t, _ in lines]
    # JA script in a region: a misread of the twin's new lettering when its box
    # changed, else lettering the twin kept — out of the caption either way
    misread = [k is not None and j for k, j in zip(owner, ja)]
    tally.misread_lines += sum(m and c for m, c in zip(misread, changed))
    tally.retained_ja_lines += sum(m and not c for m, c in zip(misread, changed))
    # unpadded: the padded box also reaches JA lettering the twin left alone
    bad = {k for k, j, c in zip(owners(0.0), ja, changed) if j and c and k is not None}
    tgt_blocks = det["tgt"]
    text_boxes = text_boxes_of(det, read)
    unread = _unread_regions(lines, tgt_blocks, p["regions"], a.pad_frac)
    group_of = {k: gi for gi, g in enumerate(p["groups"]) for k in g["regions"]}
    has_line = {group_of[k] for k, m in zip(owner, misread) if k is not None and not m}
    modes = {
        gi: mode
        for gi, g in enumerate(p["groups"])
        if (
            mode := _paste_mode(
                gi, g, pm["groups"][gi], has_line, bad, unread, a, tally
            )
        )
    }
    clean = set(modes)
    if not clean:
        tally.pages["uncaptioned"] += 1
        return None
    return {
        "stem": f"{p['anchor']}_{p['page']}_{p['lang']}",
        "key": p["key"],
        "work": p["anchor"],
        "lang": p["lang"],
        "size": p["size"],
        "groups": [
            {**g, **pm["groups"][gi], "clean": gi in clean, "paste": modes.get(gi)}
            for gi, g in enumerate(p["groups"])
        ],
        "text_boxes": text_boxes,
        "bg_resid": pm["bg_resid"],
        "lines": [
            [*ln, group_of[k]]
            for ln, k, m in zip(lines, owner, misread)
            if k is not None and not m and group_of[k] in clean
        ],
    }


def _fit(a, rows: list[dict], pages: list[dict], dets: dict, tally: _Tally) -> list:
    """``fit_page`` over the rows: ``fill`` / ``with`` on the groups that stay clean, the
    others' lines out, and the rows that keep a clean group."""
    by_key = {p["key"]: p for p in pages}
    knobs = {
        k: getattr(a, k)
        for k in ("dilate_frac", "det_pad", "max_unpasted", "max_seam_text")
    }
    jobs = [
        (
            r["key"],
            by_key[r["key"]]["dir"],
            by_key[r["key"]]["page"],
            {
                gi: (g["regions"], g["paste"])
                for gi, g in enumerate(r["groups"])
                if g["clean"]
            },
            [(b, gi) for _, b, gi in r["lines"]],
            dets[r["key"]]["src"],
            r["text_boxes"],
            knobs,
        )
        for r in rows
    ]
    with worker_pool(a.workers) as pool:
        fits = dict(pool.imap_unordered(fit_page, jobs, chunksize=4))
    out = []
    for r in rows:
        for gi, f in fits[r["key"]].items():
            g = r["groups"][gi]
            if "drop" in f:
                g["clean"], g["paste"] = False, None
                tally.unfit_groups[f["drop"]] = tally.unfit_groups.get(f["drop"], 0) + 1
                continue
            g.update(f)
            tally.filled_groups += bool(f["fill"])
            tally.paste_modes[g["paste"]] = tally.paste_modes.get(g["paste"], 0) + 1
        r["lines"] = [ln for ln in r["lines"] if r["groups"][ln[2]]["clean"]]
        if r["lines"]:
            out.append(r)
        else:
            tally.pages["uncaptioned"] += 1
    return out


def _write_tree(pool_dir, rows: list[dict], pages: list[dict]) -> None:
    for f in pool_dir.glob("*/*"):
        f.unlink()
    (pool_dir / "pool.jsonl").unlink(missing_ok=True)
    by_key = {p["key"]: p for p in pages}
    for r in rows:
        p = by_key[r["key"]]
        base = pool_dir / r["lang"]
        base.mkdir(parents=True, exist_ok=True)
        for side in ("src", "tgt"):
            (base / f"{r['stem']}.{side}.webp").symlink_to(
                os.path.relpath(p["dir"] / f"{p['page']}.{side}.webp", base)
            )
    write_jsonl(pool_dir / "pool.jsonl", rows)


def stage_pool(a) -> None:
    reads = {k: kept_lines(v) for k, v in read_json(a.root / "ocr.json").items()}
    dets = read_json(a.root / "det.json")
    tally = _Tally()
    pages = _measurable(a, reads, dets, tally)
    metrics = _measure(a, pages, reads, dets)
    rows = [
        r
        for p in pages
        if (
            r := _pool_row(
                p, reads[p["key"]], dets[p["key"]], metrics[p["key"]], a, tally
            )
        )
    ]
    rows = _fit(a, rows, pages, dets, tally)
    pool_dir = a.root / "pool"
    _write_tree(pool_dir, rows, pages)
    n_groups = sum(len(r["groups"]) for r in rows)
    stats = {
        "pages": len(rows),
        "by_lang": {lang: sum(r["lang"] == lang for r in rows) for lang in a.langs},
        "works": len({r["work"] for r in rows}),
        **{f"dropped_{k}": v for k, v in tally.pages.items()},
        "misread_lines": tally.misread_lines,
        "retained_ja_lines": tally.retained_ja_lines,
        "groups_dropped_unread_block": tally.unread_groups,
        "groups_dropped_by_colour_gate": tally.colour_gates,
        "groups_dropped_seam_leftover": tally.seam_groups,
        "groups_dropped_region_free": tally.free_groups,
        "groups_dropped_unfit": tally.unfit_groups,
        "groups_filled": tally.filled_groups,
        "groups_by_paste": tally.paste_modes,
        "clean_group_frac": round(
            sum(g["clean"] for r in rows for g in r["groups"]) / max(n_groups, 1), 3
        ),
    }
    write_stats(pool_dir / "stats.json", stats)
