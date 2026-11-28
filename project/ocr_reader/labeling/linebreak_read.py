#!/usr/bin/env python3
"""Line breaks for the mains waiting on a proposal (``crop_dataset.waiting_break``), from
whole-crop reads by readers trained on labels that keep their printed lines.

``linebreak_auto.py`` cuts the crop into ink-projection columns and reads each alone; a
column of marks only (``…``, ``!``, ``──``) is narrower than its sliver floor and joins the
line before it, and ruby between two columns merges them. Here the reader reads the
detector crop whole and its line structure is carried onto the label's characters
(``linebreak_auto.transfer_breaks``).

    make daemon-run ARGS="--queue project/ocr_reader/labeling/linebreak_read.py read \
        --ckpt output/ocr/mainsub_1124_1923/best --name v7"
    … linebreak_read.py read --ckpt output/ocr/mainsub_1127_1548/best --name 1548
    ANIMA_MANGA109S_ROOT=… .venv/bin/python project/ocr_reader/labeling/linebreak_read.py \
        fill --names v7 1548 [--apply]

``read`` writes ``output/ocr/linebreak/whole_<name>.jsonl`` (id, key, raw, read), reviewed
rows included. ``fill`` writes ``whole_fill.jsonl``: per row the first reader's breaks on
the label and a state (:func:`state`), and prints each state's agreement with the reviewed
mains. ``--apply`` writes the ``pass`` rows no review holds to
``assets/m109_breaks_reader.tsv``, which ``crop_dataset.filled_breaks`` reads: those mains
stop waiting and train with these breaks.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from project.ocr_reader.core import manga109 as m109
from project.ocr_reader.core.crop_dataset import break_proposals, waiting_break
from project.ocr_reader.core.paths import ASSETS, OUTPUT, REPO
from project.ocr_reader.labeling.linebreak_auto import (
    _fold,
    read_distance,
    transfer_breaks,
)

OUT = OUTPUT / "linebreak"
FILL = OUT / "whole_fill.jsonl"
READER_BREAKS = ASSETS / "m109_breaks_reader.tsv"
FAR = 0.3
"""A read this far from the label (``read_distance``) places its breaks by a loose
alignment: the row is not filled."""
DOT_RUN = re.compile(r"[.．・･…‥]+")
MARKS = set("…!?ー―─~-‼⁉")


def struct(t: str) -> tuple[str, ...]:
    """The lines of ``t`` blind to spaces and dot spelling (NFKC, a dot run → ``…``)."""
    lines = (
        re.sub(r"\s", "", DOT_RUN.sub("…", unicodedata.normalize("NFKC", ln)))
        for ln in t.split("\n")
    )
    return tuple(ln for ln in lines if ln)


def cuts(t: str) -> set[int]:
    """Where the lines of ``t`` start, as indices into ``"".join(struct(t))``."""
    out, i = set(), 0
    for ln in struct(t)[:-1]:
        i += len(ln)
        out.add(i)
    return out


def orphan_lines(lines: list[str], label: str) -> str:
    """``label`` cut by ``linebreak_auto``'s column reads, with a line of its own for each
    label run no column read covers that lies between two columns or at either end: the
    text of a column the projection dropped."""
    flat = label.replace("\n", "")
    lines = [ln.replace("\n", "").replace("…", "...").replace("‥", "..") for ln in lines]
    P = "".join(lines)
    seg = [i for i, ln in enumerate(lines) for _ in ln]
    n, m = len(P), len(flat)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0], D[0, :] = np.arange(n + 1), np.arange(m + 1)
    pf, lf = [_fold(c) for c in P], [_fold(c) for c in flat]
    for x in range(1, n + 1):
        for y in range(1, m + 1):
            D[x, y] = min(
                D[x - 1, y] + 1,
                D[x, y - 1] + 1,
                D[x - 1, y - 1] + (pf[x - 1] != lf[y - 1]),
            )
    own: list[int | None] = [None] * m  # label index → the column whose read covers it
    x, y = n, m
    while x > 0 and y > 0:
        if pf[x - 1] == lf[y - 1] and D[x, y] == D[x - 1, y - 1]:
            own[y - 1] = seg[x - 1]
            x, y = x - 1, y - 1
        elif D[x, y] == D[x, y - 1] + 1:
            y -= 1
        elif D[x, y] == D[x - 1, y - 1] + 1:
            own[y - 1] = seg[x - 1]
            x, y = x - 1, y - 1
        else:
            x -= 1
    at, prev, i = set(), None, 0
    while i < m:
        if own[i] is not None:
            if prev is not None and own[i] != prev:
                at.add(i)
            prev = own[i]
            i += 1
            continue
        j = i
        while j < m and own[j] is None:
            j += 1
        left = own[i - 1] if i else None
        right = own[j] if j < m else None
        if not (left is not None and left == right) and flat[i:j].strip():
            at |= {k for k in (i, j) if 0 < k < m}
        i = j
    parts, j = [], 0
    for k in sorted(at) + [m]:
        parts.append(flat[j:k].strip())
        j = k
    return "\n".join(p for p in parts if p)


def marks_line_missing(out: str, others: list[str]) -> bool:
    """One of ``others`` (the ink proposal, :func:`orphan_lines`) starts a line of marks
    only where ``out`` has no break: a mark column the reader may have joined to the line
    before it."""
    at, key = cuts(out), "".join(struct(out))
    for t in others:
        st = struct(t)
        if "".join(st) != key:
            continue
        i = 0
        for ln in st:
            if i and i not in at and set(ln) <= MARKS:
                return True
            i += len(ln)
    return False


def state(outs: list[str], ink: dict, dist: float) -> str:
    """How far the first reader's breaks (``outs[0]``) are trusted, first match:

    * ``split``: the readers' line structures differ;
    * ``marks``: :func:`marks_line_missing` against the ink proposal and its orphan lines;
    * ``segs``: fewer lines than the projection found columns;
    * ``far``: a read at ``FAR`` or over from the label;
    * ``pass``: none of them.

    Wrong among the reviewed mains that pass, the crops of every disagreement read
    (2026-11-27): 1 of 419 the user reviewed, at most 6 of 932 applied from agents."""
    if len({struct(o) for o in outs}) > 1:
        return "split"
    others = [ink["out"], orphan_lines(ink["lines"], ink["raw"])]
    if marks_line_missing(outs[0], others):
        return "marks"
    if len(struct(outs[0])) < ink["n_segs"]:
        return "segs"
    return "far" if dist >= FAR else "pass"


def waiting_rows(mainsub: Path, props: dict) -> list[dict]:
    rows = []
    for line in open(mainsub, encoding="utf-8"):
        x = json.loads(line)
        if k := waiting_break(x, props):
            rows.append(dict(x, key=k))
    return rows


def read(a):
    import cv2

    from project.ocr_reader.core.readers import Vl16Reader

    d = m109.derived_root()
    props = break_proposals(d)
    rows = [
        dict(id=x["id"], key=x["key"], raw=props[x["key"]]["raw"], path=x["path"])
        for x in waiting_rows(a.mainsub, props)
    ]
    crops = [cv2.imread(str(d / r["path"])) for r in rows]
    print(f"{len(rows)} crops", flush=True)
    reads = Vl16Reader(a.ckpt, "cuda", task="OCR:").read(
        crops, None, a.bs, prefetch=2, progress=True
    )
    with open(OUT / f"whole_{a.name}.jsonl", "w", encoding="utf-8") as f:
        for r, p in zip(rows, reads):
            f.write(json.dumps(dict(r, read=p), ensure_ascii=False) + "\n")
    n_lf = sum("\n" in p for p in reads)
    print(f"wrote {OUT / f'whole_{a.name}.jsonl'}: {n_lf} reads with a line break")


def fill(a):
    import pandas as pd

    d = m109.derived_root()
    props = break_proposals(d)
    reads = [
        {r["id"]: r["read"] for r in map(json.loads, open(OUT / f"whole_{n}.jsonl"))}
        for n in a.names
    ]
    rev = {}
    if (p := ASSETS / "m109_mainsub.tsv").exists():
        t = pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False, quoting=3)
        rev = {r.id: (r.status, r.main.replace("\\n", "\n")) for r in t.itertuples()}
    rows = []
    for x in waiting_rows(a.mainsub, props):
        if any(x["id"] not in r for r in reads):
            continue
        ink = props[x["key"]]
        rd = [r[x["id"]] for r in reads]
        outs = [transfer_breaks(p, ink["raw"]) for p in rd]
        dist = max(read_distance(p, ink["raw"]) for p in rd)
        rows.append(
            dict(
                id=x["id"],
                source=x["source"],
                key=x["key"],
                out=outs[0],
                main=transfer_breaks(rd[0], x["main"]),
                state=state(outs, ink, dist),
                dist=round(dist, 3),
                reads=rd,
            )
        )
    with open(FILL, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    new = [r for r in rows if r["id"] not in rev]
    print(f"wrote {FILL}: {len(rows)} rows, {len(new)} with no review")
    print("no review:", dict(Counter(r["state"] for r in new)))
    # the reviewed mains that hold the label's characters, per state
    for st in ("pass", "marks", "segs", "far", "split"):
        sel = [
            r
            for r in rows
            if r["state"] == st
            and r["id"] in rev
            and rev[r["id"]][0] != "drop"
            and "".join(struct(rev[r["id"]][1])) == "".join(struct(r["out"]))
        ]
        same = sum(struct(rev[r["id"]][1]) == struct(r["out"]) for r in sel)
        print(f"reviewed, {st}: {same} of {len(sel)} with the review's lines")
    if not a.apply:
        return
    keep = [r for r in new if r["state"] == "pass"]
    pd.DataFrame(
        dict(
            source=[r["source"] for r in keep],
            id=[r["id"] for r in keep],
            main=[r["main"].replace("\n", "\\n") for r in keep],
        )
    ).to_csv(READER_BREAKS, sep="\t", index=False, quoting=3)
    print(f"wrote {READER_BREAKS}: {len(keep)} mains")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["read", "fill"])
    ap.add_argument("--ckpt", help="read: the reader's checkpoint")
    ap.add_argument("--name", help="read: whole_<name>.jsonl")
    ap.add_argument(
        "--names",
        nargs="+",
        default=["v7", "1548"],
        help="fill: the reads; the first one's breaks are taken",
    )
    ap.add_argument(
        "--apply", action="store_true", help="fill: write m109_breaks_reader.tsv"
    )
    ap.add_argument(
        "--mainsub", type=Path, default=REPO / "output/ocr/mainsub/m109_mainsub.jsonl"
    )
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    {"read": read, "fill": fill}[a.cmd](a)


if __name__ == "__main__":
    main()
