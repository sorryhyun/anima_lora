#!/usr/bin/env python3
"""A reader over the review page's label rows, as trained (the manifest crops), with its
confidence: the KO ``OCR:`` crops of ``manifest_sfxp_kozh.parquet`` (gelnote_ko,
swaprelax_v5) and the hito v4 self-labels (``manifest_pseudo_hito_v4.parquet``, as
``hito_v4_ja`` / ``hito_v4_ko``), and with ``--sources mainsub_det`` the Manga109 det crops
of ``m109_mainsub.py`` (``--mainsub``; the label is the proposed main). The output is the review page's ``--flags`` file
(``review_page.py``: the read line, and the ``lowest logprob`` sort on ``conf``); ``edge`` is
the label text outside the read (``'<head>|<tail>'``) when the read sits inside the label.

The reader is anime_tools' default (v8_preview; ``--version v7`` for the opt-in v7);
``--adapter_dir output/ocr/<run>/best`` reads with a local run.
Each crop is read under ``OCR:``; anime_tools' ``guard`` is the reject test only, and the
stored read is the raw decode in the training-target form (``textnorm.training_target``:
``……`` and ``♥`` kept as the reader wrote them; ``guard``'s ``normalize_read`` folds every dot
run to ``…`` and every heart to ``♡``). ``why`` says what the guard made of the decode:
``""`` (kept), ``length`` (longer than ``length_cap`` for the crop: the read is kept, the
cap's 16 px glyph is larger than much of the KO lettering), ``runaway`` / ``empty`` (``read
= ""``, ``conf = NaN``). ``--fill <reads.parquet>`` re-reads only an earlier file's empty
rows; with ``--refold``, its rows whose read holds ``…`` or ``♡`` (the reads stored before the
raw form was kept). ``--procs N`` runs N readers on the card at once (one daemon job: N shard processes,
every N-th crop each, merged into ``--out``); one reader leaves the card half idle.

    ANIMA_MANGA109S_ROOT=... make daemon-run ARGS="--stall-timeout 600 \\
        project/ocr_reader/labeling/ko_read.py --out <reads.parquet> \\
        [--adapter_dir output/ocr/<run>/best] [--fill <reads.parquet> [--refold]] [--procs 2]"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import pandas as pd

from library.env import resolve_under_home
from project.ocr_reader.core import manga109 as m109
from project.ocr_reader.core.textnorm import training_target

KOZH = ("gelnote_ko", "swaprelax_v5")
HITO = ("hito_v4_ja", "hito_v4_ko")
MAINSUB = ("mainsub_det",)
CHUNK = 2048  # crops held in memory at once


def rows(d: Path, sources: list[str], mainsub: Path) -> pd.DataFrame:
    kz = pd.read_parquet(d / "manifest_sfxp_kozh.parquet")
    parts = [kz[kz.source.isin(sources)]]
    if any(s in HITO for s in sources):
        h = pd.read_parquet(d / "manifest_pseudo_hito_v4.parquet")
        h = h.assign(source="hito_v4_" + h.id.str.rsplit("_", n=1).str[1])
        parts.append(h[h.source.isin(sources)])
    if any(s in MAINSUB for s in sources):
        ms = [json.loads(line) for line in open(mainsub, encoding="utf-8")]
        parts.append(
            pd.DataFrame(
                [
                    dict(source=x["source"], id=x["id"], text=x["main"], path=x["path"])
                    for x in ms
                    if x["source"] in sources
                ]
            )
        )
    cols = ["source", "id", "text", "path"]
    return pd.concat([p[cols] for p in parts], ignore_index=True)


def edge(label: str, read: str) -> str | None:
    """Label text outside the read (``'<head>|<tail>'``) when the read sits inside it."""
    b, r = "".join(label.split()), "".join(read.split())
    if len(r) < 2 or b == r or (i := b.find(r)) < 0:
        return None
    return f"{b[:i]}|{b[i + len(r) :]}"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sources", nargs="+", default=[*KOZH, *HITO])
    ap.add_argument(
        "--mainsub",
        type=Path,
        default=Path("output/ocr/mainsub/m109_mainsub.jsonl"),
        help="m109_mainsub.py's rows (for --sources mainsub_det)",
    )
    ap.add_argument("--procs", type=int, default=1, help="readers run at once")
    ap.add_argument("--shard", help=argparse.SUPPRESS)  # "k/n": --procs' children
    ap.add_argument(
        "--adapter_dir",
        type=Path,
        help="a run's checkpoint dir (adapter + lm.safetensors); default: the catalog row",
    )
    ap.add_argument(
        "--version",
        help="OcrReader version (anime_tools READER_VERSIONS; default: its DEFAULT_VERSION)",
    )
    ap.add_argument(
        "--name",
        help="reader name shown on the review page (default: the run dir's name, else --version)",
    )
    ap.add_argument(
        "--fill",
        type=Path,
        help="an earlier reads file: re-read only its empty rows",
    )
    ap.add_argument(
        "--refold",
        action="store_true",
        help="with --fill: re-read its rows whose read holds … or ♡ instead",
    )
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from anime_tools.ocr.reader import DEFAULT_VERSION

    a.version = a.version or DEFAULT_VERSION
    name = a.name or (a.adapter_dir.parent.name if a.adapter_dir else a.version)
    d = m109.derived_root()
    a.out = resolve_under_home(a.out)
    if a.fill:
        df = pd.read_parquet(resolve_under_home(a.fill))
        for c, v in (("task", "OCR:"), ("why", "")):
            if c not in df:
                df[c] = [v if r else "" for r in df.read.fillna("")]
        r = df.read.fillna("")
        todo = df.index[r.str.contains("[…♡]") if a.refold else r == ""]
    else:
        df = rows(d, a.sources, resolve_under_home(a.mainsub))
        df["read"], df["conf"], df["task"], df["why"] = "", float("nan"), "", ""
        todo = df.index
    if a.procs > 1:
        return run_shards(a, df, todo, name)
    if a.shard:
        k, n = map(int, a.shard.split("/"))
        todo = todo[k::n]
    print(
        f"[read] {len(todo)} of {len(df)} crops "
        f"{df.loc[todo].source.value_counts().to_dict()}",
        flush=True,
    )
    from anime_tools.ocr.reader import (
        PROMPT,
        OcrReader,
        guard,
        is_runaway,
        normalize_read,
    )

    reader = OcrReader.load(
        device=a.device, batch_size=a.bs, adapter_dir=a.adapter_dir, version=a.version
    )

    def read(idx):
        t_all = time.time()
        for j in range(0, len(idx), CHUNK):
            part = idx[j : j + CHUNK]
            crops = [cv2.imread(str(d / p)) for p in df.loc[part, "path"]]
            t0 = time.time()
            raws = reader.read_raw_scored(crops)
            done = j + len(part)
            print(
                f"[read] {done}/{len(idx)} · {len(part) / (time.time() - t0):.1f} crops/s"
                f" · {done / (time.time() - t_all):.1f} overall",
                flush=True,
            )
            for i, (raw, conf), c in zip(part, raws, crops, strict=True):
                yield i, raw, conf, (int(c.shape[1]), int(c.shape[0]))

    for i, raw, conf, (w, h) in read(todo):
        text, norm = guard(raw, w, h), normalize_read(raw)
        why = (
            ""
            if text
            else "empty"
            if not norm
            else "runaway"
            if is_runaway(norm)
            else "length"
        )
        keep = training_target(raw) if text or why == "length" else ""
        df.loc[i, ["read", "conf", "task", "why"]] = [
            keep,
            conf if keep else float("nan"),
            PROMPT if keep else "",
            why,
        ]
    print(f"[read] why: {df.loc[todo].why.value_counts().to_dict()}", flush=True)
    df["edge"] = [edge(t, r or "") for t, r in zip(df.text, df.read.fillna(""))]
    df["reader"] = name
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.shard:
        df = df.loc[todo]
    df.to_parquet(a.out, index=bool(a.shard))
    print(f"[read] → {a.out}", flush=True)


def run_shards(a, df: pd.DataFrame, todo, name: str) -> None:
    """Run ``a.procs`` children of this script on every ``a.procs``-th crop each, then
    merge their rows into ``df`` and write ``a.out``."""
    argv, skip = [], False
    for t in sys.argv[1:]:
        if skip:
            skip = False
        elif t in ("--procs", "--out", "--shard"):
            skip = True
        elif not t.startswith(("--procs=", "--out=", "--shard=")):
            argv.append(t)
    outs = [a.out.with_suffix(f".shard{k}.parquet") for k in range(a.procs)]
    kids = [
        subprocess.Popen(
            [
                sys.executable,
                __file__,
                *argv,
                "--out",
                str(o),
                "--shard",
                f"{k}/{a.procs}",
            ]
        )
        for k, o in enumerate(outs)
    ]
    rcs = [p.wait() for p in kids]
    if any(rcs):
        sys.exit(f"[read] shard exit codes {rcs}")
    for o in outs:
        part = pd.read_parquet(o)
        for c in ("read", "conf", "task", "why", "edge"):
            df.loc[part.index, c] = part[c]
    df["reader"] = name
    print(f"[read] why: {df.loc[todo].why.value_counts().to_dict()}", flush=True)
    df.to_parquet(a.out, index=False)
    for o in outs:
        o.unlink()
    print(f"[read] → {a.out}", flush=True)


if __name__ == "__main__":
    main()
