"""The Manga109 main / sub labels as training reads them: ``assets/m109_labels.tsv``, one
row per detector crop (``manifest_sfxp_det_all``), train and val.

Columns (``\\n`` escaped in ``main`` / ``sub``):

* ``source``, ``id``, ``split``, ``cat``, ``book``, ``page``, ``path``: the crop.
* ``status``: ``reviewed`` (the review page's ``ok`` / edit), ``drop``, ``agent`` (an agent
  label), ``fixed`` (an unreviewed main corrected off the page: a proposal written twice) or
  ``proposal`` (``m109_mainsub.py``'s, with the breaks or reader text no review set). Only
  ``reviewed`` changes how the crop trains; the others train as unreviewed.
* ``main``, ``sub``: the ``OCR:`` / ``OCR2:`` targets.
* ``main_out``: why the crop has no ``OCR:`` row, ``""`` when it has one. ``drop``, ``trim``
  (an unreviewed main that is a box only partly inside) and ``empty`` (an unreviewed empty
  main: the crop shows text) take the ``OCR2:`` row out too; ``wait`` / ``held`` (line
  breaks no one settled) do not.
* ``sub_kind``: the ``OCR2:`` row. ``sub``; ``neg_m109`` (a reviewed empty sub: a negative,
  drawn first); ``neg_sfx`` (an unreviewed crop holding one SFX and nothing else, or an agent's
  empty sub: a negative); ``ruby_out`` (an unreviewed ruby read outside the trained share);
  ``""``: no row.

``apply_review.py`` writes the reviewed rows; ``m109_mainsub.py`` rebuilds the proposals and
:func:`merge` takes them into the unreviewed rows."""

from __future__ import annotations

import re
import zlib

import pandas as pd

from .paths import ASSETS
from .textnorm import training_target

PATH = ASSETS / "m109_labels.tsv"
COLS = [
    "source",
    "id",
    "split",
    "cat",
    "book",
    "page",
    "path",
    "status",
    "main",
    "sub",
    "main_out",
    "sub_kind",
]
KEEP = {"reviewed", "drop", "agent", "fixed"}  # statuses a proposal rebuild leaves alone
# 1 in RUBY_RAW_SHARE train subs headed by an unreviewed ruby read trains, picked by a hash
# of the id (not the run's seed), so the share is the same rows in every run
RUBY_RAW_SHARE = 4
DOT_FREE = re.compile(r"[\s.．・･…‥]")


def chars(t: str) -> str:
    """``t``'s characters under the training target, dots and whitespace aside."""
    return DOT_FREE.sub("", training_target("".join(t.split())))


def read() -> pd.DataFrame:
    df = pd.read_csv(PATH, sep="\t", dtype=str, keep_default_na=False, quoting=3)
    for c in ("main", "sub"):
        df[c] = df[c].str.replace("\\n", "\n", regex=False)
    return df


def write(df: pd.DataFrame) -> None:
    df = df[COLS].copy()
    for c in ("main", "sub"):
        df[c] = df[c].str.replace("\n", "\\n", regex=False)
    df.to_csv(PATH, sep="\t", index=False, quoting=3)


def reviewed(split: str, main: str, sub: str) -> dict:
    """A row the review page set (``ok`` / edit)."""
    neg = "neg_m109" if split == "train" else ""
    return dict(
        status="reviewed",
        main=main,
        sub=sub,
        main_out="",
        sub_kind="sub" if sub.strip() else neg,
    )


def proposal(x: dict) -> dict:
    """An unreviewed ``m109_mainsub.py`` row (``x``) as it trains: ``subp`` is its sub, a
    crop with partly visible text has no ``OCR2:`` row."""
    main, sub, train = x["main"], x["subp"], x["split"] == "train"
    out = dict(status="proposal", main=main, sub=sub, main_out="", sub_kind="")
    if x["trim"]:
        return dict(out, main_out="trim")
    if not main.strip():
        return dict(out, main_out="empty")
    if x["part"]:
        return out
    ruby_out = (
        train
        and bool(x.get("ruby_raw"))
        and bool(sub.strip())
        and zlib.crc32(f"0:{x['id']}".encode()) % RUBY_RAW_SHARE != 0
    )
    sfx_only = (
        bool(x["items"])
        and all(i["k"] == "sfx" for i in x["items"])
        and not sub.strip()
    )
    if ruby_out:
        kind = "ruby_out"
    elif train and sfx_only:
        kind = "neg_sfx"
    else:
        kind = "sub" if sub.strip() else ""
    return dict(out, sub_kind=kind)


def merge(rows: list[dict]) -> pd.DataFrame:
    """Rebuilt ``m109_mainsub.py`` rows into the labels: a row of a :data:`KEEP` status
    stays; an unreviewed one takes the new proposal, keeping its main (its breaks, a
    reader's ``…`` count) and ``wait`` / ``held`` while :func:`chars` is the same."""
    old = {(r.source, r.id): r for r in read().itertuples()} if PATH.exists() else {}
    out = []
    for x in rows:
        base = {c: x[c] for c in ("source", "id", "split", "cat", "book", "page", "path")}
        p = old.get((x["source"], x["id"]))
        if p is not None and p.status in KEEP:
            out.append(dict(p._asdict(), **base))
            continue
        new = proposal(x)
        if p is not None and chars(p.main) == chars(new["main"]):
            new["main"] = p.main
            if p.main_out in ("wait", "held") and not new["main_out"]:
                new["main_out"] = p.main_out
        out.append(dict(base, **new))
    return pd.DataFrame(out, columns=COLS)
