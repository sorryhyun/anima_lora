#!/usr/bin/env python3
"""Apply a ``review_page.py`` export (TSV: source, id, status, orig, new; ``\\n`` /
``\\t`` / ``\\\\`` escaped) to the label manifests: ``edit`` replaces the text, ``drop``
removes the row, ``ok`` (or an empty status: a row with only an SFX mark) changes nothing.
The optional ``sfx`` column (the page's SFX checkbox) goes to ``assets/sfx_marks.tsv``, the
optional ``sub`` column (the page's ``+ sub`` box, the ``OCR2:`` text of the same crop; ``-`` =
removed) to ``assets/sub_labels.tsv``. Edited text is stored through
``textnorm.collapse_keep_lines`` (no spaces at a line's edges, no blank lines). A row whose current text no longer equals ``orig``
is skipped and reported.

    python project/ocr_reader/labeling/apply_review.py <review.tsv> [--dry_run]

Manifests per source: gelnote_ko / gelnote_zh → ``manifest_pseudo_gelnote_{ko,zh}`` +
``manifest_sfxp_kozh``;
swaprelax_v5 → ``manifest_pseudo_swaprelax_v5`` + ``manifest_sfxp_kozh``;
hito_v4_ja / hito_v4_ko → ``manifest_pseudo_hito_v4``;
furigana → ``manifest_sfxp_speech``. Each manifest is copied to
``<name>.pre_review.parquet`` once, before its first change.

mainsub_det (``--mainsub``) → ``assets/m109_labels.tsv`` (``write_m109``).

anima_lowconf (``anima_lowconf.py``'s v7 reads of the Anima training set) →
``assets/anima_mainsub.tsv`` (source, id, status, main, sub; ``\\n`` escaped), one row per
crop, replaced whole on each export: ``ok`` / ``edit`` (or a sub typed without either) →
status ``ok`` with the main box (``orig`` for ``ok``) and the sub (the exported one, ``-`` =
none); ``drop`` → status ``drop``.

reader_split (cjk_rl's kana crops the two readers split on) → ``assets/reader_split_mainsub.tsv``,
the same columns and rules.

doujin_sfx → ``assets/sfx_labels_sincos_597.tsv`` (the doujin gate's labels, by ``row``):
``edit`` writes ``text_hand`` (a line break as a space), ``edit`` / ``ok`` set ``status`` to ``checked``, ``drop`` sets
it to ``unchecked`` (``eval_sfx.py`` skips those rows; the row stays in the file).

k3_ko / k3_zh → ``assets/k3_gelnote.tsv`` (the KO / ZH gate, by ``id``): ``edit`` writes
``text`` with its line breaks (the field is quoted; ``eval_k3``'s exact and spaced keys fold
them), ``edit`` / ``ok`` set ``status`` to ``checked``, ``drop`` sets it to ``skip``
(``eval_k3.py`` skips those rows).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from project.ocr_reader.core import m109_labels
from project.ocr_reader.core import manga109 as m109
from project.ocr_reader.core.paths import ASSETS
from project.ocr_reader.core.textnorm import collapse_keep_lines

TARGETS = {
    "gelnote_ko": ["pseudo_gelnote_ko", "sfxp_kozh"],
    "swaprelax_v5": ["pseudo_swaprelax_v5", "sfxp_kozh"],
    "gelnote_zh": ["pseudo_gelnote_zh", "sfxp_kozh"],
    "hito_v4_ja": ["pseudo_hito_v4"],
    "hito_v4_ko": ["pseudo_hito_v4"],
    "furigana": ["sfxp_speech"],
}
DOUJIN = ASSETS / "sfx_labels_sincos_597.tsv"
K3 = ASSETS / "k3_gelnote.tsv"
GATES = {"doujin_sfx", "k3_ko", "k3_zh"}
MAINSUB = {"mainsub_det"}
# edits the browser's saved state keeps exporting after the row was fixed off the page
IGNORE = {"3261138_279400", "Nekodama_007_0004b534"}
ANIMA = {"anima_lowconf"}


def unescape(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s):
            out.append({"n": "\n", "t": "\t", "\\": "\\"}.get(s[i + 1], s[i : i + 2]))
            i += 2
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("tsv", type=Path)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    rv = pd.read_csv(a.tsv, sep="\t", dtype=str, keep_default_na=False, quoting=3)
    if (ign := rv.id.isin(IGNORE)).any():
        print(f"[apply] ignored {int(ign.sum())} stale browser edits {sorted(rv.id[ign])}")
        rv = rv[~ign]
    rv["orig"] = rv.orig.map(unescape)
    # an edit is stored as training reads it
    rv["new"] = rv.new.map(unescape).map(collapse_keep_lines)
    d = m109.derived_root()
    if (rv.source == "doujin_sfx").any():
        apply_doujin(rv[rv.source == "doujin_sfx"], a.dry_run)
    if rv.source.isin(["k3_ko", "k3_zh"]).any():
        apply_k3(rv[rv.source.isin(["k3_ko", "k3_zh"])], a.dry_run)
    if rv.source.isin(MAINSUB).any():
        write_m109(rv[rv.source.isin(MAINSUB)], a.dry_run)
        rv = rv[~rv.source.isin(MAINSUB)]
    if rv.source.isin(ANIMA).any():
        write_mainsub(
            rv[rv.source.isin(ANIMA)], a.dry_run, ASSETS / "anima_mainsub.tsv"
        )
        rv = rv[~rv.source.isin(ANIMA)]
    if (rv.source == "reader_split").any():
        write_mainsub(
            rv[rv.source == "reader_split"],
            a.dry_run,
            ASSETS / "reader_split_mainsub.tsv",
        )
        rv = rv[rv.source != "reader_split"]
    for name in sorted(
        {m for s in rv.source.unique() if s not in GATES for m in TARGETS[s]}
    ):
        path = d / f"manifest_{name}.parquet"
        df = pd.read_parquet(path)
        srcs = [s for s in rv.source.unique() if name in TARGETS.get(s, ())]
        sub = rv[rv.source.isin(srcs) & rv.status.isin(["edit", "drop"])]
        if name == "sfxp_kozh":
            key = df.source.astype(str) + ":" + df.id.astype(str)
        elif name == "sfxp_speech":  # the review id is <book>_<page:03d>_<text id>
            key = [
                f"{b}_{int(p):03d}_{t}" if s in ("sfxp_speech", "m109_lines") else None
                for b, p, t, s in zip(df.book, df.page, df.id, df.source)
            ]
        else:
            key = df.id.astype(str)
        pos = {k: i for i, k in enumerate(key) if k is not None}
        edited, dropped, stale = 0, [], []
        for r in sub.itertuples():
            k = f"{r.source}:{r.id}" if name == "sfxp_kozh" else r.id
            i = pos.get(k)
            cur = None if i is None else df.text.iat[i]
            if cur is None or cur != r.orig:
                stale.append(r.id)
                continue
            if r.status == "drop":
                dropped.append(df.index[i])
                continue
            new = r.new
            if new != cur:
                df.iat[i, df.columns.get_loc("text")] = new
                edited += 1
        df = df.drop(index=dropped)
        print(
            f"[{name}] edit {edited}, drop {len(dropped)}, stale {len(stale)} {stale[:5]}"
        )
        if a.dry_run or not (edited or dropped):
            continue
        bak = path.with_suffix(".pre_review.parquet")
        if not bak.exists():
            shutil.copy2(path, bak)
        df.to_parquet(path, index=False)
    if "sfx" in rv.columns:
        write_marks(rv, a.dry_run)
    if "sub" in rv.columns:
        write_subs(rv, a.dry_run)


def apply_k3(rv: pd.DataFrame, dry_run: bool) -> None:
    """``k3_ko`` / ``k3_zh`` rows → the K3 gate's label TSV (see the module docstring)."""
    df = pd.read_csv(K3, sep="\t", dtype=str, keep_default_na=False)
    pos = {r: i for i, r in enumerate(df.id)}
    edited, checked, dropped, stale = 0, 0, 0, []
    for r in rv[rv.status.isin(["ok", "edit", "drop"])].itertuples():
        i = pos.get(r.id)
        if i is None or df.text.iat[i] != r.orig:
            stale.append(r.id)
            continue
        st = "skip" if r.status == "drop" else "checked"
        if r.status == "edit" and r.new != r.orig:
            df.iat[i, df.columns.get_loc("text")] = r.new
            edited += 1
        if df.status.iat[i] != st:
            df.iat[i, df.columns.get_loc("status")] = st
            dropped += st == "skip"
            checked += st == "checked"
    print(
        f"[k3] edit {edited}, → checked {checked}, → skip {dropped}, "
        f"stale {len(stale)} {stale[:5]}"
    )
    if dry_run or not (edited or checked or dropped):
        return
    df.to_csv(K3, sep="\t", index=False)


def apply_doujin(rv: pd.DataFrame, dry_run: bool) -> None:
    """``doujin_sfx`` rows → the doujin gate's label TSV (see the module docstring)."""
    df = pd.read_csv(DOUJIN, sep="\t", dtype=str, keep_default_na=False)
    pos = {int(r): i for i, r in enumerate(df.row)}
    edited, checked, dropped, stale = 0, 0, 0, []
    for r in rv[rv.status.isin(["ok", "edit", "drop"])].itertuples():
        i = pos.get(int(r.id))
        if i is None or df.text_hand.iat[i] != r.orig:
            stale.append(r.id)
            continue
        st = "unchecked" if r.status == "drop" else "checked"
        # the gate file keeps one row per line: a break is stored as a space (the
        # file's block separator; eval_sfx's exact is whitespace-blind)
        new = r.new.replace("\n", " ")
        if r.status == "edit" and new != r.orig:
            df.iat[i, df.columns.get_loc("text_hand")] = new
            edited += 1
        if df.status.iat[i] != st:
            df.iat[i, df.columns.get_loc("status")] = st
            dropped += st == "unchecked"
            checked += st == "checked"
    print(
        f"[doujin_sfx] edit {edited}, → checked {checked}, → unchecked {dropped}, "
        f"stale {len(stale)} {stale[:5]}"
    )
    if dry_run or not (edited or checked or dropped):
        return
    df.to_csv(DOUJIN, sep="\t", index=False, lineterminator="\r\n")  # the file is CRLF


def write_marks(rv: pd.DataFrame, dry_run: bool) -> None:
    """The page's SFX checkboxes → ``assets/sfx_marks.tsv`` (source, id, text). The
    export carries the changed rows only: ``sfx`` 1 sets the row's mark (its text as
    exported), 0 removes it, empty leaves the file alone. Training does not read the
    file."""
    path = ASSETS / "sfx_marks.tsv"
    old = (
        pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=3)
        if path.exists()
        else pd.DataFrame(columns=["source", "id", "text"])
    )
    key = lambda df: df.source + ":" + df.id  # noqa: E731
    touched = rv[rv.sfx.isin(["0", "1"])]
    new = touched[touched.sfx == "1"].assign(
        text=lambda x: x.new.where(x.status == "edit", x.orig).str.replace("\n", "\\n")
    )[["source", "id", "text"]]
    out = pd.concat([old[~key(old).isin(set(key(touched)))], new], ignore_index=True)
    print(
        f"[sfx_marks] set {len(new)}, removed {int((touched.sfx == '0').sum())}; "
        f"file {len(old)} → {len(out)} rows"
    )
    if not dry_run:
        out.to_csv(path, sep="\t", index=False, quoting=3)


def write_m109(rv: pd.DataFrame, dry_run: bool) -> None:
    """The ``mainsub_det`` rows → ``assets/m109_labels.tsv`` (``core.m109_labels``): ``ok`` /
    edit (or a sub typed without either) → ``reviewed`` with the main box (``orig`` for
    ``ok``) and the sub (the exported one, ``-`` = none); ``drop`` → ``drop``."""
    lab = m109_labels.read()
    pos = {(s, i): k for k, (s, i) in enumerate(zip(lab.source, lab.id))}
    sub_col = rv["sub"] if "sub" in rv.columns else pd.Series("", index=rv.index)
    n, missing = 0, []
    for r, b in zip(rv.itertuples(), sub_col):
        if not r.status and b == "":
            continue
        k = pos.get((r.source, r.id))
        if k is None:
            missing.append(r.id)
            continue
        if r.status == "drop":
            new = dict(status="drop", main_out="drop", sub_kind="")
        else:
            sub = "" if b in ("", "-") else collapse_keep_lines(unescape(b))
            main = r.new if r.status == "edit" else r.orig
            new = m109_labels.reviewed(lab.split.iat[k], main, sub)
        for c, v in new.items():
            lab.iat[k, lab.columns.get_loc(c)] = v
        n += 1
    print(
        f"[m109_labels] {n} rows applied, {len(missing)} not in the file {missing[:5]}; "
        f"reviewed {int((lab.status == 'reviewed').sum())}, drop {int((lab.status == 'drop').sum())}"
    )
    if not dry_run:
        m109_labels.write(lab)


def write_mainsub(rv: pd.DataFrame, dry_run: bool, path: Path) -> None:
    """The main / sub rows → ``path`` (see the module docstring); rows the export leaves
    out stay."""
    cols = ["source", "id", "status", "main", "sub"]
    old = (
        pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=3)
        if path.exists()
        else pd.DataFrame(columns=cols)
    )
    sub_col = rv["sub"] if "sub" in rv.columns else pd.Series("", index=rv.index)
    rv = rv.assign(sub=sub_col)[(rv.status != "") | (sub_col != "")]
    esc = lambda t: t.replace("\n", "\\n")  # noqa: E731
    new = pd.DataFrame(
        dict(
            source=rv.source,
            id=rv.id,
            status=["drop" if s == "drop" else "ok" for s in rv.status],
            main=[
                "" if s == "drop" else esc(n if s == "edit" else o)
                for s, n, o in zip(rv.status, rv.new, rv.orig)
            ],
            sub=[
                ""
                if s == "drop" or b in ("", "-")
                else esc(collapse_keep_lines(unescape(b)))
                for s, b in zip(rv.status, rv["sub"])
            ],
        )
    )
    key = lambda df: df.source + ":" + df.id  # noqa: E731
    out = pd.concat([old[~key(old).isin(set(key(new)))], new], ignore_index=True)
    n_sub = int((new["sub"] != "").sum())
    print(
        f"[{path.stem}] {len(new)} rows (drop {int((new.status == 'drop').sum())}, "
        f"with sub {n_sub}, empty main {int(((new.main == '') & (new.status == 'ok')).sum())}); "
        f"file {len(old)} → {len(out)} rows"
    )
    if not dry_run:
        out.to_csv(path, sep="\t", index=False, quoting=3)


def write_subs(rv: pd.DataFrame, dry_run: bool) -> None:
    """The page's sub boxes → ``assets/sub_labels.tsv`` (source, id, text, sub; ``\\n``
    escaped): the ``OCR2:`` label of the row's crop, one item per line in reading order.
    A row exported with ``-`` loses its sub; rows the export leaves out stay."""
    path = ASSETS / "sub_labels.tsv"
    old = (
        pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=3)
        if path.exists()
        else pd.DataFrame(columns=["source", "id", "text", "sub"])
    )
    touched = rv[rv["sub"] != ""].assign(sub=lambda x: x["sub"].map(unescape))
    key = lambda df: df.source + ":" + df.id  # noqa: E731
    keep = old[~key(old).isin(set(key(touched)))]
    new = touched[touched["sub"] != "-"].assign(
        text=lambda x: x.new.where(x.status == "edit", x.orig).str.replace("\n", "\\n"),
        sub=lambda x: x["sub"].map(collapse_keep_lines).str.replace("\n", "\\n"),
    )[["source", "id", "text", "sub"]]
    out = pd.concat([keep, new], ignore_index=True)
    print(
        f"[sub_labels] {len(new)} set, {len(touched) - len(new)} removed; "
        f"file {len(old)} → {len(out)} rows"
    )
    if not dry_run:
        out.to_csv(path, sep="\t", index=False, quoting=3)


if __name__ == "__main__":
    main()
