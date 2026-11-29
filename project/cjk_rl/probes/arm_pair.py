#!/usr/bin/env python
"""Arm pair — two ``s1.py`` runs read against each other on the pages they share (CPU).

Reads ``output/cjk_rl/g1/<run>/records.json`` of two runs whose ``[read]`` tables and
start rows are the same, so a (string, scene, seed) is one page in both. Two pairs:

- ``end``: each run's last arm. The arms' tables (``s1.string_table``), and per length
  bin the positions hit of run A minus run B, a string its mean over its pages, as the
  mean and standard error over strings with the count of strings over, under and level.
- ``start``: the two runs' ``start`` arms, the same rows rendered and read twice. Its
  gap is the read's repeat, the size a gap of the ``end`` pair is seen beside.

The kana alone: ``solo`` by arm and the kana that differ in the ``end`` pair.

Writes ``results/<ts>-arm_pair-<a>-<b>/`` (``result.json``, ``pair.md`` and ``sheets/``:
blind sheets of the two end arms, a val string a file, ``key.json`` the draw).

    .venv/bin/python project/cjk_rl/probes/arm_pair.py --a lbank_1129_1040 --b lctrl_1129_1040
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

LINE = Path(__file__).resolve().parents[1]  # project/cjk_rl
sys.path.insert(0, str(LINE / "src"))

import s1  # noqa: E402  (puts probes/ on the path)
from s1 import g1  # noqa: E402


def share(r: dict) -> float:
    """A page's positions hit over the positions asked, as ``s1.string_table`` counts."""
    ak = s1.keys(r["key"])
    bs = [s1.keys(x) for x in r["raw"]]
    if not bs:
        return 0.0
    bk = max(bs, key=lambda x: len(s1.align(ak, x)) / max(len(ak), len(x)))
    return len(s1.align(ak, bk)) / len(ak)


def paired(xa: list, xb: list) -> dict:
    """Per bin: A minus B over strings (a string's mean over its pages)."""
    at = {(r["key"], r["scene"], r["seed"]): share(r) for r in xb}
    by: dict = {}
    for r in xa:
        by.setdefault(r["key"], []).append(
            share(r) - at[(r["key"], r["scene"], r["seed"])]
        )
    out = {}
    for b in [f"{lo}-{hi}" for lo, hi in s1.BINS] + ["all"]:
        ds = [
            sum(v) / len(v)
            for k, v in by.items()
            if b in ("all", s1.bin_of(len(s1.units(k))))
        ]
        if not ds:
            continue
        m = sum(ds) / len(ds)
        var = sum((d - m) ** 2 for d in ds) / max(len(ds) - 1, 1)
        out[b] = {
            "strings": len(ds),
            "mean": round(m, 4),
            "se": round((var / len(ds)) ** 0.5, 4),
            "over": sum(d > 0 for d in ds),
            "under": sum(d < 0 for d in ds),
            "level": sum(d == 0 for d in ds),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True, help="a run under output/cjk_rl/g1/")
    ap.add_argument("--b", required=True)
    a = ap.parse_args()

    recs, last, cfgs = {}, {}, {}
    for run in (a.a, a.b):
        recs[run] = json.loads((g1.ROOT / run / "records.json").read_text("utf-8"))
        last[run] = list(dict.fromkeys(r["arm"] for r in recs[run]))[-1]
        cfgs[run] = tomllib.loads((LINE / "configs" / f"{run}.toml").read_text("utf-8"))
    assert cfgs[a.a]["read"] == cfgs[a.b]["read"], "the runs read other pages"
    assert cfgs[a.a]["read_scenes"] == cfgs[a.b]["read_scenes"]

    def of(run: str, arm: str, cls: tuple) -> list:
        return [r for r in recs[run] if r["arm"] == arm and r["cls"] in cls]

    out: dict = {"runs": {r: last[r] for r in recs}, "tables": {}, "pairs": {}}
    lines = [f"# {a.a} ({last[a.a]}) against {a.b} ({last[a.b]})", ""]
    for run in recs:
        for arm in ("start", last[run]):
            t = s1.string_table(of(run, arm, ("val", "seen")))
            kn = of(run, arm, g1.CLASSES)
            t["kana"] = {"pages": len(kn), "solo": sum(r["solo"] for r in kn)}
            out["tables"][f"{run}/{arm}"] = t
            lines.append(f"## {run} {arm}")
            lines += [f"- {k}: {v}" for k, v in t.items()] + [""]
    for name, arm_of in (("end", last), ("start", dict.fromkeys(recs, "start"))):
        p = paired(of(a.a, arm_of[a.a], ("val",)), of(a.b, arm_of[a.b], ("val",)))
        out["pairs"][name] = p
        lines.append(f"## {name}: {a.a} minus {a.b}, val positions hit over strings")
        lines += [f"- {k}: {v}" for k, v in p.items()] + [""]
    kn: dict = {}
    for run in recs:
        for r in of(run, last[run], g1.CLASSES):
            kn.setdefault(r["key"], dict.fromkeys(recs, 0))[run] += r["solo"]
    diff = {k: v for k, v in kn.items() if v[a.a] != v[a.b]}
    out["kana_differ"] = diff
    lines.append(f"## kana alone that differ at the end ({len(diff)} of {len(kn)})")
    lines += [f"- {k}: {v}" for k, v in diff.items()]
    print("\n".join(lines))

    from bench._common import make_run_dir, write_result

    run_dir = make_run_dir(
        "cjk_rl", label=f"arm_pair-{a.a}-{a.b}", root=LINE / "results"
    )
    both = [r | {"arm": run} for run in recs for r in of(run, last[run], ("val",))]
    g1.sheets(
        both,
        [a.a, a.b],
        cfgs[a.a]["read_scenes"],
        run_dir / "sheets",
        cfgs[a.a]["shuffle_seed"],
    )
    (run_dir / "pair.md").write_text("\n".join(lines) + "\n", "utf-8")
    write_result(
        run_dir,
        script="project/cjk_rl/probes/arm_pair.py",
        args=vars(a),
        label=f"{a.a}-{a.b}",
        metrics=out,
    )
    print(f"→ {run_dir}")


if __name__ == "__main__":
    main()
