#!/usr/bin/env python
"""Reader stream — how far the reader's loss gradient on a page sits from fp32, on the
bf16 model and on the fp32 stream it was trained on (``gd.Reader``'s ``stream``).

The pages are saved string pages of a ``bank_scenes.py`` run (``source``) that hold a
picked box: ``pages`` of them, drawn with ``page_seed``. On each, the cross-entropy of
the page's string on the reader's crop of the picked box (``gd.Reader.ce``, the tensor
path the loops back through) and its gradient at the crop's pixels, one model through
the arms in this order:

    fp32        every weight and activation fp32, ``sdpa``, TF32 off: the reference
    bf16        the model as ``anime_tools`` loads it, on ``flash_attention_2``
    bf16_again  the same once more: what two backwards of one arm differ by
    fp32_lean   ``vl16_stream.install(lean=True)``, the reader's training form
    fp32_stream ``vl16_stream.install()``, every block linear's output cast up

Per arm against ``fp32``: the gradient's relative distance and cosine a page, the
cross-entropy's distance, and the crop's read (how many read as ``fp32`` reads them,
positions of the string hit); seconds a page and the arm's peak memory.

Config: ``source``, ``pages``, ``page_seed``, ``conf_min``.

    make daemon-run ARGS="--queue --stall-timeout 600 project/cjk_rl/probes/reader_stream.py --config project/cjk_rl/configs/<name>.toml"
"""

from __future__ import annotations

import argparse
import json
import random
import time
import tomllib
from pathlib import Path

import turbo_read as T  # noqa: F401  (src/ on the path)

import gd  # noqa: E402
import s1  # noqa: E402

LINE = Path(__file__).resolve().parents[1]
ARMS = ("fp32", "bf16", "bf16_again", "fp32_lean", "fp32_stream")


def set_arm(rdr, arm: str) -> None:
    """Move the one loaded reader to ``arm``. The weights hold bf16 values in every
    arm (the checkpoint's), so a cast up and back changes none."""
    import torch
    from project.ocr_reader.core import vl16_stream

    model = rdr.ocr.model
    if arm == "fp32":
        model.float()
        model.set_attn_implementation("sdpa")
    elif arm == "bf16":
        model.to(torch.bfloat16)
        model.set_attn_implementation("flash_attention_2")
    elif arm != "bf16_again":
        vl16_stream.install(model, lean=arm == "fp32_lean")
    model.requires_grad_(False)


def quart(xs: list) -> list:
    xs = sorted(xs)
    n = len(xs)
    return [round(xs[n * q // 4 if q < 4 else n - 1], 4) for q in (1, 2, 3)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="its stem names the run")
    ap.add_argument("--smoke", action="store_true", help="8 pages")
    a = ap.parse_args()
    cfg = tomllib.loads(Path(a.config).read_text("utf-8"))
    name = ("smoke_" if a.smoke else "") + Path(a.config).stem

    import torch
    from common.readers import load_bgr

    runs = sorted((LINE / "results").glob(f"*-bank_scenes-{cfg['source']}"))
    assert runs, f"no run of {cfg['source']}"
    recs = [
        r
        for r in json.loads((runs[-1] / "records.json").read_text("utf-8"))
        if r["string"] is not None and r["pick"] is not None
    ]
    random.Random(cfg["page_seed"]).shuffle(recs)
    recs = recs[: 8 if a.smoke else cfg["pages"]]
    rdr = gd.Reader("cuda", attn="sdpa", stream="bf16")  # each arm installs its own
    print(f"{name}: {len(recs)} pages, reader {rdr.ocr.version}", flush=True)

    pages = []
    for r in recs:
        bgr = load_bgr(Path(r["file"]))
        H, W = bgr.shape[:2]
        pages.append((bgr, rdr.rect(r["pick"], W, H)))

    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    got: dict = {}
    for arm in ARMS:
        set_arm(rdr, arm)
        off = arm == "fp32"
        torch.backends.cuda.matmul.allow_tf32 = False if off else tf32[0]
        torch.backends.cudnn.allow_tf32 = False if off else tf32[1]
        torch.cuda.reset_peak_memory_stats()
        grads, ces, t0 = [], [], time.time()
        for r, (bgr, box) in zip(recs, pages):
            x0, y0, x1, y1 = box
            p01 = (
                torch.from_numpy(bgr[:, :, ::-1].copy()).cuda().permute(2, 0, 1).float()
                / 255
            ).requires_grad_(True)
            ce = rdr.ce([p01], [bgr], [box], [r["string"]]).sum()
            (g,) = torch.autograd.grad(ce, p01)
            grads.append(g[:, y0:y1, x0:x1].flatten().double().cpu())
            ces.append(float(ce))
        torch.cuda.synchronize()
        sec = (time.time() - t0) / len(recs)
        peak = torch.cuda.max_memory_allocated() / 2**30
        reads = rdr.ocr.read_scored([b[y0:y1, x0:x1] for b, (x0, y0, x1, y1) in pages])
        texts = [x[0] if x else "" for x in reads]
        hit = sum(
            sum(s1.score(s1.units(r["string"]), t)[0]) for r, t in zip(recs, texts)
        )
        got[arm] = {
            "grads": grads,
            "ce": ces,
            "texts": texts,
            "hit": hit,
            "s_page": round(sec, 3),
            "peak_gib": round(peak, 2),
        }
        print(f"  {arm}: {sec:.3f} s a page, peak {peak:.2f} GiB", flush=True)

    ref = got["fp32"]
    asked = sum(len(s1.units(r["string"])) for r in recs)
    tabs = {}
    print(
        "| arm | gradient, relative distance (quartiles) | mean | cosine, median / min | CE distance, mean | reads as fp32's | positions hit | s a page | peak GiB |"
    )
    print("|---|---|--:|---|--:|--:|--:|--:|--:|")
    for arm in ARMS:
        v = got[arm]
        rel = [
            float((g - h).norm() / h.norm()) for g, h in zip(v["grads"], ref["grads"])
        ]
        cos = [
            float((g @ h) / (g.norm() * h.norm()))
            for g, h in zip(v["grads"], ref["grads"])
        ]
        tabs[arm] = {
            "rel_quartiles": quart(rel),
            "rel_mean": round(sum(rel) / len(rel), 4),
            "cos_median": round(sorted(cos)[len(cos) // 2], 5),
            "cos_min": round(min(cos), 5),
            "ce_mean": round(sum(v["ce"]) / len(v["ce"]), 4),
            "ce_dist": round(
                sum(abs(x - y) for x, y in zip(v["ce"], ref["ce"])) / len(recs), 5
            ),
            "reads_same": sum(x == y for x, y in zip(v["texts"], ref["texts"])),
            "hit": v["hit"],
            "s_page": v["s_page"],
            "peak_gib": v["peak_gib"],
        }
        t = tabs[arm]
        print(
            f"| {arm} | {t['rel_quartiles']} | {t['rel_mean']} | {t['cos_median']} / "
            f"{t['cos_min']} | {t['ce_dist']} | {t['reads_same']} of {len(recs)} | "
            f"{t['hit']} of {asked} | {t['s_page']} | {t['peak_gib']} |",
            flush=True,
        )
    # the two bf16 backwards against each other: the arm's own repeat
    again = [
        float((g - h).norm() / h.norm())
        for g, h in zip(got["bf16_again"]["grads"], got["bf16"]["grads"])
    ]
    tabs["bf16_again_against_bf16"] = {
        "rel_quartiles": quart(again),
        "rel_mean": round(sum(again) / len(again), 4),
    }
    print(f"bf16 against itself: {tabs['bf16_again_against_bf16']}", flush=True)

    from bench._common import make_run_dir, write_result

    run_dir = make_run_dir(
        "cjk_rl", label=f"reader_stream-{name}", root=LINE / "results"
    )
    (run_dir / "reads.json").write_text(
        json.dumps(
            [
                {"file": r["file"], "string": r["string"]}
                | {arm: got[arm]["texts"][k] for arm in ARMS}
                for k, r in enumerate(recs)
            ],
            ensure_ascii=False,
            indent=1,
        ),
        "utf-8",
    )
    write_result(
        run_dir,
        script="project/cjk_rl/probes/reader_stream.py",
        args=vars(a) | {"cfg": cfg},
        label=name,
        metrics={"pages": len(recs), "asked": asked, "arms": tabs},
    )
    print(f"→ {run_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
