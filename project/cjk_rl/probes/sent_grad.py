#!/usr/bin/env python
"""Sentence gradient — do a row's renders agree on a direction (no training).

For each row of the config's ``keys``, at the rows ``s1.py`` starts from, two kinds of
group on the same scenes and seeds:

- ``glyph``: the quote holds the row's glyph alone (the glyph stage's caption);
- ``string``: the quote holds a string of the draw that has the glyph (``strings_file``,
  from index ``skip`` on).

A render's loss is ``s1.py``'s (the picked box, the tuned reader's cross-entropy with the
read's breaks, hayai's at ``hayai_weight``, the detector's term on a page with no box).
Its gradient on the row is kept in three parts: through the last step alone (``last``),
through the step before (``prev``, the last step's input cotangent carried back), and
their sum (``sum``, what ``back_steps = 2`` trains on).

With ``own = true`` a ``string`` render has a second loss, backed the same way into
``own_last`` / ``own_prev`` / ``own_sum``: the cross-entropy of the row's own glyph
positions alone (``s1.own_ce``, both readers; the other glyphs', the line breaks' and the
EOS's tokens left out). A page with no box has no such part.

With ``win = true`` a ``string`` render has a third loss, ``win_last`` / ``win_prev`` /
``win_sum``: for each position of the row's glyph, the cross-entropy of that glyph alone
(its tokens, the EOS left out; both readers) on the window that the position's
cross-attention gives (``src/loc.py``: blocks 13 – 15, the steps σ 0.75 and 0.5, the
peak inside the picked box, a square of ``window`` glyph sides), summed over the
positions. A page with no box has no such part. With ``wall = true`` a fourth,
``wall_*``: the same sum over every glyph of the string that has a row, the row's own
or not (what one backward a render would give every row). With ``split = true`` (it
needs ``win`` and ``hayai_weight``) the window loss's two readers are backed apart on the
same render: ``wint_*`` the tuned reader's cross-entropy alone, ``winh_*`` hayai's alone
at weight 1, and ``win_*`` their sum at ``hayai_weight``; the cosines between the three
on a render and hayai's weighted norm over the tuned reader's are printed by part.

With ``cross = true`` a ``string`` render keeps, under ``x``, one entry for each glyph
position of the string that has a row, the row's own or not: the row's gradient of that
position's window loss alone through the two steps (``sum``; one graph a step for all of
a render's positions, ``pol.vjps``), and the same with the embedding's cotangent kept
only at the row's own quote tokens before it goes back through the adapter
(``own_e``). The parts add, so the row's gradient under any grouping of a render's
windows into one backward is a sum of entries; :func:`cross_table` prints the row's own
windows against the ones a shared backward would give it. ``kinds`` (both by default)
names the kinds of group that run, ``reader_stream`` the reader's stream as in ``s1.py``.

With ``early = true`` (it needs ``pixel_head``, a head trained at σ 0.75) a render's
losses are also read on the page of the step before the last, the head's image of that
step's own x̂₀, on the last page's picked box and windows, and backed through that step
alone (``gd.Policy.page``): ``early`` the whole loss, ``win_early`` the window loss,
and ``add`` / ``win_add`` their sums with ``last`` / ``win_last`` (what ``s1.py``'s
``early = "add"`` trains on). That page is read as a page too (``case_e``, ``hit_e``:
whether the step's own page holds the glyph). :func:`early_table` prints the parts'
agreement across renders of a row beside each other, over all renders and over those
whose last page hits or misses the row's glyph, and the parts' cosines with each other.

Per kind and part, pooled over the rows: the mean cosine between two renders of one row
from different groups (``across``) and from the same group (``within``), the median norm,
the share over ``clip``, and the cosine of ``last`` with ``prev`` on the same render. A
row's step is the mean of ``accum`` renders, so its direction is signal when ``across``
is over 0. Per own part also its cosine with the whole loss's part on the same render
and the median of its norm over that part's.

Result → ``results/<ts>-sent_grad-<config stem>/`` (``grads.pt`` holds the vectors).

    make daemon-run ARGS="--queue --stall-timeout 900 project/cjk_rl/probes/sent_grad.py --config project/cjk_rl/configs/<name>.toml"
"""

from __future__ import annotations

import argparse
import json
import time
import tomllib
from pathlib import Path

import glyph_g0 as G
import glyph_scenes as S
import turbo_read as T

import g1  # noqa: E402  (src/, on the path through turbo_read)
import gd  # noqa: E402
import loc  # noqa: E402
import s1  # noqa: E402

LINE = Path(__file__).resolve().parents[1]
PARTS = ("last", "prev", "sum")
TAGS = ("own_", "win_", "wall_")  # a string render's other losses, by config key
BINS = ((1, 1), (2, 2), (3, 4), (5, 99))  # glyphs between a position and the row's own


def cross_table(recs: list, rows: list, torch) -> dict:
    """The ``cross`` entries read as groupings of a render's windows into one backward.
    For the row a render was drawn for, from its entries: ``own`` its own windows (what
    a backward a row gives), ``near`` / ``far`` those with the nearest / farthest other
    position's, ``all`` every position's (one backward a render); ``miss`` and
    ``miss_all`` the same two over the positions the read missed (``skip_hit``). ``_e``:
    the embedding's cotangent kept at the row's own tokens. Per grouping the mean cosine
    of two renders of a row from different strings, as the main table's ``across``; then
    the power of another position's part over the row's own by its distance in glyphs."""

    def unit(v):
        return v / v.norm().clamp_min(1e-30)

    def med(v):
        return round(sorted(v)[len(v) // 2], 4) if v else None

    names = ("own", "near", "far", "all", "miss", "miss_all")
    names = names + tuple(f"{n}_e" for n in names)
    made = {n: {k: [] for k in rows} for n in names}  # grouping -> row -> (group, v)
    ratio = {(b, part): [] for b in BINS for part in ("sum", "own_e")}
    same_e, same_win = [], []
    for r in recs:
        xs = r.get("x")
        if not xs:
            continue
        own = [x for x in xs if x["own"]]
        oth = [x for x in xs if not x["own"]]

        def far_of(x):
            return min(abs(x["p"] - o["p"]) for o in own)

        for part, tail in (("sum", ""), ("own_e", "_e")):
            mine = sum(x[part] for x in own)
            v = {"own": mine, "all": sum(x[part] for x in xs)}
            if oth:
                v["near"] = mine + min(oth, key=far_of)[part]
                v["far"] = mine + max(oth, key=far_of)[part]
            if any(not x["hit"] for x in own):
                v["miss"] = sum(x[part] for x in own if not x["hit"])
                v["miss_all"] = sum(x[part] for x in xs if not x["hit"])
            for n, g in v.items():
                made[n + tail][r["key"]].append((r["group"], g))
            p_own = float(mine.norm() ** 2)
            for x in oth:
                b = next(b for b in BINS if b[0] <= far_of(x) <= b[1])
                if p_own > 1e-12:
                    ratio[b, part].append(float(x[part].norm() ** 2) / p_own)
        a, b = sum(x["sum"] for x in own), sum(x["own_e"] for x in own)
        same_e.append(float(torch.dot(unit(a), unit(b))))
        if r.get("win_sum") is not None:  # the same loss on a graph of its own
            same_win.append(float(torch.dot(unit(a), unit(r["win_sum"]))))
    out = {"renders": len(same_e)}
    if not same_e:
        return out
    print("| grouping | renders | across | its spread over rows | norm, median |")
    print("|---|---|---|---|---|")
    for n in names:
        across, norms, count = [], [], 0
        for k in rows:
            vs = made[n][k]
            if len({g for g, _ in vs}) < 2:
                continue
            U = torch.stack([unit(v) for _, v in vs])
            g = torch.tensor([g for g, _ in vs])
            across.append(float((U @ U.T)[g[:, None] != g[None, :]].mean()))
            norms += [float(v.norm()) for _, v in vs]
            count += len(vs)
        if not across:
            continue
        m = sum(across) / len(across)
        sd = (sum((x - m) ** 2 for x in across) / max(len(across) - 1, 1)) ** 0.5
        out[n] = {
            "renders": count,
            "across": round(m, 4),
            "across_se": round(sd / len(across) ** 0.5, 4),
            "across_by_row": dict(zip(rows, (round(x, 4) for x in across))),
            "norm_median": med(norms),
        }
        print(
            f"| {n} | {count} | {out[n]['across']} | ± {out[n]['across_se']} | "
            f"{out[n]['norm_median']} |",
            flush=True,
        )
    out["own_cos_own_e"] = round(sum(same_e) / len(same_e), 4)
    print(f"  cosine of own with own_e on a render {out['own_cos_own_e']}")
    if same_win:
        out["own_cos_win_sum"] = {
            "renders": len(same_win),
            "mean": round(sum(same_win) / len(same_win), 5),
            "min": round(min(same_win), 5),
        }
        print(f"  cosine of own with win_sum on a render {out['own_cos_win_sum']}")
    for part in ("sum", "own_e"):
        cell = {
            f"{lo}-{hi}": {
                "positions": len(ratio[(lo, hi), part]),
                "median": med(ratio[(lo, hi), part]),
            }
            for lo, hi in BINS
        }
        out[f"other_over_own_power/{part}"] = cell
        print(
            f"  another position's power over the row's own ({part}), by glyphs apart: {cell}"
        )
    return out


def early_table(recs: list, rows: list, kinds: tuple, win: bool, torch) -> dict:
    """The ``early`` parts beside the last page's. Per kind and subset of renders (all;
    the last page hits every position of the row's glyph; it misses one or has no box):
    ``across`` of each part (two renders of a row from different groups), and the same
    cosine taken between two parts (a render's ``last`` with another render's ``early``:
    whether the two pages give a row one direction). Then, per kind, what the two pages
    read and the two parts' cosine on one render."""

    def unit(v):
        return v / v.norm().clamp_min(1e-30)

    def across(xs, pa, pb):
        """→ (mean over rows, its standard error, renders) or ``None``."""
        per, count = [], 0
        for k in rows:
            ys = [r for r in xs if r["key"] == k and r.get(pa) is not None]
            ys = [r for r in ys if r.get(pb) is not None]
            if len({r["group"] for r in ys}) < 2:
                continue
            A = torch.stack([unit(r[pa]) for r in ys])
            B = torch.stack([unit(r[pb]) for r in ys])
            g = torch.tensor([r["group"] for r in ys])
            per.append(float((A @ B.T)[g[:, None] != g[None, :]].mean()))
            count += len(ys)
        if not per:
            return None
        m = sum(per) / len(per)
        sd = (sum((x - m) ** 2 for x in per) / max(len(per) - 1, 1)) ** 0.5
        return round(m, 4), round(sd / len(per) ** 0.5, 4), count, len(per)

    out = {}
    print(
        "| kind | renders of | part | renders | rows | across | its spread over rows |"
    )
    print("|---|---|---|---|---|---|---|")
    for kind in kinds:
        tag = "win_" if kind == "string" and win else ""
        of = [r for r in recs if r["kind"] == kind]
        subsets = {
            "all": of,
            "hit": [r for r in of if r["pos"] and r["hit"] == r["pos"]],
            "miss": [r for r in of if r["hit"] < r["pos"]],
        }
        pairs = [(p, p) for p in ("last", "prev", "early", "add")]
        pairs += [("last", "early"), ("prev", "early")]
        for sub, xs in subsets.items():
            for pa, pb in pairs:
                name = tag + pa if pa == pb else f"{tag}{pa} · {tag}{pb}"
                got = across(xs, tag + pa, tag + pb)
                if got is None:
                    continue
                out[f"{kind}/{sub}/{name}"] = dict(
                    zip(("across", "across_se", "renders", "rows"), got)
                )
                print(
                    f"| {kind} | {sub} | {name} | {got[2]} | {got[3]} | {got[0]} | "
                    f"± {got[1]} |",
                    flush=True,
                )
        ys = [r for r in of if r.get(tag + "early") is not None]
        same = [
            float(torch.dot(unit(r[tag + "last"]), unit(r[tag + "early"]))) for r in ys
        ]
        ratio = sorted(
            float(r[tag + "early"].norm() / r[tag + "last"].norm().clamp_min(1e-30))
            for r in ys
        )
        ce = [r for r in of if r.get("ce_e") is not None]
        cell = {
            "renders": len(of),
            "positions": sum(r["pos"] for r in of),
            "hit_last": sum(r["hit"] for r in of),
            "hit_early": sum(r["hit_e"] for r in of),
            "no_box_last": sum(r["case"] == "none" for r in of),
            "no_box_early": sum(r["case_e"] == "none" for r in of),
            "hit_both": sum(min(r["hit"], r["hit_e"]) for r in of),
            "cos_last_early_a_render": round(sum(same) / max(len(same), 1), 4),
        }
        if ce:
            cell["ce_last_median"] = round(sorted(r["ce"] for r in ce)[len(ce) // 2], 4)
            cell["ce_early_median"] = round(
                sorted(r["ce_e"] for r in ce)[len(ce) // 2], 4
            )
        if ratio:
            cell["norm_early_over_last_median"] = round(ratio[len(ratio) // 2], 4)
        out[f"{kind}/pages"] = cell
        print(f"  {kind}: {cell}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="its stem names the run")
    ap.add_argument("--smoke", action="store_true", help="one row, two groups")
    a = ap.parse_args()
    import torch

    cfg = tomllib.loads(Path(a.config).read_text("utf-8"))
    name = ("smoke_" if a.smoke else "") + Path(a.config).stem
    sc = S.scenes()
    tr = list(cfg["train_scenes"])
    n_groups = 2 if a.smoke else cfg["groups_a_row"]
    want_own = bool(cfg.get("own"))
    cross = bool(cfg.get("cross"))
    want_win = bool(cfg.get("win") or cfg.get("wall") or cross)
    kinds = tuple(cfg.get("kinds", ("glyph", "string")))
    split = bool(cfg.get("split"))
    early = bool(cfg.get("early"))
    assert not early or (cfg.get("pixel_head") and not cfg.get("hayai_weight")), (
        "early: a head trained at the step before the last's σ (pixel_head), no hayai"
    )
    parts_of = PARTS + (("early", "add") if early else ())
    assert not split or (cfg.get("win") and cfg.get("hayai_weight")), (
        "split: win, hayai"
    )
    on = [t for t in TAGS if cfg.get(t[:-1])] + (["wint_", "winh_"] if split else [])
    assert not early or set(on) <= {"win_"}, "early: the whole loss and `win` alone"
    EXTRA = tuple(f"{t}{p}" for t in on for p in parts_of)
    rows = list(cfg["keys"])[: 1 if a.smoke else None]
    pool = json.loads((T.REPO / cfg["strings_file"]).read_text("utf-8"))["train"]
    pool = pool[cfg["skip"] :]
    frame = cfg["frame"]
    jobs = []  # (kind, row glyph, group, scene, quote)
    for k in rows:
        have = [s for s in pool if s1.key(k) in s1.keys(s)][:n_groups]
        assert len(have) == n_groups, k
        for j in range(n_groups):
            for kind, q in (("glyph", k), ("string", have[j])):
                if kind in kinds:
                    jobs.append((kind, k, j, tr[j % len(tr)], q))
    kana = [k for _, k, _ in g1.glyphs(cfg | {"fold_small": False}, False)]

    if (
        cross or early
    ):  # a step's graph is backed once a cotangent: as s1.py under one_graph
        import torch._functorch.config as functorch_config

        functorch_config.donated_buffer = False
    pol = gd.Policy([G.SHAPE], rows=cfg["rows"], grad_bs=1, head=cfg.get("pixel_head"))
    pol.encode([G.framed(sc[si][frame], q) for _, _, _, si, q in jobs])
    assert not (cfg.get("reader_stream") and cfg.get("hayai_weight")), (
        "reader_stream: its attention wrapper would run hayai's cores on bf16"
    )
    rdr = gd.Reader(
        "cuda",
        attn=cfg.get("reader_attn", "flash_attention_2"),
        stream=cfg.get("reader_stream"),
    )
    if cfg.get("reader_compile"):
        rdr.compile()
    hy = gd.Hayai("cuda") if cfg.get("hayai_weight") else None
    at, _ = s1.row_map(pol, sc[tr[0]][frame], kana)
    start = pol.raw.detach().clone()
    if cfg.get("start"):
        start = g1.saved_rows(cfg["start"], {k: at[s1.key(k)] for k in kana}, start)
    pol.raw.data.copy_(start)
    W, H = G.SHAPE
    rec = loc.Recorder(pol.anima) if want_win else None
    print(f"{name}: {len(rows)} rows × {n_groups} groups × {kinds}", flush=True)
    recs, t0 = [], time.time()
    for n, (kind, k, j, si, q) in enumerate(jobs):
        seeds = [cfg["seed0"] + 4 * j + x for x in range(4)]
        caption = G.framed(sc[si][frame], q)
        au = s1.units(q)
        i = at[s1.key(k)]
        e_graph = pol.embed(caption, grad=True)
        e = e_graph.detach()
        mapped = want_win and kind == "string"
        if mapped:  # the quote tokens' maps at the two steps the backward covers
            ak = [s1.key(u) for u in au]
            cols, groups, upos = loc.token_cols(pol, caption, ak, at)
            rec.cols = torch.tensor(cols, device=pol.dev)
        xs = pol.inputs(pol.noise(seeds, G.SHAPE), e, 2)
        m_prev = rec.sets()[:, 0] if mapped else None  # (4, tokens, Nq), σ 0.75
        for b in range(4):
            if mapped:
                rec.cols = torch.tensor(cols, device=pol.dev)
            px, ei, xi = pol.last(xs[-1][b : b + 1], e, wrt_x=True)
            if mapped:
                m = (m_prev[b] + rec.sets()[0, 0]) / 2
                m = torch.stack([m[g].mean(0) for g in groups])  # a glyph a map
                rec.cols = None
            img = px.detach()
            bgrs, reads = rdr.read(img)
            case, r = gd.pick(q, reads[0], cfg["conf_min"])
            leaf = img.clone().requires_grad_(True)
            p01 = (gd.ste_clamp(leaf, -1.0, 1.0) + 1) / 2
            hit = [False] * len(au)
            pos = [p for p, u in enumerate(au) if s1.key(u) == s1.key(k)]
            g_more = {}  # tag -> the image's cotangent of another loss
            box = target = None
            wins = []  # the row's own windows, read again on the early page
            x_cots = []  # with ``cross``: (glyph position, its window's cotangent)
            if r is None:
                top = rdr.det_scores(p01).max(1).values
                total = top.clamp_min(1e-6).log().neg().sum()
            else:
                hit, _, target = s1.score(au, r["sfx"] or "")
                box = rdr.rect(r["box"], W, H)
                hw = cfg["hayai_weight"] if hy is not None else 0.0
                total = rdr.ce([p01[0]], bgrs, [box], [target]).sum()
                if hy is not None:
                    total = total + hw * hy.ce([p01[0]], [box], [q]).sum()
                if want_own and kind == "string":
                    # a second forward of the readers: their compiled backward runs
                    # once a graph
                    leaf2 = img.clone().requires_grad_(True)
                    q01 = (gd.ste_clamp(leaf2, -1.0, 1.0) + 1) / 2
                    tk, htk = [], []
                    rdr.ce([q01[0]], bgrs, [box], [target], tokens=tk)
                    mine = s1.own_ce(tk[0], s1.glyph_spans(au, target), pos)
                    if hy is not None and mine is not None:
                        hy.ce([q01[0]], [box], [q], tokens=htk)
                        mine = mine + hw * s1.own_ce(htk[0], s1.glyph_spans(au, q), pos)
                    if mine is not None:
                        g_more["own_"] = torch.autograd.grad(mine, leaf2)[0]
                    del tk, htk, mine
                if mapped:
                    rb = [int(v) for v in r["box"]]
                    side = loc.glyph_side(rb, len(au), cfg["window"])
                    cs = loc.centres(m, rb, H // loc.TOK_PX, W // loc.TOK_PX)["raw"]
                    g_at = {}  # a glyph position -> the image's cotangent of its window
                    g_t, g_h = {}, {}  # with ``split``: the tuned reader's, hayai's
                    for p in upos if cfg.get("wall") or cross else pos:
                        # a graph a window, freed at once: the readers' graphs of a
                        # whole string do not fit beside the last step's
                        leaf3 = img.clone().requires_grad_(True)
                        w01 = (gd.ste_clamp(leaf3, -1.0, 1.0) + 1) / 2
                        win = loc.window(cs[upos.index(p)], side, W, H)
                        if p in pos:
                            wins.append((win, au[p]))
                        u, tk, htk = au[p], [], []
                        rdr.ce([w01[0]], bgrs, [win], [u], tokens=tk)
                        seen = s1.own_ce(tk[0], [(0, len(u))], [0])
                        if split:  # a leaf a reader; the sum is linear in the two
                            g_t[p] = torch.autograd.grad(seen, leaf3)[0]
                            leaf4 = img.clone().requires_grad_(True)
                            h01 = (gd.ste_clamp(leaf4, -1.0, 1.0) + 1) / 2
                            hy.ce([h01[0]], [win], [u], tokens=htk)
                            more = s1.own_ce(htk[0], [(0, len(u))], [0])
                            g_h[p] = torch.autograd.grad(more, leaf4)[0]
                            g_at[p] = g_t[p] + hw * g_h[p]
                            del more, h01, leaf4
                        else:
                            if hy is not None:
                                hy.ce([w01[0]], [win], [u], tokens=htk)
                                seen = seen + hw * s1.own_ce(htk[0], [(0, len(u))], [0])
                            g_at[p] = torch.autograd.grad(seen, leaf3)[0]
                        del seen, tk, htk, w01, leaf3
                    if cfg.get("win"):
                        g_more["win_"] = sum(g_at[p] for p in pos)
                    if split:
                        g_more["wint_"] = sum(g_t[p] for p in pos)
                        g_more["winh_"] = sum(g_h[p] for p in pos)
                    del g_t, g_h
                    if cfg.get("wall"):
                        g_more["wall_"] = sum(g_at.values())
                    if cross:
                        x_cots = [(p, cs[upos.index(p)], g) for p, g in g_at.items()]
                    del g_at
            ce_last = float(total.detach()) if r is not None else None
            g_px = torch.autograd.grad(total, leaf)[0]
            ge_last, g_x = torch.autograd.grad((px * g_px).sum(), (ei, xi))
            del px, ei, xi
            lasts = {"": (ge_last, g_x)}
            for tag, g in g_more.items():  # the last step again, a graph each
                lasts[tag] = pol.vjp(pol.steps - 1, xs[-1][b : b + 1], e, g)
            parts = dict.fromkeys(EXTRA) if kind == "string" else {}
            for tag, (ge_last, g_x) in lasts.items():
                ge_prev, _ = pol.vjp(pol.steps - 2, xs[-2][b : b + 1], e, g_x)
                parts[tag + "last"] = pol.row_grads(e_graph, ge_last)[0, i].cpu()
                parts[tag + "prev"] = pol.row_grads(e_graph, ge_prev)[0, i].cpu()
                parts[tag + "sum"] = parts[tag + "last"] + parts[tag + "prev"]
            del lasts
            seen_e = {}
            if early:  # the step before the last's own page, backed through it alone
                pxe, eie = pol.page(pol.steps - 2, xs[-2][b : b + 1], e)
                imge = pxe.detach()
                bgre, reade = rdr.read(imge)
                case_e, r_e = gd.pick(q, reade[0], cfg["conf_min"])
                hit_e = [False] * len(au)
                if r_e is not None:
                    hit_e, _, _ = s1.score(au, r_e["sfx"] or "")
                leaf = imge.clone().requires_grad_(True)
                p01 = (gd.ste_clamp(leaf, -1.0, 1.0) + 1) / 2
                if r is None:
                    top = rdr.det_scores(p01).max(1).values
                    total = top.clamp_min(1e-6).log().neg().sum()
                else:
                    total = rdr.ce([p01[0]], bgre, [box], [target]).sum()
                cots = {"": torch.autograd.grad(total, leaf)[0]}
                seen_e = {
                    "case_e": case_e,
                    "hit_e": sum(hit_e[p] for p in pos),
                    "ce": ce_last,
                    "ce_e": float(total.detach()) if r is not None else None,
                }
                del total, p01, leaf
                if cfg.get("win") and wins:
                    for wbox, u in wins:
                        leaf = imge.clone().requires_grad_(True)
                        w01 = (gd.ste_clamp(leaf, -1.0, 1.0) + 1) / 2
                        tk = []
                        rdr.ce([w01[0]], bgre, [wbox], [u], tokens=tk)
                        seen = s1.own_ce(tk[0], [(0, len(u))], [0])
                        if seen is None:
                            seen = tk[0][0].mean()
                        g = torch.autograd.grad(seen, leaf)[0]
                        cots["win_"] = cots["win_"] + g if "win_" in cots else g
                        del seen, tk, w01, leaf
                for n_c, (tag, g) in enumerate(cots.items()):
                    ge = torch.autograd.grad(
                        (pxe * g).sum(), eie, retain_graph=n_c < len(cots) - 1
                    )[0]
                    parts[tag + "early"] = pol.row_grads(e_graph, ge)[0, i].cpu()
                    parts[tag + "add"] = parts[tag + "last"] + parts[tag + "early"]
                del pxe, eie, cots
            if x_cots:  # every position's window through one graph a step
                xb = [x[b : b + 1] for x in xs]
                g1s = pol.vjps(pol.steps - 1, xb[-1], e, [g for _, _, g in x_cots])
                g2s = pol.vjps(pol.steps - 2, xb[-2], e, [g[1] for g in g1s])
                mine = [cols[t] for p in pos for t in groups[upos.index(p)]]
                parts["x"] = []
                for (p, c, _), g1_, g2_ in zip(x_cots, g1s, g2s):
                    ge = g1_[0] + g2_[0]
                    kept = torch.zeros_like(ge)
                    kept[:, mine] = ge[:, mine]
                    parts["x"].append(
                        {
                            "p": p,
                            "key": ak[p],
                            "own": p in pos,
                            "hit": bool(hit[p]),
                            "centre": [float(v) for v in c],
                            "sum": pol.row_grads(e_graph, ge)[0, i].cpu(),
                            "own_e": pol.row_grads(e_graph, kept)[0, i].cpu(),
                        }
                    )
                del g1s, g2s, x_cots
            recs.append(
                {"kind": kind, "key": k, "group": j, "seed": seeds[b], "quote": q}
                | {"case": case, "hit": sum(hit[p] for p in pos), "pos": len(pos)}
                | seen_e
                | parts
            )
        del e_graph
        if (n + 1) % 16 == 0:
            print(
                f"  group {n + 1} / {len(jobs)} ({(time.time() - t0) / 60:.1f} min)",
                flush=True,
            )

    def unit(v):
        return v / v.norm().clamp_min(1e-30)

    def med(v):
        return round(sorted(v)[len(v) // 2], 4)

    out = {}
    print(
        "| kind | part | renders | across | its spread over rows | within | norm, median | over clip | hit share |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for kind in kinds:
        for part in parts_of + (EXTRA if kind == "string" else ()):
            across, within, norms = [], [], []
            for k in rows:
                xs = [
                    r
                    for r in recs
                    if r["kind"] == kind and r["key"] == k and r[part] is not None
                ]
                U = torch.stack([unit(r[part]) for r in xs])
                C = U @ U.T
                g = torch.tensor([r["group"] for r in xs])
                same = g[:, None] == g[None, :]
                off = ~torch.eye(len(xs), dtype=torch.bool)
                across.append(float(C[~same].mean()))
                within.append(float(C[same & off].mean()))
                norms += [float(r[part].norm()) for r in xs]
            xs = [r for r in recs if r["kind"] == kind and r[part] is not None]
            m = sum(across) / len(across)
            sd = (sum((x - m) ** 2 for x in across) / max(len(across) - 1, 1)) ** 0.5
            cell = {
                "renders": len(xs),
                "across": round(m, 4),
                "across_se": round(sd / len(across) ** 0.5, 4),
                "across_by_row": dict(zip(rows, (round(x, 4) for x in across))),
                "within": round(sum(within) / len(within), 4),
                "norm_median": med(norms),
                "over_clip": round(sum(x > cfg["clip"] for x in norms) / len(norms), 3),
                "hit": round(
                    sum(r["hit"] for r in xs) / max(sum(r["pos"] for r in xs), 1), 3
                ),
            }
            if part in EXTRA:  # against the whole loss's part on the same render
                whole = part.rsplit("_", 1)[1]
                cell["cos_whole"] = round(
                    sum(float(torch.dot(unit(r[part]), unit(r[whole]))) for r in xs)
                    / len(xs),
                    4,
                )
                cell["norm_over_whole"] = med(
                    [
                        float(r[part].norm() / r[whole].norm().clamp_min(1e-30))
                        for r in xs
                    ]
                )
            out[f"{kind}/{part}"] = cell
            print(
                f"| {kind} | {part} | {cell['renders']} | {cell['across']} | ± {cell['across_se']} | "
                f"{cell['within']} | {cell['norm_median']} | {cell['over_clip']} | {cell['hit']} |",
                flush=True,
            )
            if part in EXTRA:
                print(
                    f"  {kind} / {part}: cosine with `{whole}` on a render "
                    f"{cell['cos_whole']}, its norm over that one's {cell['norm_over_whole']}",
                    flush=True,
                )
        if split and kind == "string":  # the two readers' parts on the same render
            hw = cfg["hayai_weight"]
            for part in PARTS:
                xs = [
                    r
                    for r in recs
                    if r["kind"] == kind and r[f"wint_{part}"] is not None
                ]

                def cos(a, b, ys):
                    c = [
                        float(torch.dot(unit(r[a + part]), unit(r[b + part])))
                        for r in ys
                    ]
                    return round(sum(c) / len(c), 4)

                cell = {
                    "renders": len(xs),
                    "tuned_hayai": cos("wint_", "winh_", xs),
                    "tuned_sum": cos("wint_", "win_", xs),
                    "hayai_sum": cos("winh_", "win_", xs),
                    "hayai_w_norm_over_tuned": med(
                        [
                            float(
                                hw
                                * r[f"winh_{part}"].norm()
                                / r[f"wint_{part}"].norm().clamp_min(1e-30)
                            )
                            for r in xs
                        ]
                    ),
                    "tuned_sum_by_row": {
                        k: cos("wint_", "win_", [r for r in xs if r["key"] == k])
                        for k in rows
                        if any(r["key"] == k for r in xs)
                    },
                    "tuned_hayai_by_row": {
                        k: cos("wint_", "winh_", [r for r in xs if r["key"] == k])
                        for k in rows
                        if any(r["key"] == k for r in xs)
                    },
                }
                out[f"split/{part}"] = cell
                print(f"  split / {part}: {cell}", flush=True)
        xs = [r for r in recs if r["kind"] == kind]
        c = [float(torch.dot(unit(r["last"]), unit(r["prev"]))) for r in xs]
        out[f"{kind}/last_prev_cos"] = round(sum(c) / len(c), 4)
        print(
            f"  {kind}: cosine of last with prev on a render {out[f'{kind}/last_prev_cos']}"
        )

    if cross:
        out["cross"] = cross_table(recs, rows, torch)
    if early:
        out["early"] = early_table(recs, rows, kinds, bool(cfg.get("win")), torch)

    from bench._common import make_run_dir, write_result

    run_dir = make_run_dir("cjk_rl", label=f"sent_grad-{name}", root=LINE / "results")
    torch.save(recs, run_dir / "grads.pt")
    write_result(
        run_dir,
        script="project/cjk_rl/probes/sent_grad.py",
        args=vars(a) | {"cfg": cfg, "model": T.MODEL},
        label=name,
        metrics=out,
    )
    print(f"→ {run_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
