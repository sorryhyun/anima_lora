#!/usr/bin/env python3
"""Does a trained LoRA learn a set's shared output directions? (``probe_sides.py``, the next step.)

Question: is the top output direction of the shared gradient at the base weights used up by the
end of a normal run? Used up -> an init or a freeze on it buys nothing. Still there -> a LoRA with
``up`` on that basis has something to add.
Read, on the set the LoRAs were trained on:

1. ``dW``: the share of each LoRA's ``||dW||²`` inside the top-j output directions (chance
   j / n_out), the squared cosine of the top one with the span of ``up``, and cos(dW, -G).
2. ``residual``: the shared gradient sketched again with the first LoRA on, same images, σ and
   noise. ``S after / before`` inside the base basis; ``left`` is <G after, G before> / S before
   (1 untouched, 0 used up, below 0 past it). The basis, and both factors of every product, come
   from different image groups. ``new`` is the after-gradient's own held-out basis.
3. ``loss``: the first LoRA's token linears cut to the basis, or with the basis taken out; the
   part of the whole LoRA's loss drop each keeps.
Cost: about 9 min.

    make daemon-run ARGS="--queue --stall-timeout 600 bench/grad_init/probe_trained.py \
        --set 'channel_(caststation)' --loras a.safetensors b.safetensors \
        --gradient_checkpointing"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from bench._anima import add_common_args, add_model_args, build_anima
from bench._common import make_run_dir, start_heartbeat, write_result
from bench.grad_init.probe_sides import (
    BANDS,
    FITS,
    GROUPS,
    PAIRS,
    Probe,
    hook,
    run_set,
    samples,
    top_basis,
)
from bench.grad_init.probe_subspace import _BLOCK_RE, enumerate_targets, module_kind
from library.env import resolve_under_home
from networks.lora_utils import relayout_adaln_comfy_to_runtime

TOPS = (1, 8, 32)
SPLIT = {"qkv_proj": ("q_proj", "k_proj", "v_proj"), "kv_proj": ("k_proj", "v_proj")}
SIGMA_BINS = (("s<0.4", 0.0, 0.4), ("0.4-0.7", 0.4, 0.7), ("s>=0.7", 0.7, 1.01))


def load_lora(path: str, names) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """``{live linear: (up · alpha / rank, down)}``; the split q / k / v rows are stacked back."""
    sd = relayout_adaln_comfy_to_runtime(load_file(str(resolve_under_home(path))))
    out, used = {}, 0
    for name in names:
        leaf = next((s for s in SPLIT if name.endswith("_" + s)), None)
        parts = [name[: -len(leaf)] + p for p in SPLIT[leaf]] if leaf else [name]
        if f"{parts[0]}.lora_down.weight" not in sd:
            continue
        downs = [sd[f"{p}.lora_down.weight"].float() for p in parts]
        assert all(torch.equal(downs[0], d) for d in downs), name
        ups = [
            sd[f"{p}.lora_up.weight"].float()
            * (float(sd[f"{p}.alpha"]) / downs[0].shape[0])
            for p in parts
        ]
        out[name] = (torch.cat(ups), downs[0])
        used += len(parts)
    total = sum(k.endswith(".lora_down.weight") for k in sd)
    assert used == total, f"{path}: {used} of {total} modules placed"
    return out


def attach(mods, lora: dict) -> list:
    def add(up, down):
        def run(_mod, inputs, out):
            y = torch.nn.functional.linear(inputs[0], down)
            return out + torch.nn.functional.linear(y, up)

        return run

    dev = next(iter(mods.values())).weight.device
    return [
        mods[n].register_forward_hook(add(u.to(dev), d.to(dev)))
        for n, (u, d) in lora.items()
    ]


def sketch(anima, shapes, targets, args, device) -> Probe:
    probe = Probe(shapes, args.sketch_q, device, args.seed)
    handles = hook(probe, targets)
    run_set(anima, probe, args.cache_dir, args, device)
    for h in handles:
        h.remove()
    probe.sketch = {
        n: {s: t.cpu() for s, t in v.items()} for n, v in probe.sketch.items()
    }
    probe.omega = {
        n: {s: t.cpu() for s, t in v.items()} for n, v in probe.omega.items()
    }
    torch.cuda.empty_cache()
    return probe


@torch.no_grad()
def loss_of(anima, args, device) -> list[tuple[float, float]]:
    out = []
    for _j, sigma, noisy, crossattn, pad, target in samples(
        args.cache_dir, args, device
    ):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = anima(noisy, sigma, crossattn, padding_mask=pad)
        out.append(
            (float(sigma), float((pred.squeeze(2).float() - target).pow(2).mean()))
        )
    return out


def read_dw(lora, names, base: Probe, basis) -> dict:
    """Energies pooled over ``names``, and the median linear's share on the top direction."""
    inside, total, dot, s = [0.0] * len(TOPS), 0.0, 0.0, 0.0
    top1, span, chance = [], [], [0.0] * len(TOPS)
    n = sum(base.n)
    for name in names:
        up, down = (t.cuda() for t in lora[name])
        gram, u = down @ down.T, basis[name]
        e = lambda a: float(((a @ gram) * a).sum())  # noqa: E731
        w = e(up)
        got = [e(u[:, :j].T @ up) for j in TOPS]
        total += w
        for i, j in enumerate(TOPS):
            inside[i] += got[i]
            chance[i] += w * j / up.shape[0]
        top1.append(got[0] / w)
        span.append(float((torch.linalg.qr(up)[0].T @ u[:, 0]).pow(2).sum()))
        y = base.sketch[name]["out"].cuda() / torch.tensor(base.n).view(-1, 1, 1).cuda()
        dot -= float(
            ((up @ (down @ base.omega[name]["out"].cuda())) * y.mean(0)).sum() / base.q
        )
        s += sum(float((y[a] * y[b]).sum()) for a, b in PAIRS) / len(PAIRS) / base.q
    med = lambda v: float(torch.tensor(v).median())  # noqa: E731
    return {
        "norm": total**0.5,
        "share": [x / total for x in inside],
        "chance": [x / total for x in chance],
        "top1_median": med(top1),
        "top1_in_up_span_median": med(span),
        "cos_minus_G": dot / (total * s) ** 0.5 if s > 0 else float("nan"),
        "n": n,
    }


def read_residual(names, base: Probe, after: Probe) -> dict:
    """Sums over ``names`` of the held-out products, per fit; medians over the six fits."""
    keys = ("before", "after", "left", "new")
    acc = {k: torch.zeros(len(FITS), len(TOPS) + 1) for k in keys}
    turn = []
    for name in names:
        y0, y1 = (
            p.sketch[name]["out"].cuda() / torch.tensor(p.n).view(-1, 1, 1).cuda()
            for p in (base, after)
        )
        for f, fit in enumerate(FITS):
            c, d = (g for g in range(GROUPS) if g not in fit)
            u0, u1 = (top_basis(y[list(fit)].sum(0)) for y in (y0, y1))
            turn.append(float((u0[:, 0] @ u1[:, 0]) ** 2))
            for key, u, pairs in (
                ("before", u0, [(y0[c], y0[d])]),
                ("after", u0, [(y1[c], y1[d])]),
                ("left", u0, [(y1[c], y0[d]), (y1[d], y0[c])]),
                ("new", u1, [(y1[c], y1[d])]),
            ):
                for a, b in pairs:
                    rows = ((u.T @ a) * (u.T @ b)).sum(1) / base.q / len(pairs)
                    for i, j in enumerate(TOPS):
                        acc[key][f, i] += float(rows[:j].sum())
                    acc[key][f, -1] += float((a * b).sum()) / base.q / len(pairs)

    def rng(x):
        return [float(x.median()), float(x.min()), float(x.max())]

    cols = [f"top{j}" for j in TOPS] + ["all"]
    out = {
        "S_before": rng(acc["before"][:, -1]),
        "S_after": rng(acc["after"][:, -1]),
        "same_top1_cos2_median": float(torch.tensor(turn).median()),
    }
    for i, c in enumerate(cols):
        out[c] = {
            "S_share_before": rng(acc["before"][:, i] / acc["before"][:, -1]),
            "S_after_over_before": rng(acc["after"][:, i] / acc["before"][:, i]),
            "left": rng(acc["left"][:, i] / acc["before"][:, i]),
            "S_share_new_basis": rng(acc["new"][:, i] / acc["new"][:, -1]),
        }
    return out


def cut(lora, basis, j: int, keep: bool) -> dict:
    out = {}
    for name, u in basis.items():
        up, down = lora[name]
        u = u[:, :j].cpu()
        part = u @ (u.T @ up)
        out[name] = (part if keep else up - part, down)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_model_args(parser, vae=False, text_encoder=False)
    add_common_args(parser, include_compile=False)
    parser.add_argument("--set", required=True)
    parser.add_argument("--loras", nargs="+", required=True)
    parser.add_argument("--cache_root", type=str, default="post_image_dataset/lora")
    parser.add_argument("--sketch_q", type=int, default=64)
    parser.add_argument("--passes", type=int, default=4)
    parser.add_argument("--loss_passes", type=int, default=2)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--max_tokens", type=int, default=4608)
    args = parser.parse_args()
    start_heartbeat(label="trained_dirs")
    args.cache_dir = Path(resolve_under_home(args.cache_root)) / args.set

    bundle = build_anima(args, adapter=None, train_mode=True)
    anima, device = bundle.anima, bundle.device
    every = enumerate_targets(anima)
    mods = {n: m for n, _o, m in every}
    targets = [
        t
        for t in every
        if _BLOCK_RE.match(t[1]) and not module_kind(t[1]).startswith("adaln")
    ]
    shapes = {n: (m.out_features, m.in_features) for n, _o, m in targets}
    block = {n: int(_BLOCK_RE.match(o).group(1)) for n, o, _ in targets}
    bands = {"all": list(shapes)} | {
        b: [n for n in shapes if block[n] in r] for b, r in BANDS.items()
    }
    loras = {Path(p).stem: load_lora(p, mods) for p in args.loras}
    first = next(iter(loras.values()))
    run_dir = make_run_dir("grad_init", label=args.label)

    base = sketch(anima, shapes, targets, args, device)
    basis = {n: top_basis(base.sketch[n]["out"].sum(0).to(device)) for n in shapes}
    res = {"dW": {}, "residual": {}, "loss": {}}
    for tag, lora in loras.items():
        res["dW"][tag] = {b: read_dw(lora, ns, base, basis) for b, ns in bands.items()}
        for b, r in res["dW"][tag].items():
            cells = "  ".join(
                f"top{j} {s:.3f} (chance {c:.4f})"
                for j, s, c in zip(TOPS, r["share"], r["chance"])
            )
            print(
                f"dW {tag} {b:>5}: |dW| {r['norm']:.3f}  {cells}  median top1 "
                f"{r['top1_median']:.3f}  top1 in span(up) "
                f"{r['top1_in_up_span_median']:.3f}  cos(dW,-G) {r['cos_minus_G']:.3f}",
                flush=True,
            )

    handles = attach(mods, first)
    after = sketch(anima, shapes, targets, args, device)
    for h in handles:
        h.remove()
    for b, ns in bands.items():
        r = res["residual"][b] = read_residual(ns, base, after)
        print(
            f"\nresidual {b}: S {r['S_before'][0]:.3g} -> {r['S_after'][0]:.3g}, "
            f"old and new top1 cos² {r['same_top1_cos2_median']:.2f}"
        )
        for c in [f"top{j}" for j in TOPS] + ["all"]:
            print(
                f"  {c:>5} "
                + "  ".join(
                    f"{k} {v[0]:.2f} ({v[1]:.2f} - {v[2]:.2f})" for k, v in r[c].items()
                ),
                flush=True,
            )

    args.passes = args.loss_passes
    tokens = {n: first[n] for n in shapes}
    arms = {"base": {}, "whole": first, "tokens": tokens}
    for j in TOPS[:2]:
        arms[f"only top{j}"] = cut(first, basis, j, True)
        arms[f"without top{j}"] = cut(first, basis, j, False)
    raw = {}
    for arm, lora in arms.items():
        handles = attach(mods, lora)
        raw[arm] = loss_of(anima, args, device)
        for h in handles:
            h.remove()
    ref = raw["base"]
    print()
    for arm, rows in raw.items():
        cells = {}
        for label, lo, hi in (("all", 0.0, 1.01),) + SIGMA_BINS:
            idx = [i for i, (s, _) in enumerate(ref) if lo <= s < hi]
            if not idx:
                continue
            drop = torch.tensor([ref[i][1] - rows[i][1] for i in idx])
            whole = torch.tensor([ref[i][1] - raw["whole"][i][1] for i in idx])
            cells[label] = {
                "n": len(idx),
                "loss": sum(rows[i][1] for i in idx) / len(idx),
                "drop": float(drop.mean()),
                "drop_sem": float(drop.std() / len(idx) ** 0.5) if len(idx) > 1 else 0,
                "of_whole": float(drop.mean() / whole.mean()) if arm != "base" else 0.0,
            }
        res["loss"][arm] = cells
        print(
            f"loss {arm:>13}: "
            + "  ".join(
                f"{k} {c['loss']:.4f} drop {c['drop']:.5f}±{c['drop_sem']:.5f} "
                f"({c['of_whole']:.2f})"
                for k, c in cells.items()
            ),
            flush=True,
        )
    (run_dir / "summary.json").write_text(json.dumps(res, indent=1))
    torch.save(
        {"basis": {n: u.cpu() for n, u in basis.items()}, "loss": raw},
        run_dir / "basis.pt",
    )
    write_result(
        run_dir,
        script=__file__,
        args=args,
        label=args.label,
        metrics=res,
        artifacts=["summary.json", "basis.pt"],
        device=device,
    )
    print(f"→ {run_dir}")


if __name__ == "__main__":
    main()
