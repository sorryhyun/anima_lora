#!/usr/bin/env python3
"""Output side against input side: which one separates a set's shared gradient from sample noise.

Question: does a basis of the gradient's top OUTPUT directions hold the part of the gradient a
set's images share with much less of one sample's energy, as on MOSS (top 8: 0.73 of S, 0.066 of
E, 11x)? About 10x in blocks 18 - 27 -> a LoRA with ``up`` frozen on that basis is worth training.
About 2x, the input side's level there -> closed.
Read: the ``gain`` column below, by block band, over six held-out splits.
Cost: about 15 min for two sets at 4 passes (two backward passes a sample).

No training. For a target linear with weight gradient ``G`` (out x in) of one sample (one image,
one σ, one ε) at the base weights:

- ``S``: the squared norm of the mean gradient, from the product of two groups' means. Groups
  share no image, so it holds no noise term and no term of one image's own direction.
- ``E``: the mean squared norm of one sample's gradient. ``B = (E - S) / S`` is the batch size at
  which signal and noise are level.

Stage 1 sketches the mean gradient of four image groups from both sides (``G Ω`` and ``Ω' G``).
The top singular vectors over two groups are a basis: output directions ``U`` (what ``up`` spans)
from the first, input directions ``V`` (what ``down`` spans) from the second. Stage 2 runs the same
samples again and projects each full ``G`` on the bases that did not see its group:

    share of S in the basis, share of E in the basis, gain = the first over the second

``gain`` is how far the basis cuts B; a random basis reads 1. ``other`` is the basis of the other
sets' gradients. Only the 196 token linears of the blocks are read (adaln is left out: one input
vector an image).

    make daemon-run ARGS="--queue --stall-timeout 600 bench/grad_init/probe_sides.py \
        --artists 'a,b' --gradient_checkpointing"
    .venv/bin/python bench/grad_init/probe_sides.py --selftest     # CPU, planted gradients
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch

from bench._anima import add_common_args, add_model_args, build_anima
from bench._common import make_run_dir, start_heartbeat, write_result
from bench.grad_init.probe_subspace import (
    _BLOCK_RE,
    enumerate_targets,
    latent_tokens,
    module_kind,
    stratified_logit_normal,
)
from library.env import resolve_under_home
from library.io.cache import (
    discover_cached_pairs,
    load_cached_latents,
    load_cached_text_features,
)

GROUPS = 4
FITS = list(itertools.combinations(range(GROUPS), 2))  # the groups a basis is fitted on
PAIRS = FITS
TOP = (1, 2, 4, 8, 16, 32)
R = max(TOP)
BANDS = {"0-11": range(12), "12-17": range(12, 18), "18-27": range(18, 28)}
SIDES = ("out", "in")


class Probe:
    """The accumulators of one set. ``feed`` takes one sample's ``(δ, x)`` of one linear."""

    def __init__(self, shapes: dict[str, tuple[int, int]], q: int, device, seed: int):
        self.q, self.device, self.stage, self.group = q, device, 1, 0
        self.n = [0] * GROUPS
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.omega, self.sketch = {}, {}
        for name, (n_out, n_in) in shapes.items():
            self.omega[name] = {
                "out": torch.randn(n_in, q, generator=gen).to(device),
                "in": torch.randn(n_out, q, generator=gen).to(device),
            }
            self.sketch[name] = {
                "out": torch.zeros(GROUPS, n_out, q, device=device),
                "in": torch.zeros(GROUPS, n_in, q, device=device),
            }
        self.basis, self.mean, self.energy, self.total = {}, {}, {}, {}

    def start_stage2(self, other: dict[str, dict[str, torch.Tensor]]) -> None:
        """Bases: one a fit in ``FITS`` order, then ``other``'s (tested on every group)."""
        for name, sk in self.sketch.items():
            self.basis[name], self.mean[name], self.energy[name] = {}, {}, {}
            self.total[name] = torch.zeros(
                GROUPS, dtype=torch.float64, device=self.device
            )
            for side in SIDES:
                fits = [
                    top_basis(sk[side][list(f)].sum(0).to(self.device)) for f in FITS
                ]
                if other:
                    fits.append(other[name][side].to(self.device))
                self.basis[name][side] = torch.stack(fits)
                free = self.omega[name][side].shape[
                    0
                ]  # the side the basis leaves whole
                k = len(fits)
                self.mean[name][side] = torch.zeros(k, GROUPS, R, free)  # RAM: 4 GB
                self.energy[name][side] = torch.zeros(
                    k, GROUPS, R, dtype=torch.float64, device=self.device
                )
        self.stage, self.n = 2, [0] * GROUPS

    def tested(self, g: int) -> list[int]:
        k = len(next(iter(self.basis.values()))["out"])
        return [i for i in range(k) if i >= len(FITS) or g not in FITS[i]]

    def feed(self, name: str, d: torch.Tensor, x: torch.Tensor) -> None:
        g = self.group
        if self.stage == 1:
            om, sk = self.omega[name], self.sketch[name]
            sk["out"][g].add_(d.T @ (x @ om["out"]))
            sk["in"][g].add_(x.T @ (d @ om["in"]))
            return
        grad = d.T @ x  # (out, in), this sample's gradient
        self.total[name][g] += grad.pow(2).sum(dtype=torch.float64)
        idx = self.tested(g)
        for side, gr in (("out", grad), ("in", grad.T)):
            p = self.basis[name][side][idx].mT @ gr  # (k, R, free side)
            self.mean[name][side][idx, g] += p.cpu()
            self.energy[name][side][idx, g] += p.pow(2).sum(-1, dtype=torch.float64)

    def finish(self, name: str) -> dict:
        """Per fit, top-j cumulative ``S`` and ``E`` inside the basis, with the linear's totals."""
        n = torch.tensor(self.n, dtype=torch.float64)
        sk = {s: self.sketch[name][s].double().cpu() / n.view(-1, 1, 1) for s in SIDES}
        s_pair = {
            (a, b): sum(float((sk[s][a] * sk[s][b]).sum()) for s in SIDES)
            / (2 * self.q)
            for a, b in PAIRS
        }
        total = self.total[name].cpu()
        out = {"own": [], "other": []}
        for k in range(len(self.basis[name]["out"])):
            own = k < len(FITS)
            groups = [g for g in range(GROUPS) if not own or g not in FITS[k]]
            pairs = [p for p in PAIRS if set(p) <= set(groups)]
            count = sum(self.n[g] for g in groups)
            row = {
                "S": sum(s_pair[p] for p in pairs) / len(pairs),
                "E": float(sum(total[g] for g in groups)) / count,
            }
            for side in SIDES:
                m = self.mean[name][side][k].double().cpu() / n.view(-1, 1, 1)
                s = sum((m[a] * m[b]).sum(-1) for a, b in pairs) / len(pairs)
                e = self.energy[name][side][k].cpu()[groups].sum(0) / count
                row[side] = {
                    "S": [float(s[:j].sum()) for j in TOP],
                    "E": [float(e[:j].sum()) for j in TOP],
                }
            out["own" if own else "other"].append(row)
        return out


def top_basis(sketch: torch.Tensor) -> torch.Tensor:
    """The top ``R`` left singular vectors, as columns."""
    return torch.linalg.svd(sketch.float(), full_matrices=False)[0][:, :R]


def pool(rows: list[dict]) -> dict:
    """Sum the linears of one fit."""
    out = {k: sum(r[k] for r in rows) for k in ("S", "E")}
    for side in SIDES:
        out[side] = {
            k: [sum(r[side][k][i] for r in rows) for i in range(len(TOP))]
            for k in ("S", "E")
        }
    return out


def read(per_linear: list[dict], which: str) -> dict | None:
    """Pooled over linears; the median over fits, with the fits' range for the gain."""
    k = len(per_linear[0][which])
    if not k:
        return None
    fits = [pool([p[which][i] for p in per_linear]) for i in range(k)]

    def med(xs):
        return float(torch.tensor(xs, dtype=torch.float64).quantile(0.5))

    out = {
        "S": med([f["S"] for f in fits]),
        "E": med([f["E"] for f in fits]),
        "S_range": [min(f["S"] for f in fits), max(f["S"] for f in fits)],
        "B": med([(f["E"] - f["S"]) / f["S"] for f in fits]),
    }
    for side in SIDES:
        s = [[v / f["S"] for v in f[side]["S"]] for f in fits]
        e = [[v / f["E"] for v in f[side]["E"]] for f in fits]
        gain = [[a / b for a, b in zip(x, y)] for x, y in zip(s, e)]
        cols = range(len(TOP))
        out[side] = {
            "S_share": [med([r[i] for r in s]) for i in cols],
            "E_share": [med([r[i] for r in e]) for i in cols],
            "gain": [med([r[i] for r in gain]) for i in cols],
            "gain_range": [
                [min(r[i] for r in gain), max(r[i] for r in gain)] for i in cols
            ],
        }
    return out


def show(title: str, res: dict | None) -> None:
    if res is None:
        return
    lo, hi = res["S_range"]
    print(
        f"\n{title}: S {res['S']:.3g} ({lo:.3g} - {hi:.3g}), E {res['E']:.3g}, B {res['B']:.1f}"
    )
    for side in SIDES:
        r = res[side]
        cells = [
            f"{s:.2f}|{e:.3f}|{g:.1f} ({a:.1f}-{b:.1f})"
            for s, e, g, (a, b) in zip(
                r["S_share"], r["E_share"], r["gain"], r["gain_range"]
            )
        ]
        print(
            f"  {side:>3} " + "  ".join(f"top{j} {c}" for j, c in zip(TOP, cells)),
            flush=True,
        )


def hook(probe: Probe, targets) -> list:
    def pre(_mod, inputs):
        x = inputs[0]
        if torch.is_grad_enabled() and not x.requires_grad:
            return (x.detach().requires_grad_(True),) + tuple(inputs[1:])
        return None

    def fwd(name):
        def run(_mod, inputs, out):
            if not out.requires_grad:  # the checkpointer's no-grad pass
                return
            x = inputs[0]

            def on_grad(delta):
                with torch.autocast("cuda", enabled=False):
                    probe.feed(
                        name,
                        delta.reshape(-1, delta.shape[-1]).float(),
                        x.detach().reshape(-1, x.shape[-1]).float(),
                    )

            out.register_hook(on_grad)

        return run

    handles = []
    for name, _orig, mod in targets:
        handles.append(mod.register_forward_pre_hook(pre))
        handles.append(mod.register_forward_hook(fwd(name)))
    return handles


def samples(cache_dir: Path, args, device):
    """The schedule of a set: the same images, σ and noise each time it is called. Yields
    ``(image index, σ, noisy latent, text features, padding mask, target velocity)``."""
    pairs = discover_cached_pairs(str(cache_dir))
    if not pairs:
        raise SystemExit(f"no cached pairs under {cache_dir}")
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    pairs = [pairs[i] for i in torch.randperm(len(pairs), generator=gen).tolist()]
    noise_gen = torch.Generator(device=device).manual_seed(args.seed + 1)
    schedule = []
    for _ in range(args.passes):
        sig = stratified_logit_normal(len(pairs), gen)
        schedule += [(j, sig[j]) for j in range(len(pairs))]
    if args.max_samples:
        schedule = schedule[: args.max_samples]
    for j, sigma_cpu in schedule:
        latents = load_cached_latents(pairs[j].npz_path)[0].unsqueeze(0)
        crossattn, _ = load_cached_text_features(pairs[j].te_path, variant=0)
        if crossattn is None or latent_tokens(latents) > args.max_tokens:
            continue
        latents = latents.to(device)
        crossattn = crossattn.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        noise = torch.randn(
            latents.shape, generator=noise_gen, device=device, dtype=latents.dtype
        )
        sigma = sigma_cpu.view(1).to(device)
        s4 = sigma.view(-1, 1, 1, 1)
        noisy = ((1.0 - s4) * latents + s4 * noise).unsqueeze(2).to(torch.bfloat16)
        pad = torch.zeros(
            1, 1, *latents.shape[-2:], dtype=torch.bfloat16, device=device
        )
        yield j, sigma, noisy, crossattn, pad, noise - latents


def run_set(anima, probe: Probe, cache_dir: Path, args, device) -> int:
    """One stage over ``samples``."""
    used, t0 = 0, time.perf_counter()
    for j, sigma, noisy, crossattn, pad, target in samples(cache_dir, args, device):
        noisy.requires_grad_(True)
        probe.group = j % GROUPS
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = anima(noisy, sigma, crossattn, padding_mask=pad)
        loss = torch.nn.functional.mse_loss(pred.squeeze(2).float(), target)
        loss.backward()
        probe.n[probe.group] += 1
        used += 1
        del pred, loss, noisy, crossattn, target
        if used % 16 == 0:
            rate = (time.perf_counter() - t0) / used
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(
                f"  [{cache_dir.name}] stage {probe.stage} {used} "
                f"{rate:.2f} s/sample, peak {peak:.1f} GB",
                flush=True,
            )
    return used


def selftest() -> None:
    """Planted: a rank-1 shared gradient (S 4) in white noise plus noise that leans on the shared
    input direction, so the output side separates the two and the input side does not. 24 linears:
    the total S is a sketch, and one rank-1 linear reads it to about 15 %."""
    torch.manual_seed(0)
    n_out, n_in, samples, linears = 96, 128, 400, 24
    names = [f"m{i}" for i in range(linears)]
    u = torch.nn.functional.normalize(torch.randn(linears, n_out), dim=1)
    v = torch.nn.functional.normalize(torch.randn(linears, n_in), dim=1)
    probe = Probe(dict.fromkeys(names, (n_out, n_in)), 48, torch.device("cpu"), 0)
    dims = {"out": n_out, "in": n_in}
    for stage in (1, 2):
        if stage == 2:
            probe.start_stage2(
                {
                    m: {s: top_basis(torch.randn(d, R)) for s, d in dims.items()}
                    for m in names
                }
            )
        gen = torch.Generator().manual_seed(1)
        for i in range(samples):
            probe.group = i % GROUPS
            probe.n[probe.group] += 1
            for k, m in enumerate(names):
                white = torch.randn(n_out, n_in, generator=gen) * 0.05
                lean = torch.outer(torch.randn(n_out, generator=gen) / n_out**0.5, v[k])
                grad = 2.0 * torch.outer(u[k], v[k]) + white + 3.0 * lean
                probe.feed(m, grad.T, torch.eye(n_in))
    per = [probe.finish(m) for m in names]
    own, rand = read(per, "own"), read(per, "other")
    show("planted, own basis", own)
    show("planted, random basis", rand)
    white = 0.05**2
    e = 4 + 9 + white * n_out * n_in
    want = {
        "out": e / (4 + 9 / n_out + white * n_in),
        "in": e / (4 + 9 + white * n_out),
    }
    print("want: S", 4 * linears, "E", round(e * linears, 1), "top1 gain", want)
    assert abs(own["S"] / (4 * linears) - 1) < 0.1
    assert abs(own["E"] / (e * linears) - 1) < 0.05
    for side, w in want.items():
        assert abs(own[side]["gain"][0] / w - 1) < 0.12, side
        assert 0.6 < rand[side]["gain"][-1] < 1.5, side


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_model_args(parser, vae=False, text_encoder=False)
    add_common_args(parser, include_compile=False)
    parser.add_argument("--artists", type=str, default="")
    parser.add_argument("--cache_root", type=str, default="post_image_dataset/lora")
    parser.add_argument("--sketch_q", type=int, default=64)
    parser.add_argument("--passes", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=0, help="a stage; 0 = all")
    parser.add_argument("--max_tokens", type=int, default=4608)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    start_heartbeat(label="grad_sides")
    artists = [a.strip() for a in args.artists.split(",") if a.strip()]
    cache_root = Path(resolve_under_home(args.cache_root))

    bundle = build_anima(args, adapter=None, train_mode=True)
    anima, device = bundle.anima, bundle.device
    targets = [
        t
        for t in enumerate_targets(anima)
        if _BLOCK_RE.match(t[1]) and not module_kind(t[1]).startswith("adaln")
    ]
    shapes = {n: (m.out_features, m.in_features) for n, _o, m in targets}
    block = {n: int(_BLOCK_RE.match(o).group(1)) for n, o, _ in targets}
    kind = {n: module_kind(o) for n, o, _ in targets}
    print(f"{len(targets)} linears: {sorted(set(kind.values()))}", flush=True)

    probes = {}
    for a in artists:
        probe = probes[a] = Probe(shapes, args.sketch_q, device, args.seed)
        handles = hook(probe, targets)
        run_set(anima, probe, cache_root / a, args, device)
        for h in handles:
            h.remove()
        for name in shapes:  # off the card until stage 2
            probe.sketch[name] = {s: t.cpu() for s, t in probe.sketch[name].items()}
            probe.omega[name] = {s: t.cpu() for s, t in probe.omega[name].items()}
        torch.cuda.empty_cache()

    summary = {}
    run_dir = make_run_dir("grad_init", label=args.label)
    for a in artists:
        probe = probes[a]
        others = [probes[b] for b in artists if b != a]
        other = (
            {
                name: {
                    # each other set's mean sketch, stacked: sets weigh by their own gradient's size
                    s: top_basis(
                        torch.cat(
                            [o.sketch[name][s].sum(0) / args.passes for o in others], 1
                        ).to(device)
                    ).cpu()
                    for s in SIDES
                }
                for name in shapes
            }
            if others
            else {}
        )
        probe.start_stage2(other)
        handles = hook(probe, targets)
        used = run_set(anima, probe, cache_root / a, args, device)
        for h in handles:
            h.remove()
        per = {name: probe.finish(name) for name in shapes}
        res = summary[a] = {"n": used, "groups": probe.n}
        for which in ("own", "other"):
            for label, names in (
                [("all", list(shapes))]
                + [
                    (f"blocks {b}", [n for n in shapes if block[n] in r])
                    for b, r in BANDS.items()
                ]
                + [
                    (f"block {b}", [n for n in shapes if block[n] == b])
                    for b in range(28)
                ]
                + [
                    (
                        f"18-27 {k}",
                        [n for n in shapes if kind[n] == k and block[n] >= 18],
                    )
                    for k in sorted(set(kind.values()))
                ]
            ):
                got = res.setdefault(which, {})[label] = read(
                    [per[n] for n in names], which
                )
                if which == "own" or label.startswith(("all", "blocks")):
                    show(f"[{a}] {which}, {label}", got)
        torch.save(per, run_dir / f"per_linear_{a}.pt")
        for d in (probe.mean, probe.basis, probe.energy, probe.omega):
            d.clear()
        torch.cuda.empty_cache()

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    write_result(
        run_dir,
        script=__file__,
        args=args,
        label=args.label,
        metrics={
            a: {
                w: {k: v for k, v in s[w].items() if k.startswith(("all", "blocks"))}
                for w in ("own", "other")
            }
            for a, s in summary.items()
        },
        artifacts=["summary.json"],
        device=device,
    )
    print(f"→ {run_dir}")


if __name__ == "__main__":
    main()
