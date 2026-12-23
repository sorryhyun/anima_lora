#!/usr/bin/env python3
"""The LoRA gradient split by latent direction: does the latent's low-variance tail carry a set's
shared signal that the loss weighs too little?

Question: a token of the latent is 64 values; the corpus's top 4 directions hold about 0.78 of
the variance, directions 17 - 64 about 0.055, and strokes, glyphs and texture sit in the latter.
Is a set's shared gradient through directions 17 - 64 as clean as the rest's (B no higher) with a
small share of the gradient? Yes -> a LoRA with the loss weighted up on that group is worth
training. B higher at every σ -> the tail holds no hidden signal for a LoRA; closed.
Read: ``B``, ``S`` and ``E`` by direction group and σ bin, two sets.
Cost: about 10 min for two sets at 4 passes (three backward passes a sample).

No training, at the base weights. The velocity error is rotated onto the principal directions of
the corpus's 2 x 2 latent patches; the MSE is then the sum of one loss a direction group, and each
loss gets its own backward pass. For a group's gradient over the 196 token linears of the blocks:

- ``S``: the squared norm of the mean gradient, from products of the means of two image groups.
- ``E``: the mean squared norm of one sample's gradient. ``B = (E - S) / S``.
- ``cos``: the cosine of two groups' shared gradients (cross-group products, no noise term).

    make daemon-run ARGS="--queue --stall-timeout 600 bench/grad_init/probe_latent_dirs.py \
        --artists 'a,b' --gradient_checkpointing"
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
from bench.grad_init.probe_sides import BANDS, GROUPS, PAIRS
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

DIRS = {"1-4": slice(0, 4), "5-16": slice(4, 16), "17-64": slice(16, 64)}
SIGMA_EDGES = (0.4, 0.7)
BINS = ("s<0.4", "0.4-0.7", "s>=0.7")


def patches(z: torch.Tensor) -> torch.Tensor:
    """``(1, 16, H, W)`` -> ``(tokens, 64)``: the DiT's 2 x 2 patch."""
    p = z.float().unfold(2, 2, 2).unfold(3, 2, 2)  # (1, 16, h, w, 2, 2)
    return p.permute(0, 2, 3, 1, 4, 5).reshape(-1, 64)


def corpus_directions(cache_root: Path, tokens: int, seed: int):
    """Principal directions of the cached latents' patches, as columns, with the variances."""
    gen = torch.Generator().manual_seed(seed)
    paths = [p.npz_path for p in discover_cached_pairs(str(cache_root))]
    rows = []
    for path in paths:
        t = patches(load_cached_latents(path)[0].unsqueeze(0))
        rows.append(t[torch.randperm(len(t), generator=gen)[:tokens]])
    cov = torch.cov(torch.cat(rows).double().T)
    val, vec = torch.linalg.eigh(cov)
    return vec.flip(1).float(), val.flip(0), len(paths)


class Recorder:
    """Sketched gradient sums ``Ω' G`` per linear, over (direction, σ bin, image group)."""

    def __init__(self, targets, q: int, device, seed: int):
        self.q = q
        shape = (len(DIRS), len(BINS), GROUPS)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.omega, self.sum, self.sq, self.handles = {}, {}, {}, []
        self.at, self.calls = (0, 0, 0), 0
        self.n = torch.zeros(len(BINS), GROUPS, dtype=torch.float64)
        self.loss = torch.zeros(len(DIRS), len(BINS), dtype=torch.float64)
        for name, _orig, mod in targets:
            self.omega[name] = torch.randn(mod.out_features, q, generator=gen).to(
                device
            )
            self.sum[name] = torch.zeros(*shape, q, mod.in_features, device=device)
            self.sq[name] = torch.zeros(shape, dtype=torch.float64, device=device)
            self.handles.append(mod.register_forward_pre_hook(self.pre))
            self.handles.append(mod.register_forward_hook(self.fwd(name)))

    @staticmethod
    def pre(_mod, inputs):
        x = inputs[0]
        if torch.is_grad_enabled() and not x.requires_grad:
            return (x.detach().requires_grad_(True),) + tuple(inputs[1:])
        return None

    def fwd(self, name):
        def run(_mod, inputs, out):
            if not out.requires_grad:
                return
            x = inputs[0]

            def on_grad(delta):
                with torch.autocast("cuda", enabled=False):
                    d = delta.reshape(-1, delta.shape[-1]).float()
                    xx = x.detach().reshape(-1, x.shape[-1]).float()
                    s = (d @ self.omega[name]).T @ xx
                    self.sum[name][self.at].add_(s)
                    self.sq[name][self.at] += s.pow(2).sum(dtype=torch.float64)
                    self.calls += 1

            out.register_hook(on_grad)

        return run

    def stats(self, name: str) -> dict:
        """``S[pair, dir, dir', bin]`` and ``E[dir, bin]``; bin -1 is every σ together."""
        n = torch.cat([self.n, self.n.sum(0, keepdim=True)])  # (bins + 1, groups)
        total = self.sum[name].double()
        total = torch.cat([total, total.sum(1, keepdim=True)], 1).cpu()
        mean = total / n[None, :, :, None, None].clamp_min(1)
        s = torch.stack(
            [
                torch.einsum("dbqi,ebqi->deb", mean[:, :, a], mean[:, :, b]) / self.q
                for a, b in PAIRS
            ]
        )
        sq = self.sq[name].cpu().sum(-1)
        sq = torch.cat([sq, sq.sum(1, keepdim=True)], 1)
        return {"S": s, "E": sq / n.sum(-1)[None].clamp_min(1) / self.q}


def run_set(anima, rec: Recorder, basis, cache_dir: Path, args, device) -> int:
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
    used, t0 = 0, time.perf_counter()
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
        noisy.requires_grad_(True)
        pad = torch.zeros(
            1, 1, *latents.shape[-2:], dtype=torch.bfloat16, device=device
        )
        b, g = sum(float(sigma_cpu) >= e for e in SIGMA_EDGES), j % GROUPS
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = anima(noisy, sigma, crossattn, padding_mask=pad)
        error = patches(pred.squeeze(2).float() - (noise - latents)) @ basis
        for k, dims in enumerate(DIRS.values()):
            rec.at = (k, b, g)
            loss = error[:, dims].pow(2).sum() / error.numel()
            loss.backward(retain_graph=k < len(DIRS) - 1)
            rec.loss[k, b] += loss.item()
        rec.n[b, g] += 1
        used += 1
        del pred, error, loss, noisy, latents, crossattn, noise
        if used % 16 == 0:
            rate = (time.perf_counter() - t0) / used
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(
                f"  [{cache_dir.name}] {used}/{len(schedule)} {rate:.2f} s/sample, "
                f"peak {peak:.1f} GB",
                flush=True,
            )
    want = used * len(DIRS) * len(rec.sum)
    if rec.calls != want:
        raise SystemExit(f"{rec.calls} gradients recorded, {want} expected")
    return used


def summarise(per: list[dict]) -> dict:
    """Pooled over linears, by σ bin: per direction group S (range over pairs), E, B, cos."""
    s, e = (
        sum(p["S"] for p in per),
        sum(p["E"] for p in per),
    )  # (pair, d, d', bin), (d, bin)
    m = s.mean(0)
    out = {}
    for b, label in enumerate((*BINS, "all")):
        row = {}
        for k, d in enumerate(DIRS):
            sk, ek = float(m[k, k, b]), float(e[k, b])
            row[d] = {
                "S": sk,
                "S_range": [float(s[:, k, k, b].min()), float(s[:, k, k, b].max())],
                "E": ek,
                "B": (ek - sk) / sk if sk > 0 else float("inf"),
                "E_share": ek / float(e[:, b].sum()),
            }
        row["cos"] = {
            f"{a}|{c}": float(
                (m[i, j, b] + m[j, i, b])
                / 2
                / (m[i, i, b].clamp_min(1e-30) * m[j, j, b].clamp_min(1e-30)).sqrt()
            )
            for (i, a), (j, c) in itertools.combinations(enumerate(DIRS), 2)
        }
        out[label] = row
    return out


def show(title: str, res: dict) -> None:
    print(f"\n{title}")
    for label, row in res.items():
        cells = [
            f"{d}: B {r['B']:.0f}, S {r['S']:.2e} ({r['S_range'][0]:.1e} - {r['S_range'][1]:.1e}), "
            f"E share {r['E_share']:.2f}"
            for d, r in row.items()
            if d != "cos"
        ]
        cos = ", ".join(f"{k} {v:.2f}" for k, v in row["cos"].items())
        print(f"  {label:>8}  " + " | ".join(cells) + f" | cos {cos}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_model_args(parser, vae=False, text_encoder=False)
    add_common_args(parser, include_compile=False)
    parser.add_argument("--artists", type=str, required=True)
    parser.add_argument("--cache_root", type=str, default="post_image_dataset/lora")
    parser.add_argument("--sketch_q", type=int, default=32)
    parser.add_argument("--passes", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=0, help="0 = all")
    parser.add_argument("--max_tokens", type=int, default=4608)
    parser.add_argument("--corpus_tokens", type=int, default=400, help="a cached page")
    args = parser.parse_args()
    start_heartbeat(label="latent_dirs")
    artists = [a.strip() for a in args.artists.split(",") if a.strip()]
    cache_root = Path(resolve_under_home(args.cache_root))

    basis, var, pages = corpus_directions(cache_root, args.corpus_tokens, args.seed)
    share = {d: round(float(var[s].sum() / var.sum()), 4) for d, s in DIRS.items()}
    print(f"corpus: {pages} pages, variance share {share}", flush=True)

    bundle = build_anima(args, adapter=None, train_mode=True)
    anima, device = bundle.anima, bundle.device
    basis = basis.to(device)
    targets = [
        t
        for t in enumerate_targets(anima)
        if _BLOCK_RE.match(t[1]) and not module_kind(t[1]).startswith("adaln")
    ]
    block = {n: int(_BLOCK_RE.match(o).group(1)) for n, o, _ in targets}

    summary = {"corpus": {"pages": pages, "variance_share": share}}
    for a in artists:
        rec = Recorder(targets, args.sketch_q, device, args.seed)
        used = run_set(anima, rec, basis, cache_root / a, args, device)
        for h in rec.handles:
            h.remove()
        per = {n: rec.stats(n) for n in rec.sum}
        n_bin = rec.n.sum(1)
        loss = {
            d: [round(float(v), 5) for v in rec.loss[k] / n_bin.clamp_min(1)]
            for k, d in enumerate(DIRS)
        }
        res = summary[a] = {"n": used, "n_bin": n_bin.tolist(), "loss_by_bin": loss}
        print(f"\n[{a}] n {used}, by σ bin {n_bin.tolist()}, loss by σ bin {loss}")
        for label, names in [("all blocks", list(per))] + [
            (f"blocks {b}", [n for n in per if block[n] in r]) for b, r in BANDS.items()
        ]:
            res[label] = summarise([per[n] for n in names])
            show(f"[{a}] {label}", res[label])
        rec.sum.clear()
        rec.omega.clear()
        del rec
        torch.cuda.empty_cache()

    run_dir = make_run_dir("grad_init", label=args.label)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    write_result(
        run_dir,
        script=__file__,
        args=args,
        label=args.label,
        metrics=summary,
        artifacts=["summary.json"],
        device=device,
    )
    print(f"→ {run_dir}")


if __name__ == "__main__":
    main()
