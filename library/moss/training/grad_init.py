"""``TrainRequest.up_init = "grad"``: start each LoRA's ``up`` on the set's shared
output directions.

A fresh LoRA (``down`` at its init, ``up`` zero) has a zero delta, and ``up``'s
gradient is ``scale · G · downᵀ``: ``G``, the base linear's weight gradient, seen
through a random rank-r slice of the input side. Summed over a few hundred samples
at the base weights, the sample-specific part cancels and what stays is the set's
shared gradient, which sits in a few output directions of each linear and those
directions differ between sets (private experiment). ``up`` takes the top-rank left
singular vectors of that sum, each column at the kaiming ``down``'s row norm
``1/√3``, and ``down`` goes to zero: the delta is still zero, ``down`` trains first
(on ``Uᵀ G``) and both factors train from there.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import torch

from library.lines.adapters import LoRAAdapter

TOP = 8  # the share of the sum's energy in its top directions, logged as a check


def lora_adapters(network) -> dict[str, LoRAAdapter]:
    """The network's LoRA pairs (the modulation and reference adapters included)."""
    return {
        name: a for name, a in network.adapters.items() if isinstance(a, LoRAAdapter)
    }


def sketch(
    adapters: dict[str, LoRAAdapter],
    passes: int,
    loss_at: Callable[[int], torch.Tensor],
) -> dict[str, torch.Tensor]:
    """``passes`` backward passes of ``loss_at(i)``, no update: each adapter's summed
    ``up`` gradient (``(out, rank)`` fp32). Every adapter's ``.grad`` is cleared
    before and after."""
    params = [p for a in adapters.values() for p in a.parameters()]
    for p in params:
        p.grad = None
    t0 = time.time()
    for i in range(passes):
        loss_at(i).backward()
        if i == 0:
            t0 = time.time()  # the first pass carries the allocator warm-up
    with torch.no_grad():
        sums = {
            name: a.up.weight.grad.detach().float().clone()
            if a.up.weight.grad is not None
            else torch.zeros_like(a.up.weight, dtype=torch.float32)
            for name, a in adapters.items()
        }
    for p in params:
        p.grad = None
    if passes > 1:
        print(
            f"grad sketch: {passes} passes, {(time.time() - t0) / (passes - 1):.2f} s each",
            flush=True,
        )
    return sums


@torch.no_grad()
def set_from_sketch(
    adapters: dict[str, LoRAAdapter], sums: dict[str, torch.Tensor]
) -> float:
    """``up`` ← the top-rank left singular vectors of each sum at column norm
    ``1/√3``, ``down`` ← 0. Returns the mean share of a sum's squared norm in its
    top ``TOP`` directions (a set with no shared direction reads near ``TOP / rank``)."""
    shares = []
    for name, a in adapters.items():
        g = sums[name].to(a.up.weight.device)
        rank = a.up.weight.shape[1]
        u, s, _ = torch.linalg.svd(g, full_matrices=False)
        energy = s.pow(2)
        if energy.sum() > 0:
            shares.append((energy[:TOP].sum() / energy.sum()).item())
        a.up.weight.copy_(u[:, :rank] / math.sqrt(3.0))
        a.down.weight.zero_()
    return sum(shares) / max(1, len(shares))


def grad_up_init(network, passes: int, loss_at: Callable[[int], torch.Tensor]) -> None:
    """:func:`sketch` then :func:`set_from_sketch` over the network's LoRA pairs."""
    adapters = lora_adapters(network)
    share = set_from_sketch(adapters, sketch(adapters, passes, loss_at))
    print(
        f"up_init grad: {len(adapters)} adapters, top {TOP} directions hold "
        f"{share:.2f} of the summed gradient (mean); down = 0",
        flush=True,
    )
