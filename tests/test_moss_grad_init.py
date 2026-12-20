"""``up_init grad`` (``library/moss/training/grad_init.py``) on a toy adapter: a shared
output direction planted under per-sample noise comes out as ``up``'s first column."""

import math

import torch

from library.lines.adapters import LoRAAdapter
from library.moss.training.grad_init import TOP, set_from_sketch, sketch


def test_sketch_puts_the_shared_direction_first():
    torch.manual_seed(0)
    n_in, n_out, rank, passes = 24, 16, 4, 400
    adapter = LoRAAdapter(n_in, n_out, rank, alpha=4.0, dtype=torch.float32)
    shared = torch.nn.functional.normalize(torch.randn(n_out), dim=0)
    gen = torch.Generator().manual_seed(1)
    x_bar = torch.randn(n_in)  # the shared pull rides on a common input, as on the DiT

    def loss_at(_i):
        x = x_bar + torch.randn(8, n_in, generator=gen)
        y = adapter(x, torch.zeros(8, n_out))
        # every sample pulls along `shared`; its own direction is three times as long
        own = 3.0 * torch.nn.functional.normalize(
            torch.randn(n_out, generator=gen), dim=0
        )
        return (y * (shared + own)).sum()

    adapters = {"a": adapter}
    sums = sketch(adapters, passes, loss_at)
    assert adapter.up.weight.grad is None and adapter.down.weight.grad is None
    share = set_from_sketch(adapters, sums)

    up = adapter.up.weight
    assert abs(torch.dot(up[:, 0], shared).item()) * math.sqrt(3.0) > 0.95
    assert torch.allclose(up.norm(dim=0), torch.full((rank,), 1 / math.sqrt(3.0)))
    assert torch.allclose(up.T @ up, torch.eye(rank) / 3.0, atol=1e-5)
    assert not adapter.down.weight.any()
    assert TOP >= rank and abs(share - 1.0) < 1e-6  # rank 4 < TOP: all in the top
    x = torch.randn(2, n_in)
    assert not adapter(x, torch.zeros(2, n_out)).any()  # the run still starts at Base
