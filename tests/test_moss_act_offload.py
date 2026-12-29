"""CPU unit tests for MOSS host-pinned activation offloading (ActOffload)."""

from __future__ import annotations

import pytest
import torch

from library.moss.act_offload import ActOffload, _check_host_ram, attach_act_offload
from library.moss.requests import TrainRequest


def test_train_request_act_offload_blocks_cli():
    req_default = TrainRequest.from_argv([])
    assert req_default.act_offload_blocks == 0
    req_set = TrainRequest.from_argv(["--act_offload_blocks", "36"])
    assert req_set.act_offload_blocks == 36


def test_check_host_ram_refuses_oversized_pin():
    with pytest.raises(RuntimeError, match="refusing to pin"):
        _check_host_ram(1024**4, headroom_gb=4.0)


def test_act_offload_empty_block_prefetch_and_close_restores_forward(monkeypatch):
    class _DummyStream:
        def synchronize(self):
            pass

    monkeypatch.setattr(torch, "Stream", lambda device=None: _DummyStream())

    class _DummyBlock:
        def forward(self, x, rope):
            return x + 1

    blocks = [_DummyBlock(), _DummyBlock(), _DummyBlock()]
    orig = [b.forward for b in blocks]
    off = attach_act_offload(blocks, 2, torch.device("cpu"))
    assert isinstance(off, ActOffload)
    assert blocks[0].forward is not orig[0]

    # Empty block 0 (used == 0 / host is None) must be skipped without TypeError.
    off.used = [0, 4096]
    off.host = [None, torch.empty(4096, dtype=torch.uint8)]
    off.start(0, avoid=1)
    assert off.pending is None

    # close() must be idempotent and restore original block.forward callables.
    off.close()
    off.close()
    assert [b.forward for b in blocks] == orig


def test_act_offload_skips_frozen_parameters_and_param_storages(monkeypatch):
    """Frozen nn.Parameters (and plain tensor views sharing their storage, e.g. under
    torch.compile) must never be offloaded, preventing races with block swapping."""

    class _DummyStream:
        def synchronize(self):
            pass

    monkeypatch.setattr(torch, "Stream", lambda device=None: _DummyStream())

    class _FrozenBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Large enough (> MIN_BYTES) to trigger offloading if not skipped
            self.w = torch.nn.Parameter(
                torch.randn(1024, 512, dtype=torch.bfloat16), requires_grad=False
            )

        def forward(self, x, rope):
            # Save a plain view of the frozen parameter in autograd graph
            return x @ self.w.detach().t()

    blk = _FrozenBlock()
    off = attach_act_offload([blk], 1, torch.device("cpu"))
    try:
        x = torch.randn(4, 512, dtype=torch.bfloat16, requires_grad=True)
        rope = torch.zeros(1)
        _ = blk.forward(x, rope)
        assert off.used[0] == 0 and off.host[0] is None
    finally:
        off.close()


def test_act_offload_refuses_a_run_whose_activations_are_overwritten(monkeypatch):
    class _DummyStream:
        def synchronize(self):
            pass

    monkeypatch.setattr(torch, "Stream", lambda device=None: _DummyStream())
    off = ActOffload(1, torch.device("cpu"))
    try:
        off.runs[0] = 2
        with pytest.raises(RuntimeError, match="ran forward again before the backward"):
            off.get(0, 1, 0)
    finally:
        off.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_act_offload_gradients_and_slots_on_the_card():
    """Same gradients as without the offload, over lengths that grow and shrink; the staging slots are
    off the card at the end of each forward and the last offloaded block is fetched ahead."""

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(1024, 1024, bias=False)
            self.b = torch.nn.Linear(1024, 1024, bias=False)

        def forward(self, x, rope):
            return x + self.b(torch.tanh(self.a(x)))

    torch.manual_seed(0)
    dev = torch.device("cuda")
    blocks = torch.nn.ModuleList([_Block() for _ in range(6)]).to(dev)
    rope = torch.zeros(1, device=dev)

    def run(x):
        for block in blocks:
            x = block.forward(x, rope)
        return x.square().mean()

    def grads(x, check=None):
        blocks.zero_grad()
        loss = run(x)
        if check is not None:
            check()
        loss.backward()
        return [p.grad.clone() for p in blocks.parameters()]

    xs = [torch.randn(1, n, 1024, device=dev) for n in (1024, 2048, 512, 2048)]
    plain = [grads(x) for x in xs]
    off = attach_act_offload(blocks, 4, dev)
    try:

        def slots_free():
            assert all(s is None for s in off.slots)

        for x, want in zip(xs, plain):
            for got, ref in zip(grads(x, slots_free), want, strict=True):
                assert torch.equal(got, ref)
        assert off.bytes > 0 and off.cold == 0
        first, second = run(xs[0]), run(xs[1])
        second.backward()
        with pytest.raises(RuntimeError, match="ran forward again"):
            first.backward()
    finally:
        off.close()
