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
            self.w = torch.nn.Parameter(torch.randn(1024, 512, dtype=torch.bfloat16), requires_grad=False)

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
