"""The per-step path reads nothing back from the GPU between log steps: the loss
recorder's deferred read, the σ-band clip and the caption dropout."""

import argparse
import random

import pytest
import torch

from library.anima.strategy import AnimaTextEncodingStrategy
from library.training.grad_clip import GradClipper
from library.training.loss_recorder import LossRecorder


def test_deferred_losses_match_floats():
    rng = random.Random(0)
    a, b = LossRecorder(), LossRecorder()
    for epoch in range(3):
        for step in range(LossRecorder.MAX_PENDING + 7):
            loss = torch.tensor(rng.random())
            a.add(epoch=epoch, step=step, loss=loss.item())
            b.add(epoch=epoch, step=step, loss=loss)
            if step % 4 == 3:
                assert b.last == loss.item()
                assert a.moving_average == b.moving_average
    assert a.moving_average == b.moving_average
    assert a.loss_list == b.loss_list


def test_recorder_reads_back_only_on_demand():
    rec = LossRecorder()
    for step in range(5):
        rec.add(epoch=0, step=step, loss=torch.tensor(float(step)))
    assert len(rec._pending) == 5 and rec.loss_list == []
    assert rec.last == 4.0 and rec._pending == []


@pytest.mark.parametrize("uncond_len", [4, 6, 9])
def test_dropout_writes_uncond_rows(monkeypatch, uncond_len):
    B, S, D = 5, 6, 3
    x = torch.randn(B, S, D, dtype=torch.bfloat16)
    before = x.clone()
    u = torch.randn(1, uncond_len, D)
    monkeypatch.setattr(torch, "rand", lambda *a, **k: torch.full((B,), 0.5))
    rates = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0])
    strategy = AnimaTextEncodingStrategy.__new__(AnimaTextEncodingStrategy)
    strategy.apply_caption_dropout_inplace(
        rates, crossattn_emb=x, uncond_crossattn_emb=u
    )
    want = torch.zeros(S, D)
    want[: min(S, uncond_len)] = u[0, :S]
    for i, r in enumerate(rates.tolist()):
        assert torch.equal(x[i], want.to(x.dtype) if r else before[i])


def _step(device, clip, rec, i):
    grads = [torch.ones(8, 4, device=device), torch.ones(16, device=device)]
    clip.clip_(grads, scale=2, sigma=torch.rand(1, device=device))
    x = torch.zeros(1, 6, 3, device=device)
    AnimaTextEncodingStrategy.__new__(
        AnimaTextEncodingStrategy
    ).apply_caption_dropout_inplace(
        torch.full((1,), 0.5, device=device),
        crossattn_emb=x,
        uncond_crossattn_emb=torch.ones(1, 6, 3, device=device),
    )
    rec.add(epoch=0, step=i, loss=x.mean())


def _clipper():
    return GradClipper(mode="median", max_norm=1.0, warmup=2, sigma_edges=[0.4, 0.8])


def test_step_has_no_data_dependent_read():
    from torch._subclasses.fake_tensor import FakeTensorMode

    # A fake tensor raises on .item(), hidden ones included.
    with FakeTensorMode():
        clip, rec = _clipper(), LossRecorder()
        for i in range(6):
            _step("cpu", clip, rec, i)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_step_does_not_synchronize_cuda():
    clip, rec = _clipper(), LossRecorder()
    _step("cuda", clip, rec, 0)  # builds the band buffers from host lists
    torch.cuda.set_sync_debug_mode("error")
    try:
        for i in range(1, 8):
            _step("cuda", clip, rec, i)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert len(rec._pending) == 8


@pytest.mark.parametrize("pin", [True, False])
def test_batches_copy_async_only_from_pinned_memory(tmp_path, pin):
    from accelerate.state import AcceleratorState

    from library.runtime.accelerator import prepare_accelerator

    args = argparse.Namespace(
        log_with=None,
        logging_dir=None,
        output_name="t",
        gradient_accumulation_steps=2,
        mixed_precision="no",
        wandb_api_key=None,
        dataloader_pin_memory=pin,
    )
    AcceleratorState._reset_state(reset_partial_state=True)
    try:
        assert prepare_accelerator(args).non_blocking is pin
    finally:
        AcceleratorState._reset_state(reset_partial_state=True)
