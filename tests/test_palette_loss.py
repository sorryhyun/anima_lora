"""``--palette_loss_weight``: the part of the error on the palette directions is weighted at
sigma >= 0.5 in training, and nowhere else."""

from __future__ import annotations

import argparse

import pytest
import torch

from library.config.experimental_args import add_experimental_arguments
from library.training.losses import LOSS_REGISTRY, LossContext
from library.config.io import load_method_preset
from library.training.palette_loss import damp_palette, palette_dirs, palette_weight

SIGMA = torch.tensor([0.2, 0.49, 0.5, 0.9])


def _ctx(weight, is_train=True, loss_type="l2") -> LossContext:
    gen = torch.Generator().manual_seed(0)
    pred, target = torch.randn(2, 4, 16, 8, 6, generator=gen)
    args = argparse.Namespace(
        loss_type=loss_type, masked_loss=False, vr_loss_weight=1.0
    )
    if weight is not None:
        args.palette_loss_weight = weight
    return LossContext(
        args=args,
        batch={},
        model_pred=pred,
        target=target,
        timesteps=SIGMA,
        weighting=None,
        huber_c=None,
        loss_weights=torch.ones(4),
        network=object(),
        is_train=is_train,
    )


def _palette_energy(error: torch.Tensor) -> torch.Tensor:
    """Per-sample squared error on the palette directions, by the patch order of the DiT."""
    p = error.unfold(2, 2, 2).unfold(3, 2, 2).permute(0, 2, 3, 1, 4, 5)
    return (
        (p.reshape(len(error), -1, 64) @ palette_dirs(error.device)).pow(2).sum((1, 2))
    )


def test_directions_are_orthonormal():
    d = palette_dirs(torch.device("cpu"))
    assert d.shape == (64, 4)
    torch.testing.assert_close(d.T @ d, torch.eye(4), atol=1e-5, rtol=0)


def test_weight_scales_the_palette_part_from_sigma_half():
    ctx = _ctx(0.3)
    error = ctx.model_pred - ctx.target
    cut = 0.7 * _palette_energy(error) * (SIGMA >= 0.5)
    want = (error.pow(2).sum((1, 2, 3)) - cut) / error[0].numel()
    got = LOSS_REGISTRY["flow_match"](ctx)
    torch.testing.assert_close(got, want)
    plain = LOSS_REGISTRY["flow_match"](_ctx(None))
    torch.testing.assert_close(got[:2], plain[:2])
    assert (got[2:] < plain[2:]).all()


@pytest.mark.parametrize("ctx", [_ctx(1.0), _ctx(0.3, is_train=False)])
def test_off_and_validation_keep_the_plain_loss(ctx):
    plain = LOSS_REGISTRY["flow_match"](_ctx(None))
    assert torch.equal(LOSS_REGISTRY["flow_match"](ctx), plain)


def test_the_gradient_is_weighted_too():
    error = torch.randn(1, 16, 4, 4, generator=torch.Generator().manual_seed(1))
    error.requires_grad_()
    damp_palette(error, torch.tensor([0.8]), 0.3).pow(2).sum().backward()
    torch.testing.assert_close(
        _palette_energy(error.grad / 2), 0.09 * _palette_energy(error.detach())
    )


def test_the_control_variate_loss_takes_the_weight():
    ctx = _ctx(0.3)
    ctx.aux["vr"] = {"z": torch.zeros_like(ctx.target), "state": {}}
    torch.testing.assert_close(
        LOSS_REGISTRY["flow_matching_vr"](ctx), LOSS_REGISTRY["flow_match"](_ctx(0.3))
    )


def test_the_cosine_schedule_ends_on_the_plain_loss():
    at = [palette_weight(0.3, "cosine", p) for p in (0.0, 0.25, 0.5, 1.0)]
    assert at == pytest.approx([0.3, 0.4025, 0.65, 1.0], abs=1e-4)
    assert at[-1] == 1.0
    assert palette_weight(0.3, "constant", 0.9) == 0.3

    def loss(weight, schedule, progress):
        ctx = _ctx(weight)
        ctx.args.palette_loss_schedule, ctx.progress = schedule, progress
        return LOSS_REGISTRY["flow_match"](ctx)

    half = loss(0.3, "cosine", 0.5)
    torch.testing.assert_close(half, loss(0.65, "constant", 0.5))
    assert torch.equal(
        loss(0.3, "cosine", 1.0), LOSS_REGISTRY["flow_match"](_ctx(None))
    )


def test_the_flag_alone_is_off_and_lora_configs_turn_it_on():
    parser = argparse.ArgumentParser()
    add_experimental_arguments(parser)
    args = parser.parse_args([])
    assert (args.palette_loss_weight, args.palette_loss_schedule) == (1.0, "constant")
    for method, subdir in [
        ("lora", "methods"),
        ("soup", "methods"),
        ("lora", "gui-methods"),
    ]:
        cfg = load_method_preset(method, "default", methods_subdir=subdir)
        assert (cfg["palette_loss_weight"], cfg["palette_loss_schedule"]) == (
            0.3,
            "cosine",
        )
    for subdir in ("methods", "gui-methods"):  # its tasks can be about colour
        cfg = load_method_preset("easycontrol", "default", methods_subdir=subdir)
        assert cfg["palette_loss_weight"] == 1.0
