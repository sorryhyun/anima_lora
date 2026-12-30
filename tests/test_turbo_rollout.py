"""Invariant tests for the turbo student rollout (``steps.student_rollout``).

* With the anchor on, the step-0 term is backwarded inside, the steps before the
  grad step run under no_grad, and x_pred's graph covers step g only.
* ``v_target=None`` (``div_weight = 0``) drops the anchor term and step 0 runs
  under no_grad.
* ``dmd.p_last`` draws the grad step, and ``dmd.band`` moves the fake's levels
  into the grad step's interval.
* ``dmd.dm_palette_weight`` scales the DM signal on the palette directions alone,
  and ``dmd.dm_palette_schedule = "cosine"`` raises it to 1 over the run.
* The config refuses the keys of the removed rollout variants.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from library.training.palette_loss import palette_dirs
from library.anima.turbo.config import (
    _FIELDS,
    DEFAULT_CONFIG,
    DERIVED_DEFAULTS,
    build_argparser,
    flat_keys,
    resolve_config,
    unread_keys,
)
from library.config.io import toml_get
from library.config.resolved import load_toml
from library.env import resolve_under_home
from library.anima.turbo.steps import (
    dmd_surrogate,
    draw_grad_step,
    grad_step_band,
    sample_fake_tau,
    student_rollout,
)

SIGMAS = [1.0, 0.75, 0.5, 0.0]
DIV_W = 0.1


def _resolve(cli: list[str] | None = None, cfg: dict | None = None):
    args = build_argparser().parse_args(cli or [])
    return resolve_config(args, cfg or {})


def _cfg(**over):
    return dataclasses.replace(_resolve(), div_weight=DIV_W, **over)


class _Student(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor(0.5))

    def v(self, x, sigma: float):
        return self.w * torch.tanh(x) + 0.1 * sigma


def _ctx(net: _Student, calls: list):
    def forward(view, x, sig, c, no_grad):
        assert view == "student"
        calls.append((round(float(sig[0]), 4), no_grad))
        with torch.no_grad() if no_grad else torch.enable_grad():
            return net.v(x, float(sig[0]))

    return SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.float32, forward=forward
    )


def _inputs():
    torch.manual_seed(0)
    return torch.randn(2, 4, 4, 4), torch.randn(2, 4, 4, 4), torch.randn(2, 3, 8)


def test_refinement_step_is_dpdmd():
    net, calls = _Student(), []
    eps, v_target, c = _inputs()
    roll = student_rollout(_ctx(net, calls), _cfg(), eps, v_target, SIGMAS, 2, c, 2)

    assert calls == [(1.0, False), (0.75, True), (0.5, False)]
    assert roll.s_g == 0.5

    ref = _Student()
    e = eps.detach()
    v0 = ref.v(e, 1.0)
    div = nn.functional.mse_loss(v0, v_target)
    (g_div,) = torch.autograd.grad(DIV_W * div, ref.w)
    assert torch.allclose(net.w.grad, g_div)  # backwarded inside
    assert torch.allclose(roll.div_loss, div)

    with torch.no_grad():
        x1 = e - 0.25 * v0
        x2 = x1 - 0.25 * ref.v(x1, 0.75)
    x_pred = x2 - 0.5 * ref.v(x2, 0.5)
    assert torch.allclose(roll.x_pred, x_pred)

    # The DM grad reaches the weight through step g only.
    net.w.grad = None
    roll.x_pred.sum().backward()
    (g_dm,) = torch.autograd.grad(x_pred.sum(), ref.w)
    assert torch.allclose(net.w.grad, g_dm)


def test_anchor_off():
    net, calls = _Student(), []
    eps, _, c = _inputs()
    roll = student_rollout(_ctx(net, calls), _cfg(), eps, None, SIGMAS, 1, c, 2)

    assert float(roll.div_loss) == 0.0
    assert net.w.grad is None
    assert calls == [(1.0, True), (0.75, False)]  # step 0 keeps no graph
    roll.x_pred.sum().backward()
    assert net.w.grad is not None


@pytest.mark.parametrize(
    "cfg",
    [
        {"dpdmd": {"dm_first_step": True}},
        {"dpdmd": {"rollout_grad": True}},
        {"dpdmd": {"teacher_handoff": True}},
        {"dmd": {"dynamic_schedule": True}},
        {"gan": {"weight_gen": 0.03}},
        {"cdm": {"weight": 1.0}},
    ],
)
def test_removed_keys_are_refused(cfg):
    with pytest.raises(ValueError, match="removed from the turbo loop"):
        _resolve(cfg=cfg)


def test_removed_keys_at_their_only_value_load():
    c = _resolve(cfg={"dpdmd": {"dm_first_step": False}, "gan": {"weight_gen": 0.0}})
    assert c.k_anchor == 7 and c.teacher_anchor_steps == 28


def test_grad_step_draw():
    torch.manual_seed(0)
    uniform = [draw_grad_step(4, 0.0) for _ in range(600)]
    assert set(uniform) == {1, 2, 3}
    torch.manual_seed(0)
    half = [draw_grad_step(4, 0.5) for _ in range(2000)]
    assert set(half) == {1, 2, 3}
    assert 0.45 < half.count(3) / len(half) < 0.55
    assert {draw_grad_step(4, 1.0) for _ in range(50)} == {3}
    assert {draw_grad_step(2, 0.5) for _ in range(50)} == {1}  # one refinement step


def test_band_levels_lie_in_the_grad_step_interval():
    sigmas = [1.0, 0.9, 0.75, 0.5, 0.0]
    ctx = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)
    for g in (1, 2, 3):
        lo, hi = grad_step_band(sigmas, g)
        assert (lo, hi) == (sigmas[g + 1], sigmas[g])
        tau = sample_fake_tau(ctx, _cfg(), 256, (lo, hi))
        assert float(tau.min()) >= lo and float(tau.max()) <= hi
    tau = sample_fake_tau(ctx, _cfg(), 256)
    assert float(tau.min()) < 0.5 < float(tau.max())


def test_p_last_is_bounded():
    with pytest.raises(ValueError, match="p_last"):
        _resolve(cfg={"dmd": {"p_last": 1.5}})
    c = _resolve(cfg={"dmd": {"p_last": 0.5, "band": True}})
    assert c.p_last == 0.5 and c.band


@pytest.mark.parametrize("band", [(0.75, 0.9), (0.0, 0.5)])
def test_dm_palette_weight_scales_that_part_of_the_signal(band):
    x_pred = torch.randn(2, 16, 8, 6, generator=torch.Generator().manual_seed(0))
    ctx = SimpleNamespace(
        device=torch.device("cpu"),
        dtype=torch.float32,
        teacher_cfg_velocity=lambda x, t, c, c_null: x * 1.5,
        forward=lambda view, x, t, c, no_grad: torch.tanh(x),
    )

    def signal(weight, schedule="constant", at=0.0):
        torch.manual_seed(3)
        cfg = _cfg(
            dm_x0_norm=True, dm_palette_weight=weight, dm_palette_schedule=schedule
        )
        g = dmd_surrogate(ctx, cfg, x_pred, None, None, 2, band, at).grad_signal
        p = g.unfold(2, 2, 2).unfold(3, 2, 2).permute(0, 2, 3, 1, 4, 5)
        p = p.reshape(2, -1, 64)
        on = p @ palette_dirs(g.device)
        return on, p - on @ palette_dirs(g.device).T

    (on, rest), (on_w, rest_w) = signal(1.0), signal(0.3)
    torch.testing.assert_close(on_w, 0.3 * on, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(rest_w, rest, atol=1e-5, rtol=1e-4)
    for at, w in ((0.0, 0.3), (0.5, 0.65), (1.0, 1.0)):
        on_w, rest_w = signal(0.3, "cosine", at)
        torch.testing.assert_close(on_w, w * on, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(rest_w, rest, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(signal(0.3, at=1.0)[0], 0.3 * on, atol=1e-5, rtol=1e-4)


def test_code_defaults_are_the_shipped_config():
    """A key left out of a config, or put in the wrong section, runs turbo.toml's value."""
    shipped = load_toml(str(resolve_under_home(DEFAULT_CONFIG)))
    assert unread_keys(shipped) == {}
    code = {f.metadata["toml"]: f.default for f in _FIELDS.values()}
    keys = set(flat_keys(shipped))
    assert DERIVED_DEFAULTS <= keys | {"network.fake_adaln"}
    differ = {
        k: (code[k], toml_get(shipped, k, None))
        for k in keys - DERIVED_DEFAULTS
        if code[k] != toml_get(shipped, k, None)
    }
    assert differ == {}


def test_misplaced_key_is_named():
    cfg = {"student_steps": 8, "network": {"nothing": 1}, "gan": {"weight_gen": 0.0}}
    assert unread_keys(cfg) == {
        "student_steps": "dmd.student_steps",
        "network.nothing": "",
    }
