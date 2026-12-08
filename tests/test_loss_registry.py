"""Smoke tests for the M1 loss registry / composer.

Asserts the set of active losses built from each method config matches the
intended pre-refactor behavior. No forward pass — these run with a fake
network object because the composer's activation logic only inspects
attribute presence.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

from library.training import (
    LossComposer,
    build_loss_composer,
)


def _make_args(**overrides) -> argparse.Namespace:
    base = dict(
        method="lora",
        loss_type="l2",
        masked_loss=False,
        multiscale_loss_weight=0.0,
        functional_loss_weight=0.0,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def _net(**attrs) -> SimpleNamespace:
    # Composer reads `_balance_loss_weight`.
    defaults = {"_balance_loss_weight": 0.0}
    defaults.update(attrs)
    return SimpleNamespace(**defaults)


def test_lora_composer_is_flow_match_only():
    args = _make_args(method="lora")
    composer = build_loss_composer(args, _net())
    assert isinstance(composer, LossComposer)
    assert composer.active_losses == ["flow_match"]


def test_hydra_balance_activates_when_network_requests_it():
    args = _make_args(method="lora")
    composer = build_loss_composer(args, _net(_balance_loss_weight=0.01))
    assert "hydra_balance" in composer.active_losses
    assert "flow_match" in composer.active_losses


def test_adapter_terms_follow_the_network_flag():
    args = _make_args(method="lora")
    assert "adapter_terms" not in build_loss_composer(args, _net()).active_losses
    on = build_loss_composer(args, _net(_adapter_terms_on=True))
    assert on.active_losses == ["flow_match", "adapter_terms"]


def test_adapter_terms_sum_what_the_adapter_weighted():
    import torch

    from library.training.losses import LOSS_REGISTRY

    pred = torch.zeros(2, 4)
    ctx = SimpleNamespace(
        is_train=True,
        model_pred=pred,
        aux={"adapter_terms": {"a": torch.tensor(0.25), "b": torch.tensor(0.5)}},
    )
    assert float(LOSS_REGISTRY["adapter_terms"](ctx)) == 0.75
    ctx.aux = {}
    assert float(LOSS_REGISTRY["adapter_terms"](ctx)) == 0.0


def test_external_method_adapter_resolves_from_its_spec():
    import pytest

    from library.training.method_adapter import resolve_adapters
    from library.training.repa import REPAMethodAdapter

    net = _net(_ext_adapters=("library.training.repa:REPAMethodAdapter",))
    (adapter,) = resolve_adapters(_make_args(), net)
    assert isinstance(adapter, REPAMethodAdapter)
    with pytest.raises(RuntimeError, match="does not import"):
        resolve_adapters(_make_args(), _net(_ext_adapters=("no_such_pkg.mod:X",)))
