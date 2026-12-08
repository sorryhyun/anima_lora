"""The adaln extension knobs of the plain LoRA network (``train_adaln_down``,
``train_final``; base.toml, off by default).

* Off: only the adaln up-projections join the attn + MLP set (``train_adaln``).
* ``train_adaln_down`` adds the fused adaln down-projection at the adaln rank and
  alpha; it needs ``train_adaln``.
* ``train_final`` adds ``final_layer.linear`` at rank min(network_dim, 64), alpha by
  the √r law.

No GPU, no DiT: a one-Block tiny module whose class names are the ones
``ANIMA_TARGET_REPLACE_MODULE`` matches.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from networks.lora_anima.factory import create_network

IN, ADALN_IN = 8, 4


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp_layer1 = nn.Linear(IN, IN, bias=False)
        self.adaln_fused_down = nn.Linear(IN, 3 * ADALN_IN, bias=False)
        self.adaln_up_self_attn = nn.Linear(ADALN_IN, 3 * IN, bias=False)
        self.adaln_up_cross_attn = nn.Linear(ADALN_IN, 3 * IN, bias=False)
        self.adaln_up_mlp = nn.Linear(ADALN_IN, 3 * IN, bias=False)


class FinalLayer(nn.Module):
    def __init__(self, rows: int) -> None:
        super().__init__()
        self.linear = nn.Linear(IN, rows, bias=False)


class _TinyDiT(nn.Module):
    def __init__(self, final_rows: int = 64) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([Block()])
        self.final_layer = FinalLayer(final_rows)


def _make(**kwargs) -> dict:
    torch.manual_seed(0)
    unet = _TinyDiT(kwargs.pop("final_rows", 64))
    net = create_network(
        multiplier=1.0,
        network_dim=kwargs.pop("dim", 4),
        network_alpha=kwargs.pop("alpha", 4.0),
        vae=None,
        text_encoders=[],
        unet=unet,
        **kwargs,
    )
    return {m.lora_name: m for m in net.unet_loras}


def test_off_by_default():
    mods = _make(train_adaln=True)
    assert sum("adaln_up_" in n for n in mods) == 3
    assert not any("adaln_fused_down" in n or "final_layer" in n for n in mods)


def test_adaln_down_at_the_adaln_rank():
    mods = _make(train_adaln=True, adaln_rank=2, adaln_alpha=3.0, train_adaln_down=True)
    down = [m for n, m in mods.items() if "adaln_fused_down" in n]
    assert len(down) == 1
    assert down[0].lora_dim == 2 and float(down[0].alpha) == 3.0


def test_adaln_down_needs_train_adaln():
    with pytest.raises(ValueError, match="train_adaln_down requires"):
        _make(train_adaln=False, train_adaln_down=True)


def test_final_layer_rank_is_capped():
    mods = _make(dim=128, alpha=64.0, train_final=True)
    (final,) = [m for n, m in mods.items() if "final_layer" in n]
    assert final.lora_dim == 64
    assert float(final.alpha) == pytest.approx(64.0 * math.sqrt(64 / 128))
    small = _make(dim=4, alpha=4.0, train_final=True)
    (final,) = [m for n, m in small.items() if "final_layer" in n]
    assert final.lora_dim == 4 and float(final.alpha) == 4.0
