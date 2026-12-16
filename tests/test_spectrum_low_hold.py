"""``replace_low_band``: the low DCT block from one tensor, the rest from another."""

import torch

from networks.spd_core import dct2, replace_low_band


def test_replace_low_band_splits_the_dct():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 4, 1, 16, 24, generator=g)
    low = torch.randn(2, 4, 1, 16, 24, generator=g)
    out = replace_low_band(x, low, 0.5)
    c_out, c_x, c_low = (dct2(t.squeeze(2)) for t in (out, x, low))
    assert torch.allclose(c_out[..., :8, :12], c_low[..., :8, :12], atol=1e-5)
    mask = torch.ones(16, 24, dtype=torch.bool)
    mask[:8, :12] = False
    assert torch.allclose(c_out[..., mask], c_x[..., mask], atol=1e-5)


def test_replace_low_band_ends():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 4, 1, 8, 8, generator=g)
    low = torch.randn(1, 4, 1, 8, 8, generator=g)
    assert torch.allclose(replace_low_band(x, x, 0.5), x, atol=1e-5)
    assert torch.allclose(replace_low_band(x, low, 1.0), low, atol=1e-5)
