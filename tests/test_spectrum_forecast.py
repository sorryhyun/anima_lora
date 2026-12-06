"""Spectrum core forecaster (networks/spectrum_forecast.py) on toy trajectories (CPU)."""

import torch

from networks.spectrum_forecast import SpectrumPredictor


def _dense_reference(ts, hs, t_star, m, lam, w, n):
    """Ridge coefficients solved per feature column, then the Taylor blend, float64."""
    t = torch.tensor(ts, dtype=torch.float64)

    def design(t):
        tau = (2.0 * t / n - 1.0).reshape(-1, 1)
        cols = [torch.ones_like(tau), tau]
        for _ in range(2, m + 1):
            cols.append(2 * tau * cols[-1] - cols[-2])
        return torch.cat(cols[: m + 1], 1)

    X = design(t)
    H = torch.stack([h.double().flatten() for h in hs])
    coef = torch.linalg.solve(
        X.T @ X + lam * torch.eye(m + 1, dtype=torch.float64), X.T @ H
    )
    cheb = design(torch.tensor([t_star], dtype=torch.float64)) @ coef
    k = (t_star - ts[-1]) / (ts[-1] - ts[-2])
    taylor = H[-1] + k * (H[-1] - H[-2])
    return ((1 - w) * taylor + w * cheb[0]).reshape(hs[0].shape)


def test_weighted_sum_matches_dense_ridge():
    torch.manual_seed(3)
    n, ts = 28, [0, 1, 2, 3, 4, 5, 6, 8, 10, 12]
    for dtype in (torch.float32, torch.bfloat16):
        hs = [(torch.randn(1, 4, 6) * 0.1 + i / n).to(dtype) for i in ts]
        for w in (0.3, 1.0):
            fc = SpectrumPredictor(3, 0.1, w, torch.device("cpu"), hs[0].shape, n)
            for t, h in zip(ts, hs):
                fc.update(float(t), h)
            stored = fc.cheb._H
            for t_star in (13.0, 15.0):
                out = fc.predict(t_star)
                assert out.dtype == dtype
                want = _dense_reference(ts, stored, t_star, 3, 0.1, w, n)
                # bf16 features: the output is rounded to bf16 once
                atol = 1e-5 if dtype == torch.float32 else 8e-3
                torch.testing.assert_close(out.double(), want, rtol=0, atol=atol)


def test_history_is_bf16_and_windowed():
    fc = SpectrumPredictor(1, 0.1, 0.0, torch.device("cpu"), (1, 2, 4), 8, K=3)
    for step in range(5):
        fc.update(float(step), torch.full((1, 2, 4), float(step)))
    assert fc.cheb.t_buf.tolist() == [2.0, 3.0, 4.0]
    assert all(h.dtype == torch.bfloat16 for h in fc.cheb._H)
    out = fc.predict(5.0)  # w = 0: the Taylor step alone, exact on a line
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, torch.full((1, 2, 4), 5.0), rtol=0, atol=0)

    half = SpectrumPredictor(1, 0.1, 0.0, torch.device("cpu"), (1, 2, 4), 8)
    for step in range(3):
        half.update(float(step), torch.full((1, 2, 4), float(step)).half())
    assert all(h.dtype == torch.float16 for h in half.cheb._H)
    assert half.predict(3.0).dtype == torch.float16
