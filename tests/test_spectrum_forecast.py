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


def test_noise_error_is_what_the_injected_noise_does_to_a_forecast():
    """ER-SDE with and without its noise, on an x0 that never reads the latent: the two
    runs' forecast x0 differ by ``noise_error`` once the weights sum to one."""
    from library.inference.sampling import ERSDESampler

    n, cached = 12, {6, 8, 9}
    t = torch.linspace(1, 0, n + 1)
    sigmas = 3 * t / (1 + 2 * t)
    torch.manual_seed(0)
    z0 = torch.randn(1, 4, 1, 8, 8)
    x0 = [torch.randn_like(z0) * 0.1 + 1 for _ in range(n)]
    noisy, clean = (
        ERSDESampler(sigmas, seed=1, s_noise=1.0),
        ERSDESampler(sigmas, seed=1, s_noise=0.0),
    )
    fc = SpectrumPredictor(3, 0.1, 0.3, torch.device("cpu"), z0.shape[1:], n)
    vs, checked = [], 0
    a = b = z0
    for i in range(n - 1):
        s = sigmas[i]
        e = noisy.injected_noise
        if i:
            torch.testing.assert_close(a - b, e, rtol=0, atol=2e-5)
        va, vb = (a - x0[i]) / s, (b - x0[i]) / s
        if i in cached:
            c = fc.weights(float(i))
            c = (c / c.sum()).float()
            fa, fb = (
                z - s * sum(ck * v[j] for ck, v in zip(c, vs))
                for j, z in enumerate((a, b))
            )
            torch.testing.assert_close(
                fa - fb, fc.noise_error(float(i), float(s), e), rtol=0, atol=5e-5
            )
            checked += 1
        else:
            fc.update(float(i), va, noise=None if e is None else e / s)
            vs.append((va, vb))
        a, b = noisy.step(a, x0[i], i), clean.step(b, x0[i], i)
    assert checked == 3 and clean.injected_noise is None
