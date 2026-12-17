"""Chebyshev feature forecasters for Spectrum — pure-compute single source.

The Chebyshev T-polynomial ridge-regression forecaster (``ChebyshevForecaster``)
and the Taylor-blended predictor (``SpectrumPredictor``) that ``networks/spectrum.py``
fits on captured ``final_layer`` features at actual steps and queries at cached
steps. Shared by the CLI Spectrum runner and the ComfyUI node
(``ComfyUI-Spectrum-KSampler``).

A ridge prediction ``x*ᵀ (XᵀX + λI)⁻¹ Xᵀ H`` is a weighted sum ``Σ c_k H_k`` of
the stored observations, and so is the Taylor term. The ``K`` weights are solved
in float64 on the CPU and the history is summed into an fp32 accumulator, so a
forecast holds one feature-sized temporary and the history is never copied.

The history is kept in bf16 (``history_feature``): an fp32 feature rounds by
about 1e-3 against a forecast error of several 1e-2, and the history halves.

torch/stdlib only — no ``comfy``, no anima-model imports.

Core forecasting algorithm adapted from:
  Spectrum (Han et al., CVPR 2026) — https://github.com/yangheng95/Spectrum
  Original source: src/utils/basis_utils.py
"""

from __future__ import annotations

from typing import Optional

import torch

HISTORY_DTYPE = torch.bfloat16


def history_feature(h: torch.Tensor) -> torch.Tensor:
    """``h`` as the history keeps it: ``HISTORY_DTYPE`` for a wider float (the
    fp32 stream's feature), unchanged otherwise (bf16, fp16)."""
    if h.dtype.is_floating_point and h.element_size() > 2:
        return h.to(HISTORY_DTYPE)
    return h


class ChebyshevForecaster:
    """Chebyshev T-polynomial ridge regression forecaster.

    Maintains a sliding window of (t, feature) observations and predicts the
    feature at an arbitrary timestep as a weighted sum of them.

    Args:
        M: Number of Chebyshev basis functions (degree).
        K: Maximum window size (number of observations to keep).
        lam: Ridge regression regularization strength.
        device: Torch device for the history (the observation's when ``None``).
    """

    def __init__(
        self,
        M: int = 4,
        K: int = 10,
        lam: float = 1e-3,
        device: Optional[torch.device] = None,
        total_steps: int = 30,
    ):
        assert K >= M + 2, "K should exceed basis size for stability"
        self.M = M
        self.K = K
        self.lam = lam
        self.device = device
        self.total_steps = total_steps

        self._t: list[float] = []
        self._H: list[torch.Tensor] = []  # history_feature() of each observation
        self._shape: Optional[torch.Size] = None
        self._dtype: Optional[torch.dtype] = (
            None  # the observations', restored by predict
        )

    @property
    def P(self) -> int:
        return self.M + 1

    @property
    def t_buf(self) -> torch.Tensor:
        """The window's timesteps, float64 ``(<=K,)``."""
        return torch.tensor(self._t, dtype=torch.float64)

    def _build_design(self, t: torch.Tensor) -> torch.Tensor:
        """Chebyshev design matrix [T0, T1, ..., TM] over τ = 2t/N − 1 ∈ [-1, 1]."""
        taus = (2.0 * t / self.total_steps - 1.0).reshape(-1, 1)
        cols = [torch.ones_like(taus), taus]
        for _ in range(2, self.M + 1):
            cols.append(2 * taus * cols[-1] - cols[-2])
        return torch.cat(cols[: self.M + 1], dim=1)

    def update(self, t: float, h: torch.Tensor) -> None:
        """Append observation (t, h) to the sliding window."""
        if self._shape is None:
            self._shape = h.shape
        else:
            assert h.shape == self._shape, "Feature shape must remain constant"
        self._dtype = h.dtype
        self._t.append(float(t))
        self._H.append(history_feature(h.detach().to(self.device or h.device)))
        if len(self._t) > self.K:
            del self._t[0], self._H[0]

    def weights(self, t_star: float) -> torch.Tensor:
        """``c`` with ridge prediction ``Σ c_k h_k`` at ``t_star``, float64 ``(n,)``."""
        X = self._build_design(self.t_buf)
        eye = torch.eye(X.shape[1], dtype=torch.float64)
        A = X.T @ X + self.lam * eye
        x_star = self._build_design(torch.tensor([float(t_star)], dtype=torch.float64))
        try:
            L = torch.linalg.cholesky(A)
        except torch.linalg.LinAlgError:
            L = torch.linalg.cholesky(A + 1e-6 * A.diag().mean() * eye)
        return (X @ torch.cholesky_solve(x_star.T, L))[:, 0]

    @torch.no_grad()
    def combine(self, c: torch.Tensor) -> torch.Tensor:
        """``Σ c_k h_k`` over the window, in the observations' dtype."""
        assert self._shape is not None
        out = torch.zeros(self._shape, dtype=torch.float32, device=self._H[0].device)
        for ck, hk in zip(c.tolist(), self._H):
            out.add_(hk, alpha=ck)
        return out.to(self._dtype)

    @torch.no_grad()
    def predict(self, t_star: float) -> torch.Tensor:
        """Predict feature at timestep t_star via Chebyshev regression."""
        return self.combine(self.weights(float(t_star)))


class SpectrumPredictor:
    """Chebyshev polynomial forecaster with optional first-order Taylor blending.

    Wraps ChebyshevForecaster and blends with a discrete Newton forward-difference
    extrapolation for improved stability on the most recent observations.

    ``K`` is the sliding-window size handed to the underlying forecaster (the node
    threads its ``history_size`` knob through here; the CLI runner keeps the
    default 100).
    """

    def __init__(
        self,
        m: int,
        lam: float,
        w: float,
        device: torch.device,
        feature_shape,
        total_steps: int = 30,
        K: int = 100,
    ):
        self.cheb = ChebyshevForecaster(
            M=m, K=K, lam=lam, device=device, total_steps=total_steps
        )
        self.w = w
        # Per observation: the injected noise its latent held, over its sigma.
        self._noise: list[Optional[torch.Tensor]] = []

    def update(self, t: float, h: torch.Tensor, noise: Optional[torch.Tensor] = None):
        """Append observation (t, h). ``noise``: the part of that forward's latent a
        stochastic sampler injected, over sigma (its share of the velocity)."""
        self.cheb.update(t, h)
        self._noise.append(noise)
        del self._noise[: -len(self.cheb._t)]

    def weights(self, t_star: float) -> torch.Tensor:
        """``c`` with blended prediction ``Σ c_k h_k`` at ``t_star``."""
        t = self.cheb._t
        c = self.cheb.weights(float(t_star))
        if self.w < 1.0 and len(t) >= 2:
            # First-order discrete Taylor (Newton forward difference)
            k = (float(t_star) - t[-1]) / max(t[-1] - t[-2], 1e-8)
            taylor = torch.zeros_like(c)
            taylor[-1], taylor[-2] = 1 + k, -k
            c = (1 - self.w) * taylor + self.w * c
        return c

    @torch.no_grad()
    def predict(self, t_star: float) -> torch.Tensor:
        return self.cheb.combine(self.weights(t_star))

    @torch.no_grad()
    def noise_error(
        self, t_star: float, sigma: float, injected: torch.Tensor
    ) -> torch.Tensor:
        """What the forecast's ``x0 = z − σ·v`` at ``t_star`` holds of the injected noise.

        ``injected`` is the part of ``z`` that a stochastic sampler's injections left
        there. An actual forward's velocity holds it over sigma, so its x0 holds none.
        The forecast's velocity holds the blend of the stored forwards' shares, and
        the rest stays in x0. The weights are normalised to sum to one, as the final
        layer's LayerNorm does to the forecast feature.
        """
        c = self.weights(t_star)
        out = injected.float().clone()
        for ck, n in zip((c / c.sum()).tolist(), self._noise):
            if n is not None:
                out.sub_(n, alpha=float(sigma) * ck)
        return out
