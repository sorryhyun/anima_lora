"""``--palette_loss_weight``: a lower flow-matching loss weight on the latent's palette directions
at high noise (``docs/anima/experimental/vae_calibrated_loss.md``).

A DiT token of the velocity error is a 2 x 2 latent patch, 64 values. The four principal directions
of the training latents' patches hold about 0.78 of their variance, mostly palette and light, and at
high sigma a set's LoRA gradient through them is nearly all noise. The knob scales their part of
the squared error at sigma >= ``SIGMA_MIN``; below it, and in validation, the loss is unchanged. With
``--palette_loss_schedule cosine`` the weight rises to 1 over the run (:func:`palette_weight`).
The directions ship as ``networks/calibration/latent_dirs.safetensors`` (from
``bench/grad_init/probe_latent_dirs.py::corpus_directions``).
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import torch
from safetensors.torch import load_file

SIGMA_MIN = 0.5
DIRS_PATH = (
    Path(__file__).resolve().parents[2]
    / "networks"
    / "calibration"
    / "latent_dirs.safetensors"
)


@lru_cache(maxsize=2)
def palette_dirs(device: torch.device) -> torch.Tensor:
    """The orthonormal directions as columns, (64, 4)."""
    return load_file(DIRS_PATH)["dirs"].to(device)


def palette_weight(weight: float, schedule: str, progress: float) -> float:
    """The weight at ``progress`` (0 at the first step, 1 at the last): ``weight`` throughout on
    ``constant``, a half cosine from ``weight`` to 1 on ``cosine``."""
    if schedule == "constant":
        return weight
    progress = min(max(progress, 0.0), 1.0)
    return 1.0 - (1.0 - weight) * 0.5 * (1.0 + math.cos(math.pi * progress))


def damp_palette(
    error: torch.Tensor, timesteps: torch.Tensor, weight: float
) -> torch.Tensor:
    """``error`` (B, 16, H, W) with its palette part scaled by ``sqrt(weight)`` in the samples at
    sigma >= ``SIGMA_MIN``, so that squaring it weights that part by ``weight``."""
    keep = torch.where(timesteps.float().view(-1) >= SIGMA_MIN, weight**0.5, 1.0)
    return scale_palette(error, keep)


def scale_palette(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``x`` (B, 16, H, W) in fp32 with its palette part multiplied by ``scale`` (B,)."""
    b, c, h, w = x.shape
    dirs = palette_dirs(x.device)
    with torch.autocast(x.device.type, enabled=False):
        cut = 1.0 - scale.float()
        t = x.float().reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5)
        t = t.reshape(b, h // 2, w // 2, -1)
        t = t - cut.view(b, 1, 1, 1) * ((t @ dirs) @ dirs.T)
        t = t.reshape(b, h // 2, w // 2, c, 2, 2).permute(0, 3, 1, 4, 2, 5)
        return t.reshape(b, c, h, w)
