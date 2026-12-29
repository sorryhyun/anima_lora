"""The flow-matching loss and its terms: edit-region weights, tone, preservation."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from library.moss.training.data import NUM_TRAIN_TIMESTEPS

CALIBRATION = Path(__file__).resolve().parents[1] / "calibration"
OUTLINE_DIRS = CALIBRATION / "outline_dirs.safetensors"
COARSE_DIRS = CALIBRATION / "coarse_dirs.safetensors"


def preserve_loss(
    transformer, network, noisy, timestep, neg_embeds, ref=None, attached=None
):
    """MSE between the adapter's and the base model's prediction on ``noisy`` for
    the trigger-stripped ``neg_embeds (1, S', 4096)``: the base one under
    ``multiplier`` 0 without grad, the adapter's with. ``attached`` (the block
    swapper): the no-grad forward has no backward to walk the swapped tail back,
    so its layout is restored by hand before the next forward."""
    network.set_multiplier(0.0)
    with torch.no_grad():
        base = transformer(noisy, timestep, neg_embeds, return_dict=False, ref=ref)[0]
    if attached is not None:
        attached.prepare(free_cache=False)
    network.set_multiplier(1.0)
    pred = transformer(noisy, timestep, neg_embeds, return_dict=False, ref=ref)[0]
    return F.mse_loss(pred.float(), base.float())


def edit_region(
    latent: torch.Tensor,
    ref: torch.Tensor,
    threshold: float,
    min_tokens: int = 5,
    dilate: int = 1,
) -> torch.Tensor:
    """``(h, w)`` bool: the tokens where ``latent`` differs from a same-size
    ``ref`` by more than ``threshold`` (RMS over channels), components under
    ``min_tokens`` dropped, grown by ``dilate``."""
    import numpy as np
    from scipy import ndimage

    diff = (latent.float() - ref.float()).pow(2).mean(0).sqrt()
    m = (diff > threshold).numpy()
    eight = np.ones((3, 3), dtype=bool)
    labels, n = ndimage.label(m, structure=eight)
    sizes = ndimage.sum(m, labels, range(1, n + 1))
    keep = np.isin(labels, 1 + np.flatnonzero(np.asarray(sizes) >= min_tokens))
    if dilate and keep.any():
        keep = ndimage.binary_dilation(keep, structure=eight, iterations=dilate)
    return torch.from_numpy(keep)


def region_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    region: torch.Tensor,
    region_weight: float,
    rest_weight: float,
    parts: dict | None = None,
    detail_weight: float = 1.0,
) -> torch.Tensor:
    """The mean over tokens of the per-token MSE times ``region_weight`` on
    ``region`` and ``rest_weight`` elsewhere (not renormalised). ``detail_weight``
    multiplies, on ``region``, the part of the error outside :func:`coarse_dirs`.
    ``parts`` receives the plain mean over each side (``region`` / ``rest``) when
    both are non-empty, and the detail part's over ``region`` (``detail``)."""
    error = pred.float() - target.float()
    err = error.pow(2).mean(1)[0]
    if parts is not None and region.any() and not region.all():
        parts.update(region=err[region].mean().item(), rest=err[~region].mean().item())
    if detail_weight != 1.0 and region.any():
        coarse = torch.einsum("cd,chw->dhw", coarse_dirs(error.device), error[0])
        detail = err - coarse.pow(2).sum(0) / error.shape[1]
        if parts is not None:
            parts["detail"] = detail[region].mean().item()
        err = err + torch.where(region, detail_weight - 1.0, 0.0) * detail
    return (torch.where(region, region_weight, rest_weight) * err).mean()


def tone_projection(path, b_weight: float = 1.0) -> torch.Tensor:
    """``(3, C)`` least-squares map from a per-channel latent offset to Lab
    ``(L, a, b)``, from the per-unit directions in ``path``; the b row scaled by
    ``b_weight``."""
    from safetensors.torch import load_file

    dirs = load_file(str(path))
    proj = torch.linalg.pinv(
        torch.stack([dirs[k] for k in ("L", "a", "b")], 1).double()
    ).float()
    proj[2] *= b_weight
    return proj


def tone_loss(
    err: torch.Tensor, rest: torch.Tensor, pool: int, proj: torch.Tensor | None = None
) -> torch.Tensor:
    """``err (1,C,h,w)`` (x̂₀ − x₀) averaged over ``rest (h,w)`` per ``pool``×``pool``
    cell (``pool`` 0 = one cell), cells under half coverage skipped. With ``proj``
    the cell means map to Lab and the term is their squared norm (ΔE²); without it,
    the mean square over channels. Mean over cells; 0 when no cell qualifies."""
    m = rest[None, None].to(err.dtype)
    if pool == 0:
        num, cov = (err * m).mean((2, 3), keepdim=True), m.mean((2, 3), keepdim=True)
        ok = cov[0, 0] > 0
    else:
        num = F.avg_pool2d(err * m, pool, ceil_mode=True)
        cov = F.avg_pool2d(m, pool, ceil_mode=True)
        ok = cov[0, 0] >= 0.5
    if not ok.any():
        return err.sum() * 0
    cells = (num / cov.clamp(min=1e-6))[0][:, ok]
    if proj is None:
        return cells.pow(2).mean()
    return (proj.to(cells) @ cells).pow(2).sum(0).mean()


@lru_cache(maxsize=2)
def outline_dirs(device: torch.device) -> torch.Tensor:
    """``(128, 4)``: the packed latent's four largest principal directions, orthonormal columns."""
    from safetensors.torch import load_file

    return load_file(str(OUTLINE_DIRS))["dirs"].to(device)


@lru_cache(maxsize=2)
def coarse_dirs(device: torch.device) -> torch.Tensor:
    """``(128, 32)``: the packed latent's 32 largest principal directions, orthonormal columns.
    What lies outside them is fine strokes: which letter is written, screentone."""
    from safetensors.torch import load_file

    return load_file(str(COARSE_DIRS))["dirs"].to(device)


def outline_weight(weight: float, schedule: str, progress: float) -> float:
    """``outline_loss_weight`` at ``progress`` (0 at the first step, 1 at the last)."""
    if schedule == "constant":
        return weight
    progress = min(max(progress, 0.0), 1.0)
    return weight + (1.0 - weight) * 0.5 * (1.0 - math.cos(math.pi * progress))


def damp_outline(error: torch.Tensor, weight: float) -> torch.Tensor:
    """``error (1,128,h,w)`` with its part along :func:`outline_dirs` scaled by
    ``sqrt(weight)``, so that squaring it weights that part by ``weight``."""
    dirs = outline_dirs(error.device)
    error = error.float()
    part = torch.einsum(
        "cd,bdhw->bchw", dirs, torch.einsum("cd,bchw->bdhw", dirs, error)
    )
    return error - (1.0 - weight**0.5) * part


def training_loss(
    transformer,
    latent,
    embeds,
    sigma: float,
    gen=None,
    ref=None,
    region=None,
    region_weight: float = 1.0,
    rest_weight: float = 1.0,
    detail_weight: float = 1.0,
    parts: dict | None = None,
    tone: dict | None = None,
    state: dict | None = None,
    teacher=None,
    teacher_add: float = 0.0,
    teacher_balance: bool = False,
    teacher_gate: bool = False,
    outline: float = 1.0,
):
    """``latent (1,128,h,w)`` fp32, ``embeds (1,S,4096)`` at true length,
    ``ref (1,128,h',w')`` an optional clean reference latent (never noised),
    ``region (h,w)`` bool on the latent's device: :func:`region_mse` instead of
    the plain MSE, with ``region_weight``, ``rest_weight`` and ``detail_weight``. ``tone``: ``rest`` mask, ``pool``, ``proj``, ``weight`` for
    :func:`tone_loss` on ``x̂₀ − x₀ = σ·(target − pred)``, added at ``weight``
    and logged in ``parts`` as ``tone``. ``state`` receives ``noisy`` and
    ``timestep`` (:func:`preserve_loss` runs on the same ones). ``teacher(noisy,
    timestep, flow, ref)`` replaces the flow target (self-distillation,
    ``library/moss/distill.py``); the flow MSE is then logged in ``parts`` as ``fm``.
    ``teacher_add`` > 0 keeps the flow target and adds the teacher MSE at that weight
    times ``sqrt(flow MSE / teacher MSE)``, so at 1 both gradients on the prediction
    have the same norm; logged in ``parts`` as ``t``. ``teacher_balance`` (replace
    only) scales the teacher MSE by ``sqrt(flow MSE / teacher MSE)``, so its gradient
    on the prediction has the flow term's norm; logged in ``parts`` as ``t``.
    ``teacher_gate``: the teacher target (or, with ``teacher_add``, the added
    term) only when its own flow MSE is below the prediction's on this sample, a
    plain flow step otherwise (the teacher step then
    has a positive inner product with the flow step on the prediction); logged in
    ``parts`` as ``fm_t`` and ``gate`` (1 = teacher). ``outline`` below 1: every MSE to a
    target weights its error along :func:`outline_dirs` by it (the tone term does not);
    the plain flow MSE is then logged in ``parts`` as ``fm``."""
    noise = torch.randn(
        latent.shape, generator=gen, device=latent.device, dtype=latent.dtype
    )
    noisy = (1.0 - sigma) * latent + sigma * noise
    target = noise - latent
    timestep = torch.tensor([NUM_TRAIN_TIMESTEPS * sigma], device=latent.device)
    if state is not None:
        state.update(noisy=noisy, timestep=timestep)
    flow = target
    if teacher is not None:
        target = teacher(noisy, timestep, flow, ref)
    pred = transformer(noisy, timestep, embeds, return_dict=False, ref=ref)[0]
    if (teacher is not None or outline != 1.0) and parts is not None:
        parts["fm"] = F.mse_loss(pred.detach().float(), flow.float()).item()
    if teacher is not None and teacher_gate:
        fm_t = F.mse_loss(target.float(), flow.float())
        is_open = bool(fm_t < F.mse_loss(pred.detach().float(), flow.float()))
        if parts is not None:
            parts.update(fm_t=fm_t.item(), gate=float(is_open))
        if not is_open:
            teacher, target = None, flow

    def mse(t):
        if outline != 1.0:
            error = damp_outline(pred.float() - t.float(), outline)
            if region is None:
                return error.pow(2).mean()
            zero = torch.zeros_like(error)
            return region_mse(
                error, zero, region, region_weight, rest_weight, parts, detail_weight
            )
        if region is not None:
            return region_mse(
                pred, t, region, region_weight, rest_weight, parts, detail_weight
            )
        return F.mse_loss(pred.float(), t.float())

    if teacher is not None and teacher_add:
        loss, term = mse(flow), mse(target)
        scale = (loss.detach() / term.detach().clamp(min=1e-12)).sqrt()
        if parts is not None:
            parts["t"] = term.item()
        loss = loss + teacher_add * scale * term
    elif teacher is not None and teacher_balance:
        term = mse(target)
        flow_mse = F.mse_loss(pred.detach().float(), flow.float())
        scale = (flow_mse / term.detach().clamp(min=1e-12)).sqrt()
        if parts is not None:
            parts["t"] = term.item()
        loss = scale * term
    else:
        loss = mse(target)
    if tone is None:
        return loss
    term = tone_loss(
        sigma * (target.float() - pred.float()),
        tone["rest"],
        tone["pool"],
        tone["proj"],
    )
    if parts is not None:
        parts["tone"] = term.item()
        if pred.requires_grad:
            # Output-space gradient norms, the tone one at the configured weight
            # even before tone_start: one backward cannot split them per param.
            g_fm, g_tone = (
                torch.autograd.grad(x, pred, retain_graph=True)[0].float()
                for x in (loss, term)
            )
            g_tone = g_tone * tone.get("log_weight", tone["weight"])
            parts.update(
                g_fm=g_fm.norm().item(),
                g_tone=g_tone.norm().item(),
                g_cos=F.cosine_similarity(g_fm.flatten(), g_tone.flatten(), 0).item(),
            )
    return loss + tone["weight"] * term if tone["weight"] else loss
