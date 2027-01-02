"""``--decoder_loss_weight``: the error of the model's clean latent as the VAE decoder's features see
it, added to the flow-matching loss at low noise (``docs/anima/experimental/decoder_loss.md``).

After LPL (arXiv:2411.04873): on training steps at sigma <= ``SIGMA_MAX``, random crops of the
predicted clean latent x0hat and of the training latent go through the frozen decoder, and the loss is
the squared difference of their features at five depths. Each channel is divided by the std of x0hat's own
features in the crop, with the gradient through it, and x0hat's outlying activations are masked.

:class:`DecoderLossAdapter` takes the gradient to the prediction in ``extra_forwards`` and hands it on
as a linear term, so the decoder's graph is gone before the DiT's backward.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from library.training.method_adapter import (
    ForwardArtifacts,
    MethodAdapter,
    SetupCtx,
    StepCtx,
)

logger = logging.getLogger(__name__)

SIGMA_MAX = 0.5
CROP, CROPS = 64, 2  # latent cells a side, crops a sample
EDGE = 4  # latent cells left out on each side of a crop: the decoder sees no picture beyond it
# The factor at decoder_loss_weight = 1.0, as it was trained and read: the term's gradient is then
# mostly 0.3 to 0.9 of the flow-matching loss's on the same cells (decoder_loss/grad_over_fm).
UNIT = 0.0042
CHUNK = 2**22  # activations whose error is taken at a time
FLOOR = 0.1  # of the fixed std, added in square to x0hat's own: a flat crop has none
STD_PATH = (
    Path(__file__).resolve().parents[2]
    / "networks"
    / "calibration"
    / "decoder_feat_std.safetensors"
)


def inlier_mask(f: torch.Tensor, down: int, quant: float = 0.02) -> torch.Tensor:
    """1 where an activation of ``f`` (B, C, H, W) lies within two std of its channel's 2 - 98 %
    quantile range, smoothed by a closing and an opening. ``down`` is the picture's side over the
    map's. The quantiles and the std are read on 64 activations a side at most."""
    step = max(1, f.shape[-1] // 64)
    flat = f[..., step // 2 :: step, step // 2 :: step].flatten(-2).float()
    n, margin = flat.shape[-1], 2 * flat.std(-1)
    ranked = flat.sort(-1).values
    lo = (ranked[..., max(1, int(n * quant)) - 1] - margin)[..., None, None]
    hi = (ranked[..., int(n * (1 - quant)) - 1] + margin)[..., None, None]
    x = ((lo < f) & (f < hi)).float()
    k_open, k_close = {1: (5, 3), 2: (3, 1), 4: (3, 1), 8: (1, 1)}[down]
    if k_close > 1:
        x = F.max_pool2d(x, k_close, 1, k_close // 2)
    return -F.max_pool2d(-x, k_open, 1, k_open // 2) if k_open > 1 else x


class DecoderFeatureError:
    """The frozen decoder of ``vae`` (folded to 2D) and the error of two latents in its features.
    ``compile`` applies to crops of the full ``CROP`` size, whose shape is fixed."""

    def __init__(self, vae, *, compile: bool = False):
        self.vae = vae
        p = next(vae.decoder.parameters())
        self.dtype = p.dtype
        self.mean = torch.tensor(vae.latents_mean).view(1, -1, 1, 1).to(p.device)
        self.scale = torch.tensor(vae.latents_std).view(1, -1, 1, 1).to(p.device)
        std = load_file(STD_PATH)
        self.std = [
            std[f"depth_{i}"].to(p.device).view(1, -1, 1, 1) for i in range(len(std))
        ]
        self._compiled = torch.compile(self._walk) if compile else self._walk

    def _walk(self, x: torch.Tensor) -> list[torch.Tensor]:
        d = self.vae.decoder
        x = d.mid_block(d.conv_in(self.vae.post_quant_conv(x)))
        out = [x[:, :, 0]]
        for block in d.up_blocks:
            for resnet in block.resnets:
                x = resnet(x)
            out.append(x[:, :, 0])
            if block.upsamplers is not None:
                x = block.upsamplers[0](x)
        return out

    def features(self, z: torch.Tensor) -> list[torch.Tensor]:
        """Normalised latent (B, 16, h, w) -> the decoder's features at five depths, (B, C, H, W)."""
        walk = self._compiled if z.shape[-2:] == (CROP, CROP) else self._walk
        x = (
            z.float() * self.scale + self.mean
        )  # fp16 only from here: at low sigma the two are close
        return walk(x[:, :, None].to(self.dtype))

    def error(
        self, fa, fb, mask: Optional[torch.Tensor] = None, grad_scale: float = 1024.0
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The depths' mean errors, averaged, and ``grad_scale`` times its gradient to each map of
        ``fa``, x0hat's. ``mask`` (B, 1, h, w) weighs the latent's cells. A few channels at a time:
        all at once, in fp32, take 1.1 GB more, beside the DiT's whole graph."""
        h, total, grads = fa[0].shape[-2], 0.0, []
        cells = slice(EDGE, -EDGE)
        for fa_i, fb_i, std in zip(fa, fb, self.std):
            k = fa_i.shape[-2] // h
            at = (..., slice(EDGE * k, -EDGE * k), slice(EDGE * k, -EDGE * k))
            out = torch.zeros_like(fa_i)
            share = 1 / len(fa) / fa_i.shape[1]
            step = max(1, CHUNK // fa_i[0, 0].numel())
            for c in range(0, fa_i.shape[1], step):
                ch = slice(c, c + step)
                a = fa_i[:, ch][at].detach().float().requires_grad_(True)
                w = inlier_mask(a.detach(), 8 // k)
                n = w.sum((2, 3), keepdim=True).clamp_min(1)
                mean = (a * w).sum((2, 3), keepdim=True) / n
                var = ((a - mean).pow(2) * w).sum((2, 3), keepdim=True) / n
                floor = (FLOOR * std[:, ch]).pow(2)
                e = (a - fb_i[:, ch][at].float()).pow(2) * w / (var + floor)
                if mask is not None:
                    e = F.avg_pool2d(e, k) * mask[..., cells, cells]
                e = e.mean((0, 2, 3)).sum() * share
                (g,) = torch.autograd.grad(e * grad_scale, a)
                out[:, ch][at] = g.to(out.dtype)
                total = total + e.detach()
            grads.append(out)
        return total, grads

    def grad(
        self,
        za: torch.Tensor,
        zb: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        grad_scale: float = 1024.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The error of ``za`` against ``zb`` and its gradient to ``za``, the decoder's graph freed.
        ``grad_scale`` keeps the backward inside fp16's range."""
        za = za.detach().requires_grad_(True)
        # The trainer's autocast would take the fp16 decoder to bf16.
        with torch.enable_grad(), torch.autocast(za.device.type, enabled=False):
            with torch.no_grad():
                fb = self.features(zb)
            fa = self.features(za)
            loss, grads = self.error(fa, fb, mask, grad_scale)
            del fb
            (g,) = torch.autograd.grad(fa, za, grads)
        return loss, g.float() / grad_scale


def load_decoder(
    vae_path: str, device, *, compile: bool = False
) -> DecoderFeatureError:
    """The decoder of a VAE file, fp16 on a card, for :class:`DecoderLossAdapter`."""
    from library.models.qwen_vae import load_vae

    vae = load_vae(vae_path, device="cpu", eval=True, vae_2d=True)
    vae.encoder = None
    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    vae = vae.to(device, dtype=dtype).requires_grad_(False)
    return DecoderFeatureError(vae, compile=compile)


class DecoderLossAdapter(MethodAdapter):
    """Returns the term under ``aux["decoder_loss"]`` on the training steps with a sample at
    sigma <= ``SIGMA_MAX``; ``losses._decoder_loss`` applies ``network._decoder_loss_weight``."""

    name = "decoder_loss"
    sigma_demote_safe = True  # it crops whatever grid the step ran on

    def on_network_built(self, ctx: SetupCtx) -> None:
        args = ctx.args
        ctx.network._decoder_loss_weight = float(args.decoder_loss_weight)
        self.decoder = load_decoder(
            args.vae, ctx.accelerator.device, compile=bool(args.torch_compile)
        )
        # A stream of its own: sigma and noise stay those of a run without the term.
        self.rng = torch.Generator().manual_seed(int(args.seed or 0))
        self.batch: dict = {}
        self.seen: dict = {}
        logger.info(
            "decoder loss: weight %g at sigma <= %g, decoder of %s. The latent cache has to be "
            "made with the same VAE.",
            ctx.network._decoder_loss_weight,
            SIGMA_MAX,
            args.vae,
        )

    def on_step_start(self, ctx: StepCtx, batch, *, is_train: bool) -> None:
        self.batch = batch

    def _crop(self, size: int) -> slice:
        side = min(CROP, size)
        start = 2 * int(torch.randint((size - side) // 2 + 1, (1,), generator=self.rng))
        return slice(start, start + side)

    def _mask(self, ctx: StepCtx, z: torch.Tensor) -> Optional[torch.Tensor]:
        """What the flow-matching loss is multiplied by, (B, 1, h, w), or None without a mask."""
        from library.training.losses import apply_masked_loss

        has_alpha = self.batch.get("alpha_masks") is not None
        if not (getattr(ctx.args, "masked_loss", False) or has_alpha):
            return None
        return apply_masked_loss(torch.ones_like(z[:, :1]), self.batch)

    def extra_forwards(self, ctx: StepCtx, primary: ForwardArtifacts) -> Optional[dict]:
        if not primary.is_train:
            return None
        sigmas = primary.timesteps.float().view(-1).tolist()
        active = [b for b, s in enumerate(sigmas) if 0 < s <= SIGMA_MAX]
        if not active:
            return None
        v = primary.model_pred.squeeze(2).float()
        z = primary.latents.float()
        target = primary.noise.float() - z
        mask = self._mask(ctx, z)
        sample_weight = self.batch.get("loss_weights")
        terms = []
        for b in active:
            s = sigmas[b]
            # The flow-matching loss is x0hat's squared error over sigma^2, and a mean over the batch.
            w = UNIT / s**2 / CROPS / len(v)
            if sample_weight is not None:
                w = w * float(sample_weight[b])
            for _ in range(CROPS):
                at = (slice(b, b + 1), slice(None), self._crop(z.shape[-2]), self._crop(z.shape[-1]))  # fmt: skip
                v_at = v[at]
                err = s * (target[at] - v_at.detach())  # x0hat less the clean latent
                loss, g = self.decoder.grad(
                    z[at] + err, z[at], None if mask is None else mask[at]
                )
                self.seen = {"value": loss, "grad": g, "err": err, "sigma": s}
                # The value of the loss, its gradient through x0hat = z + s * (target - v).
                terms.append((-s * w * g * (v_at - v_at.detach())).sum() + w * loss)
        return {"decoder_loss": sum(terms)}

    def metrics(self, ctx) -> dict:
        """The last crop's error, and its gradient's norm over the flow-matching loss's there."""
        if not self.seen:
            return {}
        inner = self.seen["err"][..., EDGE:-EDGE, EDGE:-EDGE]
        # Both to the prediction: weight / s * |g| over 2 / s * |err| / cells.
        weight = ctx.network._decoder_loss_weight * UNIT
        ratio = weight * self.seen["grad"].norm() * inner.numel() / (2 * inner.norm())
        return {
            "decoder_loss/value": self.seen["value"].item(),
            "decoder_loss/grad_over_fm": ratio.item(),
            "decoder_loss/sigma": self.seen["sigma"],
        }
