"""``--decoder_loss_weight``: the error in the VAE decoder's features reaches the prediction at
sigma <= 0.5 in training, with the gradient computed, and nothing is built when it is off."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest
import torch

from library.config.experimental_args import add_experimental_arguments
from library.config.io import load_method_preset
from library.training import decoder_loss as D
from library.training.losses import (
    _LIVENESS_PROBES,
    LOSS_REGISTRY,
    LossContext,
    build_loss_composer,
)
from library.training.method_adapter import ForwardArtifacts, resolve_adapters


class _Square:
    """A decoder whose error is the squared difference, weighted by the mask."""

    def __init__(self):
        self.calls = []

    def grad(self, za, zb, mask=None):
        m = torch.ones_like(za[:, :1]) if mask is None else mask
        self.calls.append((tuple(za.shape[-2:]), m))
        return ((za - zb).pow(2) * m).mean(), 2 * (za - zb) * m / za.numel()


def _adapter(seed=0):
    a = D.DecoderLossAdapter()
    a.decoder, a.seen, a.batch = _Square(), {}, {}
    a.rng = torch.Generator().manual_seed(seed)
    return a


def _primary(sigmas, side=(80, 96), is_train=True, seed=0):
    gen = torch.Generator().manual_seed(seed)
    z, noise, pred = torch.randn(3, len(sigmas), 16, *side, generator=gen)
    t = torch.tensor(sigmas)
    return ForwardArtifacts(
        anima_call=None,
        noisy_model_input=None,
        timesteps=t,
        crossattn_emb=None,
        padding_mask=None,
        forward_kwargs={},
        model_pred=pred.unsqueeze(2).requires_grad_(),
        noise=noise,
        latents=z,
        is_train=is_train,
    )


STEP = SimpleNamespace(args=argparse.Namespace(masked_loss=False))


def _args(*argv):
    parser = argparse.ArgumentParser()
    add_experimental_arguments(parser)
    return parser.parse_args(list(argv))


def test_it_is_off_by_default():
    args = _args()
    assert args.decoder_loss_weight == 0.0
    assert resolve_adapters(args, SimpleNamespace()) == []
    assert "decoder_loss_weight" not in load_method_preset("lora", "default")


def test_the_weight_builds_the_adapter():
    (adapter,) = resolve_adapters(
        _args("--decoder_loss_weight", "1"), SimpleNamespace()
    )
    assert isinstance(adapter, D.DecoderLossAdapter)


def test_the_method_file_is_the_lora_recipe_with_the_loss():
    lora, lpl = (load_method_preset(m, "default") for m in ("lora", "lpl_loss"))
    changed = {k for k in lora | lpl if lora.get(k) != lpl.get(k)}
    assert changed == {"decoder_loss_weight", "activation_memory_budget", "output_name"}
    assert (lpl["decoder_loss_weight"], lpl["activation_memory_budget"]) == (1.0, 0.45)


def test_absent_above_sigma_half_and_in_validation():
    a = _adapter()
    assert a.extra_forwards(STEP, _primary([0.51, 0.9])) is None
    assert a.extra_forwards(STEP, _primary([0.3], is_train=False)) is None
    assert a.decoder.calls == []


def test_the_gradient_is_that_of_the_error_of_x0hat():
    """The linear term against autograd through x0hat on the same crops."""
    sigma, side = 0.4, D.CROP
    p = _primary(
        [sigma], side=(side, side)
    )  # one place for a crop, so both are the picture
    term = _adapter().extra_forwards(STEP, p)["decoder_loss"]
    (got,) = torch.autograd.grad(term, p.model_pred)
    v = p.model_pred.detach().requires_grad_()
    x0hat = p.latents + sigma * (p.noise - p.latents - v.squeeze(2))
    want = D.UNIT / sigma**2 * (x0hat - p.latents).pow(2).mean()
    torch.testing.assert_close(term.detach(), want.detach())
    torch.testing.assert_close(got, torch.autograd.grad(want, v)[0])


def test_only_the_samples_at_low_sigma_carry_it():
    p = _primary([0.3, 0.8])
    term = _adapter().extra_forwards(STEP, p)["decoder_loss"]
    (g,) = torch.autograd.grad(term, p.model_pred)
    assert g[0].abs().sum() > 0
    assert g[1].abs().sum() == 0


def test_sample_weight_and_mask_act_on_it():
    def grad(batch, masked=False):
        a, p = _adapter(), _primary([0.3])
        a.on_step_start(STEP, batch, is_train=True)
        ctx = SimpleNamespace(args=argparse.Namespace(masked_loss=masked))
        return torch.autograd.grad(
            a.extra_forwards(ctx, p)["decoder_loss"], p.model_pred
        )[0][0, :, 0]

    plain = grad({"loss_weights": torch.ones(1)})
    torch.testing.assert_close(grad({"loss_weights": torch.tensor([0.25])}), plain / 4)
    alpha = torch.ones(1, 640, 768)
    alpha[:, :, :384] = 0  # the left half
    masked = grad({"alpha_masks": alpha}, masked=True)
    assert masked[..., :48].abs().sum() == 0
    torch.testing.assert_close(masked[..., 48:], plain[..., 48:])


def test_a_side_under_the_crop_is_taken_whole():
    a, p = _adapter(), _primary([0.3], side=(48, 90))
    a.extra_forwards(STEP, p)
    assert [shape for shape, _ in a.decoder.calls] == [(48, 64)] * D.CROPS


def test_the_composer_weighs_the_term_and_probes_it():
    pred = torch.zeros(2, 16, 4, 4)
    args = argparse.Namespace(loss_type="l2", masked_loss=False)
    net = SimpleNamespace(_decoder_loss_weight=0.5)
    composer = build_loss_composer(args, net)
    assert composer.active_losses == ["flow_match", "decoder_loss"]
    assert build_loss_composer(args, SimpleNamespace()).active_losses == ["flow_match"]
    assert not _LIVENESS_PROBES["decoder_loss"]({})

    def loss(is_train=True):
        aux = {"decoder_loss": torch.tensor(3.0)}
        return LossContext(
            args=args, batch={}, model_pred=pred, target=pred, timesteps=torch.zeros(2),
            weighting=None, huber_c=None, loss_weights=torch.ones(2), network=net, aux=aux,
            is_train=is_train,
        )  # fmt: skip

    assert composer.compose(loss()).item() == pytest.approx(1.5)
    assert LOSS_REGISTRY["decoder_loss"](loss(is_train=False)).item() == 0.0


def test_the_real_decoder_reads_five_depths_and_masks_cells():
    """Random weights: the shipped std fits the channels, a mask of ones changes nothing and a
    masked half takes its share out."""
    from library.models.qwen_vae import AutoencoderKLQwenImage

    torch.manual_seed(0)
    vae = AutoencoderKLQwenImage(
        base_dim=96, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
        attn_scales=[], temperal_downsample=[False, True, True],
    )  # fmt: skip
    vae.convert_to_2d()
    vae.encoder = None
    dec = D.DecoderFeatureError(vae.eval().requires_grad_(False))
    za, zb = torch.randn(2, 1, 16, 16, 16)
    feats = dec.features(za)
    assert [f.shape[1] for f in feats] == [s.shape[1] for s in dec.std]
    assert [f.shape[-1] // 16 for f in feats] == [1, 1, 2, 4, 8]
    ones = torch.ones(1, 1, 16, 16)
    loss, g = dec.grad(za, zb)
    same, _ = dec.grad(za, zb, ones)
    torch.testing.assert_close(loss, same)
    assert g.shape == za.shape
    step = 1e-2 * g / g.norm()  # the slope along the gradient
    slope = (dec.grad(za + step, zb)[0] - dec.grad(za - step, zb)[0]) / (
        2 * step.norm()
    )
    torch.testing.assert_close(slope, g.norm(), rtol=0.05, atol=0)
    half = ones.clone()
    half[..., :8] = 0
    other, _ = dec.grad(za, zb, 1 - half)
    torch.testing.assert_close(dec.grad(za, zb, half)[0] + other, loss)
