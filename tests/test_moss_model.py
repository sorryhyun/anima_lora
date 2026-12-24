"""MOSS-Image vendored DiT + sampler invariants, on a tiny random model (CPU)."""

import pytest
import torch

from library.moss import model as moss_model
from library.moss.generate import denoise
from library.moss.model import (
    MOSSImageScheduler,
    MOSSImageTransformer,
    RefCache,
    snapped_sigmas,
)


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    model = MOSSImageTransformer(
        dim=96, ffn_dim=128, num_heads=4, num_layers=4, text_dim=32, latent_channels=8
    ).eval()
    # The zero-init-free random weights make every block contribute.
    return model


def _inputs(batch=2, s=7):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(batch, 8, 4, 6, generator=g)
    e = torch.randn(batch, s, 32, generator=g)
    mask = torch.ones(batch, s, dtype=torch.bool)
    mask[-1, 3:] = False
    return x, e, mask


@pytest.mark.core
@torch.no_grad()
def test_batched_matches_reference(tiny):
    x, e, mask = _inputs()
    ref = tiny(x, 500.0, e, mask).sample
    assert torch.allclose(tiny.forward_batched(x, 500.0, e, mask), ref, atol=1e-5)


@pytest.mark.core
@torch.no_grad()
def test_batched_per_sample_skip(tiny):
    """A batched CFG pair, uncond skipping a block, matches two reference forwards."""
    x, e, mask = _inputs()
    r0 = tiny(x[:1], 500.0, e[:1], mask[:1]).sample
    r1 = tiny(x[1:], 500.0, e[1:], mask[1:], skip_layers=[2]).sample
    out = tiny.forward_batched(x, 500.0, e, mask, skip_layers=[(), (2,)])
    assert torch.allclose(out, torch.cat([r0, r1]), atol=1e-5)


@torch.no_grad()
def test_features_then_head_is_forward(tiny):
    x, e, mask = _inputs()
    feats = tiny(x, 250.0, e, mask, return_features=True)
    _, head = tiny.time_conditioning(250.0, x.shape[0])
    out = torch.cat(
        [tiny.head(feats[b : b + 1], head[b : b + 1], 4, 6) for b in range(2)]
    )
    assert torch.equal(out, tiny(x, 250.0, e, mask).sample)


def _ref(batch=2):
    return torch.randn(batch, 8, 2, 3, generator=torch.Generator().manual_seed(2))


@pytest.fixture
def ref_t(tiny):
    """Sets ``tiny.ref_timestep`` for one test and restores the shared default."""

    def set_(value):
        tiny.ref_timestep = value

    yield set_
    tiny.ref_timestep = None


@torch.no_grad()
def test_ref_timestep_at_image_t_is_shared(tiny, ref_t):
    x, e, mask = _inputs()
    shared = tiny(x, 500.0, e, mask, ref=_ref()).sample
    ref_t(500.0)
    assert torch.allclose(tiny(x, 500.0, e, mask, ref=_ref()).sample, shared, atol=1e-6)


@torch.no_grad()
def test_ref_timestep_zero_batched_matches_reference(tiny, ref_t):
    x, e, mask = _inputs()
    shared = tiny(x, 500.0, e, mask, ref=_ref()).sample
    ref_t(0.0)
    single = tiny(x, 500.0, e, mask, ref=_ref()).sample
    assert not torch.allclose(single, shared, atol=1e-3)
    batched = tiny.forward_batched(x, 500.0, e, mask, ref=_ref())
    assert torch.allclose(batched, single, atol=1e-5)
    r1 = tiny(x[1:], 500.0, e[1:], mask[1:], skip_layers=[2], ref=_ref()[1:]).sample
    out = tiny.forward_batched(x, 500.0, e, mask, skip_layers=[(), (2,)], ref=_ref())
    assert torch.allclose(out, torch.cat([single[:1], r1]), atol=1e-5)


@pytest.fixture
def ref_iso(tiny):
    tiny.ref_isolate = True
    yield
    tiny.ref_isolate = False


@pytest.mark.core
@torch.no_grad()
def test_ref_isolate_batched_matches_reference(tiny, ref_t, ref_iso):
    x, e, mask = _inputs()
    ref_t(0.0)
    single = tiny(x, 500.0, e, mask, ref=_ref()).sample
    tiny.ref_isolate = False
    assert not torch.allclose(tiny(x, 500.0, e, mask, ref=_ref()).sample, single)
    tiny.ref_isolate = True
    batched = tiny.forward_batched(x, 500.0, e, mask, ref=_ref())
    assert torch.allclose(batched, single, atol=1e-5)
    r1 = tiny(x[1:], 500.0, e[1:], mask[1:], skip_layers=[2], ref=_ref()[1:]).sample
    out = tiny.forward_batched(x, 500.0, e, mask, skip_layers=[(), (2,)], ref=_ref())
    assert torch.allclose(out, torch.cat([single[:1], r1]), atol=1e-5)


@torch.no_grad()
def test_ref_isolate_skip_spares_the_reference(tiny, ref_t, ref_iso):
    """A skipped block still runs the isolated reference, so the skip-22 uncond
    reads the cond branch's reference; ``ref_follows_skip`` skips it too."""
    ref_t(0.0)
    x, e, _ = _inputs(batch=1)
    tokens, rope = tiny.embed_sample(x, e, _ref(1))
    mod, _ = tiny.time_conditioning(500.0, 1)
    mod, n_ref = tiny.ref_modulation(mod, (2, 3))

    def stream(skip):
        out = tiny.run_layers(tokens, rope, mod, skip, n_img=24, n_ref=n_ref)
        return out[:, -n_ref:]

    full = stream(frozenset())
    assert torch.allclose(stream(frozenset({2})), full, atol=1e-6)
    assert torch.allclose(stream([frozenset({2})]), full, atol=1e-6)
    tiny.ref_follows_skip = True
    try:
        assert not torch.allclose(stream(frozenset({2})), full, atol=1e-3)
    finally:
        tiny.ref_follows_skip = False


@pytest.mark.core
@torch.no_grad()
def test_ref_cache_matches_uncached(tiny, ref_t, ref_iso):
    """One reference build serves cond, the skip uncond and later steps, per-sample
    and batched, and gives what the full sequence gives."""
    ref_t(0.0)
    ref = _ref(1)
    calls = []
    for seed, t, s in ((1, 500.0, 7), (5, 900.0, 4)):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(1, 8, 4, 6, generator=g)
        e = torch.randn(1, s, 32, generator=g)
        calls += [(x, t, e, None), (x, t, e, [2])]
    full = [tiny(x, t, e, skip_layers=k, ref=ref).sample for x, t, e, k in calls]
    tiny.ref_cache = cache = RefCache()
    try:
        cached = [tiny(x, t, e, skip_layers=k, ref=ref).sample for x, t, e, k in calls]
        x, t, e, _ = calls[0]
        batched = tiny.forward_batched(
            x.repeat(2, 1, 1, 1),
            t,
            e.repeat(2, 1, 1),
            skip_layers=[(), (2,)],
            ref=ref.repeat(2, 1, 1, 1),
        )
    finally:
        tiny.ref_cache = None
    for a, b in zip(cached, full):
        assert torch.allclose(a, b, atol=1e-5)
    assert torch.allclose(batched, torch.cat(full[:2]), atol=1e-5)
    assert cache.builds == 2  # the per-sample reference, then the batch of two


@torch.no_grad()
def test_ref_timestep_ignored_without_ref(tiny, ref_t):
    x, e, mask = _inputs()
    plain = tiny(x, 500.0, e, mask).sample
    ref_t(0.0)
    assert torch.equal(tiny(x, 500.0, e, mask).sample, plain)


@pytest.mark.core
@pytest.mark.parametrize("steps", [1, 50])
def test_snapped_sigmas_match_scheduler(steps):
    sched = MOSSImageScheduler()
    sched.set_timesteps(steps)
    assert torch.equal(sched.sigmas[:-1], snapped_sigmas(steps).float())
    assert sched.sigmas[-1] == 0


@pytest.mark.core
@torch.no_grad()
@pytest.mark.parametrize("cfg,skip", [(3.0, (2,)), (3.0, ()), (1.0, ())])
def test_denoise_matches_scheduler_loop(tiny, cfg, skip):
    """Our loop vs ``MOSSImagePipeline.__call__``'s, written against the scheduler."""
    x, e, mask = _inputs(batch=1)
    _, ne, nmask = _inputs(batch=2, s=5)
    ne, nmask = ne[1:], nmask[1:]
    sched = MOSSImageScheduler()
    sched.set_timesteps(6)
    ref = x.clone()
    for t in sched.timesteps:
        pred = tiny(ref, t, e, mask).sample.float()
        if cfg != 1.0:
            un = tiny(ref, t, ne, nmask, skip_layers=skip).sample.float()
            pred = un + cfg * (pred - un)
        ref = sched.step(pred, t, ref, return_dict=False)[0]
    ours = denoise(
        tiny, x, e, mask, ne, nmask, snapped_sigmas(6), cfg=cfg, uncond_skip=skip
    )
    assert torch.equal(ours, ref)
    batched = denoise(
        tiny,
        x,
        e,
        mask,
        ne,
        nmask,
        snapped_sigmas(6),
        cfg=cfg,
        uncond_skip=skip,
        batched=True,
    )
    assert torch.allclose(batched, ref, atol=1e-4)


@torch.no_grad()
def test_denoise_runs_the_text_embedder_once_per_prompt(tiny, monkeypatch):
    x, e, mask = _inputs(batch=1)
    _, ne, nmask = _inputs(batch=2, s=5)
    calls = []
    embed = tiny.text_embedder.forward
    monkeypatch.setattr(
        tiny.text_embedder, "forward", lambda *a: calls.append(1) or embed(*a)
    )
    denoise(tiny, x, e, mask, ne[1:], nmask[1:], snapped_sigmas(6), uncond_skip=(2,))
    assert len(calls) == 2
    assert tiny.text_cache is None


@torch.no_grad()
def test_denoise_spectrum_protocol(tiny):
    """A forecaster that replays the last observed features is called in order."""
    x, e, mask = _inputs(batch=1)
    calls = []

    class Hold:
        def begin(self, sigmas):
            calls.append(("begin", len(sigmas)))

        def is_full_step(self, i):
            return i % 2 == 0

        def observe(self, i, features, noise):
            calls.append(("observe", i, tuple(features.shape)))
            self.last = features

        def keep_x0(self, x0):
            self.x0 = x0

        def correct(self, i, x0, sigma, noise):
            assert x0.shape == self.x0.shape
            return x0

        def forecast(self, i):
            calls.append(("forecast", i))
            return self.last

    denoise(
        tiny,
        x,
        e,
        mask,
        e,
        mask,
        snapped_sigmas(4),
        cfg=2.0,
        uncond_skip=(1,),
        spectrum=Hold(),
    )
    assert calls[0] == ("begin", 4)
    assert [c[0] for c in calls[1:]] == ["observe", "forecast", "observe", "forecast"]
    assert calls[1][2] == (2, 24, 96)


class _ExactX0:
    """Stub DiT whose velocity is the exact ``ε − x₀`` for a fixed ``x₀``."""

    def __init__(self, x0):
        self.x0 = x0

    def __call__(self, latents, t, e, m, skip_layers=(), return_features=True):
        return latents.clone()

    def time_conditioning(self, t, batch):
        return None, t / 1000

    def head(self, features, sigma, h, w):
        return (features - self.x0) / sigma.clamp_min(1e-4)


@pytest.mark.core
@torch.no_grad()
@pytest.mark.parametrize("sampler", ["euler", "er_sde"])
def test_denoise_samplers_land_on_exact_x0(sampler):
    """With the exact velocity, both samplers integrate to x₀ (er_sde's injected
    noise cancels against the drift on an exact model)."""
    g = torch.Generator().manual_seed(2)
    x0, noise = torch.randn(2, 1, 8, 4, 6, generator=g)
    e, mask = torch.zeros(1, 3, 4), torch.ones(1, 3, dtype=torch.bool)
    z = denoise(
        _ExactX0(x0),
        noise,
        e,
        mask,
        e,
        mask,
        snapped_sigmas(20),
        cfg=3.0,
        sampler=sampler,
        seed=0,
    )
    assert torch.allclose(z, x0, atol=1e-5)


@pytest.mark.core
@torch.no_grad()
def test_ref_pos_offset_moves_the_reference_beside_the_image(tiny):
    """``offset`` shifts only the reference rows' w coordinate, by the image width;
    the batched path follows ``tiny.ref_pos`` as the per-sample one does."""
    h, w, s = 4, 6, 7
    a = tiny.rope(h, w, s, "cpu", (2, 3))
    b = tiny.rope(h, w, s, "cpu", (2, 3), "offset")
    n = h * w + s
    assert torch.equal(a[:, :n], b[:, :n]) and not torch.allclose(a[:, n:], b[:, n:])
    with pytest.raises(ValueError, match="ref_pos"):
        tiny.rope(h, w, s, "cpu", (2, 3), "side")

    x, e, mask = _inputs()
    single = tiny(x, 500.0, e, mask, ref=_ref()).sample
    tiny.ref_pos = "offset"
    try:
        off = tiny(x, 500.0, e, mask, ref=_ref()).sample
        assert not torch.allclose(off, single)
        assert torch.allclose(
            tiny.forward_batched(x, 500.0, e, mask, ref=_ref()), off, atol=1e-5
        )
    finally:
        tiny.ref_pos = "aligned"


@pytest.mark.core
@torch.no_grad()
def test_ref_pos_canvas_is_one_wide_picture(tiny):
    """``canvas`` gives the image and a same-height reference the coordinates of
    the left and right panels of one ``width + rw`` picture; a smaller reference
    keeps unit spacing, centred on the canvas's row axis."""
    h, w, s, rw = 4, 6, 7, 3
    n = h * w
    rope = tiny.rope(h, w, s, "cpu", (h, rw), "canvas")
    wide = tiny.rope(h, w + rw, s, "cpu")
    panels = wide[0, : h * (w + rw)].view(h, w + rw, -1)
    assert torch.allclose(rope[0, :n], panels[:, :w].flatten(0, 1), atol=1e-6)
    assert torch.allclose(rope[0, n + s :], panels[:, w:].flatten(0, 1), atol=1e-6)
    assert torch.equal(rope[:, n : n + s], wide[:, h * (w + rw) :])

    small = tiny.rope(h, w, s, "cpu", (2, rw), "canvas")
    assert torch.allclose(small[0, :n], rope[0, :n])
    rows = rope[0, n + s :].view(h, rw, -1)
    assert torch.allclose(small[0, n + s :], rows[1:3].flatten(0, 1), atol=1e-6)

    x, e, mask = _inputs()
    tiny.ref_pos = "canvas"
    try:
        out = tiny(x, 500.0, e, mask, ref=_ref()).sample
        assert torch.allclose(
            tiny.forward_batched(x, 500.0, e, mask, ref=_ref()), out, atol=1e-5
        )
    finally:
        tiny.ref_pos = "aligned"


def _f16in_with_s_acc(q, k, v, softmax_scale=None, s_acc=None):
    return q


def _f16in_without_s_acc(q, k, v, softmax_scale=None):
    return q


def test_blocks_ask_for_two_fp16_accumulators_up_to_block_24(monkeypatch):
    monkeypatch.delenv("FLASH_ATTN_FP16ACC_FWD", raising=False)
    monkeypatch.setattr(moss_model, "flash_attn_f16in_func", _f16in_with_s_acc)
    modes = [moss_model.block_s_acc(42, i) for i in range(42)]
    assert modes[25:] == [0] * 17
    assert modes[:25] == [1] * 25
    # a depth that was not measured
    assert moss_model.block_s_acc(4, 0) is None


def test_s_acc_is_left_to_the_wheel_when_it_cannot_be_set(monkeypatch):
    monkeypatch.setattr(moss_model, "flash_attn_f16in_func", _f16in_with_s_acc)
    for value in ("", "all", "0"):
        monkeypatch.setenv("FLASH_ATTN_FP16ACC_FWD", value)
        assert moss_model.block_s_acc(42, 0) is None
    monkeypatch.delenv("FLASH_ATTN_FP16ACC_FWD")
    monkeypatch.setattr(moss_model, "flash_attn_f16in_func", _f16in_without_s_acc)
    assert moss_model.block_s_acc(42, 0) is None
    monkeypatch.setattr(moss_model, "flash_attn_f16in_func", None)
    assert moss_model.block_s_acc(42, 0) is None


@torch.no_grad()
def test_each_block_calls_fa2_with_its_s_acc(monkeypatch):
    calls = []

    def f16in(q, k, v, softmax_scale=None, s_acc="unset"):
        calls.append(s_acc)
        return moss_model._sdpa(q, k, v)

    monkeypatch.delenv("FLASH_ATTN_FP16ACC_FWD", raising=False)
    monkeypatch.setattr(moss_model, "flash_attn_f16in_func", f16in)
    monkeypatch.setattr(moss_model, "flash_attn_f16in_takes", lambda q, k, v: True)
    monkeypatch.setattr(moss_model, "_flash_ok", lambda x: True)
    monkeypatch.setitem(moss_model.S_ACC_FP32_BLOCKS, 4, (3,))
    torch.manual_seed(0)
    model = MOSSImageTransformer(
        dim=96, ffn_dim=128, num_heads=4, num_layers=4, text_dim=32, latent_channels=8
    ).eval()
    assert [layer.s_acc for layer in model.layers] == [1, 1, 1, 0]
    x, e, mask = _inputs(batch=1)
    model(x, 500.0, e, mask)
    # the text embedder's two blocks pass no mode, then the four blocks pass theirs
    assert calls == ["unset", "unset", 1, 1, 1, 0]
    assert moss_model._S_ACC is None


@torch.no_grad()
def test_o_follows_an_fp16_v_on_any_wheel(monkeypatch):
    seen = []

    def with_out(q, k, v, softmax_scale=None, s_acc=None, out_dtype=None):
        seen.append(out_dtype)
        return moss_model._sdpa(q, k, v).to(out_dtype or torch.bfloat16)

    def without_out(q, k, v, softmax_scale=None, s_acc=None):
        return moss_model._sdpa(q, k, v).bfloat16()

    monkeypatch.setattr(moss_model, "flash_attn_f16in_takes", lambda q, k, v: True)
    monkeypatch.setattr(moss_model, "_flash_ok", lambda x: True)
    q = torch.randn(1, 5, 64)
    rope = torch.zeros(1, 5, 16)
    for fn, has in ((with_out, True), (without_out, False)):
        monkeypatch.setattr(moss_model, "flash_attn_f16in_func", fn)
        monkeypatch.setattr(moss_model, "_F16IN_OUT_DTYPE", has)
        for dtype in (torch.float16, torch.bfloat16):
            out = moss_model._attention(q, q, q.to(dtype), rope, 4)
            assert out.dtype == dtype
    assert seen == [torch.float16, None]
