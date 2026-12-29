"""The Anima fp32 stream's invariants: ``bf16`` is today's forward and sampler bit for bit,
``fp32`` keeps every parameter's dtype, runs the stream in fp32 and the block linears in
bf16, and survives what generation and the trainer do around it."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from library.anima.int8 import CONVERT_SUFFIXES
from library.anima.models import Anima
from library.anima.stream import (
    Fp16KeptRMSNorm,
    Fp16Linear,
    Fp16TrainLinear,
    Fp32Linear,
    Fp32RMSNorm,
    adapter_fp32_,
    block_fp16_,
    block_fp16_train_,
    fp16_block_dtype,
    fp32_linears,
    latent_dtype,
    settle_block_dtype,
    settle_training_stream,
    stream_fp32_,
    training_input_dtype,
)
from library.anima.strategy import AnimaTextEncodingStrategy
from library.anima.trainer.cli import setup_parser
from library.anima.trainer.step import AnimaStep
from library.anima.trainer.trainer import AnimaTrainer
from library.inference import generation
from library.inference.args import build_default_args
from library.inference.models import load_dit_model
from library.inference.request import GenerationRequest
from library.runtime import flash16
from networks import attention_dispatch
from networks.lora_modules.hydra import HydraLoRAModule
from networks.lora_modules.lora import LoRAModule


def tiny(*, concat_padding_mask: bool = False, llm_adapter: bool = False) -> Anima:
    torch.manual_seed(0)
    model = Anima(
        max_img_h=256,
        max_img_w=256,
        max_frames=4,
        in_channels=16,
        out_channels=16,
        patch_spatial=2,
        patch_temporal=1,
        concat_padding_mask=concat_padding_mask,
        model_channels=64,
        num_blocks=2,
        num_heads=4,
        mlp_ratio=2.0,
        crossattn_emb_channels=1024 if llm_adapter else 64,
        use_adaln_lora=True,
        adaln_lora_dim=16,
        use_llm_adapter=llm_adapter,
        attn_mode="torch",
    )
    for block in model.blocks:
        block.reset_parameters()
    for p in model.parameters():
        nn.init.normal_(p, std=0.05)
    return model.eval().to(torch.bfloat16)


def inputs():
    torch.manual_seed(1)
    return (
        torch.randn(1, 16, 1, 8, 8),
        torch.tensor([0.5]),
        torch.randn(1, 8, 64).to(torch.bfloat16),
    )


@pytest.mark.core
def test_conversion_keeps_parameters_and_block_linears():
    model = tiny()
    before = {n: (p.dtype, p.detach().clone()) for n, p in model.named_parameters()}
    stream_fp32_(model)

    for n, p in model.named_parameters():
        assert p.dtype == before[n][0] and torch.equal(p, before[n][1])
    assert model.dtype == torch.bfloat16
    swapped = {id(m) for m in model.modules() if isinstance(m, Fp32Linear)}
    assert swapped == {id(m) for m in fp32_linears(model)}
    for name, m in model.named_modules():
        if name.endswith(CONVERT_SUFFIXES) or name.endswith("kv_proj"):
            assert type(m) is nn.Linear, name
    assert len(swapped) == 1 + 1 + 2 + 2 + 2 * 4  # embed, head, t, final, 2 × adaln


@pytest.mark.core
def test_block_gemms_stay_bf16_and_the_stream_stays_fp32():
    model = tiny()
    stream_fp32_(model)
    seen = {}

    def tap(name):
        def hook(_mod, inputs, output):
            seen[name] = (inputs[0].dtype, output.dtype)

        return hook

    block = model.blocks[-1]
    for name, m in (
        ("qkv", block.self_attn.qkv_proj),
        ("kv", block.cross_attn.kv_proj),
        ("mlp", block.mlp.layer1),
        ("adaln", block.adaln_up_mlp),
        ("head", model.final_layer.linear),
        ("embed", model.x_embedder.proj[1]),
    ):
        m.register_forward_hook(tap(name))
    block.register_forward_hook(tap("block"))
    with torch.no_grad():
        out = model(*inputs())

    assert seen["qkv"][1] == seen["kv"][1] == seen["mlp"][1] == torch.bfloat16
    for name in ("adaln", "head", "embed"):
        assert seen[name][1] == torch.float32, name
    assert seen["block"] == (torch.float32, torch.float32)
    assert out.dtype == torch.float32


@pytest.mark.core
def test_fp16_blocks_keep_the_fp32_stream_under_a_lora_hook():
    model = tiny()
    x, t, c = inputs()
    stream_fp32_(model)
    with torch.no_grad():
        narrow = model(x, t, c)

    model = tiny()
    block_fp16_(model)
    stream_fp32_(model)
    names = {n for n, m in model.named_modules() if isinstance(m, Fp16Linear)}
    assert len(names) == 7 * len(model.blocks)
    assert {n for n, _ in model.named_modules() if n.endswith(CONVERT_SUFFIXES)} < names
    kv = model.blocks[0].cross_attn.kv_proj
    lora = LoRAModule("lora_unet_kv", kv, 1.0, 4, 1)
    lora.apply_to()  # first: until then the base linear is its submodule, and .to() casts it
    lora.to(torch.bfloat16).eval()
    seen = []
    for m in (kv, model.blocks[0].mlp.layer2, model.blocks[0]):
        m.register_forward_hook(lambda _m, _i, out: seen.append(out.dtype))
    with torch.no_grad():
        wide = model(x, t, c)
    # a zero LoRA: its bf16 delta must not widen v, which FA2 takes in 16 bits only
    assert seen == [torch.float16, torch.float16, torch.float32]
    assert wide.dtype == torch.float32
    assert 0 < (wide - narrow).norm() / narrow.norm() < 0.05


@pytest.mark.core
def test_fp16_load_dtypes():
    """A merged or fp16 weight outside the blocks is not rounded to bf16; one bf16 holds is."""
    exact = torch.tensor([1.0, 0.5])
    fine = torch.tensor([1.0 + 2**-10, 0.5])
    adaln = "blocks.3.adaln_up_mlp.weight"
    assert (
        fp16_block_dtype("blocks.3.cross_attn.kv_proj.weight", exact) == torch.float16
    )
    assert fp16_block_dtype(adaln, exact) == torch.bfloat16
    assert fp16_block_dtype(adaln, fine) == torch.float32
    assert fp16_block_dtype(adaln, fine.half()) == torch.float16
    for key in (
        "llm_adapter.blocks.0.mlp.0.weight",
        "blocks.3.self_attn.q_norm.weight",
    ):
        assert fp16_block_dtype(key, fine) == torch.bfloat16


def test_rope_keeps_fp32_up_to_attention():
    model = tiny()
    stream_fp32_(model)
    q_norm = model.blocks[0].self_attn.q_norm
    assert type(q_norm) is Fp32RMSNorm
    x = torch.randn(1, 2, 4, 16).to(torch.bfloat16)
    assert q_norm(x).dtype == torch.float32

    plain = tiny()
    stream_fp32_(plain, rope=False)
    assert type(plain.blocks[0].self_attn.q_norm) is not Fp32RMSNorm


@pytest.mark.core
def test_stream_moves_the_prediction_only_a_little():
    x, t, c = inputs()
    model = tiny()
    with torch.no_grad():
        narrow = model(x.to(torch.bfloat16), t.to(torch.bfloat16), c).float()
    stream_fp32_(model)
    with torch.no_grad():
        wide = model(x, t, c)
    assert torch.isfinite(wide).all()
    assert (wide - narrow).norm() / narrow.norm() < 0.05


def gen_args(**over):
    argv = ["--text_encoder", "x", "--save_path", "x", "--prompt", "x"]
    argv += ["--image_size", "32", "32", "--infer_steps", "3", "--seed", "3"]
    argv += ["--guidance_scale", "1.0", "--flow_shift", "3.0", "--sampler", "euler"]
    argv += ["--device", "cpu"]
    args = build_default_args(argv)
    return SimpleNamespace(**{**vars(args), **over})


def context():
    torch.manual_seed(2)
    return {"embed": [torch.randn(1, 8, 64)], "prompt": "x"}


def today(model, args, ctx):
    """The loop as it stood before ``--stream``."""
    seed_g = torch.Generator(device="cpu").manual_seed(args.seed)
    from diffusers.utils.torch_utils import randn_tensor

    device = torch.device("cpu")
    latents = randn_tensor(
        (1, 16, 1, 4, 4), generator=seed_g, device=device, dtype=torch.bfloat16
    )
    embed = ctx["embed"][0].to(torch.bfloat16)
    pad = torch.zeros(1, 1, 4, 4, dtype=torch.bfloat16)
    timesteps, sigmas = generation.inference_utils.get_timesteps_sigmas(3, 3.0, device)
    timesteps = timesteps.to(device, dtype=torch.bfloat16)
    for i, t in enumerate(timesteps):
        with torch.no_grad():
            v = model(latents, t.expand(1), embed, padding_mask=pad)
        latents = (latents.float() - (sigmas[i] - sigmas[i + 1]) * v.float()).to(
            latents.dtype
        )
    return latents


@pytest.mark.core
def test_bf16_generation_is_bit_identical_to_today():
    model = tiny(concat_padding_mask=True)
    args, ctx = gen_args(), context()
    expected = today(model, args, ctx)
    got = generation.generate_body(args, model, ctx, None, torch.device("cpu"), 3)
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, expected)


def test_fp32_generation_keeps_the_sampler_state():
    model = tiny(concat_padding_mask=True)
    stream_fp32_(model)
    assert latent_dtype(model) == torch.float32
    got = generation.generate_body(
        gen_args(), model, context(), None, torch.device("cpu"), 3
    )
    assert got.dtype == torch.float32
    assert torch.isfinite(got).all()


@pytest.mark.core
def test_fp32_is_the_cli_default_and_a_namespace_without_it_is_bf16():
    assert gen_args().stream == "fp32"
    assert latent_dtype(SimpleNamespace()) == torch.bfloat16
    assert "--stream" not in GenerationRequest().to_argv()
    argv = GenerationRequest(stream="bf16").to_argv()
    assert argv[argv.index("--stream") + 1] == "bf16"


def adapter_inputs():
    torch.manual_seed(4)
    mask = torch.arange(8)[None] < 6
    return (
        torch.randn(1, 8, 1024).to(torch.bfloat16),
        torch.randint(0, 100, (1, 8)),
        mask,
        mask,
    )


@pytest.mark.core
def test_generation_runs_the_adapter_in_fp32_up_to_kv_proj(monkeypatch):
    """Its bf16 weights stay, and the embedding is not rounded on the way to the blocks."""
    from library.inference import models as im

    monkeypatch.setattr(
        im.anima_utils, "load_anima_model", lambda *a, **k: tiny(llm_adapter=True)
    )
    monkeypatch.setattr(im, "attach_adapters", lambda *a, **k: None)
    monkeypatch.setattr(im, "clean_memory_on_device", lambda *a: None)
    # the bf16 adapter's FA2 has no CPU kernel; it falls back to SDPA
    monkeypatch.setattr(attention_dispatch, "flash_attn_varlen_func", None)
    ref = tiny(llm_adapter=True).float()
    with torch.no_grad():
        want, _ = ref._preprocess_text_embeds(
            *(v.float() if v.is_floating_point() else v for v in adapter_inputs())
        )
    off, seen = {}, {}
    for stream in ("bf16", "fp32"):
        args = gen_args(
            dit="/nowhere", lora_weight=None, stream=stream, attn_mode="torch"
        )
        dit = load_dit_model(args, torch.device("cpu"), torch.bfloat16)
        assert {p.dtype for p in dit.llm_adapter.parameters()} == {torch.bfloat16}
        with torch.no_grad():
            emb, _ = dit._preprocess_text_embeds(*adapter_inputs())
        off[stream] = (emb.float() - want).norm() / want.norm()
        dit.concat_padding_mask = False
        dit.blocks[0].cross_attn.kv_proj.register_forward_pre_hook(
            lambda _m, a, s=stream: seen.update({s: (a[0].dtype, a[0].clone())})
        )
        ctx = {"embed": [emb], "prompt": "x"}
        generation.generate_body(args, dit, ctx, None, torch.device("cpu"), 3)
        assert seen[stream][0] == latent_dtype(dit) == emb.dtype
        assert torch.equal(seen[stream][1], emb)
    assert off["fp32"] < 1e-5 < off["bf16"]
    adapter_fp32_(tiny())  # a DiT with no adapter is left as it is


@pytest.mark.core
@pytest.mark.parametrize("stream", ["fp32", "bf16"])
def test_training_reads_the_cached_embedding_unrounded(stream):
    """An fp16 cache reaches kv_proj, and a dropped row the uncond, as written; bf16 stream: bf16."""
    from library.training.forward import prepare_text_conds

    torch.manual_seed(5)
    cached, uncond = torch.randn(2, 8, 64).half(), torch.randn(1, 8, 64).half()
    dtype = training_input_dtype(argparse.Namespace(stream=stream), torch.bfloat16)
    tc = prepare_text_conds(
        text_encoder_conds=[None, None, None, None, cached],
        batch={"caption_dropout_rates": torch.tensor([0.0, 1.0])},
        text_encoding_strategy=AnimaTextEncodingStrategy(),
        device=torch.device("cpu"),
        weight_dtype=torch.bfloat16,
        crossattn_dtype=dtype,
        uncond_crossattn_emb=uncond.to(dtype),
    )
    want = torch.stack([cached[0], uncond[0]])
    assert tc.crossattn_emb.dtype == dtype
    assert torch.equal(tc.crossattn_emb, want.to(dtype))
    assert torch.equal(tc.crossattn_emb.half(), want) == (stream == "fp32")


@pytest.mark.parametrize(
    ("stream", "easycontrol", "attn", "swapped", "fp16"),
    [
        ("fp32", None, "flash", True, True),
        ("fp32", None, "torch", True, False),
        ("bf16", None, "flash", False, False),
        ("fp32", "ec.safetensors", "flash", False, False),
    ],
)
def test_load_gates_the_conversion(
    monkeypatch, stream, easycontrol, attn, swapped, fp16
):
    from library import anima as anima_pkg
    from library.inference import models as im

    model = tiny()
    monkeypatch.setattr(
        im.anima_utils, "load_anima_model", lambda *a, **k: model, raising=True
    )
    monkeypatch.setattr(im, "attach_adapters", lambda *a, **k: None)
    monkeypatch.setattr(attention_dispatch, "_F16IN_OUT_DTYPE", True)
    monkeypatch.setattr(im, "clean_memory_on_device", lambda *a: None)
    assert anima_pkg is not None
    args = gen_args(
        dit="/nowhere",
        lora_weight=None,
        stream=stream,
        easycontrol_weight=easycontrol,
        attn_mode=attn,
    )
    out = load_dit_model(args, torch.device("cpu"), torch.bfloat16)
    for cls, on in ((Fp32Linear, swapped), (Fp16Linear, fp16)):
        assert any(isinstance(m, cls) for m in out.modules()) is on
    assert latent_dtype(out) == (torch.float32 if swapped else torch.bfloat16)


@pytest.mark.parametrize(
    ("over", "called"),
    [
        ({}, [True]),
        ({"int8_mean": "off"}, [False]),
        ({"attn_mode": "torch"}, []),
        ({"stream": "bf16"}, []),
    ],
)
def test_load_gates_the_int8_fp16_blocks(monkeypatch, over, called):
    from library.anima import int8
    from library.inference import models as im

    monkeypatch.setattr(im.anima_utils, "load_anima_model", lambda *a, **k: tiny())
    monkeypatch.setattr(im, "attach_adapters", lambda *a, **k: None)
    monkeypatch.setattr(im, "clean_memory_on_device", lambda *a: None)
    monkeypatch.setattr(attention_dispatch, "_F16IN_OUT_DTYPE", True)
    monkeypatch.setattr(int8, "infer_load_file", lambda *a: "")
    monkeypatch.setattr(int8, "convert_for_inference", lambda *a: None)
    seen = []
    monkeypatch.setattr(int8, "infer_blocks_fp16_", lambda _m, on: seen.append(on))
    base = dict(stream="fp32", attn_mode="flash", easycontrol_weight=None)
    args = gen_args(dit="/nowhere", lora_weight=None, int8=True, **(base | over))
    out = load_dit_model(args, torch.device("cpu"), torch.bfloat16)
    assert seen == called
    assert not any(isinstance(m, Fp16Linear) for m in out.modules())


def test_load_with_dy_exp_takes_the_training_form(monkeypatch):
    from library.inference import models as im

    monkeypatch.setattr(im.anima_utils, "load_anima_model", lambda *a, **k: tiny())
    monkeypatch.setattr(im, "attach_adapters", lambda *a, **k: None)
    monkeypatch.setattr(attention_dispatch, "_F16IN_OUT_DTYPE", True)
    monkeypatch.setattr(im, "clean_memory_on_device", lambda *a: None)
    args = gen_args(dit="/nowhere", lora_weight=None, stream="fp32", attn_mode="flash")
    out = load_dit_model(args, torch.device("cpu"), torch.bfloat16, dy_exp=4)
    ms = [m for m in out.modules() if type(m) is Fp16TrainLinear]
    assert len(ms) == 7 * len(out.blocks) and all(m.dy_exp == 4 for m in ms)
    assert not any(isinstance(m, Fp16Linear) for m in out.modules())


def test_dy_exp_holds_a_large_gradient():
    m = torch.nn.Linear(64, 32, bias=False)
    m.weight.data = m.weight.data.to(torch.float16)
    m.__class__ = Fp16TrainLinear
    x = torch.randn(8, 64, requires_grad=True)
    dy = 220 * torch.randn(8, 32).clamp(-1, 1)
    want = dy @ m.weight.data.float()
    got = {}
    for m.dy_exp in (4, 16):
        got[m.dy_exp] = torch.autograd.grad(m(x), x, dy)[0]
    assert torch.allclose(got[4], want, rtol=1e-2, atol=0.5)
    assert not torch.allclose(got[16], want, rtol=1e-2, atol=0.5)


@pytest.mark.core
def test_training_flag_defaults_to_fp32():
    assert setup_parser().parse_args([]).stream == "fp32"
    assert setup_parser().parse_args(["--stream", "bf16"]).stream == "bf16"
    with pytest.raises(SystemExit):
        setup_parser().parse_args(["--stream", "fp16"])


@pytest.mark.parametrize(
    ("network_module", "stream"),
    [("networks.methods.easycontrol", "bf16"), ("networks.lora_anima", "fp32")],
)
def test_easycontrol_trains_on_bf16(network_module, stream):
    args = SimpleNamespace(network_module=network_module, stream="fp32")
    settle_training_stream(args)
    assert args.stream == stream


@pytest.mark.parametrize(("stream", "stamped"), [("bf16", False), ("fp32", True)])
def test_lora_records_the_stream(stream, stamped):
    meta = {}
    args = SimpleNamespace(
        weighting_scheme="none",
        logit_mean=0.0,
        logit_std=1.0,
        mode_scale=1.29,
        timestep_sampling="sigma",
        sigmoid_scale=1.0,
        discrete_flow_shift=1.0,
        stream=stream,
    )
    AnimaTrainer._update_metadata(meta, args)
    assert ("ss_stream" in meta) is stamped
    if stamped:
        assert meta["ss_stream"] == "fp32"


@pytest.mark.parametrize(
    ("stream", "weight_dtype", "expected"),
    [
        ("bf16", torch.bfloat16, torch.bfloat16),
        ("bf16", torch.float32, torch.float32),
        ("fp32", torch.bfloat16, torch.float32),
    ],
)
def test_training_input_and_sigma_follow_the_stream(stream, weight_dtype, expected):
    args = SimpleNamespace(
        sampler="default",
        ip_noise_gamma=None,
        stream=stream,
    )
    ctx = SimpleNamespace(
        args=args,
        noise_scheduler=SimpleNamespace(
            config=SimpleNamespace(num_train_timesteps=1000)
        ),
        accelerator=SimpleNamespace(device=torch.device("cpu")),
        weight_dtype=weight_dtype,
        network=SimpleNamespace(),
    )
    latents = torch.randn(1, 16, 8, 8)
    noisy, timesteps, _ = AnimaStep._sample_noisy_input(
        SimpleNamespace(_hydra_warmup_step=0),
        ctx,
        latents,
        torch.randn_like(latents),
        is_train=True,
        sigmas=torch.tensor([0.3]),
    )
    assert noisy.dtype == timesteps.dtype == expected


@pytest.mark.core
def test_training_gradient_reaches_a_lora_past_the_stream():
    model = tiny().train()
    model.requires_grad_(False)
    stream_fp32_(model)
    block = model.blocks[0]
    loras = [
        LoRAModule(f"lora_unet_{i}", target, 1.0, 4, 1)
        for i, target in enumerate((block.adaln_up_mlp, block.self_attn.output_proj))
    ]
    for lora in loras:
        lora.to(torch.bfloat16)
        lora.apply_to()
        lora.train()
    x, t, c = inputs()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(x, t, c)
    assert out.dtype == torch.float32
    out.square().mean().backward()
    for lora in loras:
        grad = lora.lora_up.weight.grad
        assert grad.dtype == torch.bfloat16
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())


def test_a_compiled_block_is_one_graph_with_fa2_rounding(monkeypatch):
    """The modulation's autocast exit and ``Attention.forward``'s FA2 rounding stay in the
    block's graph, so ``compile_dynamic_seq`` keeps one graph per block."""
    model = tiny()
    stream_fp32_(model)
    model.requires_grad_(False)
    params = attention_dispatch.AttentionParams.create_attention_params("torch", None)
    monkeypatch.setattr(
        type(params), "supports_fp32", property(lambda self: False), raising=True
    )
    x = torch.randn(1, 1, 16, 1, 64).requires_grad_()
    args = (
        x,
        torch.randn(1, 1, 64),
        torch.randn(1, 8, 64).to(torch.bfloat16),
        params,
        (torch.randn(1, 16, 16), torch.randn(1, 16, 16)),
        torch.randn(1, 1, 3 * 64),
    )
    torch.set_autocast_enabled("cuda", True)  # the state FA2's branch reads
    try:
        assert torch.is_autocast_enabled()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            explained = torch._dynamo.explain(model.blocks[0]._forward)(*args)
    finally:
        torch.set_autocast_enabled("cuda", False)
    assert explained.graph_count == 1
    assert explained.graph_break_count == 0


# --block_dtype fp16


def fp16_linear(inp=32, out=24) -> Fp16TrainLinear:
    torch.manual_seed(0)
    lin = nn.Linear(inp, out, bias=False).half().requires_grad_(False)
    lin.__class__ = Fp16TrainLinear
    return lin


def is_fp16_valued(t: torch.Tensor) -> bool:
    return t.dtype == torch.float32 and torch.equal(t.half().float(), t)


@pytest.mark.core
def test_fp16_train_linear_keeps_a_small_gradient_and_its_weight():
    lin = fp16_linear()
    kept = lin.weight.clone()
    nn.Sequential(lin).to(dtype=torch.bfloat16)  # what prepare_with_accelerator does
    assert lin.weight.dtype == torch.float16 and torch.equal(lin.weight, kept)
    x = torch.randn(2, 8, 32, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = lin(x)
    assert is_fp16_valued(y)
    g = 1e-8 * torch.randn(2, 8, 24)  # zero in fp16
    y.backward(g)
    want = g @ kept.float()
    assert (x.grad - want).norm() < 1e-2 * want.norm()


@pytest.mark.core
@pytest.mark.parametrize("size", [1e-8, 1e-2])
def test_fp16_forward_proj_has_the_two_calls_gradients(size):
    lin = fp16_linear()
    x = (50 * torch.randn(2, 8, 32)).requires_grad_()
    p = torch.randn(4, 32, requires_grad=True)
    gy, gh = size * torch.randn(2, 8, 24), size * torch.randn(2, 8, 4)
    y, h = lin.forward_proj(x, p)
    assert torch.equal(y, lin(x)) and h.dtype == torch.float32
    assert (h - x @ p.t()).norm() < 2e-3 * h.norm()
    torch.autograd.backward([y, h], [gy, gh])
    dx = gy @ lin.weight.float() + gh @ p
    dp = gh.flatten(0, 1).t() @ x.flatten(0, 1)
    assert (x.grad - dx).norm() < 1e-2 * dx.norm()
    assert (p.grad - dp).norm() < 2e-3 * dp.norm()


def test_the_fp16_backward_leaves_autocast():
    """A compiled backward is traced under the forward's autocast, which would run its GEMMs
    in bf16 on a weight cast every call."""
    lin = fp16_linear()
    x = torch.randn(2, 8, 32, requires_grad=True)
    p = torch.randn(4, 32, requires_grad=True)
    seen, matmul = [], torch.Tensor.__matmul__

    def spy(a, b):
        out = matmul(a, b)
        seen.append((tuple(b.shape), out.dtype))
        return out

    with (
        torch.autocast("cpu", dtype=torch.bfloat16),
        pytest.MonkeyPatch.context() as mp,
    ):
        y, h = lin.forward_proj(x, p)
        mp.setattr(torch.Tensor, "__matmul__", spy)
        (y.mean() + h.mean()).backward()
    f16 = torch.float16
    assert seen == [((24, 32), f16), ((4, 32), torch.bfloat16), ((16, 32), f16)]


@pytest.mark.parametrize("cls", [LoRAModule, HydraLoRAModule])
def test_a_lora_on_an_fp16_linear_sums_in_fp16(cls):
    lin = fp16_linear()
    lora = cls("lora_unet_x", lin, 1.0, 4, 4)
    up = lora.lora_up.weight if cls is LoRAModule else lora.lora_up_weight
    nn.init.normal_(up, std=0.1)
    lora.apply_to()
    lora.train()
    seen, linear = [], nn.functional.linear

    def spy(x, w, *a, **k):
        seen.append((x.dtype, w.shape[0]))
        return linear(x, w, *a, **k)

    x = torch.randn(2, 8, 32, requires_grad=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(nn.functional, "linear", spy)
        y = lin(x)
    down = torch.float16 if cls is LoRAModule else torch.bfloat16  # Hydra: its own
    assert (torch.float16, 24) in seen and (down, 4) in seen
    assert is_fp16_valued(y)
    y.backward(1e-9 * torch.randn(y.shape))
    for g in (x.grad, up.grad, lora.lora_down.weight.grad):
        assert g.dtype == torch.float32 and g.abs().sum() > 0


def test_fp16_kept_norm_has_the_norms_gradient():
    norm = tiny().blocks[0].self_attn.q_norm.float()
    x0 = torch.randn(2, 8, 4, norm.weight.shape[0]).half().float()
    g = torch.randn_like(x0)
    out = []
    for cls in (Fp32RMSNorm, Fp16KeptRMSNorm):
        norm.__class__ = cls
        x = x0.clone().requires_grad_()
        y = norm(x)
        y.backward(g)
        out.append((y.detach(), x.grad))
    (y, dx), (y16, dx16) = out
    assert torch.allclose(y, y16, rtol=1e-5) and torch.allclose(dx, dx16, atol=1e-5)


@pytest.mark.parametrize("o16", [True, False])
def test_fp16_attention_hands_dout_on_unrounded(monkeypatch, o16):
    """The FA2 path on stand-in kernels: q, k, v in fp16, O fp16 in fp32, dO in bf16, and the saved O
    in fp16 where the wheel's backward takes it (`o16`)."""
    seen = {}

    def fwd(q, k, v, scale, s_acc, fp16_out):
        seen["fwd"] = (q.dtype, k.dtype, v.dtype, scale, s_acc, fp16_out)
        return q + v, torch.zeros(1), None

    def bwd(dout, q, k, v, out, lse, dq, dk, dv, *a, **kw):
        seen["bwd"] = (dout.dtype, out.dtype, kw["s_acc"])
        dq.copy_(dout), dk.zero_(), dv.copy_(dout)

    ad = attention_dispatch
    monkeypatch.setattr(flash16, "_wrapped_flash_attn_forward_f16in", fwd)
    monkeypatch.setattr(flash16, "_wrapped_flash_attn_backward", bwd)
    monkeypatch.setattr(flash16, "_BWD_TAKES_FP16_O", o16)
    monkeypatch.setattr(ad, "flash_attn_f16in_func", object())
    monkeypatch.setattr(ad, "flash_attn_f16in_takes", lambda *a: True)
    monkeypatch.setattr(ad, "_F16IN_OUT_DTYPE", True)
    q, k, v = (torch.randn(1, 6, 2, 16, requires_grad=True) for _ in range(3))
    params = ad.AttentionParams.create_attention_params("flash")
    out = ad.dispatch_attention(q, k, v, attn_params=params, s_acc=1)
    assert is_fp16_valued(out)
    out.backward(torch.full_like(out, 1e-9))
    f16, bf16 = torch.float16, torch.bfloat16
    assert seen["fwd"] == (f16, f16, f16, 0.25, 1, True)
    assert seen["bwd"] == (bf16, f16 if o16 else bf16, 1)
    assert torch.allclose(v.grad, torch.full_like(v, 1e-9), rtol=1e-2)


@pytest.mark.core
def test_fp16_training_blocks_reach_a_lora():
    model = tiny().train().requires_grad_(False)
    stream_fp32_(model)
    block_fp16_train_(model)
    n = sum(type(m) is Fp16TrainLinear for m in model.modules())
    assert n == 7 * len(model.blocks)
    assert type(model.blocks[0].cross_attn.k_norm) is Fp16KeptRMSNorm
    lora = LoRAModule("lora_unet_x", model.blocks[0].self_attn.qkv_proj, 1.0, 4, 1)
    lora.apply_to()
    lora.train()
    model.to(torch.bfloat16)
    x, t, c = inputs()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(x, t, c)
    out.square().mean().backward()
    assert torch.isfinite(lora.lora_up.weight.grad).all()
    assert lora.lora_up.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    ("int8", "stream", "attn", "kept"),
    [
        ("off", "fp32", "flash", "fp16"),
        ("full", "fp32", "flash", "fp16"),
        ("off", "bf16", "flash", "bf16"),
        ("off", "fp32", "torch", "bf16"),
    ],
)
def test_block_dtype_falls_back_to_bf16(monkeypatch, int8, stream, attn, kept):
    monkeypatch.setattr(attention_dispatch, "_F16IN_OUT_DTYPE", True)
    args = SimpleNamespace(block_dtype="fp16", int8=int8, stream=stream, attn_mode=attn)
    settle_block_dtype(args)
    assert args.block_dtype == kept
    assert setup_parser().parse_args([]).block_dtype == "fp16"
