"""The Anima int8 base's surface: which file supplies the forward copies, the plan it
refuses, the LoRA stamps, dX on block swap, the LoRA down from the quantizer's read and
the q|k|v mark. The GEMMs: ``test_moss_int8.py``."""

from __future__ import annotations

import dataclasses
import json
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import comfy_kitchen
import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from library import downloads
from library.anima import int8 as anima_int8
from library.anima.int8 import (
    CONVERT_SUFFIXES,
    stream_blocks_,
    ROUND_TO_NEAREST,
    check_plan,
    convert_dit_,
    convert_for_turbo,
    convert_targets,
    dequantize_checkpoint_,
    forward_file,
    infer_blocks_fp16_,
    load_input_means,
    train_blocks_fp16_,
)
from library.runtime.fp16_linear import Fp16TrainLinear
from library.anima.models import Anima
from library.anima.stream import Fp16Linear, stream_fp32_
from library.anima.trainer.trainer import AnimaTrainer
from library.anima.weights import is_int8_checkpoint
from library.int8.linear import (
    Int8Fp16Linear,
    Int8Fp16TrainLinear,
    _int8_flops,
    close_stream,
    convert_,
    infer_fp16_,
    quantize,
    stream_wqt_,
    train_fp16_,
)
from library.int8.qkv_save import QKVSave
from library.runtime.dynamo import _flash_flops, set_activation_memory_budget
from library.runtime.dit_setup import (
    _apply_activation_memory_budget,
    place_dit_for_training,
)
from networks.lora_modules.base import BaseLoRAModule
from networks.lora_modules.lora import LoRAModule
from networks.lora_modules.step_expert import StepExpertLoRAModule


@contextmanager
def selective_block_grad_ckpt(model: Anima):
    """Arm per-block unsloth-offload checkpointing for one forward, then restore.
    The recompute runs at backward, under whatever state the model is in then."""
    saved = [
        (b.gradient_checkpointing, b.unsloth_offload_checkpointing)
        for b in model.blocks
    ]
    for b in model.blocks:
        b.gradient_checkpointing = True
        b.unsloth_offload_checkpointing = True
    try:
        yield
    finally:
        for b, (g, u) in zip(model.blocks, saved):
            b.gradient_checkpointing = g
            b.unsloth_offload_checkpointing = u


def args(**over):
    base = dict(
        int8="full",
        int8_file=None,
        blocks_to_swap=0,
        base_weights=None,
        pretrained_model_name_or_path="/nowhere/dit.safetensors",
    )
    return SimpleNamespace(**{**base, **over})


@pytest.mark.core
def test_forward_file_order(tmp_path):
    """Which file supplies the int8 forward copies; the wrong one renders wrong, silently."""
    dit = tmp_path / "dit.safetensors"
    assert forward_file(None, str(dit)) == ""
    beside = tmp_path / "dit_int8_gptq.safetensors"
    beside.touch()
    assert forward_file(None, str(dit)) == str(beside)
    assert forward_file(ROUND_TO_NEAREST, str(dit)) == ""
    other = tmp_path / "other.safetensors"
    assert forward_file(str(other), str(dit)) == str(other)


def test_catalog_dit_fetches_its_forward_file(monkeypatch, tmp_path):
    fetched = []
    target = tmp_path / downloads.ANIMA_DIT_INT8_FILE
    asset = dataclasses.replace(downloads.by_id()["anima_dit_int8"], dest=tmp_path)
    monkeypatch.setattr(downloads, "by_id", lambda: {"anima_dit_int8": asset})
    monkeypatch.setattr(downloads, "fetch", lambda a: fetched.append(a))

    dit = str(tmp_path / downloads.ANIMA_DIT_FILE)
    assert forward_file(None, dit) == str(target) and fetched == [asset]
    assert forward_file(ROUND_TO_NEAREST, dit) == "" and len(fetched) == 1
    target.touch()
    assert forward_file(None, dit) == str(target) and len(fetched) == 1


def tiny_dit(num_blocks: int = 6) -> Anima:
    torch.manual_seed(0)
    model = Anima(
        max_img_h=256,
        max_img_w=256,
        max_frames=4,
        in_channels=16,
        out_channels=16,
        patch_spatial=2,
        patch_temporal=1,
        concat_padding_mask=False,
        model_channels=256,
        num_blocks=num_blocks,
        num_heads=4,
        mlp_ratio=2.0,
        crossattn_emb_channels=64,
        use_adaln_lora=True,
        adaln_lora_dim=16,
        use_llm_adapter=False,
        attn_mode="torch",
    )
    for block in model.blocks:
        block.reset_parameters()
    for p in model.parameters():
        nn.init.normal_(p, std=0.05)
    return model.to(torch.bfloat16).train().requires_grad_(False)


def convert_tiny(model: Anima, mode: str) -> None:
    if mode == "stream":
        model.to("cuda")
    convert_dit_(model, "full" if mode == "stream" else mode)
    if mode == "stream":
        stream_blocks_(model)


def swapped_step(model: Anima):
    """One forward + backward from the swap start layout; ``(output, dX)``."""
    model.prepare_block_swap_before_forward()
    torch.manual_seed(1)
    x = torch.randn(1, 16, 1, 8, 8, device="cuda", dtype=torch.bfloat16)
    x.requires_grad_()
    t = torch.tensor([0.5], device="cuda")
    c = torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = model.forward_mini_train_dit(x, t, c)
    y.square().mean().backward()
    return y.detach(), x.grad


@pytest.mark.core
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
@pytest.mark.parametrize(
    "order, mode, stream, swap",
    [
        ("train", "stream", "fp32", 3),
        ("turbo", "stream", "fp32", 4),
        ("turbo", "stream", "bf16", 3),
        ("train", "fwd", "bf16", 4),
        ("turbo", "fwd", "fp32", 3),
        ("train", "full", "fp32", 4),
        ("turbo", "full", "bf16", 3),
    ],
)
def test_swapped_step_is_the_resident_step(order, mode, stream, swap):
    """Both places the swapper attaches: train.py before the conversion, turbo after.
    The resident reference is the same model with the swapper off, so the int8 copies
    are the same bytes."""
    device = torch.device("cuda")
    model = tiny_dit()
    if order == "train":
        model.enable_block_swap(swap, device)
        convert_tiny(model, mode)
    else:
        place_dit_for_training(model, device, blocks_to_swap=swap)
        convert_for_turbo(model, mode, ROUND_TO_NEAREST, "/nowhere/dit.safetensors")
    if stream == "fp32":
        stream_fp32_(model)
    model.to(dtype=torch.bfloat16)
    model.move_to_device_except_swap_blocks(device)
    model.prepare_block_swap_before_forward()

    tail = model.blocks[-1].mlp.layer1
    assert tail.wq.device.type == "cpu" and tail.s.device.type == "cuda"
    steps = [swapped_step(model) for _ in range(3)]

    model.pause_block_swap()
    for handle in model.offloader.remove_handles:
        handle.remove()
    assert tail.wq.device.type == "cuda"
    y_ref, dx_ref = swapped_step(model)
    assert dx_ref.abs().sum() > 0
    for y, dx in steps:
        assert torch.equal(y, y_ref) and torch.equal(dx, dx_ref)
    close_stream()


def turbo_step(model: Anima, cdm: bool) -> list[torch.Tensor]:
    """A student forward whose graph outlives teacher and fake forwards, then under
    ``cdm`` a second student forward, checkpointed, backwarded first; every ``dX``."""

    def forward(x, no_grad=False):
        model.rewind_block_swap()
        grad = torch.no_grad() if no_grad else torch.enable_grad()
        with grad, torch.autocast("cuda", dtype=torch.bfloat16):
            return model.forward_mini_train_dit(x, t, c)

    torch.manual_seed(1)
    x = torch.randn(1, 16, 1, 8, 8, device="cuda", dtype=torch.bfloat16)
    x.requires_grad_()
    t = torch.tensor([0.5], device="cuda")
    c = torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16)
    y = forward(x)
    forward(x.detach(), no_grad=True)
    fake = forward(x.detach(), no_grad=True)
    leaves = [x]
    if cdm:
        x_off = (x.detach() + 0.1 * fake).requires_grad_()
        with selective_block_grad_ckpt(model):
            y_off = forward(x_off)
        forward(x_off.detach(), no_grad=True)
        y_off.square().mean().backward()
        leaves.append(x_off)
    y.square().mean().backward()
    return [leaf.grad for leaf in leaves]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
@pytest.mark.parametrize("cdm", [False, True])
@pytest.mark.parametrize("mode", ["off", "fwd", "full", "stream"])
def test_turbo_step_on_swap_is_the_resident_step(mode, cdm):
    device = torch.device("cuda")
    model = tiny_dit()
    model.enable_block_swap(3, device)
    if mode != "off":
        convert_tiny(model, mode)
    model.to(dtype=torch.bfloat16)
    model.move_to_device_except_swap_blocks(device)
    model.prepare_block_swap_before_forward()
    got = turbo_step(model, cdm)
    assert model.offloader.moved == 0

    model.pause_block_swap()
    for handle in model.offloader.remove_handles:
        handle.remove()
    for dx, dx_ref in zip(got, turbo_step(model, cdm), strict=True):
        assert dx_ref.abs().sum() > 0 and torch.equal(dx, dx_ref)
    close_stream()


def gan_step(model: Anima, tap: int, ckpt: bool, between: bool) -> list[torch.Tensor]:
    """A tapped teacher forward on the student's output, backwarded with the student's
    graph (``between``: a full forward in the way), then the disc's tapped forwards
    around a fake update; every ``dX``."""

    def forward(x, no_grad=False, **tapped):
        model.rewind_block_swap()
        grad = torch.no_grad() if no_grad else torch.enable_grad()
        with grad, torch.autocast("cuda", dtype=torch.bfloat16):
            return model.forward_mini_train_dit(x, t, c, **tapped)

    tapped = dict(return_block_features={tap}, return_features_early=True)
    torch.manual_seed(1)
    x = torch.randn(1, 16, 1, 8, 8, device="cuda", dtype=torch.bfloat16)
    x.requires_grad_()
    t = torch.tensor([0.5], device="cuda")
    c = torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16)
    y = forward(x)
    forward(x.detach(), no_grad=True)
    with selective_block_grad_ckpt(model) if ckpt else nullcontext():
        feats = forward(0.9 * y, **tapped)
    if between:
        forward(x.detach(), no_grad=True)
    (y.square().mean() + feats[tap].square().mean()).backward()

    x_fake = y.detach().requires_grad_()
    forward(x_fake).square().mean().backward()
    disc_x = forward(x_fake.detach(), no_grad=True, **tapped)[tap]
    disc_real = forward(x.detach(), no_grad=True, **tapped)[tap]
    return [x.grad, x_fake.grad, disc_x, disc_real]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
@pytest.mark.parametrize(
    "mode, tap, swap, ckpt, between",
    [
        ("off", 1, 4, True, False),
        ("stream", 1, 3, False, True),
        ("off", 2, 4, False, False),
        ("stream", 2, 3, True, True),
        ("off", 3, 3, True, True),
        ("stream", 3, 4, False, False),
        ("off", 4, 3, False, False),
        ("stream", 4, 4, True, True),
        ("off", 5, 3, False, True),
        ("stream", 5, 4, True, False),
    ],
)
def test_gan_step_on_swap_is_the_resident_step(mode, tap, swap, ckpt, between):
    device = torch.device("cuda")
    model = tiny_dit()
    model.enable_block_swap(swap, device)
    if mode != "off":
        convert_tiny(model, mode)
    model.to(dtype=torch.bfloat16)
    model.move_to_device_except_swap_blocks(device)
    model.prepare_block_swap_before_forward()
    got = gan_step(model, tap, ckpt, between)

    model.pause_block_swap()
    for handle in model.offloader.remove_handles:
        handle.remove()
    ref = gan_step(model, tap, ckpt, between)
    for a, b in zip(got, ref, strict=True):
        assert b.abs().sum() > 0 and torch.equal(a, b)
    close_stream()


def test_base_weights_need_round_to_nearest(tmp_path):
    (tmp_path / "dit_int8_gptq.safetensors").touch()
    dit = str(tmp_path / "dit.safetensors")
    plan = dict(base_weights=["x"], pretrained_model_name_or_path=dit)
    with pytest.raises(SystemExit, match="base_weights"):
        check_plan(args(**plan))
    check_plan(args(int8_file=ROUND_TO_NEAREST, **plan))


def test_targets_are_the_block_linears():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.layer1 = nn.Linear(4, 4, bias=False)
            self.adaln = nn.Linear(4, 4, bias=False)

    dit = nn.Module()
    dit.blocks = nn.ModuleList([Block()])
    dit.layer1 = nn.Linear(4, 4, bias=False)
    assert [n for n, _ in convert_targets(dit)] == ["blocks.0.mlp.layer1"]


@pytest.mark.core
def test_input_means_cover_the_28_blocks_or_none():
    def names(blocks):
        return [f"blocks.{i}.{s}" for i in range(blocks) for s in CONVERT_SUFFIXES]

    means = load_input_means(names(28))
    assert list(means) == names(28)
    assert means["blocks.0.self_attn.qkv_proj"].shape == (2048,)
    assert means["blocks.27.mlp.layer2"].shape == (8192,)
    assert load_input_means(names(40)) == {}


@pytest.mark.core
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
@pytest.mark.parametrize("centred", [False, True])
def test_infer_blocks_fp16_keep_the_prediction_and_a_lora(centred, monkeypatch):
    """Fp16 out of every block linear, on the fp32 stream; the mean taken off a kernel's
    input comes back, whatever the mean is, and a zero LoRA hook changes nothing."""
    dev = "cuda"

    def model():
        m = tiny_dit(2).eval().to(dev)
        convert_dit_(m, "infer")
        return m

    def predict(m):
        torch.manual_seed(1)
        x, c = torch.randn(1, 16, 1, 8, 8), torch.randn(1, 8, 64)
        with torch.no_grad():
            return m(x.to(dev), torch.tensor([0.5], device=dev), c.to(dev))

    old = model()
    stream_fp32_(old)
    want = predict(old)

    def some_means(names):
        gen = torch.Generator().manual_seed(2)
        sizes = {n: 512 if n.endswith("layer2") else 256 for n in names}
        return {n: 0.3 * torch.randn(k, generator=gen) for n, k in sizes.items()}

    monkeypatch.setattr(anima_int8, "load_input_means", some_means)
    new = model()
    infer_blocks_fp16_(new, centred)
    stream_fp32_(new)
    block = new.blocks[0]
    kinds = {n: type(m) for n, m in block.named_modules() if n.endswith("_proj")}
    assert kinds.pop("cross_attn.kv_proj") is Fp16Linear
    assert set(kinds.values()) == {Int8Fp16Linear}
    assert (block.mlp.layer1.mean is not None) is centred
    seen = []
    for m in (block.self_attn.qkv_proj, block.mlp.layer2, block):
        m.register_forward_hook(lambda _m, _i, out: seen.append(out.dtype))
    got = predict(new)
    assert seen == [torch.float16, torch.float16, torch.float32]
    assert 0 < rel(got, want) < 0.05

    lora = LoRAModule("lora_unet_o", block.self_attn.output_proj, 1.0, 4, 1)
    lora.apply_to()
    lora.to(dev, torch.bfloat16).eval()
    assert torch.equal(predict(new), got)


def stamp(**over):
    meta = {}
    fields = dict(
        weighting_scheme="none",
        logit_mean=0.0,
        logit_std=1.0,
        mode_scale=1.29,
        timestep_sampling="sigma",
        sigmoid_scale=1.0,
        discrete_flow_shift=1.0,
    )
    AnimaTrainer._update_metadata(meta, SimpleNamespace(**fields, **over))
    return meta


@pytest.mark.core
def test_lora_stamps():
    assert "ss_int8_base" not in stamp(int8="off")
    meta = stamp(int8="full", int8_base_id=ROUND_TO_NEAREST)
    assert (meta["ss_int8_base"], meta["ss_int8_base_id"]) == ("full", ROUND_TO_NEAREST)


def test_int8_flops_count_tokens_on_fake_5d():
    wq = torch.empty(2048, 2048, dtype=torch.int8)
    flat = _int8_flops(torch.empty(1, 4096, 2048), wq)
    assert _int8_flops(torch.empty(1, 1, 4096, 1, 2048), wq) == flat
    assert flat == int(0.5 * 4096 * 2048 * 2048)


def test_fa2_flops_read_the_key_length():
    q, k = (1, 4096, 16, 128), (1, 512, 16, 128)
    assert _flash_flops(q, k) == 2 * 16 * 128 * 4096 * 512


@pytest.mark.parametrize("budget, ckpt, on", [(0.4, False, True), (0.4, True, False)])
def test_budget_joins_custom_ops_to_the_knapsack(monkeypatch, budget, ckpt, on):
    import torch._functorch.config as functorch_config

    monkeypatch.setattr(functorch_config, "activation_memory_budget", 1.0)
    monkeypatch.setattr(functorch_config, "is_non_builtin_to_include", False)
    _apply_activation_memory_budget(budget, grad_ckpt=ckpt)
    assert functorch_config.is_non_builtin_to_include is on
    assert functorch_config.activation_memory_budget == (budget if on else 1.0)


def _write_int8_checkpoint(path, w):
    wq, s = quantize(w)
    save_file(
        {
            "net.blocks.0.mlp.layer1.weight": wq,
            "net.blocks.0.mlp.layer1.weight_scale": s,
            "net.blocks.0.mlp.layer1.comfy_quant": torch.zeros(4, dtype=torch.uint8),
        },
        str(path),
        metadata={"int8_modules": json.dumps(["blocks.0.mlp.layer1"])},
    )


@pytest.mark.core
def test_an_int8_checkpoint_is_its_own_forward_file(tmp_path):
    dit = tmp_path / "dit.safetensors"
    _write_int8_checkpoint(dit, torch.randn(8, 256))
    (tmp_path / "dit_int8_gptq.safetensors").touch()
    assert is_int8_checkpoint(str(dit))
    assert forward_file(None, str(dit)) == str(dit)
    assert forward_file(ROUND_TO_NEAREST, str(dit)) == ""


@pytest.mark.core
def test_dequantize_rebuilds_the_weight_and_drops_side_keys(tmp_path):
    dit = tmp_path / "dit.safetensors"
    w = torch.randn(8, 256)
    _write_int8_checkpoint(dit, w)
    key = "blocks.0.mlp.layer1"
    sd = {
        f"{key}.weight": torch.zeros(8, 256, dtype=torch.bfloat16),
        f"{key}.weight_scale": torch.zeros(8, 1),
        f"{key}.comfy_quant": torch.zeros(4),
    }
    dequantize_checkpoint_(sd, str(dit))
    assert list(sd) == [f"{key}.weight"]
    assert sd[f"{key}.weight"].dtype == torch.bfloat16
    assert (sd[f"{key}.weight"].float() - w).norm() / w.norm() < 0.03


# The LoRA down from the int8 quantizer's read (networks/lora_modules/base.py). The tests
# that compare it set _proj_ok themselves; it needs the wheel's kernel.
needs_proj = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and hasattr(comfy_kitchen, "quantize_int8_convrot_proj")
    ),
    reason="comfy_kitchen without quantize_int8_convrot_proj",
)
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
PK, PN, PM = 512, 768, 256


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def proj_linear() -> nn.Linear:
    torch.manual_seed(0)
    lin = nn.Linear(PK, PN, bias=False).to("cuda", torch.bfloat16)
    nn.init.normal_(lin.weight, std=PK**-0.5)
    return lin.requires_grad_(False)


def lora_on(lin: nn.Module, kind: str, rank: int, channel_scale=None) -> BaseLoRAModule:
    """A LoRA module built on the float linear (as create_network does), up drawn so its
    delta and gradients are not zero; ``apply_to`` is the caller's."""
    torch.manual_seed(rank)
    if kind == "step_expert":
        mod = StepExpertLoRAModule(
            f"m{rank}", lin, lora_dim=rank, alpha=rank, channel_scale=channel_scale
        )
        mod.set_step(1)
        ups = list(mod.lora_ups)
    else:
        mod = LoRAModule(
            f"m{rank}", lin, lora_dim=rank, alpha=rank, channel_scale=channel_scale
        )
        ups = [mod.lora_up]
    for up in ups:
        nn.init.normal_(up.weight, std=0.02)
    return mod.to("cuda")


def spy_proj(lin: nn.Module) -> list[int]:
    """The rank of each ``forward_proj`` call on ``lin``."""
    calls, call = [], lin.forward_proj

    def counted(x, p):
        calls.append(p.shape[0])
        return call(x, p)

    lin.forward_proj = counted
    return calls


def grads(*mods: BaseLoRAModule) -> list[torch.Tensor]:
    return [p.grad for m in mods for p in m.parameters() if p.grad is not None]


@pytest.mark.core
@needs_proj
@pytest.mark.parametrize(
    ("mode", "dtype", "kind", "scaled"),
    [
        ("fwd", torch.bfloat16, "lora", False),
        ("full", torch.bfloat16, "lora", False),
        ("stream", torch.bfloat16, "lora", False),
        ("stream", torch.float32, "lora", False),
        ("stream", torch.bfloat16, "lora", True),
        ("full", torch.float32, "lora", True),
        ("stream", torch.bfloat16, "step_expert", False),
    ],
)
def test_lora_module_down_from_the_quantizer_read_matches_its_own(
    mode, dtype, kind, scaled, monkeypatch
):
    """An Anima LoRA module on an int8 base linear, its down from ``forward_proj``
    against its own ``_down``, on the same weights: the output, ``dx`` and both
    gradients within the MOSS adapter's bounds (``test_moss_int8.py``). ``scaled``: the
    channel scale folded into the projection. The step-expert module's separate down
    scales ``x`` in bf16 instead, so there the down gradient is held against an fp32
    reference, within the bf16 rank GEMMs' rounding (about 3e-3 on either path)."""
    import library.int8.linear as int8_linear

    lin = proj_linear()
    scale = torch.rand(PK, generator=torch.Generator().manual_seed(3)) + 0.5
    mod = lora_on(lin, kind, 16, scale if scaled else None)
    convert_(lin, "full" if mode == "stream" else mode)
    if mode == "stream":
        stream_wqt_([[lin]])
    mod.apply_to()
    calls = spy_proj(lin)
    torch.manual_seed(1)
    x0 = torch.randn(2, PM, PK, device="cuda", dtype=dtype)
    g = torch.randn(2, PM, PN, device="cuda", dtype=torch.bfloat16)

    def run(fused):
        monkeypatch.setattr(int8_linear, "_proj_ok", fused)
        mod.zero_grad(set_to_none=True)
        x = x0.clone().requires_grad_()
        y = lin(x)
        y.backward(g)
        return [y, x.grad, *grads(mod)]

    try:
        fused, plain = run(True), run(False)
    finally:
        close_stream()
    assert calls == [16]
    assert len(fused) == len(plain) == 4
    y, dx, d_down, d_up = (rel(a, b) for a, b in zip(fused, plain))
    if scaled:
        up = mod.lora_up.weight.detach().float()
        xs = x0.to(torch.bfloat16).float().reshape(-1, PK) * mod.inv_scale.float()
        ref = mod.scale * (g.float().reshape(-1, PN) @ up).T @ xs
        d_down = rel(fused[2], ref)
        assert rel(plain[2], ref) < 5e-3, rel(plain[2], ref)
    assert y < 3e-3 and dx < 1e-3 and d_down < (5e-3 if scaled else 1e-3), (
        y,
        dx,
        d_down,
    )
    assert d_up < 1e-2, d_up


@pytest.mark.core
@needs_proj
@pytest.mark.parametrize(
    ("student_on", "fake_on", "fused_ranks"),
    [
        (False, False, []),  # teacher
        (True, False, [8]),  # student: its own base
        (False, True, [16]),  # fake: through the student, off
        (True, True, [8]),  # both (no turbo view): the fake keeps its own down
    ],
)
def test_stacked_student_and_fake_take_the_read_over_the_plain_base_only(
    student_on, fake_on, fused_ranks, monkeypatch
):
    """Turbo's chain, ``linear -> fake -> student -> int8 forward``: a module takes the
    read only when every module under it is off, and the result and gradients match
    the separate downs."""
    import library.int8.linear as int8_linear

    lin = proj_linear()
    student, fake = lora_on(lin, "lora", 8), lora_on(lin, "lora", 16)
    convert_(lin, "full")
    student.apply_to()  # student first, as TurboDMDNetwork does
    fake.apply_to()
    assert student._proj_base_ref == [lin] and student._proj_inner == ()
    assert fake._proj_base_ref == [lin] and fake._proj_inner == (student,)
    student.enabled, fake.enabled = student_on, fake_on
    calls = spy_proj(lin)
    torch.manual_seed(1)
    x0 = torch.randn(1, PM, PK, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(1, PM, PN, device="cuda", dtype=torch.bfloat16)

    def run(fused):
        monkeypatch.setattr(int8_linear, "_proj_ok", fused)
        for m in (student, fake):
            m.zero_grad(set_to_none=True)
        x = x0.clone().requires_grad_()
        y = lin(x)
        y.backward(g)
        return [y, x.grad, *grads(student, fake)]

    fused, plain = run(True), run(False)
    assert calls == fused_ranks
    assert len(fused) == len(plain) == 2 + 2 * (student_on + fake_on)
    for a, b in zip(fused, plain):
        assert rel(a, b) < 1e-2
    if not fused_ranks:
        assert torch.equal(fused[0], plain[0])

    calls.clear()
    for m in (student, fake):
        m.eval()  # eval forwards keep the separate down
    monkeypatch.setattr(int8_linear, "_proj_ok", True)
    with torch.no_grad():
        lin(x0.float())  # eval runs the rank GEMMs in the adapter's dtype, fp32 here
    assert calls == []


def test_a_module_off_an_int8_linear_never_takes_the_read():
    lin, conv = nn.Linear(256, 256, bias=False), nn.Conv2d(4, 4, 1, bias=False)
    mods = [LoRAModule("lin", lin, lora_dim=4), LoRAModule("conv", conv, lora_dim=4)]
    for m in mods:
        m.apply_to()
    assert [m._proj_base_ref for m in mods] == [[], []]
    assert mods[1]._proj_down() is None


@pytest.mark.core
@needs_cuda
@pytest.mark.parametrize("mode", ["fwd", "full", "stream"])
@pytest.mark.parametrize("centred", [False, True])
def test_fp16_training_linear(mode, centred):
    """The forward is generation's fp16 kernel handed on in fp32; dX comes from a dY that
    is zero in fp16; the projection and its gradient are of ``x``, not ``x − mean``. The
    trainer's ``.to(bf16)`` rounds no scale and no mean."""
    lin, ref = proj_linear(), proj_linear()
    w = lin.weight.detach().float()
    mean = mean_out = None
    if centred:
        mean = 3 * torch.randn(PK, device="cuda")
        mean_out = w @ mean
    convert_(ref, "infer")
    infer_fp16_(ref, mean, mean_out)
    convert_(lin, "full" if mode == "stream" else mode)
    if mode == "stream":
        stream_wqt_([[lin]])
    train_fp16_(lin, mean, mean_out)
    if mode != "fwd":  # its float weight is the caller's to place
        nn.Sequential(lin).to(dtype=torch.bfloat16)
    x = torch.randn(1, PM, PK, device="cuda") + (mean if centred else 0)
    x.requires_grad_()
    p = (torch.randn(8, PK, device="cuda") / PK**0.5).requires_grad_()
    gy = 1e-9 * torch.randn(1, PM, PN, device="cuda")
    gh = 1e-9 * torch.randn(1, PM, 8, device="cuda")
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y0 = lin(x)
            y, h = lin.forward_proj(x, p)
        (dx0,) = torch.autograd.grad(y0, x, gy)
        dx, dp = torch.autograd.grad([y, h], [x, p], [gy, gh])
    finally:
        close_stream()
    assert y.dtype == h.dtype == dx.dtype == dp.dtype == torch.float32
    assert torch.equal(y0, ref(x.detach()).float()) and torch.equal(y, y0)
    assert rel(y, x @ w.T) < 2e-2
    assert rel(h, x @ p.T) < 2e-3
    assert rel(dx0, gy @ w) < 2e-2 and rel(dx, gy @ w + gh @ p) < 2e-2
    assert rel(dp, gh[0].T @ x[0]) < 2e-3


@needs_cuda
@pytest.mark.parametrize("lora_on_base", [True, False])
def test_fp16_training_blocks_on_the_int8_base(lora_on_base, monkeypatch):
    """``train_blocks_fp16_`` compiled as turbo runs it: every block linear hands on fp16
    values in fp32, the LoRA sum is rounded, the int8 GEMMs with a down stay out of the
    backward, and the gradient follows the bf16 form's."""
    import torch._functorch.config as functorch_config
    import torch._inductor.compile_fx as compile_fx
    import torch._inductor.config as inductor_config

    import library.int8.linear as int8_linear

    monkeypatch.setattr(functorch_config, "activation_memory_budget", 1.0)
    monkeypatch.setattr(functorch_config, "is_non_builtin_to_include", False)
    set_activation_memory_budget(0.1)
    monkeypatch.setattr(
        anima_int8,
        "load_input_means",
        lambda names: {n: torch.randn(512 if "layer2" in n else 256) for n in names},
    )
    backward = []
    partition = compile_fx.min_cut_rematerialization_partition

    def capture(*args, **kwargs):
        fw, bw = partition(*args, **kwargs)
        backward.append(bw)
        return fw, bw

    monkeypatch.setattr(compile_fx, "min_cut_rematerialization_partition", capture)

    def run(fp16):
        model = tiny_dit(1).to("cuda").requires_grad_(False)
        block = model.blocks[0]
        lins = [block.self_attn.qkv_proj, block.self_attn.output_proj]
        lins += [block.mlp.layer1, block.mlp.layer2]
        loras = [lora_on(lin, "lora", 8) for lin in lins] if lora_on_base else []
        convert_dit_(model, "full")
        stream_fp32_(model)
        if fp16:
            train_blocks_fp16_(model)
            assert type(block.cross_attn.kv_proj) is Fp16TrainLinear
            assert all(type(lin) is Int8Fp16TrainLinear for lin in lins)
        for lora in loras:
            lora.apply_to()
            lora.train()
        torch.manual_seed(1)
        x, c = torch.randn(1, 16, 1, 32, 32), torch.randn(1, 8, 64)
        x = x.to("cuda").requires_grad_()
        torch._dynamo.reset()
        backward.clear()
        block.forward = torch.compile(block.forward)
        save = QKVSave()
        with (
            inductor_config.patch(joint_custom_pre_pass=save, fx_graph_cache=False),
            functorch_config.patch(enable_autograd_cache=False),
        ):
            out = model(x, torch.tensor([0.5], device="cuda"), c.to("cuda"))
            out.float().square().mean().backward()
        return out.detach(), [x.grad, *grads(*loras)], save.marked, list(backward)

    int8_linear.proj_available()
    y, g, marked, graphs = run(True)
    y0, g0, marked0, _ = run(False)
    assert rel(y, y0) < 0.05
    assert len(g) == len(g0) == 1 + 2 * 4 * lora_on_base
    assert all(rel(a, b) < 0.1 for a, b in zip(g, g0)), [
        rel(a, b) for a, b in zip(g, g0)
    ]
    assert marked == (4 if lora_on_base else 1)
    tagged = [
        n
        for bw in graphs
        for n in bw.graph.nodes
        if n.target is torch.ops.int8_train.mm16.default
        and n.meta.get("custom", {}).get("int8_save")
    ]
    assert not tagged


@pytest.mark.parametrize(
    "fused",
    [pytest.param(True, marks=needs_proj), pytest.param(False, marks=needs_cuda)],
)
def test_qkv_save_marks_the_anima_self_attn_op(fused, monkeypatch):
    """``Attention.compute_qkv`` tags the ``qkv_proj`` call: ``QKVSave`` finds its int8
    op in the joint graph, the fused ``proj`` and the plain ``linear_full``, and the
    backward then runs no forward int8 op. This toy graph is not recomputed unmarked
    either (as the MOSS one): the test checks that the tag reaches the joint graph."""
    import torch._functorch.config as functorch_config
    import torch._inductor.compile_fx as compile_fx
    import torch._inductor.config as inductor_config

    import library.int8.linear as int8_linear

    monkeypatch.setattr(int8_linear, "_proj_ok", fused)
    monkeypatch.setattr(functorch_config, "activation_memory_budget", 1.0)
    monkeypatch.setattr(functorch_config, "is_non_builtin_to_include", False)
    set_activation_memory_budget(0.1)
    attn = tiny_dit(1).blocks[0].self_attn.to("cuda")
    lin = attn.qkv_proj
    lora = lora_on(lin, "lora", 8)
    convert_(lin, "full")
    lora.apply_to()
    forward_ops = {
        torch.ops.int8_train.proj.default,
        torch.ops.int8_train.linear_full.default,
    }
    backward = []
    partition = compile_fx.min_cut_rematerialization_partition

    def capture(*args, **kwargs):
        fw, bw = partition(*args, **kwargs)
        backward.append(bw)
        return fw, bw

    monkeypatch.setattr(compile_fx, "min_cut_rematerialization_partition", capture)
    torch._dynamo.reset()
    x = torch.randn(1, 1024, lin.in_features, device="cuda", dtype=torch.bfloat16)
    save = QKVSave()
    with (
        inductor_config.patch(joint_custom_pre_pass=save, fx_graph_cache=False),
        functorch_config.patch(enable_autograd_cache=False),
    ):
        qkv = torch.compile(attn.compute_qkv, fullgraph=True)(x.requires_grad_(), None)
        sum(t.float().pow(2).sum() for t in qkv).backward()
    (bw,) = backward
    assert sum(node.target in forward_ops for node in bw.graph.nodes) == 0
    assert save.marked == 1


@pytest.mark.parametrize(
    ("fused", "marked"),
    [pytest.param(True, 1, marks=needs_proj), pytest.param(False, 0, marks=needs_cuda)],
)
def test_qkv_save_marks_every_op_that_carries_a_down(fused, marked, monkeypatch):
    """A LoRA module's fused read is tagged whichever linear it sits on (here the
    self-attention output projection): ``QKVSave`` marks that ``proj`` op, and leaves
    the plain base op of the separate down alone."""
    import torch._functorch.config as functorch_config
    import torch._inductor.config as inductor_config

    import library.int8.linear as int8_linear

    monkeypatch.setattr(int8_linear, "_proj_ok", fused)
    lin = tiny_dit(1).blocks[0].self_attn.output_proj.to("cuda")
    lora = lora_on(lin, "lora", 8)
    convert_(lin, "full")
    lora.apply_to()
    torch._dynamo.reset()
    x = torch.randn(1, 1024, lin.in_features, device="cuda", dtype=torch.bfloat16)
    save = QKVSave()
    with (
        inductor_config.patch(joint_custom_pre_pass=save, fx_graph_cache=False),
        functorch_config.patch(enable_autograd_cache=False),
    ):
        y = torch.compile(lambda t: lin(t), fullgraph=True)(x.requires_grad_())
        y.float().pow(2).sum().backward()
    assert save.marked == marked


@pytest.mark.parametrize(
    ("env", "save_ops", "installed"),
    [("1", True, True), ("0", True, False), ("1", False, True), ("", False, False)],
)
def test_turbo_conversion_reads_the_flag_and_installs_the_pass(
    env, save_ops, installed, monkeypatch
):
    """``convert_for_turbo`` (and the trainer's ``convert_for_training``) read
    ``proj_available()`` before the compile and install ``QKVSave`` on
    ``ANIMA_INT8_QKV_SAVE``; turbo's ``int8_save`` off leaves it out."""
    import torch._inductor.config as inductor_config

    import library.int8.linear as int8_linear

    monkeypatch.setattr(int8_linear, "_proj_ok", None)
    monkeypatch.setenv("ANIMA_INT8_QKV_SAVE", env)
    entry = inductor_config._config["joint_custom_pre_pass"]
    before = (inductor_config.joint_custom_pre_pass, entry.default)
    try:
        inductor_config.joint_custom_pre_pass = None  # an earlier conversion's pass
        dit = "/nowhere/dit.st"
        convert_for_turbo(tiny_dit(1), "full", ROUND_TO_NEAREST, dit, save_ops)
        assert int8_linear._proj_ok is not None
        assert isinstance(inductor_config.joint_custom_pre_pass, QKVSave) is installed
    finally:
        inductor_config.joint_custom_pre_pass, entry.default = before
