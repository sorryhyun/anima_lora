"""The int8 base's linears, ``wq_t`` stream, card EMA and memory plan."""

import copy
import dataclasses

import comfy_kitchen
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import flop_registry

from library import downloads
from library.lines.adapters import LoRAAdapter, _patched_forward
from library.moss.dit_int8.base import (
    blocks_fp16_,
    QKVPart,
    QKVSave,
    check_plan,
    convert_moss_,
    forward_file,
    fuse_qkv_,
    qkv_save_on,
    train_blocks_fp16_,
)
from library.int8.linear import (
    Int8TrainLinear,
    close_stream,
    convert_,
    int8_mm,
    int8_mm16,
    kernel_divides_fp32,
    quantize,
    stream_wqt_,
)
from library.moss.loader import compile_blocks
from library.moss.lora import LoRANetwork
from library.moss.model import _Block
from library.moss.requests import TrainRequest
from library.moss.train import ema_step, ema_step_card
from library.moss.training.memory import set_activation_memory_budget
from library.moss.training.muon import BatchedMuon
from library.runtime.blockswap import place

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

M, K, N, R = 256, 1024, 768, 16
TOY_DIM = 512
DEV = "cuda"


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def linear(seed=0):
    torch.manual_seed(seed)
    lin = nn.Linear(K, N, bias=False, device=DEV, dtype=torch.bfloat16)
    lin.requires_grad_(False)
    return lin


@pytest.mark.core
def test_default_plan_is_stream_at_budget_04_swap_20():
    req = TrainRequest()
    assert (req.int8, req.ema_card, req.stream) == ("stream", True, "fp32")
    assert (req.blocks_to_swap, req.activation_memory_budget) == (30, 0.4)
    check_plan(req)


@pytest.mark.core
def test_bf16_config_is_the_swap_plan():
    req = TrainRequest.from_argv(["--config", "configs/moss/lora_bf16.toml"])
    assert (req.int8, req.ema_card, req.stream) == ("off", False, "bf16")
    assert (req.blocks_to_swap, req.activation_memory_budget) == (36, 0.5)


@needs_cuda
@pytest.mark.parametrize("mode", ["infer", "full"])
def test_forward_gives_the_fp32_input(mode):
    """comfy-kitchen#289: a stock kernel rounds a bf16 input around its division, so the
    forward casts; a fixed one (ck-fp32div) takes the bf16 input with the same bits."""
    lin = linear()
    convert_(lin, mode)
    x = torch.randn(M, K, device=DEV, dtype=torch.bfloat16)
    y = lin(x)
    assert y.dtype == torch.bfloat16
    assert torch.equal(y, int8_mm(x.float(), lin.wq, lin.s))
    assert torch.equal(y, int8_mm(x, lin.wq, lin.s)) == kernel_divides_fp32()


@needs_cuda
@pytest.mark.parametrize("wide", [2048, 3072, 8192])
def test_wide_bf16_rows_divide_in_fp32_on_the_fixed_kernel(wide):
    """The fixed build quantizes bf16 rows of 2048 and of 3072 to 16384 columns with a
    faster kernel that packs from fp32 (comfy-kitchen 0.2.43+anima.3): the forward and the
    backward's ``dY`` at those widths give the output of the same rows cast to fp32."""
    if not kernel_divides_fp32():
        pytest.skip("a stock kernel rounds a bf16 row around its division")
    torch.manual_seed(0)
    lin = nn.Linear(wide, wide, bias=False, device=DEV, dtype=torch.bfloat16)
    lin.requires_grad_(False)
    convert_(lin, "full")
    x = torch.randn(M, wide, device=DEV, dtype=torch.bfloat16)
    dy = torch.randn(M, wide, device=DEV, dtype=torch.bfloat16) * 1e-3
    assert torch.equal(int8_mm(x, lin.wq, lin.s), int8_mm(x.float(), lin.wq, lin.s))
    assert torch.equal(
        int8_mm(dy, lin.wq_t, lin.s_t), int8_mm(dy.float(), lin.wq_t, lin.s_t)
    )


@pytest.mark.core
def test_int8_refuses_loha_and_runs_swap():
    check_plan(TrainRequest(blocks_to_swap=20))
    with pytest.raises(SystemExit, match="lora_bf16.toml"):
        check_plan(TrainRequest(algo="loha"))


def test_forward_file_order(monkeypatch, tmp_path):
    fetched = []
    target = tmp_path / downloads.MOSS_DIT_INT8_FILE
    asset = dataclasses.replace(downloads.by_id()["moss_dit_int8"], dest=tmp_path)
    monkeypatch.setattr(downloads, "by_id", lambda: {"moss_dit_int8": asset})
    monkeypatch.setattr(downloads, "fetch", lambda a: fetched.append(a))

    assert forward_file(TrainRequest(int8_file="rtn")) == ""
    assert forward_file(TrainRequest(int8_file="x.safetensors")) == "x.safetensors"
    assert forward_file(TrainRequest(model="sft")) == ""
    assert forward_file(TrainRequest()) == str(target) and fetched == [asset]
    target.touch()
    assert forward_file(TrainRequest()) == str(target) and len(fetched) == 1


@pytest.mark.core
@needs_cuda
@pytest.mark.parametrize("mode", ["fwd", "full"])
def test_forward_and_dx_match_bf16(mode):
    lin = linear()
    w = lin.weight.detach().clone()
    convert_(lin, mode)
    x = torch.randn(2, M, K, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    y = lin(x)
    assert y.shape == (2, M, N) and y.dtype == torch.bfloat16
    assert rel(y, x.detach() @ w.T) < 0.03
    dy = torch.randn_like(y)
    (dx,) = torch.autograd.grad(y, x, dy)
    assert rel(dx, dy @ w) < 0.03


@needs_cuda
def test_infer_mode_matches_bf16_and_drops_weight():
    lin = linear()
    w = lin.weight.detach().clone()
    convert_(lin, "infer")
    assert "weight" not in lin._parameters and not hasattr(lin, "wq_t")
    x = torch.randn(2, M, K, device=DEV, dtype=torch.bfloat16)
    with torch.no_grad():
        assert rel(lin(x), x @ w.T) < 0.03


@pytest.mark.core
@needs_cuda
@pytest.mark.parametrize("mode", ["fwd", "full"])
def test_lora_grads_match_eager_reference(mode):
    lin = linear()
    w = lin.weight.detach().clone()
    convert_(lin, mode)
    org_forward = lin.forward  # captured after the swap, as LoRA's apply_to does
    torch.manual_seed(1)
    A = (torch.randn(R, K, device=DEV) / K**0.5).bfloat16().requires_grad_()
    B = (torch.randn(N, R, device=DEV) / R**0.5).bfloat16().requires_grad_()
    scale = 0.5
    x = torch.randn(M, K, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(M, N, device=DEV, dtype=torch.bfloat16)

    y = org_forward(x) + F.linear(F.linear(x, A), B) * scale
    dx, dA, dB = torch.autograd.grad(y, (x, A, B), g)

    with torch.no_grad():
        h = x @ A.T
        ref_dB = scale * g.T @ h
        dh = scale * g @ B
        ref_dA = dh.T @ x
        base_dx = int8_mm(g, lin.wq_t, lin.s_t) if mode == "full" else g @ w
        ref_dx = base_dx + dh @ A
    assert rel(dA, ref_dA) < 1e-2
    assert rel(dB, ref_dB) < 1e-2
    assert rel(dx, ref_dx) < 1e-2


@needs_cuda
def test_ema_on_card_matches_cpu_shadow():
    torch.manual_seed(0)
    params = [torch.randn(32, K, device=DEV), torch.randn(N, 32, device=DEV)]
    staging = [torch.empty(p.shape).pin_memory() for p in params]
    cpu, card = [[]], [[]]
    for _ in range(20):
        ema_step(cpu, staging, params, [0.958])
        ema_step_card(card, staging, params, [0.958])
        for p in params:
            p.add_(torch.randn_like(p) * 0.01)
    for c, g in zip(cpu[0], card[0]):
        assert g.device.type == "cuda"
        assert rel(g.cpu(), c) < 1e-6


@needs_cuda
def test_dtype_cast_keeps_fp32_scales():
    lin = linear()
    convert_(lin, "full")
    lin.to(dtype=torch.bfloat16)
    assert lin.wq.dtype == lin.wq_t.dtype == torch.int8
    assert lin.s.dtype == lin.s_t.dtype == torch.float32
    lin.to("cpu")
    assert lin.s.device.type == lin.s_t.device.type == lin.wq.device.type == "cpu"
    assert not hasattr(lin, "weight")
    assert isinstance(lin, Int8TrainLinear)


class MiniBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(K, elementwise_affine=False)
        self.layer1 = nn.Linear(K, 4 * K, bias=False)
        self.layer2 = nn.Linear(4 * K, K, bias=False)

    def forward(self, x):
        return x + self.layer2(F.gelu(self.layer1(self.norm(x)), approximate="tanh"))


def full_stack(n=4, mode="full"):
    torch.manual_seed(0)
    stack = nn.Sequential(*[MiniBlock() for _ in range(n)])
    stack.to(DEV, torch.bfloat16).requires_grad_(False)
    for block in stack:
        convert_(block.layer1, mode)
        convert_(block.layer2, mode)
    return stack


def stream_blocks(stack):
    return stream_wqt_([[b.layer1, b.layer2] for b in stack])


@needs_cuda
def test_stream_dx_is_full_dx_and_prefetches():
    torch.manual_seed(1)
    x0 = torch.randn(M, K, device=DEV, dtype=torch.bfloat16)

    def grad(stack):
        x = x0.clone().requires_grad_()
        stack(x).square().mean().backward()
        return x.grad

    stack = full_stack()
    ref = grad(stack)
    stream = stream_blocks(stack)
    assert not hasattr(stack[0].layer1, "wq_t")
    assert stack[3].layer2.sid.device.type == "cpu"
    assert torch.equal(grad(stack), ref)
    assert stream.entered == 4 and stream.cold == 1  # block 3; the rest prefetched
    assert torch.equal(grad(stack), ref)  # the next step restarts at block 3
    assert stream.entered == 8 and stream.cold == 2


@needs_cuda
def test_stream_out_of_order_block_is_copied_in():
    stack = full_stack(3)
    linears = [b.layer1 for b in stack]
    wq_t = [lin.wq_t.clone() for lin in linears]
    stream = stream_blocks(stack)
    for b in (0, 2, 1, 1, 0, 2):
        got = stream.get(int(linears[b].sid))
        assert torch.equal(got, wq_t[b])


class SwappedStack(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


@pytest.mark.core
@needs_cuda
@pytest.mark.parametrize("h2d_only", [False, True])
@pytest.mark.parametrize("mode", ["fwd", "full", "stream"])
def test_swapped_dx_is_resident_dx(mode, h2d_only):
    torch.manual_seed(1)
    x0 = torch.randn(M, K, device=DEV, dtype=torch.bfloat16)

    def step(net):
        x = x0.clone().requires_grad_()
        y = net(x)
        y.square().mean().backward()
        return y.detach(), x.grad

    net = SwappedStack(full_stack(6, "full" if mode == "stream" else mode))
    stream = stream_blocks(net.layers) if mode == "stream" else None
    y_ref, dx_ref = step(net)
    attached = place(
        net,
        "layers",
        torch.device(DEV),
        blocks_to_swap=3,
        supports_backward=True,
        h2d_only=h2d_only,
    )
    tail = net.layers[5].layer1
    assert tail.wq.device.type == "cpu" and tail.s.device.type == "cuda"
    for _ in range(3):  # the masters are reused, not rebuilt
        y, dx = step(net)
        assert torch.equal(y, y_ref) and torch.equal(dx, dx_ref)
    if stream is not None:
        stream.close()
    attached.detach()


# the fused read needs the wheel's kernel; the tests that compare it set _proj_ok themselves
needs_proj = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and hasattr(comfy_kitchen, "quantize_int8_convrot_proj")
    ),
    reason="comfy_kitchen without quantize_int8_convrot_proj",
)


@pytest.mark.core
@needs_proj
@pytest.mark.parametrize(
    ("mode", "dtype"),
    [
        ("fwd", torch.bfloat16),
        ("full", torch.bfloat16),
        ("stream", torch.bfloat16),
        ("full", torch.float32),
    ],
)
def test_lora_down_from_the_quantizer_read_matches_its_own(mode, dtype, monkeypatch):
    """The adapter's ``down(x)`` from the int8 quantizer's read of ``x`` (``proj_op``)
    against its own ``F.linear``: ``dx`` and the down gradient do not move; ``down(x)``,
    so the output and the up gradient, by the two GEMMs' bf16 output rounding."""
    import library.int8.linear as int8_linear

    lin = linear()
    convert_(lin, "full" if mode == "stream" else mode)
    if mode == "stream":
        stream_wqt_([[lin]])
    adapter = LoRAAdapter(K, N, R, float(R), torch.float32).to(DEV)
    nn.init.normal_(adapter.up.weight, std=0.02)
    lin.forward = _patched_forward(lin, adapter)
    torch.manual_seed(1)
    x0 = torch.randn(2, M, K, device=DEV, dtype=dtype)
    g = torch.randn(2, M, N, device=DEV, dtype=torch.bfloat16)

    def run(fused):
        monkeypatch.setattr(int8_linear, "_proj_ok", fused)
        adapter.zero_grad(set_to_none=True)
        x = x0.clone().requires_grad_()
        y = lin(x)
        y.backward(g)
        return y, x.grad, adapter.down.weight.grad, adapter.up.weight.grad

    try:
        fused, plain = run(True), run(False)
    finally:
        close_stream()
    y, dx, d_down, d_up = (rel(a, b) for a, b in zip(fused, plain))
    assert y < 3e-3 and dx < 1e-3 and d_down < 1e-3 and d_up < 1e-2, (
        y,
        dx,
        d_down,
        d_up,
    )


@needs_proj
@pytest.mark.parametrize(("wide", "rank"), [(2048, 32), (3072, 96), (8192, 32)])
def test_fast_rows_take_the_quantizer_and_one_gemm(wide, rank):
    """``proj_op`` on bf16 rows the fast quantizer takes: the base output is the plain int8
    forward's and the projection a separate ``F.linear``'s, bit for bit; both sit by the
    fused kernel's (a code at a rounding tie, the scale's last bit, and at few rows the
    GEMM's own reduction)."""
    from library.int8.linear import _fast_rows, proj_op

    if not kernel_divides_fp32():
        pytest.skip("a stock kernel rounds a bf16 row around its division")
    torch.manual_seed(0)
    lin = nn.Linear(wide, 512, bias=False, device=DEV, dtype=torch.bfloat16)
    lin.requires_grad_(False)
    convert_(lin, "infer")
    x = torch.randn(M, wide, device=DEV, dtype=torch.bfloat16)
    x[:, ::97] *= 30
    p = (torch.randn(rank, wide, device=DEV) * wide**-0.5).bfloat16()
    assert _fast_rows(x) and not _fast_rows(x.float())
    y, h = proj_op(x, lin.wq, lin.s, p, None, None, None, 0)
    assert torch.equal(y, int8_mm(x, lin.wq, lin.s))
    assert torch.equal(h, F.linear(x, p))
    q, xs, h_fused = comfy_kitchen.quantize_int8_convrot_proj(x, p, out_dtype=p.dtype)
    y_fused = comfy_kitchen.int8_mm_quantized(
        q, xs, lin.wq, lin.s, out_dtype=torch.bfloat16
    )
    assert rel(y, y_fused) < 1e-3 and rel(h, h_fused) < 1e-2, (
        rel(y, y_fused),
        rel(h, h_fused),
    )


@needs_proj
def test_compiled_block_with_adapters_has_no_graph_break(monkeypatch):
    import library.int8.linear as int8_linear

    monkeypatch.setattr(int8_linear, "_proj_ok", True)
    torch.manual_seed(0)
    block = MiniBlock().to(DEV, torch.bfloat16).requires_grad_(False)
    for lin in (block.layer1, block.layer2):
        convert_(lin, "full")
        adapter = LoRAAdapter(
            lin.in_features, lin.out_features, R, float(R), torch.float32
        ).to(DEV)
        nn.init.normal_(adapter.up.weight, std=0.02)
        lin.forward = _patched_forward(lin, adapter)
        lin.adapter = adapter
    x = torch.randn(1, M, K, device=DEV, dtype=torch.bfloat16)
    torch._dynamo.reset()
    explained = torch._dynamo.explain(block)(x)
    assert explained.graph_break_count == 0, explained.break_reasons
    ref = block(x)
    y = torch.compile(block, fullgraph=True)(x.clone().requires_grad_())
    assert rel(y, ref) < 1e-2
    y.square().mean().backward()
    assert block.layer1.adapter.down.weight.grad is not None


@needs_cuda
@pytest.mark.parametrize("mode", ["fwd", "full", "stream"])
def test_compiled_block_has_no_graph_break(mode):
    torch.manual_seed(0)
    block = MiniBlock().to(DEV, torch.bfloat16).requires_grad_(False)
    x = torch.randn(1, M, K, device=DEV, dtype=torch.bfloat16)
    ref = block(x)
    for lin in (block.layer1, block.layer2):
        convert_(lin, "full" if mode == "stream" else mode)
    if mode == "stream":
        stream_wqt_([[block.layer1, block.layer2]])
    torch._dynamo.reset()
    explained = torch._dynamo.explain(block)(x)
    assert explained.graph_break_count == 0, explained.break_reasons

    compiled = torch.compile(block, fullgraph=True)
    xg = x.clone().requires_grad_()
    y = compiled(xg)
    assert rel(y, ref) < 0.03
    y.square().mean().backward()
    assert xg.grad is not None and torch.isfinite(xg.grad).all()


def test_budget_prices_custom_ops(monkeypatch):
    import torch._functorch.config as functorch_config

    monkeypatch.setattr(functorch_config, "activation_memory_budget", 1.0)
    monkeypatch.setattr(functorch_config, "is_non_builtin_to_include", False)
    set_activation_memory_budget(0.1)
    assert functorch_config.is_non_builtin_to_include
    priced = (
        torch.ops.flash_attn._flash_attn_forward,
        torch.ops.int8_train.linear_stream,
    )
    assert all(op in flop_registry for op in priced)


MUON_TOL = 0.02  # both run Newton-Schulz in bf16; the rounding differs


def lora_matrices(device):
    torch.manual_seed(3)
    shapes = [(32, 3072)] * 3 + [(3072, 32)] * 3 + [(16384, 32)] * 2 + [(32, 8192)] * 2
    return [torch.randn(sh, device=device) * 1e-3 for sh in shapes]


@needs_cuda
def test_batched_muon_matches_torch():
    kwargs = dict(lr=5e-5, weight_decay=0.01, adjust_lr_fn="match_rms_adamw")
    ref, got, start = lora_matrices(DEV), lora_matrices(DEV), lora_matrices(DEV)
    ref_opt, got_opt = torch.optim.Muon(ref, **kwargs), BatchedMuon(got, **kwargs)
    torch.manual_seed(4)
    for _ in range(5):
        for a, b in zip(ref, got):
            a.grad = torch.randn_like(a)
            b.grad = a.grad.clone()
        ref_opt.step()
        got_opt.step()
    for a, b, s in zip(ref, got, start):
        assert rel(b - s, a - s) < MUON_TOL
        assert torch.equal(
            ref_opt.state[a]["momentum_buffer"], got_opt.state[b]["momentum_buffer"]
        )


@needs_cuda
def test_batched_muon_skips_param_without_grad():
    a, b = lora_matrices(DEV)[:2]
    a0, b0 = a.clone(), b.clone()
    a.grad = torch.randn_like(a)
    kwargs = dict(lr=5e-5, weight_decay=0.01, adjust_lr_fn="match_rms_adamw")
    BatchedMuon([a, b], **kwargs).step()
    assert not torch.equal(a, a0) and torch.equal(b, b0)


def fuse_block():
    torch.manual_seed(0)
    block = _Block(TOY_DIM, 2 * TOY_DIM, 4).to(DEV, torch.bfloat16)
    return block.requires_grad_(False)


def fuse_input():
    return torch.randn(2, 64, TOY_DIM, device=DEV, dtype=torch.bfloat16)


@pytest.mark.core
@needs_cuda
@pytest.mark.parametrize("mode", ["infer", "fwd", "full"])
def test_fused_qkv_rows_are_the_three_linears(mode):
    block = fuse_block()
    parts = [block.proj[p] for p in "qkv"]
    three = copy.deepcopy(parts)
    for lin in three:
        convert_(lin, "infer")
    y = fuse_input()
    fuse_qkv_(block, mode, {}, "layers.0")
    for got, lin in zip(block._qkv(y), three):
        assert torch.equal(got, int8_mm(y.float(), lin.wq, lin.s))
    assert isinstance(block.qkv, Int8TrainLinear)
    assert block.qkv.out_features == 3 * TOY_DIM
    assert all(isinstance(m, QKVPart) and not m.weight.numel() for m in parts)
    assert block.proj["q"].weight.dtype == torch.bfloat16


@needs_cuda
def test_fused_qkv_concatenates_the_forward_copies():
    block = fuse_block()
    copies = {
        f"layers.0.proj.{p}": quantize(block.proj[p].weight.detach()) for p in "qkv"
    }
    fuse_qkv_(block, "infer", copies, "layers.0")
    for got, p in zip(block.qkv.wq.chunk(3), "qkv"):
        assert torch.equal(got, copies[f"layers.0.proj.{p}"][0])


@pytest.mark.core
@needs_cuda
@pytest.mark.parametrize("mode", ["fwd", "full"])
def test_fused_qkv_keeps_adapters_and_their_gradient(mode):
    """On a bit-identical forward an adapter's output and ``up`` gradient are exact;
    the input gradient changes by the fused ``wq_t``'s rounding."""

    def run(block):
        torch.manual_seed(1)
        adapters = [LoRAAdapter(TOY_DIM, TOY_DIM, 4, 4.0, torch.float32) for _ in "qkv"]
        for p, adapter in zip("qkv", adapters):
            nn.init.normal_(adapter.to(DEV).up.weight, std=1e-3)
            block.proj[p].forward = _patched_forward(block.proj[p], adapter)
        y = fuse_input().requires_grad_(True)
        rows = block._qkv(y)
        sum(row.float().pow(2).sum() for row in rows).backward()
        return torch.cat(rows, -1), y.grad, [a.up.weight.grad for a in adapters]

    block = fuse_block()
    plain = fuse_block()
    for p in "qkv":
        convert_(plain.proj[p], mode)
    fuse_qkv_(block, mode, {}, "layers.0")
    torch.manual_seed(2)
    rows_a, dx_a, up_a = run(plain)
    torch.manual_seed(2)
    rows_b, dx_b, up_b = run(block)
    assert torch.equal(rows_a, rows_b)
    assert rel(dx_b, dx_a) < 0.1
    for a, b in zip(up_a, up_b):
        assert a.abs().sum() > 0 and rel(b, a) < 1e-6


@pytest.mark.parametrize(
    ("env", "fused", "on"),
    [(None, True, True), (None, False, False), ("1", False, True), ("0", True, False)],
)
def test_qkv_save_follows_the_fused_read_unless_set(env, fused, on, monkeypatch):
    import library.int8.linear as int8_linear

    if env is None:
        monkeypatch.delenv("ANIMA_INT8_QKV_SAVE", raising=False)
    else:
        monkeypatch.setenv("ANIMA_INT8_QKV_SAVE", env)
    monkeypatch.setattr(int8_linear, "_proj_ok", fused)
    assert qkv_save_on() is on


@pytest.mark.parametrize(
    "fused",
    [pytest.param(True, marks=needs_proj), pytest.param(False, marks=needs_cuda)],
)
def test_qkv_save_keeps_the_qkv_gemm_out_of_the_backward(fused, monkeypatch):
    """``QKVSave`` finds ``block.qkv``'s int8 op by ``model.QKV_TAG`` in the joint graph,
    the fused ``proj`` and the plain ``linear_full``, and the backward then runs no
    forward int8 op. This toy graph is not recomputed unmarked either: the recompute
    the mark removes is the MOSS block's at budget 0.4, measured on the training step."""
    import torch._functorch.config as functorch_config
    import torch._inductor.compile_fx as compile_fx
    import torch._inductor.config as inductor_config

    import library.int8.linear as int8_linear

    monkeypatch.setattr(int8_linear, "_proj_ok", fused)
    monkeypatch.setattr(functorch_config, "activation_memory_budget", 1.0)
    monkeypatch.setattr(functorch_config, "is_non_builtin_to_include", False)
    set_activation_memory_budget(0.1)
    block = fuse_block()
    fuse_qkv_(block, "full", {}, "layers.0")
    torch.manual_seed(1)
    for p in "qkv":
        adapter = LoRAAdapter(TOY_DIM, TOY_DIM, 4, 4.0, torch.float32).to(DEV)
        nn.init.normal_(adapter.up.weight, std=1e-3)
        block.proj[p].forward = _patched_forward(block.proj[p], adapter)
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

    def recomputed(save):
        torch._dynamo.reset()
        backward.clear()
        y = torch.randn(1, 4096, TOY_DIM, device=DEV, dtype=torch.bfloat16)
        with (
            inductor_config.patch(joint_custom_pre_pass=save, fx_graph_cache=False),
            functorch_config.patch(enable_autograd_cache=False),
        ):
            rows = torch.compile(block._qkv, fullgraph=True)(y.requires_grad_())
            sum(row.float().pow(2).sum() for row in rows).backward()
        (bw,) = backward
        return sum(node.target in forward_ops for node in bw.graph.nodes)

    save = QKVSave()
    assert recomputed(save) == 0
    assert save.marked == 1


def test_generate_refuses_swap_and_stamps_the_fingerprint():
    from library.moss.dit_int8.base import generate_base
    from library.moss.generation.jobs import build_jobs, fingerprint
    from library.moss.requests import GenerateRequest

    with pytest.raises(SystemExit, match="blocks_to_swap"):
        generate_base(GenerateRequest(int8="on", blocks_to_swap=10))

    bf16 = GenerateRequest(prompt="x", prompt_format="text", int8="off")
    job = build_jobs(bf16)[0]
    assert "int8" not in fingerprint(bf16, job)
    on = GenerateRequest(prompt="x", prompt_format="text")
    assert fingerprint(on, job)["int8"] == "on"
    assert fingerprint(on, job)["int8_mean"] is True
    for off in (
        dict(int8="off"),
        dict(stream="bf16"),
        dict(model="sft"),
        dict(int8_mean="off"),
    ):
        assert not GenerateRequest(**off).int8_centred


@pytest.mark.core
@needs_cuda
@pytest.mark.parametrize("centred", [False, True])
def test_fp16_blocks_give_the_float_rows_and_keep_adapters(centred):
    """``blocks_fp16_``: every kernel gives fp16, the mean taken off comes back, and an
    adapter adds what it adds on the bf16 base."""
    block = fuse_block()
    weights = {p: block.proj[p].weight.detach().float() for p in block.proj}
    y = fuse_input().float() * 0.1
    y = y + 5.0 * torch.randn(TOY_DIM, device=DEV)  # a loud shared vector
    mean = y.mean((0, 1))
    means = {}
    if centred:
        for p, w in weights.items():
            m = mean if w.shape[1] == TOY_DIM else torch.zeros(w.shape[1], device=DEV)
            means[f"layers.0.proj.{p}"] = m, w @ m
    fuse_qkv_(block, "infer", {}, "layers.0")
    for p in ("o", "ffn_up_gate", "ffn_down"):
        convert_(block.proj[p], "infer")
    old = block._qkv(y)
    blocks_fp16_(nn.ModuleDict({"layers": nn.ModuleList([block])}), means)

    x = y.to(block.proj["q"].weight.dtype)
    assert x.dtype == (torch.float32 if centred else torch.float16)
    ref = [y @ weights[p].T for p in "qkv"]
    err = [
        [(a.float() - r).norm() / r.norm() for a, r in zip(t, ref)]
        for t in (old, block._qkv(x))
    ]
    assert all(a.dtype == torch.float16 for a in block._qkv(x))
    assert all(new < was * (0.7 if centred else 1.05) for was, new in zip(*err))
    assert block.proj["o"](x).dtype == torch.float16

    base = block._qkv(x)[0]
    adapter = LoRAAdapter(TOY_DIM, TOY_DIM, 4, 4.0, torch.float32).to(DEV)
    nn.init.normal_(adapter.up.weight, std=1e-2)
    block.proj["q"].forward = _patched_forward(block.proj["q"], adapter)
    got = block._qkv(x)[0].float() - base.float()
    want = y @ adapter.down.weight.T @ adapter.up.weight.T
    # fp16 rounds the sum; bf16 would leave 8x this
    assert (got - want).norm() < 0.05 * want.norm()


@needs_cuda
def test_int8_mm16_is_the_kernel_with_an_fp16_output():
    lin = nn.Linear(K, N, bias=False, device=DEV, dtype=torch.bfloat16)
    convert_(lin, "infer")
    x = torch.randn(2, M, K, device=DEV)
    y = int8_mm16(x, lin.wq, lin.s, None)
    assert y.dtype == torch.float16
    assert torch.equal(y.bfloat16(), int8_mm(x, lin.wq, lin.s)) or (
        (y.float() - int8_mm(x, lin.wq, lin.s).float()).norm() < 4e-3 * y.float().norm()
    )


def test_block_dtype_is_fp16_where_the_int8_base_and_the_fp32_stream_are_on(capsys):
    from library.moss.dit_int8.base import TrainBase
    from library.moss.train import settle_block_dtype

    assert settle_block_dtype(TrainRequest()).block_dtype == "fp16"
    assert capsys.readouterr().out == ""
    for off in (dict(int8="off"), dict(stream="bf16")):
        assert settle_block_dtype(TrainRequest(**off)).block_dtype == "bf16"
        assert "train in bf16" in capsys.readouterr().out
    assert TrainBase("stream", "x", None, "fp16").metadata()["block_dtype"] == "fp16"
    assert "block_dtype" not in TrainBase("stream", "x").metadata()


def test_adapter_on_fp16_values_keeps_small_weights_and_gradients():
    """``fp16_base``: the sum is fp16 in fp32, an ``up`` near its zero start is not rounded
    at fp16's floor, and a dY that is zero in fp16 still gives every gradient."""
    torch.manual_seed(0)
    adapter = LoRAAdapter(32, 24, 4, 4.0, torch.float32)
    nn.init.normal_(adapter.up.weight, std=1e-7)
    x = torch.randn(2, 8, 32, requires_grad=True)
    dy = 1e-9 * torch.randn(2, 8, 24)

    def run(fp16):
        adapter.fp16_base = fp16
        adapter.zero_grad(set_to_none=True)
        x.grad = None
        y = adapter(x, torch.zeros(2, 8, 24))
        y.backward(dy)
        return [x.grad, adapter.down.weight.grad, adapter.up.weight.grad]

    for got, want in zip(run(True), run(False)):
        assert want.abs().sum() > 0 and rel(got, want) < 0.02
    lx = F.linear(x, adapter.down.weight)
    from library.runtime.fp16_linear import LoraUp16

    up = adapter.up.weight
    assert rel(LoraUp16.apply(lx, up), F.linear(lx, up)) < 2e-3
    y = adapter(x, torch.randn(2, 8, 24).half().float())
    adapter.fp16_base = True
    y = adapter(x, torch.randn(2, 8, 24).half().float())
    assert y.dtype == torch.float32 and torch.equal(y.half().float(), y)


class ToyDiT(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.layers = nn.ModuleList(blocks)


@pytest.mark.core
@needs_cuda
@pytest.mark.parametrize("compiled", [False, True])
def test_a_block_trains_in_fp16_nearer_the_float_block(compiled):
    """A whole block with a reference part, its LoRA hooked on: ``train_blocks_fp16_``
    against the bf16 int8 base, both by their distance from the block in fp32."""
    length, ref = 192, 64
    torch.manual_seed(3)
    shared = 3.0 * torch.randn(TOY_DIM, device=DEV)
    x0 = torch.randn(1, length, TOY_DIM, device=DEV) + shared
    rope = torch.randn(1, length, TOY_DIM // 4, device=DEV)
    mod = 0.1 * torch.randn(1, 6, 2, TOY_DIM, device=DEV)
    g = 1e-6 * torch.randn(1, length, TOY_DIM, device=DEV)

    def run(arm):
        torch._dynamo.reset()
        dit = ToyDiT([fuse_block()])
        block = dit.layers[0]
        torch.manual_seed(4)
        net = LoRANetwork(dit, rank=4, alpha=4.0).to(DEV)
        for a in net.adapters.values():
            nn.init.normal_(a.up.weight, std=1e-2)
        if arm == "fp32":
            block.float()
        else:
            for m in (block.norm1, block.norm2, block.q_norm, block.k_norm):
                m.float()
            means = {}
            if arm == "fp16":
                y = block.norm1(x0).mean((0, 1))
                for p, m in block.proj.items():
                    w = m.weight.float()
                    mean = y if p in "qkv" else torch.zeros(w.shape[1], device=DEV)
                    means[f"layers.0.proj.{p}"] = mean, w @ mean
            fuse_qkv_(block, "full", {}, "layers.0")
            for p in ("o", "ffn_up_gate", "ffn_down"):
                convert_moss_(block.proj[p], "full")
            if arm == "fp16":
                train_blocks_fp16_(dit, means)
        net.apply_to()
        if compiled and arm != "fp32":
            compile_blocks(dit.layers, (length - 32, length + 32))
        x = x0.clone().requires_grad_()
        y = block(x, rope, mod, None, length - ref, True)
        y.backward(g)
        assert y.dtype == torch.float32
        return [y.detach(), x.grad] + [p.grad for p in net.parameters()]

    want, bf16, fp16 = run("fp32"), run("bf16"), run("fp16")
    assert all(torch.isfinite(t).all() and t.abs().sum() > 0 for t in fp16)
    errs = [[rel(a, w) for a, w in zip(arm, want)] for arm in (bf16, fp16)]
    assert errs[1][0] < errs[0][0], errs
    assert sum(errs[1]) < sum(errs[0]) and max(errs[1]) < 0.1, errs
