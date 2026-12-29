"""CPU unit tests for ROCm INT8 proj / proj16 custom ops and QKVSave registration."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import CheckpointPolicy

from library.int8 import QKV_TAG
from library.int8 import linear as int8_linear
from library.int8.qkv_save import QKVSave


@pytest.mark.parametrize("has_mean_out", [False, True])
def test_proj16_op_fake_and_dispatch(monkeypatch, has_mean_out):
    """proj16_op dispatches to quantize_int8_convrot_proj + int8_mm_quantized with
    optional mean_out bias and matches its fake tensor shapes/dtypes."""
    seen_bias = []

    def fake_quant(rows, p, out_dtype):
        assert out_dtype == torch.float16
        return (
            torch.zeros(rows.shape, dtype=torch.int8),
            torch.ones((rows.shape[0], 1), dtype=torch.float32),
            torch.zeros((rows.shape[0], p.shape[0]), dtype=out_dtype),
        )

    def fake_mm(q, xs, wq, s, bias=None, out_dtype=torch.float16):
        seen_bias.append(bias)
        assert out_dtype == torch.float16
        return torch.zeros((q.shape[0], wq.shape[0]), dtype=out_dtype)

    monkeypatch.setattr(
        int8_linear.comfy_kitchen,
        "quantize_int8_convrot_proj",
        fake_quant,
        raising=False,
    )
    monkeypatch.setattr(
        int8_linear.comfy_kitchen, "int8_mm_quantized", fake_mm, raising=False
    )

    x16 = torch.randn(2, 17, 256, dtype=torch.float16)
    wq = torch.zeros(512, 256, dtype=torch.int8)
    s = torch.ones(512, 1, dtype=torch.float32)
    p = torch.randn(96, 256, dtype=torch.float32)
    mean_out = torch.randn(512, dtype=torch.float16) if has_mean_out else None

    y, h = int8_linear.proj16_op(x16, wq, s, p, mean_out)
    assert y.shape == (2, 17, 512) and y.dtype == torch.float16
    assert h.shape == (2, 17, 96) and h.dtype == torch.float16
    assert seen_bias == [mean_out]


def test_qkv_save_marks_proj16():
    """QKVSave must mark tagged int8_train.proj16 nodes MUST_SAVE."""
    tagged = SimpleNamespace(
        target=torch.ops.int8_train.proj16.default,
        meta={"custom": {QKV_TAG: True}},
    )
    untagged = SimpleNamespace(
        target=torch.ops.int8_train.proj16.default,
        meta={"custom": {}},
    )
    saver = QKVSave()
    saver(SimpleNamespace(nodes=[tagged, untagged]))
    assert tagged.meta.get("recompute") == CheckpointPolicy.MUST_SAVE
    assert "recompute" not in untagged.meta
    assert saver.marked == 1


@pytest.mark.parametrize(
    "opt_in, supported, expected",
    [(None, True, False), ("0", True, False), ("1", False, False), ("1", True, True)],
)
def test_proj_available_is_opt_in_on_rocm(monkeypatch, opt_in, supported, expected):
    """On ROCm, proj_available() needs ANIMA_ROCM_INT8_PROJ=1 and the HIP kernels."""
    monkeypatch.delenv("ANIMA_INT8_PROJ", raising=False)
    monkeypatch.delenv("ANIMA_ROCM_INT8_PROJ", raising=False)
    if opt_in is not None:
        monkeypatch.setenv("ANIMA_ROCM_INT8_PROJ", opt_in)
    monkeypatch.setattr(int8_linear, "_proj_ok", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "7.18.0", raising=False)
    monkeypatch.setattr(
        int8_linear.comfy_kitchen, "quantize_int8_convrot_proj", object(), raising=False
    )
    monkeypatch.setattr(
        int8_linear.comfy_kitchen, "int8_mm_quantized", object(), raising=False
    )
    monkeypatch.setattr(int8_linear, "_hip_int8_proj_supported", lambda: supported)
    assert int8_linear.proj_available() is expected
