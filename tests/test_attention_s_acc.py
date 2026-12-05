"""Anima's S = QKᵀ mode on the sm_120 FlashAttention build (``networks/attention_dispatch.py``)."""

from networks import attention_dispatch


def _with_s_acc(q, k, v, softmax_scale=None, s_acc=None):
    return q


def _without_s_acc(q, k, v, softmax_scale=None):
    return q


def test_anima_asks_for_two_fp16_accumulators_outside_blocks_6_and_25(monkeypatch):
    monkeypatch.delenv("FLASH_ATTN_FP16ACC_FWD", raising=False)
    monkeypatch.setattr(attention_dispatch, "flash_attn_f16in_func", _with_s_acc)
    modes = [attention_dispatch.anima_s_acc(28, i) for i in range(28)]
    assert modes[6] == modes[25] == (0, 1)
    assert all(m == (1, 1) for i, m in enumerate(modes) if i not in (6, 25))


def test_an_unmeasured_depth_keeps_the_wheel_default(monkeypatch):
    monkeypatch.delenv("FLASH_ATTN_FP16ACC_FWD", raising=False)
    monkeypatch.setattr(attention_dispatch, "flash_attn_f16in_func", _with_s_acc)
    assert attention_dispatch.anima_s_acc(40, 25) == (None, None)


def test_the_variable_decides_when_set(monkeypatch):
    monkeypatch.setattr(attention_dispatch, "flash_attn_f16in_func", _with_s_acc)
    for value in ("", "all", "0"):
        monkeypatch.setenv("FLASH_ATTN_FP16ACC_FWD", value)
        assert attention_dispatch.anima_s_acc(28, 0) == (None, None)


def test_a_wheel_without_the_argument_keeps_its_default(monkeypatch):
    monkeypatch.delenv("FLASH_ATTN_FP16ACC_FWD", raising=False)
    monkeypatch.setattr(attention_dispatch, "flash_attn_f16in_func", _without_s_acc)
    assert attention_dispatch.anima_s_acc(28, 0) == (None, None)
    monkeypatch.setattr(attention_dispatch, "flash_attn_f16in_func", None)
    assert attention_dispatch.anima_s_acc(28, 0) == (None, None)


def test_the_dit_carries_the_mode_on_its_blocks(monkeypatch):
    monkeypatch.delenv("FLASH_ATTN_FP16ACC_FWD", raising=False)
    monkeypatch.setattr(attention_dispatch, "flash_attn_f16in_func", _with_s_acc)
    from tests.test_anima_stream import tiny

    monkeypatch.setitem(attention_dispatch.S_ACC_FP32_SELF_BLOCKS, 2, (1,))
    model = tiny()
    assert len(model.blocks) == 2
    assert [(b.self_attn.s_acc, b.cross_attn.s_acc) for b in model.blocks] == [
        (1, 1),
        (0, 1),
    ]
