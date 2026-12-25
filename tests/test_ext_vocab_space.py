"""Whitespace between routed chars (``mapping["space_t5"]``).

Invariants:

* **Off by default**: a pack without the key (or with it false) leaves no T5
  id for a space between two routed chars, as before the key.
* **On**: a run of whitespace between two routed chars is T5's ``▁`` once among
  the ids, and the text on either side encodes as it does alone. Whitespace
  before a routed run that follows T5 text, a space beside a Hangul char, the
  full-width space and an EN prompt are unchanged.
* Offsets index the typed text (the ``▁`` spans its whitespace), and truncation
  at ``max_length`` cuts the same list.
* The key reaches the digest only when set, and survives the json and the bake
  tool.

The encoder checks run on the real tokenizers + a pack on disk (skipped when
absent); digest and bake checks are synthetic.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

from library.anima import ext_vocab as ev

REPO = Path(__file__).resolve().parents[1]
_REAL_PACKS = (
    REPO / "models" / "vocab_packs" / "anima_cjk_vocab_pack_jp_v1",
    REPO
    / "models"
    / "vocab_packs"
    / "anima_cjk_vocab_pack_jp_v1"
    / "anima_cjk_vocab_pack_jp_v1",
)

_CACHE: dict = {}


def _encs():
    """``(off, on, mapping)`` encoders on the first pack found."""
    if "encs" in _CACHE:
        return _CACHE["encs"]
    prefix = next((p for p in _REAL_PACKS if p.with_suffix(".json").exists()), None)
    if prefix is None:
        pytest.skip("no vocab pack on disk (make download-model ARGS=vocab-pack)")
    from library.anima.strategy import AnimaTokenizeStrategy
    from library.env import default_checkpoints

    ckpt = default_checkpoints()
    if not Path(ckpt.text_encoder).exists():
        pytest.skip("Qwen3 text encoder not downloaded")
    tok = AnimaTokenizeStrategy(qwen3_path=ckpt.text_encoder)
    _, mapping = ev.load_ext_assets(prefix)
    mapping = {k: v for k, v in mapping.items() if k != "space_t5"}
    t5, qw = tok.t5_tokenizer, tok.qwen3_tokenizer
    off = ev.HybridT5Encoder.from_mapping(t5, qw, mapping)
    on = ev.HybridT5Encoder.from_mapping(t5, qw, {**mapping, "space_t5": True})
    _CACHE["encs"] = (off, on, mapping)
    return _CACHE["encs"]


def _live(enc, text: str, max_length: int = 512) -> list[int]:
    """The ids of ``text`` before the EOS."""
    ids, mask, _ = enc.encode_aligned(text, max_length)
    return ids[: sum(mask) - 1]


SPACED = [
    ("あ", " ", "い"),
    ("ぐ", " ", "ぐぐ"),
    ("今日は", " ", "いい天気"),
    ("あ", "   ", "い"),  # a run of spaces is one piece
    ("あ", "\n", "い"),  # a line feed is whitespace too
    ("あ", "\t", "い"),
    ("日", " ", "日日"),  # Qwen holds a space-prefixed piece for 日
]


def test_the_space_piece_is_id_3():
    off, _, _ = _encs()
    assert off.t5_tok.convert_ids_to_tokens(ev.T5_SPACE_ID) == "▁"


@pytest.mark.parametrize("a,gap,b", SPACED)
def test_off_leaves_no_id_for_the_space(a, gap, b):
    off, _, _ = _encs()
    ids = _live(off, a + gap + b)
    assert ev.T5_SPACE_ID not in ids
    assert all(i >= ev.T5_TABLE_SIZE for i in ids)


@pytest.mark.parametrize("a,gap,b", SPACED)
def test_on_writes_the_space_piece_between(a, gap, b):
    off, on, _ = _encs()
    assert _live(on, a + gap + b) == _live(off, a) + [ev.T5_SPACE_ID] + _live(off, b)


def test_on_in_a_quote():
    off, on, _ = _encs()
    text = 'Japanese text reads as "ぐ ぐ ぐ".'
    ids_on, ids_off = _live(on, text), _live(off, text)
    rows = [i for i in ids_on if i >= ev.T5_TABLE_SIZE]
    assert rows == [
        i
        for i in _live(off, text.replace("ぐ ぐ ぐ", "ぐぐぐ"))
        if i >= ev.T5_TABLE_SIZE
    ]
    assert ids_on.count(ev.T5_SPACE_ID) == ids_off.count(ev.T5_SPACE_ID) + 2
    k = ids_on.index(rows[0])
    assert ids_on[k : k + 5] == [
        rows[0],
        ev.T5_SPACE_ID,
        rows[1],
        ev.T5_SPACE_ID,
        rows[2],
    ]


UNCHANGED = [
    "1girl, solo, looking at viewer",  # an EN prompt
    'Text reads as "hello world".',
    "1girl, 東京",  # whitespace before a routed run, T5 text before it
    'Japanese text reads as "ぐぐぐ".',  # no space between routed chars
    "안녕 하세요",  # Korean is spaced by word
    "あ 가",  # a space beside a Hangul char
    "あ　い",  # the full-width space is routed: a row of its own
    " あ",  # whitespace that opens the text
]


@pytest.mark.parametrize("text", UNCHANGED)
def test_on_leaves_these_unchanged(text):
    off, on, _ = _encs()
    assert on.encode_aligned(text) == off.encode_aligned(text)


@pytest.mark.parametrize("text", ["あ い", 'x "今日は  いい天気" y', "あ\nい う"])
def test_on_offsets_index_the_typed_text(text):
    _, on, _ = _encs()
    ids, mask, offs = on.encode_aligned(text)
    live = ids[: sum(mask)]
    assert len(offs) == len(live)
    assert offs[-1] == (len(text), len(text))
    for i, (a, b) in zip(live[:-1], offs[:-1]):
        assert 0 <= a < b <= len(text)
        if i == ev.T5_SPACE_ID and text[a:b].isspace():
            assert a > 0 and b < len(text)
            assert not text[a - 1].isspace() and not text[b].isspace()
    spaces = [text[a:b] for i, (a, b) in zip(live, offs) if i == ev.T5_SPACE_ID]
    assert any(s.isspace() for s in spaces)


@pytest.mark.parametrize("text", ["あ い う え お", 'tag, "ぐ ぐ ぐ ぐ ぐ".'])
def test_on_truncation(text):
    _, on, _ = _encs()
    full_ids, full_mask, full_offs = on.encode_aligned(text)
    n = sum(full_mask)
    for m in range(2, n + 1):
        ids, mask, offs = on.encode_aligned(text, m)
        assert len(ids) == len(mask) == m
        k = min(m - 1, n - 1)
        assert ids[: sum(mask)] == full_ids[:k] + [ev.T5_EOS_ID]
        assert offs == full_offs[:k] + [(len(text), len(text))]


def test_digest():
    table = torch.zeros(4, 8)
    base = {"qwen": {}, "char": {}}
    d = ev.pack_digest(table, base)
    assert d == ev.pack_digest(table, {**base, "space_t5": False})
    assert d != ev.pack_digest(table, {**base, "space_t5": True})
    assert ev.pack_digest(table, {**base, "space_t5": True}) != ev.pack_digest(
        table, {**base, "join_t5": True}
    )


def test_key_round_trips():
    off, _, mapping = _encs()
    from library.anima import vocab_pack as vp

    m = json.loads(json.dumps({**mapping, "space_t5": True}, ensure_ascii=False))
    assert m["space_t5"] is True
    pack = vp.VocabPack(prefix=Path("x"), table=torch.zeros(1, 1), mapping=m, digest="")
    assert pack.build_encoder(off.t5_tok, off.qwen_tok).space_t5 is True


def test_bake_writes_the_key(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from scripts.toolkits import bake_vocab_pack as bvp

    dim, rows = 8, 4
    table = torch.randn(rows, dim, generator=torch.Generator().manual_seed(0))
    mapping = {"rows": rows, "qwen": {}, "char": {"あ": 0, "い": 1}}
    base = tmp_path / "base" / "pack"
    base.parent.mkdir()
    save_file({"ext_embed": table}, str(base.with_suffix(".safetensors")))
    base.with_suffix(".json").write_text(json.dumps(mapping), encoding="utf-8")
    save = tmp_path / "run" / "rows.pt"
    save.parent.mkdir()
    torch.save(
        {
            "ext_ids": [0, 1],
            "rows": {"あ": 0},
            "raw": torch.cat([torch.ones(1, dim), torch.zeros(1, dim)]),
            "steps": {"あ": 2},
        },
        save,
    )

    def bake(out: str, *flags: str) -> dict:
        argv = ["bake", str(save), "--base", str(base), "--out", out, *flags]
        monkeypatch.setattr(sys, "argv", argv)
        bvp.main()
        return json.loads(Path(out).with_suffix(".json").read_text(encoding="utf-8"))

    plain = bake(str(tmp_path / "a" / "pack"))
    spaced = bake(str(tmp_path / "b" / "pack"), "--space_t5")
    assert "space_t5" not in plain and spaced["space_t5"] is True
