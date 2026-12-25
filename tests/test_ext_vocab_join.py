"""T5 text after a routed run (``mapping["join_t5"]``).

Invariants:

* **Off by default**: a pack without the key (or with it false) encodes every
  text as each T5 span tokenized alone, as before the key.
* **On**: a T5 span that directly follows a routed run and does not start
  with whitespace is tokenized as a continuation, with no leading ``▁``
  (``"ぐ".`` closes on ``".``, as stock T5 closes an English quote). A span at
  the start of the text or after whitespace is unchanged, and so is one whose
  first char T5 cannot spell either.
* Offsets of the kept tokens index the typed text, under ``dots`` too, and
  truncation at ``max_length`` cuts the same list.
* The key reaches the digest only when set, and survives the json and the
  bake tool.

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
    mapping = {k: v for k, v in mapping.items() if k != "join_t5"}
    t5, qw = tok.t5_tokenizer, tok.qwen3_tokenizer
    off = ev.HybridT5Encoder.from_mapping(t5, qw, mapping)
    on = ev.HybridT5Encoder.from_mapping(t5, qw, {**mapping, "join_t5": True})
    _CACHE["encs"] = (off, on, mapping)
    return _CACHE["encs"]


def _pieces(enc, text: str, max_length: int = 512) -> list[str]:
    """The live T5 pieces of ``text``; a run of pack rows reads as one ``#``."""
    ids, mask, _ = enc.encode_aligned(text, max_length)
    out: list[str] = []
    for i in ids[: sum(mask)]:
        if i >= ev.T5_TABLE_SIZE:
            if not out or out[-1] != "#":
                out.append("#")
        else:
            out.append(enc.t5_tok.convert_ids_to_tokens(i))
    return out


def _per_span(enc, text: str, max_length: int = 512):
    """Ids, mask and offsets with every T5 span tokenized alone — the encoding
    a pack without ``join_t5`` has always produced."""
    norm, src = enc.normalized(text)
    quotes = enc.quote_spans(norm)
    ids: list[int] = []
    offs: list[tuple[int, int]] = []
    base = 0
    for kind, span in ev.segment_runs(norm, enc.route):
        if kind == "cjk":
            s_ids, s_offs = enc.encode_cjk_run(span, base, quotes)
        else:
            e = enc.t5_tok(span, add_special_tokens=False, return_offsets_mapping=True)
            s_ids = list(e["input_ids"])
            s_offs = [(int(a), int(b)) for a, b in e["offset_mapping"]]
        ids += s_ids
        offs += [(base + a, base + b) for a, b in s_offs]
        base += len(span)
    if src is not None:
        offs = [
            (src[a][0], src[b - 1][1])
            if b > a
            else ((src[a][0],) * 2 if a < len(src) else (len(text),) * 2)
            for a, b in offs
        ]
    ids, offs = ids[: max_length - 1] + [ev.T5_EOS_ID], offs[: max_length - 1]
    offs.append((len(text), len(text)))
    pad = max_length - len(ids)
    return ids + [ev.T5_PAD_ID] * pad, [1] * len(ids) + [0] * pad, offs


PROMPTS = [
    'Text reads as "ぐ".',
    '"ぐ" in a speech bubble.',
    '"ぐ", 1girl',
    'x "愛してる"と言った.',
    '"だせえなw".',
    '"ましょう!".',
    '"ひとり156cm50kg".',
    '"はぁ...".',
    '"はぁ…".',
    '"ジョン・".',
    "ぐ x",
    'ぐ "x"',
    "ぐǂa",
    "1girl, 猫耳, 銀髪, セーラー服",
    'speech bubble. Japanese text reads as "『えっ！？』~".',
    "회사에 갔다 ok",
    "ぐ",
    "",
    'A sign reads "ANIMA".',
]


@pytest.mark.parametrize("text", PROMPTS)
def test_off_is_each_span_alone(text):
    off, _, mapping = _encs()
    assert off.join_t5 is False
    false = ev.HybridT5Encoder.from_mapping(
        off.t5_tok, off.qwen_tok, {**mapping, "join_t5": False}
    )
    for n in (512, 6):
        ref = _per_span(off, text, n)
        assert off.encode_aligned(text, n) == ref
        assert false.encode_aligned(text, n) == ref


@pytest.mark.parametrize(
    "text, pieces",
    [
        ('Text reads as "ぐ".', ["▁Text", "▁read", "s", "▁as", '▁"', "#", '".']),
        (
            '"ぐ" in a speech bubble.',
            ['▁"', "#", '"', "▁in", "▁", "a", "▁speech", "▁bubble", "."],
        ),
        ('"ぐ", 1girl', ['▁"', "#", '",', "▁1", "girl"]),
        ('x "愛してる"と言った.', ["▁", "x", '▁"', "#", '"', "#", "."]),
        ('"だせえなw".', ['▁"', "#", "w", '".']),
        ('"ましょう!".', ['▁"', "#", '!"', "."]),
        ('"ひとり156cm50kg".', ['▁"', "#", "156", "c", "m", "50", "kg", '".']),
    ],
)
def test_on_joins_the_span_after_rows(text, pieces):
    off, on, _ = _encs()
    assert on.join_t5 is True
    assert _pieces(on, text) == pieces + ["</s>"]
    assert _pieces(off, text) != _pieces(on, text)


def test_on_under_dots():
    """``...`` beside kana becomes the routed ``…`` row; a lone ``・`` becomes
    ``.``, which T5 reads, so the span after the run opens on it."""
    off, on, mapping = _encs()
    if not mapping.get("dots"):
        pytest.skip("pack has no dots rule")
    text = '"はぁ...".'
    assert _pieces(on, text) == ['▁"', "#", '".', "</s>"]
    ids, mask, offs = on.encode_aligned(text, 512)
    assert offs[-2:] == [(6, 8), (8, 8)]  # `".` spans the typed `".`
    text = '"ジョン・".'
    assert _pieces(on, text) == ['▁"', "#", '."', ".", "</s>"]
    ids, mask, offs = on.encode_aligned(text, 512)
    assert offs[-3:] == [(4, 6), (6, 7), (7, 7)]
    assert _pieces(off, text) == ['▁"', "#", "▁", '."', ".", "</s>"]


@pytest.mark.parametrize(
    "text",
    [
        "ぐ x",  # span opens on a space
        'ぐ "x"',
        "ぐǂa",  # opens on a char T5 does not know: joins the lead's <unk>
        "ぐ",
        "",
        'A sign reads "ANIMA".',
        "1girl, silver hair, cat ears, smile, classroom, upper body",
        'masterpiece. A sign that reads "ANIMA". On the left, hakurei reimu, red eyes.',
    ],
)
def test_on_leaves_these_unchanged(text):
    off, on, _ = _encs()
    assert on.encode_aligned(text, 512) == off.encode_aligned(text, 512)


def test_on_en_prompt_is_stock():
    _, on, _ = _encs()
    text = 'A sign reads "ANIMA".'
    ids, mask, _ = on.encode_aligned(text, 512)
    stock = on.t5_tok(text, add_special_tokens=False)["input_ids"]
    assert ids[: sum(mask)] == list(stock) + [ev.T5_EOS_ID]


@pytest.mark.parametrize("text", PROMPTS)
def test_on_offsets_index_the_typed_text(text):
    _, on, _ = _encs()
    ids, mask, offs = on.encode_aligned(text, 512)
    live = ids[: sum(mask)]
    assert len(offs) == len(live) and offs[-1] == (len(text), len(text))
    if on.normalized(text)[1] is None or on.normalized(text)[0] == text:
        for i, (a, b) in zip(live[:-1], offs[:-1]):
            if i >= ev.T5_TABLE_SIZE or i == ev.T5_UNK_ID:
                continue
            piece = on.t5_tok.convert_ids_to_tokens(i)
            if piece != "▁":
                assert text[a:b] == piece.lstrip("▁"), (text, piece, a, b)
    assert all(0 <= a <= b <= len(text) for a, b in offs)


@pytest.mark.parametrize("text", PROMPTS[:10])
def test_on_truncation(text):
    _, on, _ = _encs()
    full_ids, full_mask, full_offs = on.encode_aligned(text, 512)
    n = sum(full_mask)
    for m in range(2, n + 2):
        ids, mask, offs = on.encode_aligned(text, m)
        k = min(m - 1, n - 1)
        assert ids[: sum(mask)] == full_ids[:k] + [ev.T5_EOS_ID]
        assert offs == full_offs[:k] + [(len(text), len(text))]


def test_digest():
    table = torch.zeros(4, 8)
    base = {"qwen": {}, "char": {}}
    d = ev.pack_digest(table, base)
    assert d == ev.pack_digest(table, {**base, "join_t5": False})
    assert d != ev.pack_digest(table, {**base, "join_t5": True})


def test_key_round_trips():
    off, _, mapping = _encs()
    from library.anima import vocab_pack as vp

    m = json.loads(json.dumps({**mapping, "join_t5": True}, ensure_ascii=False))
    assert m["join_t5"] is True
    pack = vp.VocabPack(prefix=Path("x"), table=torch.zeros(1, 1), mapping=m, digest="")
    assert pack.build_encoder(off.t5_tok, off.qwen_tok).join_t5 is True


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
    joined = bake(str(tmp_path / "b" / "pack"), "--join_t5")
    assert "join_t5" not in plain and joined["join_t5"] is True
