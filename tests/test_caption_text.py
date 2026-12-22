"""Quoted text in training captions (``library.anima.caption_text``): a line break is
encoded as a line feed, and a line on untrained pack rows as its script's tag."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from library.anima.caption_text import training_caption
from library.anima.ext_vocab import T5_TABLE_SIZE, T5_UNK_ID

ROWS = {"あ": "render", "い": "render", "壱": "render", "饮": "mapped"}
ROWS |= {"贋": "mapped", "쌌": "mapped", "★": "mapped", "가": "render"}


class _Encoder:
    """One id a character: its row in ``ROWS``, ``<unk>`` for another Hangul."""

    def encode_aligned(self, text):
        order = list(ROWS)
        ids = [
            T5_TABLE_SIZE + order.index(c)
            if c in ROWS
            else (T5_UNK_ID if "가" <= c <= "힣" else 5)
            for c in text
        ]
        return ids, [1] * len(ids), [(i, i + 1) for i in range(len(ids))]


def _strategy(provenance):
    return SimpleNamespace(
        pack=SimpleNamespace(mapping={"provenance": provenance}), encoder=_Encoder()
    )


PACKED = _strategy(list(ROWS.values()))
JA = "Japanese text reads as "


@pytest.mark.parametrize(
    "caption,want",
    [
        # line breaks: inside a quote only
        (f'1girl. {JA}"あ\\nい"', f'1girl. {JA}"あ\nい"'),
        ("1girl, \\n, solo", "1girl, \\n, solo"),
        # the whole clause goes, the tag comes once
        (f'1girl. {JA}"쌌\\n쌌", "뷁"', "1girl, korean text"),
        (f'korean text, solo. {JA}"쌌"', "korean text, solo"),
        # lines on trained rows stay
        (f'1girl. {JA}"あ", "쌌", "い"', f'1girl, korean text. {JA}"あ", "い".'),
        (f'1girl. {JA}"가"', f'1girl. {JA}"가"'),
        (f'1girl. {JA}"壱"', f'1girl. {JA}"壱"'),
        # a symbol's untrained row does not take the line out
        (f'1girl. {JA}"あ★"', f'1girl. {JA}"あ★"'),
        # scripts, and a quote in the tag bag
        (f'1girl. {JA}"贋あ"', "1girl, japanese text"),
        (f'1girl. {JA}"贋"', "1girl, japanese text"),
        (f'1girl. {JA}"饮"', "1girl, chinese text"),
        ('1girl, sign that says "쌌", solo', "1girl, solo, korean text"),
        # position clauses and unquoted tags are left alone
        (
            f'2girls. On the left, solo. {JA}"쌌"',
            "2girls, korean text. On the left, solo.",
        ),
        ("1girl, 쌌", "1girl, 쌌"),
    ],
)
def test_training_caption(caption, want):
    assert training_caption(caption, PACKED) == want


@pytest.mark.parametrize("strategy", [SimpleNamespace(), _strategy(["mapped"] * 8)])
def test_without_trained_rows_only_line_breaks_change(strategy):
    assert training_caption(f'a. {JA}"쌌\\n쌌"', strategy) == f'a. {JA}"쌌\n쌌"'
