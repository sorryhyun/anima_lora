"""Quoted text in a training caption, as the TE caches encode it.

:func:`training_caption` runs on every caption the caching paths encode
(``library/preprocess/text.py`` and the inline path in ``strategy.py``); the
caption files keep the text as read. Prompts at inference do not pass here.

* A line break inside a quote is stored as the two characters ``\\n``
  (``anime_tools.captions.position_clauses.LINE_BREAK``). It becomes a line feed,
  as ``library.inference.text.process_escape`` makes it in a prompt, so the pack's
  ``space_t5`` writes it as T5's ``▁``.
* A quoted line with a letter whose vocab-pack row is untrained (most Hangul, rare
  hanzi) is left out and the caption names its script instead (``korean text``).
  The pack's ``provenance`` decides, letter by letter, so a pack that trains those
  rows keeps the lines. Symbols (``★``, ``💢``) do not take a line out.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

from anime_tools.captions.position_clauses import (
    LINE_BREAK,
    compose_caption,
    parse_caption,
    quoted_spans,
)

from library.anima.ext_vocab import (
    T5_TABLE_SIZE,
    T5_UNK_ID,
    is_hangul_char,
    is_ja_glyph,
)

#: ``provenance`` value of a row trained to render; ``mapped`` is the initial value.
TRAINED = "render"


def _is_letter(ch: str) -> bool:
    return is_ja_glyph(ch) or is_hangul_char(ch)


def _script_tag(text: str) -> str:
    """The danbooru tag for the script of ``text``. Ideographs alone read as
    Japanese when Shift-JIS spells them all, else as Chinese."""
    if any(is_hangul_char(c) for c in text):
        return "korean text"
    if any(0x3040 <= ord(c) <= 0x30FF for c in text):
        return "japanese text"
    try:
        "".join(c for c in text if is_ja_glyph(c)).encode("cp932")
    except UnicodeEncodeError:
        return "chinese text"
    return "japanese text"


def line_feeds(caption: str) -> str:
    """``caption`` with each :data:`LINE_BREAK` inside a quote as a line feed."""
    if LINE_BREAK not in caption:
        return caption
    out, at = [], 0
    for a, b in quoted_spans(caption):
        out += [caption[at:a], caption[a:b].replace(LINE_BREAK, "\n")]
        at = b
    return "".join(out) + caption[at:]


def has_untrained_letter(text: str, encoder, provenance: list[str]) -> bool:
    """Whether a kana, ideograph or Hangul char of ``text`` lands on an untrained
    pack row, or on ``<unk>``."""
    if not any(map(_is_letter, text)):
        return False
    ids, _, offsets = encoder.encode_aligned(text)
    for i, (a, b) in zip(ids, offsets):
        row = i - T5_TABLE_SIZE
        untrained = i == T5_UNK_ID or (
            0 <= row < len(provenance) and provenance[row] != TRAINED
        )
        if untrained and any(map(_is_letter, text[a:b])):
            return True
    return False


def _name_untrained_lines(caption: str, encoder, provenance: list[str]) -> str:
    parsed = parse_caption(caption)
    named: list[str] = []

    def keep(tag: str) -> bool:
        quoted = "".join(tag[a:b] for a, b in quoted_spans(tag))
        if not has_untrained_letter(line_feeds(quoted), encoder, provenance):
            return True
        named.append(_script_tag(quoted))
        return False

    flat = [t for t in parsed.flat_tags if keep(t)]
    clauses = []
    for c in parsed.clauses:
        tags = tuple(t for t in c.tags if keep(t))
        if tags or not c.is_text:
            clauses.append(dataclasses.replace(c, tags=tags))
    if not named:
        return caption
    flat += [t for t in dict.fromkeys(named) if t not in parsed.tag_keys]
    return compose_caption(flat, clauses)


def training_caption(caption: str, tokenize_strategy: Optional[object]) -> str:
    """``caption`` as the TE caches encode it (module docstring). Without a pack,
    or with one whose ``provenance`` marks no trained row, only the line breaks
    change."""
    pack = getattr(tokenize_strategy, "pack", None)
    if pack is not None and '"' in caption:
        provenance = pack.mapping.get("provenance") or []
        if TRAINED in provenance:
            caption = _name_untrained_lines(
                caption, tokenize_strategy.encoder, provenance
            )
    return line_feeds(caption)
