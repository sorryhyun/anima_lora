"""CJK vocab extension for the LLM Adapter's T5-side query stream.

The runtime surface (``segment_runs`` / ``HybridT5Encoder`` /
``load_ext_assets``) is what the vocab-pack loaders (in-repo shim, ComfyUI
node vendor tree) consume; the ``build_*`` / ``fit_anchor_map`` helpers are
build-time only (``_archive/bench/cjk_adapter/build_ext.py``).

The adapter's target vocab is the old t5-v1_1-xxl spiece (32128 rows, no CJK).
Instead of training a new SentencePiece, we borrow the CJK subset of Qwen3's
own tokenizer — every borrowed piece is an existing Qwen token, so its
extended-row init is an exact anchor-mapped embedding (``W @ qwen_embed[id]``,
where ``W`` is a :func:`fit_anchor_map` fit Qwen-embed → T5-embed on tokens whose
surface form exists in both vocabs), and the Qwen source stream and T5 query
stream segment CJK spans identically (token-aligned cross-attention).

Byte-fragment fallback: Qwen is byte-BPE, so some chars tokenize as UTF-8
fragments. Those get per-character supplementary rows, initialised from the
mapped mean of their fragment embeddings. Plain mean is order-invariant, so
two chars whose UTF-8 bytes are permutations of each other (527 pairs, e.g.
鯰/鰯) would get identical rows; exactly those use a position-weighted mean.

Symbol routing: the stock spiece also has no row for a long tail of non-CJK
symbols (``^`` ``<`` ``~`` ``·`` ``×`` ``☆``, emoji …) that danbooru tags and
zh names use; T5 maps them all to ``<unk>``. Those chars route to the Qwen side
like CJK, with their rows appended *after* the CJK blocks (``mapping["sym"]`` /
``mapping["sym_char"]``) so existing row ids stay valid. The routing rule
ships **inside the pack json** (``mapping["route"]``); a pack without it routes
the CJK ranges only.

Quote partition: a pack may carry a second,
**content-free isotropic block** (``mapping["iso"]``: i.i.d. Gaussian rows
regenerated from ``(seed, n_rows, dim, norm)`` — :func:`iso_block`) that
mirrors the trained blocks row-for-row at an offset. Routed spans *inside a
quote pair* (``route.quotes``: ``「…」`` / ``『…』`` / ``"…"``) resolve to the
isotropic block; bare CJK keeps the trained rows; the delimiters themselves
stay on their usual path (``「」`` → trained row, ``"`` → spiece).

Per-glyph routing (``mapping["glyph_route"]``, or ``ANIMA_VOCAB_GLYPH_ROUTE``
through :class:`~library.anima.vocab_pack.VocabPack`): every JA Qwen token
(one holding a kana or kanji) resolves on the T5 side to its glyphs' single
rows instead of its own row — a piece (こんにちは) becomes five single ids,
a space-prefixed glyph (`` の``) its glyph's row. The Qwen text is untouched.
A token with a glyph that has no single row keeps its own row. Hangul tokens
(회사, `` 하세요``) split the same way only under their own key,
``mapping["glyph_route_ko"]`` (or ``ANIMA_VOCAB_GLYPH_ROUTE_KO``): a token
holding a Hangul syllable becomes its syllables' single rows. Either key works
without the other.

Encode fold (``mapping["fold"]``: one char → one char): applied to the text
before routing and encoding, on the T5 side only (the Qwen text is the text
as typed): ``！`` → ``!``, ``~`` → ``～``, ``『`` → ``「`` … so variant forms
share one row. Char for char, so every offset still indexes the typed text.

Dot runs (``mapping["dots"]``, :class:`Dots`): after the fold, a run of
``・ ･ . ． ‥ …`` is rewritten by its dot count — one ``・`` → ``.``, 2–3 dots
→ ``…``, 4+ → ``……`` (the ``sent`` tier's ``norm_ellipsis``), so
``はぁ・・・`` / ``はぁ...`` / ``はぁ…`` share the ``…`` row. A run of only ``.`` /
``…`` rewrites only where it touches a routed char; elsewhere ``…`` is spelled
``...`` (T5 reads both alike), so an EN prompt never routes for it. Not char
for char: ``encode_aligned`` maps the offsets back onto the typed text.

Joined T5 spans (``mapping["join_t5"]``): each T5 span is tokenized as a text
of its own, so SentencePiece opens it with its dummy-prefix ``▁``; after a
routed run that gives ``row ▁" .`` where stock T5 closes an English quote on
``".``. With the key, a T5 span right after a routed run that does not start
with whitespace is tokenized as a continuation, without that ``▁``. A span whose
first char T5 cannot spell either is left as it was.

Spaces between routed chars (``mapping["space_t5"]``): whitespace before a
routed run is folded into the run (:func:`segment_runs`), so ``"あ い"`` leaves
no T5 id for its space where stock T5 writes a bare ``▁`` there. With the key,
a run of whitespace between two routed chars is that ``▁`` (id 3) among the
ids, and the text on either side is tokenized without it. A space beside a
Hangul char stays as it was (Korean is spaced by word; its space-prefixed Qwen
pieces are rows), and so does whitespace the pack routes (U+3000).

Pure-CPU module: no model load; consumers pass embedding tensors in.

Each of the keys above is optional; a pack without one skips that step.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch

T5_PAD_ID = 0
T5_EOS_ID = 1
T5_UNK_ID = 2
T5_SPACE_ID = 3  # ``▁``: the piece T5 writes for a bare space
T5_TABLE_SIZE = 32128  # embedding rows in the checkpoint; ext ids start here

# Character ranges routed to the Qwen fallback (and eligible for rows).
_CJK_RANGES = (
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0x3400, 0x4DBF),  # CJK Ext A
    (0x3040, 0x309F),  # hiragana
    (0x30A0, 0x30FF),  # katakana
    (0x31F0, 0x31FF),  # katakana phonetic ext
    (0xAC00, 0xD7AF),  # hangul syllables
    (0x1100, 0x11FF),  # hangul jamo
    (0x3130, 0x318F),  # hangul compat jamo
    (0x3000, 0x303F),  # CJK symbols & punctuation (「」、。々 etc.)
    (0xFF00, 0xFFEF),  # fullwidth forms
)


def is_cjk_char(ch: str) -> bool:
    o = ord(ch)
    return any(lo <= o <= hi for lo, hi in _CJK_RANGES)


def is_ja_glyph(ch: str) -> bool:
    """Kana or a CJK ideograph: what per-glyph routing splits a token into."""
    o = ord(ch)
    return (
        0x3040 <= o <= 0x30FF
        or 0x31F0 <= o <= 0x31FF
        or 0x4E00 <= o <= 0x9FFF
        or 0x3400 <= o <= 0x4DBF
    )


def is_hangul_syllable(ch: str) -> bool:
    """A precomposed Hangul syllable (U+AC00–U+D7A3): what KO glyph routing
    splits a token into."""
    return 0xAC00 <= ord(ch) <= 0xD7A3


def is_hangul_char(ch: str) -> bool:
    o = ord(ch)
    return 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F


@dataclass(frozen=True)
class Route:
    """Which characters leave the T5 spiece path for the Qwen-side ext rows.

    ``ranges`` are inclusive codepoint intervals (the legacy CJK blocks);
    ``chars`` is an explicit set (the symbol tail, chosen at build time as
    "T5 emits ``<unk>`` for it"). Serialised into the pack json so the
    ComfyUI node and the trainer segment a prompt identically without a code
    release per rule change; a pack that carries no ``route`` gets
    :meth:`default`, which is exactly :func:`is_cjk_char`.
    """

    ranges: tuple[tuple[int, int], ...] = _CJK_RANGES
    chars: frozenset[str] = frozenset()
    # Delimiter pairs whose *content* routes to the isotropic block (only
    # meaningful when the pack also carries ``iso``; see ``quote_spans``).
    quotes: tuple[tuple[str, str], ...] = ()

    def __call__(self, ch: str) -> bool:
        if ch in self.chars:
            return True
        o = ord(ch)
        return any(lo <= o <= hi for lo, hi in self.ranges)

    def any(self, text: str) -> bool:
        return any(self(c) for c in text)

    @classmethod
    def default(cls) -> "Route":
        return cls()

    @classmethod
    def from_mapping(cls, mapping: dict | None) -> "Route":
        spec = (mapping or {}).get("route")
        if not spec:
            return cls.default()
        ranges = tuple((int(lo), int(hi)) for lo, hi in spec.get("ranges", _CJK_RANGES))
        quotes = tuple((str(o), str(c)) for o, c in spec.get("quotes", ()))
        return cls(ranges=ranges, chars=frozenset(spec.get("chars", "")), quotes=quotes)

    def to_json(self) -> dict:
        out = {
            "ranges": [list(r) for r in self.ranges],
            "chars": "".join(sorted(self.chars)),
        }
        if self.quotes:
            out["quotes"] = [list(q) for q in self.quotes]
        return out

    def quote_spans(self, text: str) -> list[tuple[int, int]]:
        """``[start, end)`` of the *content* of every closed quote pair.

        One non-greedy regex over the whole caption, alternation over the
        pack's pairs, no nesting: an opener without its closer matches
        nothing (so a stray ``"`` never swallows the rest of the prompt),
        and pairs are consumed left to right. Delimiters fall outside the
        returned spans.
        """
        if not self.quotes:
            return []
        pat = "|".join(
            f"{re.escape(o)}([^{re.escape(o)}{re.escape(c)}]*?){re.escape(c)}"
            for o, c in self.quotes
        )
        spans: list[tuple[int, int]] = []
        for m in re.finditer(pat, text):
            g = next(i for i in range(1, len(m.groups()) + 1) if m.group(i) is not None)
            if m.end(g) > m.start(g):
                spans.append((m.start(g), m.end(g)))
        return spans


# The quote pairs the span rule recognises:
# CJK corner brackets (both weights) and the ASCII double quote new caption
# builders emit. Script-neutral by design.
DEFAULT_QUOTES: tuple[tuple[str, str], ...] = (("「", "」"), ("『", "』"), ('"', '"'))


@dataclass(frozen=True)
class Dots:
    """Encode-time dot runs (``mapping["dots"]``): a maximal run of ``run``
    chars is rewritten by its dot count (``count``, 1 per char otherwise) —
    one dot: ``lone`` (``・`` → ``.``; a char it lacks stays); under
    ``long_at``: ``to`` (``…``); else ``long`` (``……``). A run made only of
    ``anchored`` chars (``.`` / ``…``) rewrites only where it touches a routed
    char (``はぁ...`` → ``はぁ…``); elsewhere it is spelled through ``plain``
    (``…`` → ``...``, what T5 reads it as), so an EN prompt never routes for it.
    """

    run: str
    count: dict
    lone: dict
    anchored: str
    plain: dict
    to: str = "…"
    long: str = "……"
    long_at: int = 4

    @classmethod
    def from_mapping(cls, mapping: dict | None) -> "Dots | None":
        spec = (mapping or {}).get("dots")
        if not spec:
            return None
        return cls(
            run=spec["run"],
            count={k: int(v) for k, v in spec.get("count", {}).items()},
            lone=dict(spec.get("lone", {})),
            anchored=spec.get("anchored", ""),
            plain=dict(spec.get("plain", {})),
            to=spec.get("to", "…"),
            long=spec.get("long", "……"),
            long_at=int(spec.get("long_at", 4)),
        )

    def apply(self, text: str, route: "Route") -> tuple[str, list[tuple[int, int]]]:
        """``(text', src)``: the rewritten text and, per char of it, the
        ``[start, end)`` of ``text`` it came from (a rewritten run's chars all
        span the whole run)."""
        out: list[str] = []
        src: list[tuple[int, int]] = []
        at = 0
        for m in re.finditer(f"[{re.escape(self.run)}]+", text):
            a, b = m.span()
            run = m.group()
            out.append(text[at:a])
            src.extend((i, i + 1) for i in range(at, a))
            touches = (a > 0 and route(text[a - 1])) or (
                b < len(text) and route(text[b])
            )
            if not touches and all(c in self.anchored for c in run):
                rep = "".join(self.plain.get(c, c) for c in run)
            else:
                n = sum(self.count.get(c, 1) for c in run)
                if n == 1:
                    rep = self.lone.get(run, run)
                else:
                    rep = self.to if n < self.long_at else self.long
            out.append(rep)
            src.extend((a, b) for _ in rep)
            at = b
        out.append(text[at:])
        src.extend((i, i + 1) for i in range(at, len(text)))
        return "".join(out), src


# ---------------------------------------------------------------------------
# Isotropic block — content-free rows regenerated from a seed
# ---------------------------------------------------------------------------

ISO_RECIPE = "gauss_rows_v1"


def iso_block(
    seed: int, n_rows: int, dim: int, norm: float, chunk: int = 4096
) -> torch.Tensor:
    """``(n_rows, dim)`` float32 rows, i.i.d. Gaussian directions at ``norm``.

    Reproducible across machines, so the pack json only needs
    ``(seed, n_rows, dim, norm)``: NumPy's legacy ``RandomState`` stream (stable
    under NEP 19, unlike ``Generator`` / torch RNGs), drawn in float64
    row-major so chunking never changes the values, normalised in float64 and
    cast once, with no BLAS, threads or device.
    """
    import numpy as np

    rs = np.random.RandomState(int(seed))
    out = torch.empty(int(n_rows), int(dim), dtype=torch.float32)
    done = 0
    while done < n_rows:
        n = min(chunk, n_rows - done)
        z = rs.standard_normal((n, int(dim)))  # float64, sequential stream
        z *= float(norm) / np.sqrt((z * z).sum(axis=1, keepdims=True))
        out[done : done + n] = torch.from_numpy(z.astype(np.float32))
        done += n
    return out


@dataclass(frozen=True)
class IsoSpec:
    """The ``mapping["iso"]`` record: how to regenerate the isotropic block
    and where it sits in the table (``rows = [start, end)``)."""

    seed: int
    n_rows: int
    dim: int
    norm: float
    start: int
    recipe: str = ISO_RECIPE

    @property
    def end(self) -> int:
        return self.start + self.n_rows

    @classmethod
    def from_mapping(cls, mapping: dict | None) -> "IsoSpec | None":
        spec = (mapping or {}).get("iso")
        if not spec:
            return None
        start, end = spec["rows"]
        return cls(
            seed=int(spec["seed"]),
            n_rows=int(end) - int(start),
            dim=int(spec["dim"]),
            norm=float(spec["norm"]),
            start=int(start),
            recipe=str(spec.get("recipe", ISO_RECIPE)),
        )

    def to_json(self) -> dict:
        return {
            "recipe": self.recipe,
            "seed": self.seed,
            "dim": self.dim,
            "norm": self.norm,
            "rows": [self.start, self.end],
        }

    def build(self) -> torch.Tensor:
        if self.recipe != ISO_RECIPE:
            raise ValueError(f"unknown iso recipe {self.recipe!r} (have {ISO_RECIPE})")
        return iso_block(self.seed, self.n_rows, self.dim, self.norm)


def materialize_iso(table: torch.Tensor, mapping: dict) -> torch.Tensor:
    """Append the isotropic block when the pack shipped without its rows.

    A pack may carry only the ``iso`` record (seed-only, ~0 bytes) or the
    rows themselves; either way the table handed to the model is the same.
    Raises when the table is neither ``[0, start)`` nor ``[0, end)`` rows —
    the json is from a different pack.
    """
    spec = IsoSpec.from_mapping(mapping)
    if spec is None:
        return table
    if table.shape[0] == spec.end:
        return table
    if table.shape[0] != spec.start:
        raise ValueError(
            f"vocab pack mismatch: iso block starts at row {spec.start} but the "
            f"table has {table.shape[0]} rows"
        )
    return torch.cat([table, spec.build().to(table.dtype)])


def materialize(table: torch.Tensor, mapping: dict) -> torch.Tensor:
    """Every regenerated block (``iso``). A pack carrying a line block
    (``mapping["line"]``, a removed mode) is refused."""
    if mapping.get("line"):
        raise ValueError(
            "vocab pack carries a line block (mapping['line']) — line mode was "
            "removed 2026-09-28; rebake the pack from its rows"
        )
    return materialize_iso(table, mapping)


# Mapping keys that describe the *rows and routing* — what a LoRA trained
# through the pack is coupled to. Provenance (``training`` / ``stats``) is
# excluded so a re-annotated json keeps its digest.
_DIGEST_KEYS = (
    "qwen",
    "char",
    "sym",
    "sym_char",
    "word",
    "word_sub",
    "route",
    "iso",
    "glyph_route",
    "glyph_route_ko",
    "fold",
    "dots",
    "join_t5",
    "space_t5",
)


def pack_digest(table: torch.Tensor, mapping: dict) -> str:
    """sha256 over the (materialised, float32) table bytes + the id/route maps.

    Stamped on TE caches and merged checkpoints; the ComfyUI node computes it
    the same way.
    """
    table = materialize(table, mapping)
    h = hashlib.sha256()
    h.update(table.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
    sub = {k: mapping[k] for k in _DIGEST_KEYS if mapping.get(k)}
    h.update(json.dumps(sub, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


# Candidate blocks scanned by ``symbol_route_chars`` — ASCII/Latin-1 symbols,
# general punctuation through dingbats, enclosed/compat CJK, variation
# selectors, emoji. Letters in these blocks that T5 *can* spell are filtered
# out by the ``<unk>`` test, so only genuine spiece gaps get routed.
SYMBOL_CANDIDATE_RANGES = (
    (0x0021, 0x007E),  # ASCII printable (^ < > ~ \ ` { } | …)
    (0x00A1, 0x00BF),  # Latin-1 punctuation & symbols (¡ · ¿ …)
    (0x00D7, 0x00D7),  # ×
    (0x00F7, 0x00F7),  # ÷
    # Kaomoji alphabet — (˘ω˘) ٩(◕‿◕｡)۶ (꒳) ˗ˏˋ ˎˊ˗ — spelled with IPA /
    # spacing modifiers, combining marks, Greek, Arabic and Yi radicals; the
    # <unk> test keeps only what T5 cannot spell.
    (0x0250, 0x036F),  # IPA extensions, spacing modifier letters, combining marks
    (0x0370, 0x03FF),  # Greek (ω ρ δ …)
    (0x0600, 0x06FF),  # Arabic (٩ ۶ و …)
    (0x1D00, 0x1DBF),  # phonetic extensions (ᵕ ᴗ …)
    (0x2000, 0x2BFF),  # general punct, arrows, math, shapes, misc symbols, dingbats
    (0x2E00, 0x2E7F),  # supplemental punctuation
    (0x3200, 0x33FF),  # enclosed CJK letters/months, CJK compatibility (㊙ ㎝ …)
    (0xA490, 0xA4CF),  # Yi radicals (꒳)
    (0xFE00, 0xFE0F),  # variation selectors (emoji presentation U+FE0F)
    (0x1F000, 0x1FAFF),  # emoji & pictographs
)


def symbol_route_chars(t5_tok, qwen_tok, candidates=SYMBOL_CANDIDATE_RANGES) -> str:
    """Chars T5 spiece cannot encode (emits ``<unk>``) but Qwen round-trips.

    Deterministic given the two tokenizers, so the result is written into the
    pack json once (``route.chars``) and never recomputed at load time. Chars
    already inside the legacy CJK ranges are excluded (they route anyway).
    """
    base = Route.default()
    out: list[str] = []
    for lo, hi in candidates:
        for o in range(lo, hi + 1):
            ch = chr(o)
            if base(ch) or ch.isspace():
                continue
            t5_ids = t5_tok(ch, add_special_tokens=False)["input_ids"]
            if T5_UNK_ID not in t5_ids:
                continue
            q_ids = qwen_tok(ch, add_special_tokens=False)["input_ids"]
            if not q_ids or qwen_tok.decode(q_ids) != ch:
                continue
            out.append(ch)
    return "".join(out)


def segment_runs(text: str, route: "Route | None" = None) -> list[tuple[str, str]]:
    """Split text into ("t5"|"cjk", span) runs.

    ``route`` decides which chars leave the spiece path (default: the legacy
    CJK ranges). The "cjk" kind name is kept for every routed run — symbol
    runs included — because the row lookup downstream is the same.

    Whitespace immediately preceding a routed run is folded into it (Qwen's
    byte-BPE handles leading spaces natively; T5 spiece would just emit a
    bare ``▁``).
    """
    route = route or is_cjk_char
    runs: list[tuple[str, str]] = []
    buf, kind = [], None
    for ch in text:
        k = "cjk" if route(ch) else "t5"
        if k != kind and buf:
            runs.append((kind, "".join(buf)))
            buf = []
        buf.append(ch)
        kind = k
    if buf:
        runs.append((kind, "".join(buf)))

    merged: list[tuple[str, str]] = []
    for kind, span in runs:
        if (
            kind == "cjk"
            and merged
            and merged[-1][0] == "t5"
            and merged[-1][1].isspace()
        ):
            span = merged.pop()[1] + span
        if merged and merged[-1][0] == kind:
            span = merged.pop()[1] + span
        merged.append((kind, span))
    return merged


def collect_clean_qwen_tokens(qwen_tok, chars: str | None = None) -> dict[int, str]:
    """Qwen token ids whose decoded surface is pure CJK (spaces allowed).

    With ``chars`` given, the surface must instead be made only of those
    chars (plus spaces) — the symbol block. The two calls partition the
    vocab: a token mixing CJK and symbol chars lands in neither and resolves
    per-char through the fragment path at encode time.
    """
    n = qwen_tok.vocab_size
    surfaces = qwen_tok.batch_decode([[i] for i in range(n)])
    if chars is None:
        ok = is_cjk_char
    else:
        allowed = frozenset(chars)
        ok = allowed.__contains__
    clean = {}
    for i, s in enumerate(surfaces):
        core = s.strip()
        if core and "�" not in s and all(ok(c) or c == " " for c in s):
            clean[i] = s
    return clean


def build_anchor_pairs(t5_tok, qwen_tok) -> tuple[list[int], list[int]]:
    """(t5_ids, qwen_ids) of tokens with identical decoded surfaces."""
    qwen_surface_to_id: dict[str, int] = {}
    n = qwen_tok.vocab_size
    for i, s in enumerate(qwen_tok.batch_decode([[i] for i in range(n)])):
        if s and "�" not in s:
            qwen_surface_to_id.setdefault(s, i)

    t5_ids, qwen_ids = [], []
    for piece, tid in t5_tok.get_vocab().items():
        if tid >= T5_TABLE_SIZE or piece.startswith("<"):
            continue
        surface = piece.replace("▁", " ")
        qid = qwen_surface_to_id.get(surface)
        if qid is not None:
            t5_ids.append(tid)
            qwen_ids.append(qid)
    return t5_ids, qwen_ids


MAP_METHODS = ("ridge", "procrustes-mix")


def fit_anchor_map(
    qwen_embed: torch.Tensor,
    t5_embed: torch.Tensor,
    t5_ids: list[int],
    qwen_ids: list[int],
    ridge: float = 1e-2,
    holdout: int = 1000,
    method: str = "ridge",
    mix: float = 0.6,
) -> tuple[torch.Tensor, float]:
    """Anchor map W (d_qwen × d_t5) with a held-out cosine sanity.

    ``method="ridge"``: plain ridge least squares. Ridge shrinks toward the
    directions the anchors share, so the mapped ext keys collapse onto a thin
    subspace.

    ``method="procrustes-mix"``: ridge plus ``mix`` × the scaled orthogonal
    Procrustes rotation fitted on the same anchors (centered fit, applied as a
    plain linear map). The rotation carries the Qwen spectrum through, so the
    ext keys stay spread for a small held-out cost (cos 0.75 → 0.70 at the
    measured ``mix=0.6``).

    Returns (W, mean held-out cosine of ``qwen_embed @ W`` vs the true T5 row).
    """
    if method not in MAP_METHODS:
        raise ValueError(f"unknown anchor-map method {method!r} (want {MAP_METHODS})")
    A = qwen_embed[qwen_ids].float()
    B = t5_embed[t5_ids].float()
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(t5_ids), generator=g)
    hold, train = perm[:holdout], perm[holdout:]
    At, Bt = A[train], B[train]
    d = At.shape[1]
    lam = ridge * At.pow(2).mean() * len(train)
    W = torch.linalg.solve(At.T @ At + lam * torch.eye(d), At.T @ Bt)
    if method == "procrustes-mix":
        ma, mb = At.mean(0), Bt.mean(0)
        U, _, Vt = torch.linalg.svd((At - ma).T @ (Bt - mb))
        R = U @ Vt
        scale = float((Bt - mb).norm() / ((At - ma) @ R).norm())
        W = W + mix * (R * scale)
    cos = torch.nn.functional.cosine_similarity(A[hold] @ W, B[hold], dim=-1)
    return W, float(cos.mean())


def char_row_surfaces(
    qwen_tok, clean: dict[int, str], chars: str | None = None
) -> dict[str, list[int]]:
    """Chars that get a supplementary row → their Qwen byte-fragment ids.

    Every standard-range char that is not itself a clean single Qwen token
    and round-trips through the tokenizer. Shared by the table builder and
    the contextual-init path (``build_ext.py --char-init contextual``), so
    both see the identical char inventory and row order. ``chars`` swaps the
    legacy CJK ranges for an explicit inventory (the symbol block).
    """
    single_clean = {s: qid for qid, s in clean.items() if len(s) == 1}
    char_ids: dict[str, list[int]] = {}
    inventory = (
        (chr(o) for lo, hi in _CJK_RANGES for o in range(lo, hi + 1))
        if chars is None
        else iter(chars)
    )
    for ch in inventory:
        if ch in single_clean:
            continue
        ids = qwen_tok(ch, add_special_tokens=False)["input_ids"]
        if not ids or qwen_tok.decode(ids) != ch:
            continue
        char_ids[ch] = ids
    return char_ids


def build_ext_table(
    qwen_tok,
    qwen_embed: torch.Tensor,
    W: torch.Tensor,
    clean: dict[int, str],
    char_init: dict[str, torch.Tensor] | None = None,
    *,
    symbols: str | None = None,
    sym_clean: dict[int, str] | None = None,
) -> tuple[torch.Tensor, dict]:
    """Extended rows + id mapping.

    Rows = every clean Qwen CJK token, plus per-character supplementary rows
    for standard-range chars whose Qwen tokenization is byte-fragments only
    (init = mapped mean of fragment embeddings; chars sharing a fragment-id
    multiset with another char get a position-weighted mean so permuted byte
    orders cannot land on identical rows).

    ``char_init``: optional per-char vectors *already in T5 space* that
    replace the fragment-mean init for the chars they cover (the fragment mean
    is near-degenerate because the lead byte is shared by thousands of chars).
    The id mapping is identical either way.

    ``symbols`` (the string :func:`symbol_route_chars` returns) + ``sym_clean``
    (``collect_clean_qwen_tokens(qwen_tok, chars=symbols)``) append the symbol
    block **after** the two CJK blocks: symbol tokens sorted by Qwen id, then
    per-char rows for symbol chars that are byte-fragments. Row ids of the
    CJK blocks are untouched, so a table built with symbols is a strict
    superset of one built without.
    """
    qwen_map: dict[int, int] = {}
    vecs: list[torch.Tensor] = []
    for qid in sorted(clean):
        qwen_map[qid] = len(vecs)
        vecs.append(qwen_embed[qid].float() @ W)

    def _char_rows(char_ids: dict[str, list[int]]) -> tuple[dict[str, int], int]:
        by_multiset: dict[tuple[int, ...], int] = {}
        for ids in char_ids.values():
            key = tuple(sorted(ids))
            by_multiset[key] = by_multiset.get(key, 0) + 1
        cmap: dict[str, int] = {}
        n_ctx = 0
        for ch, ids in char_ids.items():
            if char_init is not None and ch in char_init:
                cmap[ch] = len(vecs)
                vecs.append(char_init[ch].float().reshape(-1))
                n_ctx += 1
                continue
            emb = qwen_embed[ids].float()
            if by_multiset[tuple(sorted(ids))] > 1:
                # Same byte multiset as another char — order is the only
                # distinguishing signal, so pool with position weights 1..n.
                w = torch.arange(1, len(ids) + 1, dtype=torch.float32)
                pooled = (emb * w.unsqueeze(1)).sum(dim=0) / w.sum()
            else:
                pooled = emb.mean(dim=0)
            cmap[ch] = len(vecs)
            vecs.append(pooled @ W)
        return cmap, n_ctx

    char_map, n_contextual = _char_rows(char_row_surfaces(qwen_tok, clean))
    n_cjk = len(vecs)

    sym_map: dict[int, int] = {}
    sym_char_map: dict[str, int] = {}
    route = Route.default()
    if symbols:
        sym_clean = sym_clean or {}
        for qid in sorted(sym_clean):
            sym_map[qid] = len(vecs)
            vecs.append(qwen_embed[qid].float() @ W)
        sym_char_map, n_sym_ctx = _char_rows(
            char_row_surfaces(qwen_tok, sym_clean, chars=symbols)
        )
        n_contextual += n_sym_ctx
        route = Route(chars=frozenset(symbols))

    table = torch.stack(vecs) if vecs else torch.zeros(0, W.shape[1])
    mapping = {
        "qwen": {str(k): v for k, v in qwen_map.items()},
        "char": char_map,
        "rows": table.shape[0],
        "char_rows_contextual": n_contextual,
    }
    if symbols:
        mapping["sym"] = {str(k): v for k, v in sym_map.items()}
        mapping["sym_char"] = sym_char_map
        mapping["sym_rows"] = [n_cjk, table.shape[0]]
        mapping["route"] = route.to_json()
    return table, mapping


# The char ``join_t5`` tokenizes a T5 span behind: T5 has no piece for it.
_JOIN_LEAD = "あ"


@dataclass
class HybridT5Encoder:
    """T5-side encoder: old spiece for covered text, extended rows for CJK.

    Non-CJK spans tokenize as before (pure-English prompts are
    unchanged). CJK spans tokenize with the Qwen tokenizer: clean tokens map to
    ``T5_TABLE_SIZE + row``; byte-fragment runs are regrouped into characters
    and looked up per-char (unknown chars degrade to the old ``<unk>``).
    """

    t5_tok: object
    qwen_tok: object
    qwen_map: dict[int, int]
    char_map: dict[str, int]
    word_map: dict[str, int] | None = None
    # Which chars leave the spiece path. ``None`` = the legacy CJK ranges.
    route: Route | None = None
    # surface → base-vocab t5 id sequence (the C fallback: substitute a known
    # CJK surface with the EN tag's stock spiece tokens at encode time — the
    # pretrained rows carry the identity no minted row learns; zero training).
    word_sub: dict[str, list[int]] | None = None
    # Row offset of the isotropic block (``mapping["iso"]["rows"][0]``).
    # With ``route.quotes`` set, routed spans inside a quote pair land on
    # ``T5_TABLE_SIZE + iso_offset + row`` instead of the trained row.
    iso_offset: int | None = None
    # Per-glyph routing: Qwen id of a JA (or, with ``glyph_route_ko``, a
    # Hangul) token → its glyphs' single rows (a glyph's row: the token that
    # is exactly it, else its char row).
    # Tokens absent keep their own row; ``None`` when off.
    glyph_split: dict[int, list[int]] | None = None
    # Encode fold (``mapping["fold"]``) as a ``str.translate`` table; ``None``
    # when the pack has none.
    fold: dict[int, str] | None = None
    # Dot runs (``mapping["dots"]``), applied after the fold; ``None`` when
    # the pack has none.
    dots: Dots | None = None
    # ``mapping["join_t5"]``: a T5 span right after a routed run is tokenized
    # without SentencePiece's leading ``▁`` (:meth:`_encode_t5_joined`).
    join_t5: bool = False
    # ``mapping["space_t5"]``: whitespace between two routed chars is T5's
    # ``▁`` among the ids (:meth:`_encode_cjk_spaced`).
    space_t5: bool = False

    @classmethod
    def from_mapping(
        cls,
        t5_tok,
        qwen_tok,
        mapping: dict,
        glyph_route: bool | None = None,
        glyph_route_ko: bool | None = None,
    ) -> "HybridT5Encoder":
        """``glyph_route`` / ``glyph_route_ko``: per-glyph routing of JA /
        Hangul tokens; ``None`` = the pack's ``mapping`` key of that name
        (off when absent)."""
        qwen_map = {int(k): v for k, v in mapping["qwen"].items()}
        # The symbol block (if the pack has one) is a plain extension of the
        # same two lookups — kept separate in the json only so the CJK row
        # ids stay contiguous for everything that indexes them.
        qwen_map.update({int(k): v for k, v in (mapping.get("sym") or {}).items()})
        # Chars that are clean single tokens were excluded from char_map (no
        # separate row needed) — but they can still arrive as byte-fragments
        # mid-word, so the char lookup must cover them via their token row.
        char_map = dict(mapping["char"])
        char_map.update(mapping.get("sym_char") or {})
        ids = sorted(qwen_map)
        surf = dict(zip(ids, qwen_tok.batch_decode([[i] for i in ids])))
        for qid, s in surf.items():
            core = s.strip()
            if len(core) == 1:
                char_map.setdefault(core, qwen_map[qid])
        if glyph_route is None:
            glyph_route = bool(mapping.get("glyph_route"))
        if glyph_route_ko is None:
            glyph_route_ko = bool(mapping.get("glyph_route_ko"))
        glyph_split = None
        if glyph_route or glyph_route_ko:
            # A glyph's single row is the token that is exactly it (not the
            # space-prefixed `` の``, which char_map may hold), else its char row.
            glyph = {
                **char_map,
                **{s: qwen_map[q] for q, s in surf.items() if len(s) == 1},
            }
            glyph_split = {}
            for qid, s in surf.items():
                core = "".join(s.split())
                rows = [glyph.get(c) for c in core]
                split = (glyph_route and any(is_ja_glyph(c) for c in core)) or (
                    glyph_route_ko and any(is_hangul_syllable(c) for c in core)
                )
                if split and None not in rows:
                    if rows != [qwen_map[qid]]:
                        glyph_split[qid] = rows
        fold = mapping.get("fold") or None
        if fold:
            bad = {k: v for k, v in fold.items() if len(k) != 1 or len(v) != 1}
            assert not bad, f"pack fold maps one char to one char: {bad}"
            fold = str.maketrans(fold)
        return cls(
            t5_tok=t5_tok,
            qwen_tok=qwen_tok,
            qwen_map=qwen_map,
            char_map=char_map,
            word_map=mapping.get("word") or None,
            word_sub=mapping.get("word_sub") or None,
            route=Route.from_mapping(mapping),
            iso_offset=(iso.start if (iso := IsoSpec.from_mapping(mapping)) else None),
            glyph_split=glyph_split,
            fold=fold,
            dots=Dots.from_mapping(mapping),
            join_t5=bool(mapping.get("join_t5")),
            space_t5=bool(mapping.get("space_t5")),
        )

    def folded(self, text: str) -> str:
        """``text`` under the pack's encode fold (unchanged without one)."""
        return text.translate(self.fold) if self.fold else text

    def normalized(self, text: str) -> tuple[str, list[tuple[int, int]] | None]:
        """``text`` folded, then its dot runs rewritten; the second item maps
        each char of the result to its ``[start, end)`` in ``text`` (``None``
        without ``dots``: the fold is char for char)."""
        text = self.folded(text)
        if self.dots is None:
            return text, None
        return self.dots.apply(text, self.route or Route.default())

    @property
    def quote_routing(self) -> bool:
        """Both halves of the partition present: a quote rule and a block."""
        return bool(self.iso_offset is not None and self.route and self.route.quotes)

    def routes(self, text: str) -> bool:
        """Does any char of ``text`` (normalized) leave the spiece path under this pack?"""
        return (self.route or Route.default()).any(self.normalized(text)[0])

    def _encode_cjk(
        self, span: str, offset: int = 0
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """(ids, char offsets into ``span``) for one CJK run.

        ``offset`` shifts every ext row id (never ``<unk>``) — the isotropic
        block is a row-for-row mirror of the trained blocks, so quoted
        content uses the same lookups at ``iso_offset``.
        """
        base = T5_TABLE_SIZE + int(offset)
        out: list[int] = []
        offs: list[tuple[int, int]] = []
        frag: list[int] = []
        frag_off: list[tuple[int, int]] = []

        def flush_frag():
            if not frag:
                return
            decoded = self.qwen_tok.decode(frag)
            # A byte-fragment group resolves to characters jointly, so every
            # character it yields inherits the whole group's span.
            group = (frag_off[0][0], frag_off[-1][1])
            for ch in decoded:
                if ch in self.char_map:
                    out.append(base + self.char_map[ch])
                elif not ch.isspace():
                    out.append(T5_UNK_ID)
                else:
                    continue
                offs.append(group)
            frag.clear()
            frag_off.clear()

        enc = self.qwen_tok(span, add_special_tokens=False, return_offsets_mapping=True)
        for qid, off in zip(enc["input_ids"], enc["offset_mapping"]):
            off = (int(off[0]), int(off[1]))
            if qid in self.qwen_map:
                # A clean token can never complete a byte sequence — any
                # pending fragments are unresolvable, degrade them now.
                flush_frag()
                for r in (self.glyph_split or {}).get(qid) or [self.qwen_map[qid]]:
                    out.append(base + r)
                    offs.append(off)
                continue
            frag.append(qid)
            frag_off.append(off)
            if "�" not in self.qwen_tok.decode(frag):
                flush_frag()
        flush_frag()
        return out, offs

    def _encode_cjk_words(self, span: str) -> tuple[list[int], list[tuple[int, int]]]:
        """``_encode_cjk`` with a greedy longest-match pass over ``word_map``.

        Minted word rows (``mapping["word"]``) take one slot for a surface the
        base vocab would spell out char-by-char; everything between matches
        goes through the ordinary Qwen path unchanged.

        Eojeol boundary guard (hangul only; JA has no spaces to anchor on): a
        hangul surface may only match where an eojeol starts, so a prefix match
        still fires on 레이무가 but not mid-word (…아레이무…).
        """
        surfaces: set[str] = set(self.word_map or ()) | set(self.word_sub or ())
        if not surfaces:
            return self._encode_cjk(span)
        lengths = sorted({len(w) for w in surfaces}, reverse=True)
        out: list[int] = []
        offs: list[tuple[int, int]] = []
        i, rest_start = 0, 0

        def flush_rest(end: int):
            if end > rest_start:
                r_ids, r_offs = self._encode_cjk(span[rest_start:end])
                out.extend(r_ids)
                offs.extend((rest_start + a, rest_start + b) for a, b in r_offs)

        while i < len(span):
            if is_hangul_char(span[i]) and i > 0 and is_hangul_char(span[i - 1]):
                i += 1
                continue
            hit = next(
                (
                    span[i : i + n]
                    for n in lengths
                    if i + n <= len(span) and span[i : i + n] in surfaces
                ),
                None,
            )
            if hit is None:
                i += 1
                continue
            flush_rest(i)
            group = (i, i + len(hit))
            if self.word_sub and hit in self.word_sub:
                # C fallback wins over a minted row for the same surface: the
                # substituted stock tokens carry pretrained identity.
                sub = self.word_sub[hit]
                out.extend(int(t) for t in sub)
                offs.extend(group for _ in sub)
            else:
                out.append(T5_TABLE_SIZE + self.word_map[hit])
                offs.append(group)
            i += len(hit)
            rest_start = i
        flush_rest(len(span))
        return out, offs

    def encode_aligned(
        self, text: str, max_length: int = 512
    ) -> tuple[list[int], list[int], list[tuple[int, int]]]:
        """``encode`` plus per-token ``(start, end)`` char offsets into ``text``
        (for span-level supervision). Offsets cover the real tokens only: the
        trailing EOS gets a zero-width span at ``len(text)`` and padding gets
        none. Under ``dots`` the offsets still index the typed ``text`` (a
        rewritten run's tokens span the whole run).
        """
        typed_len = len(text)
        text, src = self.normalized(text)
        ids: list[int] = []
        offs: list[tuple[int, int]] = []
        base = 0
        quotes = self.quote_spans(text)
        after_routed = False
        for kind, span in segment_runs(text, self.route):
            if kind == "cjk" and self.space_t5:
                s_ids, s_offs = self._encode_cjk_spaced(span, base, quotes)
            elif kind == "cjk":
                s_ids, s_offs = self.encode_cjk_run(span, base, quotes)
            elif self.join_t5 and after_routed and not span[0].isspace():
                s_ids, s_offs = self._encode_t5_joined(span)
            else:
                s_ids, s_offs = self._encode_t5(span)
            ids.extend(s_ids)
            offs.extend((base + a, base + b) for a, b in s_offs)
            base += len(span)
            after_routed = kind == "cjk"

        if src is not None:
            offs = [
                (src[a][0], src[b - 1][1])
                if b > a
                else ((src[a][0],) * 2 if a < len(src) else (typed_len,) * 2)
                for a, b in offs
            ]
        keep = max_length - 1
        ids, offs = ids[:keep], offs[:keep]
        ids.append(T5_EOS_ID)
        offs.append((typed_len, typed_len))
        mask = [1] * len(ids)
        pad = max_length - len(ids)
        return ids + [T5_PAD_ID] * pad, mask + [0] * pad, offs

    def _encode_t5(self, span: str) -> tuple[list[int], list[tuple[int, int]]]:
        """(ids, char offsets into ``span``) for one T5 span, tokenized alone."""
        enc = self.t5_tok(span, add_special_tokens=False, return_offsets_mapping=True)
        return list(enc["input_ids"]), [
            (int(a), int(b)) for a, b in enc["offset_mapping"]
        ]

    def _encode_t5_joined(self, span: str) -> tuple[list[int], list[tuple[int, int]]]:
        """:meth:`_encode_t5` as a continuation, without the leading ``▁``.

        The span is tokenized behind a lead char T5 cannot spell (``<unk>``,
        which merges with no known piece), and the tokens of the lead are
        dropped. When the span's first char joins that ``<unk>`` (T5 cannot
        spell it either), the span is tokenized alone.
        """
        enc = self.t5_tok(
            _JOIN_LEAD + span, add_special_tokens=False, return_offsets_mapping=True
        )
        n = len(_JOIN_LEAD)
        offs = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
        if any(a < n < b for a, b in offs):
            return self._encode_t5(span)
        keep = [
            (i, (a - n, b - n)) for i, (a, b) in zip(enc["input_ids"], offs) if a >= n
        ]
        return [i for i, _ in keep], [o for _, o in keep]

    def _encode_cjk_spaced(
        self, span: str, start: int, quotes: list[tuple[int, int]]
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """:meth:`encode_cjk_run` with T5's ``▁`` for each run of whitespace
        between two routed chars of the run.

        The run is cut at those spaces and each piece encoded alone, so a
        piece opens on its glyph and not on a space-prefixed Qwen token. The
        whitespace that opens the run (folded in by ``segment_runs``), a space
        beside a Hangul char and whitespace the pack routes are left to
        ``encode_cjk_run`` as before.
        """
        route = self.route or is_cjk_char

        def blank(ch: str) -> bool:
            return ch.isspace() and not route(ch)

        n = len(span)
        i = 0
        while i < n and blank(span[i]):
            i += 1
        cuts: list[tuple[int, int]] = []
        while i < n:
            if not blank(span[i]):
                i += 1
                continue
            j = i
            while j < n and blank(span[j]):
                j += 1
            if j < n and not (is_hangul_char(span[i - 1]) or is_hangul_char(span[j])):
                cuts.append((i, j))
            i = j
        if not cuts:
            return self.encode_cjk_run(span, start, quotes)
        ids: list[int] = []
        offs: list[tuple[int, int]] = []
        at = 0
        for a, b in cuts + [(n, n)]:
            p_ids, p_offs = self.encode_cjk_run(span[at:a], start + at, quotes)
            ids.extend(p_ids)
            offs.extend((at + x, at + y) for x, y in p_offs)
            if a < n:
                ids.append(T5_SPACE_ID)
                offs.append((a, b))
            at = b
        return ids, offs

    def quote_spans(self, text: str) -> list[tuple[int, int]]:
        """Quote-content intervals of ``text`` under this pack (``[]`` unless
        both halves of the partition — rule and block — are present)."""
        return self.route.quote_spans(text) if self.quote_routing else []

    @staticmethod
    def _cut_run(
        span: str, start: int, quotes: list[tuple[int, int]]
    ) -> list[tuple[str, bool, int]]:
        """Cut one routed run ``text[start:start+len(span)]`` at the quote
        boundaries → ``(piece, inside_quote, offset_in_span)``."""
        end = start + len(span)
        pieces: list[tuple[str, bool, int]] = []
        pos = start
        for a, b in quotes:
            a, b = max(a, start), min(b, end)
            if b <= a:
                continue
            if a > pos:
                pieces.append((span[pos - start : a - start], False, pos - start))
            pieces.append((span[a - start : b - start], True, a - start))
            pos = b
        if pos < end:
            pieces.append((span[pos - start :], False, pos - start))
        return pieces

    def encode_cjk_run(
        self, span: str, start: int, quotes: list[tuple[int, int]]
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """Ids + offsets (into ``span``) for one routed run of a text whose
        quote intervals are ``quotes`` (absolute; from :meth:`quote_spans`).

        The span rule: the regex ran once over the whole text *before*
        ``segment_runs``, so the spiece side is tokenised exactly as without
        the partition (EN is unchanged) and only routed runs are cut at
        the delimiters. Quoted pieces go to the isotropic mirror with no
        minted-word / C-fallback substitutions (those are trained content);
        unquoted pieces take the ordinary path.
        """
        if not quotes:
            return self._encode_cjk_words(span)
        ids: list[int] = []
        offs: list[tuple[int, int]] = []
        for piece, quoted, rel in self._cut_run(span, start, quotes):
            if quoted:
                p_ids, p_offs = self._encode_cjk(piece, self.iso_offset)
            else:
                p_ids, p_offs = self._encode_cjk_words(piece)
            ids.extend(p_ids)
            offs.extend((rel + a, rel + b) for a, b in p_offs)
        return ids, offs

    def encode(self, text: str, max_length: int = 512) -> tuple[list[int], list[int]]:
        """Return (ids, attention_mask), eos-terminated and padded to max_length."""
        ids, mask, _ = self.encode_aligned(text, max_length)
        return ids, mask


def load_ext_assets(prefix: Path) -> tuple[torch.Tensor, dict]:
    """Load (table, mapping) written by build_ext.py from a path prefix.

    A pack that ships its ``iso`` record without the rows gets the block
    regenerated here (:func:`materialize`), so every consumer sees the full
    table.
    """
    from safetensors.torch import load_file

    prefix = Path(prefix)
    table = load_file(str(prefix.with_suffix(".safetensors")))["ext_embed"]
    mapping = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    return materialize(table, mapping), mapping
