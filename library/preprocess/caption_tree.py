"""Text-only passes over the revised captions (``post_image_dataset/resized``).

The curation stages rewrite the captions there; these fill in what the trainer
needs around them. Torch-free, and none writes the hand-written master.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from anime_tools._walk import walk_images

_BY = "combine"
"""The hand :func:`combine_ocr` signs its writes with in ``{stem}.history.txt``."""


@dataclass(frozen=True)
class Captioned:
    """One resized image and the caption that speaks for it: the revised file,
    else the master (the workspace overlay's, else the source folder's)."""

    image: Path
    revised: Path
    path: Path | None

    @property
    def text(self) -> str:
        return self.path.read_text(encoding="utf-8").strip() if self.path else ""


def captioned(
    resized: Path,
    source: Path,
    *,
    overlay: Path | None = None,
    pattern: str | None = None,
) -> Iterator[Captioned]:
    for image in walk_images(resized, recursive=True, pattern=pattern):
        revised = image.with_suffix(".txt")
        rel = revised.relative_to(resized)
        ladder = [revised, *(r / rel for r in (overlay, source) if r is not None)]
        yield Captioned(image, revised, next((p for p in ladder if p.is_file()), None))


def has_uncaptioned(resized: Path, source: Path, **scope) -> bool:
    """Is there a resized image with no caption text, revised or master?"""
    return any(not c.text for c in captioned(resized, source, **scope))


def mirror_missing(resized: Path, source: Path, **scope) -> int:
    """Copy the master caption beside every resized image that has no revised
    one, so an encode of ``resized`` never reads such an image as uncaptioned."""
    copied = 0
    for c in captioned(resized, source, **scope):
        if c.path is None or c.path == c.revised:
            continue
        c.revised.write_text(c.text, encoding="utf-8")
        copied += 1
    return copied


def _text_clauses(caption: str) -> str:
    from anime_tools.captions.position_clauses import compose_caption, parse_caption

    return compose_caption((), parse_caption(caption).text_clauses)


def clause_is_ocr(c: Captioned, resized: Path, ocr_dir: Path) -> bool:
    """Did a combine write the caption's text clause? Its history says so, or the
    clause is what the image's sidecar still spells."""
    from anime_tools.captions.history import history_sidecar_path, read_history
    from anime_tools.captions.ocr_sidecar import (
        ocr_sidecar_path,
        read_ocr,
        with_ocr_clause,
    )

    if any(e.by == _BY for e in read_history(history_sidecar_path(c.revised))):
        return True
    clause = _text_clauses(c.text)
    sidecar = ocr_sidecar_path(ocr_dir / c.image.relative_to(resized))
    return bool(clause) and clause == with_ocr_clause("", read_ocr(sidecar))


def combine_ocr(
    captions: Iterable[Captioned],
    resized: Path,
    ocr_dir: Path,
    *,
    fresh: Collection[Path] = (),
    read: Collection[Path] = (),
    ours: Collection[Path] = (),
    full: bool = False,
    apply: bool = True,
    **floors: float,
) -> int:
    """Attach each image's OCR lines to its caption and every variant line, as
    trailing text clauses. Returns how many captions changed.

    A clause this pass wrote is replaced when the sidecar is newer than the
    caption, and removed when a new read (``read``) found no text. One somebody
    typed or edited is kept, and one somebody deleted stays away until the image
    is read again. ``full`` attaches the lines to every image, those included; the
    caption it replaces goes to ``{stem}.history.txt``. ``fresh`` images had no
    revised caption when the run began, so an old history says nothing about them;
    ``ours`` had an OCR clause before they were read again. An unchanged file is
    not written, which keeps its TE cache current.
    """
    from anime_tools.captions.history import push_history
    from anime_tools.captions.ocr_sidecar import (
        ocr_sidecar_path,
        read_ocr,
        with_ocr_clause,
    )
    from anime_tools.captions.variants import (
        read_variants_sidecar,
        variants_sidecar_path,
        write_variants_sidecar,
    )

    changed = 0
    for c in captions:
        if c.path != c.revised:
            continue
        old = c.text
        clause = _text_clauses(old)
        sidecar = ocr_sidecar_path(ocr_dir / c.image.relative_to(resized))
        written = c.image in ours or clause_is_ocr(c, resized, ocr_dir)
        if sidecar.is_file():
            newer = c.image in read or (
                sidecar.stat().st_mtime_ns > c.revised.stat().st_mtime_ns
            )
            if clause:
                due = written and newer
            else:
                due = newer or not written or c.image in fresh
            if not (due or full):
                continue
            lines = read_ocr(sidecar)
        elif clause and written and c.image in read:
            lines = []  # the text is gone from the image
        else:
            continue

        def attach(text: str) -> str:
            new = with_ocr_clause(text, lines, **floors)
            # Attaching nothing to a caption without text leaves it as written.
            return new if _text_clauses(text) or _text_clauses(new) else text

        new = attach(old)
        writes = new != old
        if writes and apply:
            push_history(c.revised, old, by=_BY)
            c.revised.write_text(new, encoding="utf-8")
        variants = variants_sidecar_path(c.revised)
        if variants.is_file():
            rows = read_variants_sidecar(variants)
            combined = [(label, attach(text)) for label, text in rows]
            if combined != rows:
                writes = True
                if apply:
                    write_variants_sidecar(variants, combined)
        changed += writes
    return changed
