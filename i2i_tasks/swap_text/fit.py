"""Whether a pasted group brings its captioned lettering whole: the pool's last gate.

The paste follows the diff regions, and lettering can lie outside them: a short line
under the regions' area floor, pale ink under their threshold. Left alone, the target
keeps JA strokes beside the translation, or the caption names a line that is not there.

``fit_page`` measures it per captioned line, on the line's box and on the JA text
blocks it replaces: the share of the pixels that differ between the editions
(``CHANGED``) the page's paste leaves out. Over ``max_unpasted``, the boxes are pasted
whole (``fill``, other groups' regions excepted); a group whose fill tears the paper
(``paper_seam`` round the filled boxes over ``max_seam_text``) or still leaves lettering behind is not clean, and
its lettering stays JA and unnamed. A drop can uncover a neighbour's line, so the page is
measured again until nothing changes.
"""

from __future__ import annotations

import cv2
import numpy as np

from i2i_tasks.swap_text.metrics import INK_L, paper_seam
from i2i_tasks.swap_text.regions import INVALID, box_mask, group_mask

CHANGED = 40  # largest channel |src - twin| above which a pixel changed
MIN_LEFT_PX = 60  # changed pixels left out below this are noise, whatever their share
MIN_OVERLAP = (
    0.5  # of the smaller box: a JA block this far on a line is what it replaces
)


def _overlap(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return (
        w
        * h
        / max(1, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))
    )


def _int_box(b) -> list[int]:
    return [int(b[0]), int(b[1]), int(np.ceil(b[2])), int(np.ceil(b[3]))]


def unpasted(changed: np.ndarray, mask: np.ndarray, box, others=None) -> float:
    """The share of ``box``'s changed pixels outside ``mask`` (0 under ``MIN_LEFT_PX``),
    those of the bool page ``others`` left out."""
    x0, y0, x1, y1 = (max(0, v) for v in box)
    sl = slice(y0, y1), slice(x0, x1)
    c = changed[sl] if others is None else changed[sl] & ~others[sl]
    left = int((c & ~mask[sl]).sum())
    return left / int(c.sum()) if left >= MIN_LEFT_PX else 0.0


def fit_groups(src, tgt, labels, groups, lines, src_blocks, text_boxes, a) -> dict:
    """``{group: {"fill": boxes, "with": groups} | {"drop": why}}`` for the clean groups
    of one page. ``groups``: ``{index: (regions, paste mode)}``; ``lines``: ``(box, group)``
    of the captioned lines; ``a``: ``dilate_frac``, ``det_pad``, ``max_unpasted``,
    ``max_seam_text``. ``with``: the groups a line of this one is also lettered in."""
    valid = labels != INVALID
    changed = (cv2.absdiff(src, tgt).max(-1) > CHANGED) & valid
    text = box_mask(labels.shape, text_boxes, a["det_pad"])
    others = {
        gi: ~np.isin(labels, [0, INVALID, *(k + 1 for k in regions)])
        for gi, (regions, _) in groups.items()
    }
    # per line: its own box, and the JA blocks under it less other groups' lettering
    checks: dict[int, list] = {gi: [] for gi in groups}
    for box, gi in lines:
        box = _int_box(box)
        checks[gi].append((box, None))
        checks[gi] += [
            (_int_box(b), others[gi])
            for b in src_blocks
            if _overlap(box, b) >= MIN_OVERLAP
        ]
    fill: dict[int, list] = {gi: [] for gi in groups}

    def mask_of(gi):
        regions, mode = groups[gi]
        return group_mask(
            labels, regions, mode, text, a["dilate_frac"], fill[gi], a["det_pad"]
        )

    masks = {gi: mask_of(gi) for gi in groups}
    out: dict[int, dict] = {}
    settled = False
    while not settled:
        settled = True
        page = np.zeros(labels.shape, bool)
        for m in masks.values():
            page |= m
        for gi in list(masks):
            short = [
                box
                for box, off in checks[gi]
                if unpasted(changed, page, box, off) > a["max_unpasted"]
            ]
            if not short:
                continue
            settled = False
            if any(b in fill[gi] for b in short):  # a filled box still falls short
                out[gi] = {"drop": "unpasted"}
                del masks[gi]
                break
            fill[gi] += [b for k, b in enumerate(short) if b not in short[:k]]
            masks[gi] = mask_of(gi)
            page |= masks[gi]
    gs, gt = (cv2.cvtColor(x, cv2.COLOR_BGR2LAB)[..., 0] for x in (src, tgt))
    paper = (gs > INK_L) & (gt > INK_L) & valid
    absd = cv2.absdiff(src, tgt).mean(-1, dtype=np.float32)

    def torn_by_fill(gi) -> bool:
        # round the filled boxes alone: a long line's clean edge would hide a short one's
        filled = box_mask(labels.shape, fill[gi], a["det_pad"]) & ~others[gi]
        free = paper & ~text & ~others[gi] & ~masks[gi]
        return paper_seam(filled, absd, free) > a["max_seam_text"]

    torn = [gi for gi in masks if fill[gi] and torn_by_fill(gi)]
    if torn:
        rest = {gi: g for gi, g in groups.items() if gi in masks and gi not in torn}
        kept = [(b, gi) for b, gi in lines if gi in rest]
        again = fit_groups(src, tgt, labels, rest, kept, src_blocks, text_boxes, a)
        return {**out, **{gi: {"drop": "fill_seam"} for gi in torn}, **again}
    for gi, m in masks.items():
        short = [
            box
            for box, off in checks[gi]
            if unpasted(changed, m, box, off) > a["max_unpasted"]
        ]
        with_ = {
            other
            for box in short
            for other, mo in masks.items()
            if other != gi and (mo & box_mask(labels.shape, [box], 0)).any()
        }
        out[gi] = {"fill": fill[gi], "with": sorted(with_)}
    return out


def fit_page(job) -> tuple[str, dict]:
    """``(key, fit_groups(...))`` for one built page."""
    key, d, page, *rest = job
    src = cv2.imread(str(d / f"{page}.src.webp"), cv2.IMREAD_COLOR)
    tgt = cv2.imread(str(d / f"{page}.tgt.webp"), cv2.IMREAD_COLOR)
    labels = cv2.imread(str(d / f"{page}.lab.png"), cv2.IMREAD_UNCHANGED)
    return key, fit_groups(src, tgt, labels, *rest)
