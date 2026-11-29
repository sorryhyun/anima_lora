"""Reading renders back: detector + the tuned VL reader, and contact sheets.

Every read is the tuned PaddleOCR-VL-1.6 reader (``anime_tools.ocr.reader.OcrReader``,
trained on SFX and dialogue); stock VL16 is not a reader here. :class:`StockVl16`
stays for the cjk_ko probes that load it by name."""

from __future__ import annotations

import math
from glob import glob
from pathlib import Path

from .text import cer, norm


class StockVl16:
    """Stock PaddleOCR-VL-1.6 (no adapter), greedy, one batch per call — the
    ``stock`` sweeper of the finished DiT line's ``ocr/pseudo_label.py``, lifted
    here so the wake line does not import from ``project/finished/``."""

    MAX_NEW_TOKENS = 96

    def __init__(self, device: str):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from .paths import REPO

        path = str(REPO / "models/paddleocr_vl_1.6")
        self.torch = torch
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                path, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .to(device)
            .eval()
        )
        self.proc = AutoProcessor.from_pretrained(path)
        self.device = device
        self.min_edge = self.proc.image_processor.size["shortest_edge"]
        msgs = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": "OCR:"}],
            }
        ]
        self.text = self.proc.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=False
        )

    def read(self, crops: list, batch: int | None = None) -> list[tuple[str, int]]:
        """``(text, n_tokens)`` per BGR crop: all in one batch, or ``batch`` at a
        time in order of area (similar sizes pad less)."""
        if batch is None or len(crops) <= batch:
            return self._read(crops)
        order = sorted(range(len(crops)), key=lambda i: crops[i].size)
        out: list = [None] * len(crops)
        for s in range(0, len(order), batch):
            idx = order[s : s + batch]
            for i, r in zip(idx, self._read([crops[i] for i in idx])):
                out[i] = r
        return out

    def _read(self, crops: list) -> list[tuple[str, int]]:
        from PIL import Image

        tok = self.proc.tokenizer
        images = [Image.fromarray(c[:, :, ::-1]) for c in crops]
        inputs = self.proc(
            text=[self.text] * len(images),
            images=images,
            padding=True,
            padding_side="left",
            return_tensors="pt",
            images_kwargs={
                "size": {"shortest_edge": self.min_edge, "longest_edge": 1280 * 28 * 28}
            },
        ).to(self.device)
        n = inputs["input_ids"].shape[-1]
        with self.torch.inference_mode():
            o = self.model.generate(
                **inputs,
                max_new_tokens=self.MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
            )
        out = []
        for row in o:
            ids = [
                t
                for t in row[n:].tolist()
                if t not in (tok.eos_token_id, tok.pad_token_id)
            ]
            out.append((tok.decode(ids).strip(), len(ids)))
        return out


def crop(bgr, box):
    """``box`` padded by 12 % a side, clipped to the page."""
    import numpy as np

    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = box
    pw, ph = int(0.12 * (x1 - x0)), int(0.12 * (y1 - y0))
    c = bgr[max(0, y0 - ph) : min(H, y1 + ph), max(0, x0 - pw) : min(W, x1 + pw)]
    return np.ascontiguousarray(c)


class Readers:
    def __init__(
        self,
        device: str,
        tight: bool = False,
        attn: str | None = None,
        stream: str = "bf16",
    ):
        """``tight``: a box is cut as the reader's version was trained
        (``OcrReader.crop``: 4 px at most from v7 on) and not by :func:`crop`'s 12 % a
        side. ``attn``: the reader's attention implementation (``anime_tools``' own
        when ``None``). ``stream``: ``OcrReader.load``'s (``"bf16"``, ``"fp32_lean"``,
        ``"fp32"``)."""
        from anime_tools.ocr.animetext import AnimeTextDetector
        from anime_tools.ocr.reader import DEFAULT_ATTN, OcrReader

        self.det = AnimeTextDetector.load(device=device)
        self.sfx = OcrReader.load(
            device=device, batch_size=16, attn=attn or DEFAULT_ATTN, stream=stream
        )
        self.tight = tight

    def cut(self, bgr, box):
        """The crop of ``box`` the reader is given."""
        if not self.tight:
            return crop(bgr, box)
        import numpy as np

        c = self.sfx.crop(bgr, box)
        return crop(bgr, box) if c is None else np.ascontiguousarray(c)

    def read_image(self, bgr, *, whole: bool = True):
        """Return list of dict(box, whole, sfx, sfx_conf) — one per detector
        box, plus the whole image as a pseudo-box when ``whole``."""
        return self.read_images([bgr], whole=whole)[0]

    def read_images(self, bgrs: list, *, whole: bool = False, times=None):
        """:meth:`read_image` over many pages, every page's crops read in shared
        batches (a GRPO group's renders in one pass). Without ``whole`` each page
        still ends in an unread whole pseudo-box (``sfx`` None), which
        ``score_page`` takes the page size from. ``times``: a dict the seconds of
        ``det`` / ``sfx`` are added to (synchronised)."""
        import time

        import torch

        def lap(key, t0):
            if times is not None:
                torch.cuda.synchronize()
                times[key] = times.get(key, 0.0) + time.time() - t0
            return time.time()

        t = time.time()
        pages, crops = [], []
        # the pages share detector forwards (``max_batch`` = 16 a forward)
        for bgr, found in zip(bgrs, self.det.detect_batch(bgrs)):
            H, W = bgr.shape[:2]
            boxes = [tuple(int(v) for v in b) for b in found]
            crops += [self.cut(bgr, b) for b in boxes]
            if whole:
                crops.append(bgr)
            pages.append((boxes, (0, 0, W, H)))
        t = lap("det", t)
        sfx = self.sfx.read_scored(crops) if crops else []
        lap("sfx", t)
        out, k = [], 0
        for boxes, page in pages:
            rows = []
            for b in boxes + ([page] if whole else []):
                s = sfx[k]
                k += 1
                rows.append(
                    {
                        "box": list(b),
                        "whole": b == page,
                        "sfx": None if s is None else s[0],
                        "sfx_conf": None if s is None else float(s[1]),
                    }
                )
            if not whole:
                rows.append(
                    {"box": list(page), "whole": True, "sfx": None, "sfx_conf": None}
                )
            out.append(rows)
        return out


def read_scored(rd: Readers, m: dict) -> list:
    """Read ``m['file']`` (whole image included); attach ``reads`` and each
    reader's best CER against ``m['text']`` to ``m``."""
    reads = rd.read_image(load_bgr(Path(m["file"])), whole=True)
    m["reads"] = reads
    m["cer_sfx"] = min([cer(r["sfx"] or "", m["text"]) for r in reads] or [1.0])
    return reads


def hit(reads: list, text: str, reader: str) -> bool:
    """Any box where ``reader`` (``'sfx'``) reads exactly ``text``."""
    return any(norm(r[reader] or "") == norm(text) for r in reads)


def load_bgr(path: Path):
    import numpy as np
    from PIL import Image

    return np.ascontiguousarray(np.array(Image.open(path).convert("RGB"))[:, :, ::-1])


def _label_font(size=22):
    from PIL import ImageFont

    for p in glob("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc") + glob(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
    ):
        return ImageFont.truetype(p, size, index=0)
    return ImageFont.load_default()


def contact_sheet(rows, path: Path, thumb=256, cols=4):
    """rows: list of (PIL image, [lines of text]). Grid contact sheet."""
    from PIL import Image, ImageDraw

    font = _label_font(18)
    cell_h = thumb + 22 * 4
    n = len(rows)
    r = math.ceil(n / cols)
    sheet = Image.new("RGB", (cols * (thumb + 8), r * cell_h + 8), "white")
    d = ImageDraw.Draw(sheet)
    for i, (im, lines) in enumerate(rows):
        x = (i % cols) * (thumb + 8) + 4
        y = (i // cols) * cell_h + 4
        t = im.copy()
        t.thumbnail((thumb, thumb))
        sheet.paste(t, (x, y))
        for j, ln in enumerate(lines[:4]):
            d.text((x, y + thumb + 2 + 22 * j), ln[:26], fill="black", font=font)
    sheet.save(path)
