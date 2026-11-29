"""Training data for the reader fine-tunes: the crop manifests as a torch ``Dataset`` of
(BGR crop, target string) with train-time augmentation.

* **Sets** — :func:`load_mainsub` (the main / sub mix, README § main / sub) and the
  per-kind loaders (:func:`load_sfxp`; :func:`load_split`: COO ``sfx`` : Manga109 ``speech``
  1 : 1 by count, ``--speech_ratio`` rescales the speech draw, both from one book split).
* **Target rule** — :func:`normalize_target` (``textnorm.training_target``).
* **Augmentation** — ``augment.Augment`` on the train split only; per-worker
  seeding so DataLoader workers do not replay one RNG stream.
"""

from __future__ import annotations

import random

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import manga109 as m109
from . import m109_labels, textnorm
from .augment import Augment
from .paths import ANIMA_LOWCONF, ASSETS

MAX_TARGET_CHARS = 150
"""Longest training target, in characters after :func:`normalize_target`. A longer label is
dropped, not cut (a cut target trains a paragraph that stops mid-sentence). Stays under the
reader's 200-token decode cap."""


def cap_targets(out: pd.DataFrame, what: str) -> pd.DataFrame:
    """``target`` = the normalized label; rows over :data:`MAX_TARGET_CHARS` dropped."""
    out = out.copy()
    out["target"] = out.text.map(normalize_target)
    long = out.target.str.len() > MAX_TARGET_CHARS
    if long.any():
        print(
            f"[data] {what}: {int(long.sum())} rows over {MAX_TARGET_CHARS} chars dropped",
            flush=True,
        )
    return out[~long]


TARGET_NORM = 14
"""The version of :func:`normalize_target`, stamped on each run; bump it when a fold
changes (the folds: ``core/textnorm.py``)."""


def normalize_target(s: str) -> str:
    """:func:`textnorm.training_target`."""
    return textnorm.training_target(s)


def load_split(
    split: str,
    *,
    speech_ratio: float = 1.0,
    limit: int | None = None,
    seed: int = 0,
    extra: list[str] | None = None,
    extra_repeat: int = 1,
    extra_replace: bool = False,
) -> pd.DataFrame:
    """Manifest rows of one split; speech drawn at ``speech_ratio`` × the SFX count.

    ``extra`` = names of sibling manifests (``manifest_<name>.parquet``, colorized
    crops) whose rows of the same split are **appended** before the
    speech draw / ``limit``, tagged by their ``source`` column, each row
    ``extra_repeat`` times (oversampling a small colorized set).
    ``extra_replace`` instead **swaps** them in: every grey row whose polygon
    (``kind, book, page, id``) an extra row re-cuts is dropped first, so the
    colorized copy stands in for its original and the total stays put.
    """
    df = pd.read_parquet(m109.derived_root() / "manifest.parquet")
    if "source" not in df.columns:
        df["source"] = "grey"
    df = df[df.split == split]
    key = ["kind", "book", "page", "id"]
    for name in extra or []:
        ex = pd.read_parquet(m109.derived_root() / f"manifest_{name}.parquet")
        ex = ex[ex.split == split]
        if extra_replace:
            drop = set(map(tuple, ex[key].values))
            df = df[[t not in drop for t in map(tuple, df[key].values)]]
        df = pd.concat([df] + [ex] * max(1, extra_repeat), ignore_index=True)
    sfx = df[df.kind == "sfx"]
    sp = df[df.kind == "speech"]
    n_sp = min(len(sp), int(round(len(sfx) * speech_ratio)))
    sp = sp.sample(n_sp, random_state=seed) if n_sp < len(sp) else sp
    out = pd.concat([sfx, sp])
    if limit:
        out = pd.concat(
            [
                g.sample(min(limit, len(g)), random_state=seed)
                for _, g in out.groupby("kind")
            ]
        )
    out = cap_targets(out, split)
    out = out[out.target.str.len() > 0]
    return out.sort_values(["source", "kind", "book", "page", "id"]).reset_index(
        drop=True
    )


OCR_TASK, SFX_TASK = "OCR:", "SFX:"
KOZH_SFX = ASSETS / "kozh_sfx.tsv"


def load_sfxp(
    split: str,
    *,
    neg_share: float = 0.2,
    limit: int | None = None,
    seed: int = 0,
    det_manifest: str = "sfxp_det_clean",
    missed_manifest: str | None = None,
) -> pd.DataFrame:
    """The two-prompt mix (``_archive/ocr_reader/history/proposals/ocr_sfx_prefix.md``; crops from
    ``build_sfx_prefix.py``). Column ``task`` is the prompt, ``metric`` the val group.

    * ``OCR:`` — Manga109 speech + KO / ZH (train) + the speech of the detector's
      mixed boxes; negatives (target ``""``) = detector boxes holding only SFX.
    * ``SFX:`` — detector boxes with SFX (mixed boxes: the SFX alone); negatives =
      detector speech boxes and KO / ZH crops, half each where both exist.

    ``missed_manifest`` (``sfxp_missed``, ``build_sfx_prefix.py --missed``) adds the COO
    polygons the detector misses, cut from the polygon, as ``SFX:`` rows (source
    ``missed_<sub>``; rows without a crop skipped).

    ``assets/kozh_sfx.tsv`` (source, id, text): KO / ZH crops that also hold SFX
    lettering. Each gives an ``SFX:`` row with that text (source ``kozh_sfx``) and leaves
    the ``SFX:`` negative pool, which would otherwise train it to ``""``.

    Negatives are at most ``neg_share`` of each task's rows. ``limit`` caps every
    ``metric`` group (val / smoke).
    """
    d = m109.derived_root()
    rng = np.random.default_rng(seed)
    det = pd.read_parquet(d / f"manifest_{det_manifest}.parquet")
    det = det[(det.split == split) & det.path.notna()]
    speech = pd.read_parquet(d / "manifest_sfxp_speech.parquet")
    speech = speech[speech.split == split]
    kozh = pd.read_parquet(d / "manifest_sfxp_kozh.parquet")
    kozh = kozh[kozh.split == split]
    ks = (
        pd.read_csv(KOZH_SFX, sep="\t", dtype=str, keep_default_na=False, quoting=3)
        if KOZH_SFX.exists()
        else pd.DataFrame(columns=["source", "id", "text"])
    )
    ks_text = {
        (s, i): t.replace("\\n", "\n") for s, i, t in zip(ks.source, ks.id, ks.text)
    }
    ks_mask = np.array([k in ks_text for k in zip(kozh.source, kozh.id)], dtype=bool)
    kozh_sfx = kozh[ks_mask]

    def rows(df, task, metric, kind, text, source):
        cols = ["book", "page", "id", "orient", "w", "h", "path"]
        out = df[cols].copy()
        out["text"] = list(text) if not isinstance(text, str) else text
        out["task"], out["metric"], out["kind"] = task, metric, kind
        out["source"] = source if isinstance(source, str) else list(source)
        return out

    def draw(df, n):
        n = int(min(len(df), n))
        return df.iloc[rng.permutation(len(df))[:n]]

    sfx_det = det[det.cat.isin(["pos", "pos_mixed"])]
    mixed_sp = det[(det.cat == "pos_mixed") & det.speech_text.notna()]
    ocr_pos = pd.concat(
        [
            rows(speech, OCR_TASK, "speech", "speech", speech.text, "m109_speech"),
            rows(kozh, OCR_TASK, "speech", "speech", kozh.text, kozh.source),
            rows(
                mixed_sp,
                OCR_TASK,
                "speech",
                "speech",
                mixed_sp.speech_text,
                "det_mixed",
            ),
        ]
    )
    sfx_pos = rows(
        sfx_det, SFX_TASK, "sfx", "sfx", sfx_det.sfx_text, "det_" + sfx_det.cat
    )
    if len(kozh_sfx):
        t = [ks_text[k] for k in zip(kozh_sfx.source, kozh_sfx.id)]
        sfx_pos = pd.concat(
            [sfx_pos, rows(kozh_sfx, SFX_TASK, "sfx", "sfx", t, "kozh_sfx")]
        )
    if missed_manifest:
        mi = pd.read_parquet(d / f"manifest_{missed_manifest}.parquet")
        mi = mi[(mi.split == split) & mi.path.notna()]
        if len(mi):
            sfx_pos = pd.concat(
                [sfx_pos, rows(mi, SFX_TASK, "sfx", "sfx", mi.text, mi.source)]
            )
    cap = neg_share / (1 - neg_share)
    only_sfx = det[det.cat == "pos"]
    ocr_neg = draw(
        rows(only_sfx, OCR_TASK, "ocr_neg", "sfx", "", "det_pos"), cap * len(ocr_pos)
    )
    n_sfx_neg = cap * len(sfx_pos)
    det_sp = det[det.cat == "neg_speech"]
    pools = [p for p in (det_sp, kozh[~ks_mask]) if len(p)]
    sfx_neg = []
    for i, p in enumerate(pools):
        share = n_sfx_neg / len(pools)
        src = "det_speech" if p is det_sp else p.source
        sfx_neg.append(draw(rows(p, SFX_TASK, "sfx_neg", "speech", "", src), share))
    out = pd.concat([ocr_pos, ocr_neg, sfx_pos, *sfx_neg], ignore_index=True)
    out = cap_targets(out, f"sfxp {split}")
    is_neg = out.metric.str.endswith("_neg")
    out = out[is_neg | (out.target.str.len() > 0)]
    if limit:
        out = pd.concat(
            [
                g.sample(min(limit, len(g)), random_state=seed)
                for _, g in out.groupby("metric")
            ]
        )
    return out.sort_values(
        ["task", "metric", "source", "book", "page", "id"]
    ).reset_index(drop=True)


OCR2_TASK = "OCR2:"

def load_mainsub(
    split: str,
    *,
    neg_share: float = 0.2,
    limit: int | None = None,
    seed: int = 0,
    hito_ko: bool = False,
) -> pd.DataFrame:
    """The main / sub mix (README § main / sub): ``OCR:`` reads the main text of a
    crop, ``OCR2:`` the rest (furigana, smaller lettering), one item per line.

    * Manga109: the detector crops (``manifest_sfxp_det_all``) as ``assets/m109_labels.tsv``
      holds them (``core.m109_labels``: ``main_out`` and ``sub_kind`` say which rows a crop
      gives).
    * KO / ZH (``manifest_sfxp_kozh``, train only): ``OCR:`` = the label; ``OCR2:`` =
      ``assets/sub_labels.tsv``'s sub, else ``assets/kozh_sfx.tsv``'s SFX text.
    * ``hito_ko`` (train only; the trainer turns it on): the ``hito_v4_ko`` rows of
      ``manifest_pseudo_hito_v4`` (ids ending ``_ko``), every one, on the hito crops as
      cut (a wider margin than the kozh crops): ``OCR:`` = the label, no ``OCR2:`` row
      (no one checked these crops for sub text). ``metric`` ``main_kozh``.
    * Anima (``assets/anima_mainsub.tsv``, train only; the review page's ``anima_lowconf``
      rows as applied, ``drop`` out): ``OCR:`` = the main, ``""`` a negative;
      ``OCR2:`` = the sub, ``""`` a negative that goes in with the reviewed Manga109 ones.
    * ``OCR2:`` negatives (train only): the Manga109 ones ``sub_kind`` names and a
      ``swaprelax_v5`` crop with no sub label (proofread KO speech lines).

    Negatives (target ``""``) are at most ``neg_share`` of each prompt's rows (``OCR2:``:
    counted with the ruby subs the quarter leaves out). The reviewed
    Manga109 negatives go in first; the rest are drawn at random, alternating between the
    SFX-only crops and the KO / ZH ones (1 : 1). ``metric`` is
    ``main`` / ``main_kozh`` / ``main_neg`` / ``sub`` / ``sub_neg``. ``limit`` caps every
    ``metric`` group."""
    d = m109.derived_root()
    rng = np.random.default_rng(seed)
    rd = lambda p: (  # noqa: E731
        pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False, quoting=3)
        if p.exists()
        else None
    )
    un = lambda t: t.replace("\\n", "\n")  # noqa: E731
    subl = {}
    if (t := rd(ASSETS / "sub_labels.tsv")) is not None:
        subl = {(r.source, r.id): un(r.sub) for r in t.itertuples()}
    ks = {}
    if (t := rd(KOZH_SFX)) is not None:
        ks = {(r.source, r.id): un(r.text) for r in t.itertuples()}
    det = pd.read_parquet(d / "manifest_sfxp_det_all.parquet")
    det = det[det.split == split]
    geo = {p: (w, h, o) for p, w, h, o in zip(det.path, det.w, det.h, det.orient)}
    recs = []
    lab = m109_labels.read()
    lab = lab[(lab.split == split) & lab.path.isin(geo)]
    n_out = lab.main_out.value_counts().to_dict()
    n_rev = int((lab.status == "reviewed").sum())
    n_ruby = int((lab.sub_kind == "ruby_out").sum())
    for x in lab.itertuples():
        if x.main_out in ("drop", "trim", "empty"):
            continue
        w, h, o = geo[x.path]
        base = dict(
            book=x.book,
            page=int(x.page),
            id=x.id,
            orient=o,
            w=w,
            h=h,
            path=x.path,
            source="m109_" + x.cat,
        )
        if not x.main_out:
            recs.append(dict(base, text=x.main, task=OCR_TASK, kind="main"))
        if x.sub_kind in ("sub", "neg_m109", "neg_sfx"):
            neg = x.sub_kind != "sub"
            recs.append(
                dict(
                    base,
                    text=x.sub,
                    task=OCR2_TASK,
                    kind="sub_neg" if neg else "sub",
                    neg_group=("m109" if x.sub_kind == "neg_m109" else "sfx_only")
                    if neg
                    else None,
                )
            )
    n_anima = 0
    if split == "train" and (t := rd(ASSETS / "anima_mainsub.tsv")) is not None:
        # the Anima training set's low-confidence v7 reads as reviewed on the page
        # (``ok``) or applied from the agents' majority (``agent``); crops under
        # ANIMA_LOWCONF/crops, cut with the training margin
        from PIL import Image

        for r in t.itertuples():
            if r.status == "drop":
                continue
            p = ANIMA_LOWCONF / "crops" / f"{r.id}.png"
            if not p.exists():
                continue
            w, h = Image.open(p).size
            base = dict(
                book="anima:" + r.id.split("__")[0],
                page=0,
                id=r.id,
                orient="vertical" if h > w else "horizontal",
                w=w,
                h=h,
                path=str(p),
                source=r.source,
            )
            main, sub = un(r.main), un(r.sub)
            recs.append(dict(base, text=main, task=OCR_TASK, kind="main"))
            recs.append(
                dict(
                    base,
                    text=sub,
                    task=OCR2_TASK,
                    kind="sub" if sub.strip() else "sub_neg",
                    neg_group=None if sub.strip() else "anima",
                )
            )
            n_anima += 1
    if split == "train":
        kozh = pd.read_parquet(d / "manifest_sfxp_kozh.parquet")
        kozh = kozh[kozh.split == split]
        for r in kozh.itertuples():
            base = dict(
                book=r.book,
                page=r.page,
                id=r.id,
                orient=r.orient,
                w=r.w,
                h=r.h,
                path=r.path,
            )
            k = (r.source, r.id)
            sub = subl.get(k, ks.get(k, ""))
            recs.append(
                dict(
                    base, text=r.text, task=OCR_TASK, kind="main_kozh", source=r.source
                )
            )
            neg = r.source == "swaprelax_v5" and not sub.strip()
            recs.append(
                dict(
                    base,
                    text=sub,
                    task=OCR2_TASK,
                    kind="sub_neg" if neg else "sub",
                    source=r.source,
                    neg_group="kozh",
                )
            )
    n_hito = 0
    if split == "train" and hito_ko:
        hito = pd.read_parquet(d / "manifest_pseudo_hito_v4.parquet")
        hito = hito[hito.id.str.endswith("_ko")]
        for r in hito.itertuples():
            recs.append(
                dict(
                    book=r.book,
                    page=r.page,
                    id=r.id,
                    orient=r.orient,
                    w=r.w,
                    h=r.h,
                    path=r.path,  # absolute: the hito crop as cut
                    text=r.text,
                    task=OCR_TASK,
                    kind="main_kozh",
                    source="hito_v4_ko",
                )
            )
        n_hito = len(hito)
    df = pd.DataFrame(recs)
    df = cap_targets(df, f"mainsub {split}")
    no_sub = (
        (df.task == OCR2_TASK) & (df.target.str.len() == 0) & (df.kind != "sub_neg")
    )
    df = df[~no_sub].copy()
    df["metric"] = np.where(
        df.task == OCR_TASK,
        np.where(
            df.target.str.len() == 0,
            "main_neg",
            np.where(df.kind == "main_kozh", "main_kozh", "main"),
        ),
        df.kind,
    )
    cap = neg_share / (1 - neg_share)
    parts = []
    for task in (OCR_TASK, OCR2_TASK):
        t = df[df.task == task]
        pos, neg = t[~t.metric.str.endswith("_neg")], t[t.metric.str.endswith("_neg")]
        # OCR2: negatives are sized on the subs before the ruby quarter, so leaving
        # ruby subs out does not cut the negatives
        base = len(pos) + (n_ruby if task == OCR2_TASK else 0)
        n = int(min(len(neg), cap * base))
        neg = neg.iloc[rng.permutation(len(neg))]
        group = neg.neg_group.fillna("m109")
        # the reviewed rows (Manga109, Anima) first, then the other groups in turn
        rest = [neg[group == g] for g in ("sfx_only", "kozh")]
        turn = np.concatenate([np.arange(len(r)) * 2 + i for i, r in enumerate(rest)])
        rest = pd.concat(rest).iloc[np.argsort(turn, kind="stable")]
        neg = pd.concat([neg[group.isin(["m109", "anima"])], rest])
        parts += [pos, neg.iloc[:n]]
    out = pd.concat(parts, ignore_index=True)
    print(
        f"[data] mainsub {split}: reviewed {n_rev}, main out "
        f"{ {k: v for k, v in n_out.items() if k} }, "
        f"unreviewed ruby sub out {n_ruby}, "
        f"anima_lowconf crops {n_anima}, hito_v4_ko rows {n_hito}, empty sub out "
        f"{int(no_sub.sum())}; {out.groupby(['task', 'metric']).size().to_dict()}",
        flush=True,
    )
    if limit:
        out = pd.concat(
            [
                g.sample(min(limit, len(g)), random_state=seed)
                for _, g in out.groupby("metric")
            ]
        )
    return out.sort_values(
        ["task", "metric", "source", "book", "page", "id"]
    ).reset_index(drop=True)


class CropDataset(Dataset):
    def __init__(
        self, df: pd.DataFrame, *, augment: bool, seed: int = 0, tight: bool = False
    ):
        """``tight``: the crops carry the 4 px margin (``load_sfxp``), see ``Augment.tight``."""
        self.df = df.reset_index(drop=True)
        self.tight = tight
        self.derived = m109.derived_root()
        self.paths = [str(self.derived / p) for p in self.df.path]
        self.targets = list(self.df.target)
        self.orients = list(self.df.orient)
        self.area = (self.df.w * self.df.h).to_numpy()
        self.augment = augment
        self.seed = seed
        self._aug: Augment | None = None

    def __len__(self):
        return len(self.df)

    def _get_aug(self) -> Augment:
        if self._aug is None:
            info = torch.utils.data.get_worker_info()
            wid = info.id if info else 0
            self._aug = Augment(seed=self.seed * 1000 + wid, tight=self.tight)
        return self._aug

    def __getitem__(self, i: int):
        img = cv2.imread(self.paths[i])
        if img is None:
            raise FileNotFoundError(self.paths[i])
        if self.augment:
            img = self._get_aug()(img)
        return img, self.targets[i], i


def area_batches(
    area: np.ndarray, batch_size: int, rng: random.Random
) -> list[list[int]]:
    """Batches of similar crop area (the VL batching rule); batch order shuffled,
    membership jittered by a random tie-break so epochs differ."""
    key = area * np.exp(np.array([rng.gauss(0, 0.15) for _ in range(len(area))]))
    order = np.argsort(key)
    batches = [
        order[s : s + batch_size].tolist() for s in range(0, len(order), batch_size)
    ]
    rng.shuffle(batches)
    return batches


def vl_tokens(
    w: np.ndarray, h: np.ndarray, min_pixels: int, max_pixels: int, factor: int = 28
) -> np.ndarray:
    """Exact patch-token count each crop will cost the VL tower, from its (w, h) alone.

    Mirrors ``transformers…paddleocr_vl.smart_resize``: the processor rounds each
    edge to a multiple of ``factor`` (= patch 14 × merge 2) and then rescales so the
    pixel budget lands inside ``[min_pixels, max_pixels]``. Tokens = pixels / 14².
    Every crop below ``min_pixels`` is upscaled to the same cost, so crop area does not
    order crops by cost.
    """
    w = np.asarray(w, dtype=np.float64).copy()
    h = np.asarray(h, dtype=np.float64).copy()
    small_h = h < factor
    w[small_h] = np.round(w[small_h] * factor / h[small_h])
    h[small_h] = factor
    small_w = w < factor
    h[small_w] = np.round(h[small_w] * factor / w[small_w])
    w[small_w] = factor
    hb = np.round(h / factor) * factor
    wb = np.round(w / factor) * factor
    px = hb * wb
    over = px > max_pixels
    if over.any():
        beta = np.sqrt(h[over] * w[over] / max_pixels)
        hb[over] = np.maximum(factor, np.floor(h[over] / beta / factor) * factor)
        wb[over] = np.maximum(factor, np.floor(w[over] / beta / factor) * factor)
    under = px < min_pixels
    if under.any():
        beta = np.sqrt(min_pixels / (h[under] * w[under]))
        hb[under] = np.ceil(h[under] * beta / factor) * factor
        wb[under] = np.ceil(w[under] * beta / factor) * factor
    return ((hb * wb) / 196).astype(np.int64)


def token_batches(
    tokens: np.ndarray,
    budget: int,
    batch_size: int,
    rng: random.Random,
    *,
    padded: bool = False,
    lm_tokens: np.ndarray | None = None,
    lm_budget: int = 0,
) -> list[list[int]]:
    """Batches of crops sorted by token cost (jittered) and cut at ``budget`` total
    tokens, so a batch from the large-crop tail cannot cost several times the median
    and OOM the tower (``area_batches`` fixes the crop count instead).

    ``padded=True`` caps the padded cost (largest crop × crops) instead of the sum:
    the LM input is padded to the batch's longest row, and the jittered order can
    put one large crop among small ones.

    ``batch_size`` stays the upper bound on crops per batch.

    ``lm_budget`` > 0 also caps the batch's padded LM tokens (longest row of
    ``lm_tokens`` × crops): a long label pads the decoder's sequence for every row.
    """
    key = tokens * np.exp(np.array([rng.gauss(0, 0.15) for _ in range(len(tokens))]))
    order = np.argsort(key)
    batches: list[list[int]] = []
    cur: list[int] = []
    run = top = lm_top = 0
    for i in order:
        t = int(tokens[i])
        lm = int(lm_tokens[i]) if lm_budget else 0
        cost = max(top, t) * (len(cur) + 1) if padded else run + t
        over = cost > budget or max(lm_top, lm) * (len(cur) + 1) > lm_budget > 0
        if cur and (over or len(cur) >= batch_size):
            batches.append(cur)
            cur, run, top, lm_top = [], 0, 0, 0
        cur.append(int(i))
        run += t
        top = max(top, t)
        lm_top = max(lm_top, lm)
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def lm_row_tokens(
    tok,
    prompts: list[str],
    image_tokens: np.ndarray,
    targets: list[str],
    pad_to: int = 1,
) -> np.ndarray:
    """LM input tokens per row, for ``token_batches``' ``lm_budget``: the row's prompt
    with its one image placeholder expanded to ``image_tokens``, then the label and the
    end token, rounded up to ``pad_to``. Exact on the unaugmented crop."""
    n_prompt = {
        p: len(tok(p, add_special_tokens=False).input_ids) - 1 for p in set(prompts)
    }
    labels = tok([t + tok.eos_token for t in targets], add_special_tokens=False)
    n = np.array([n_prompt[p] for p in prompts]) + np.asarray(image_tokens)
    n = n + np.array([len(i) for i in labels.input_ids])
    return -(-n // pad_to) * pad_to


def collate_raw(items):
    imgs, targets, idx = zip(*items)
    return list(imgs), list(targets), list(idx)
