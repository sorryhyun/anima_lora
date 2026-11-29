# Issues — the cjk_rl line

Problems found that are not fixed and that no plan item covers yet. One entry each: what was
seen, where it was counted, what it touches. An entry leaves this file when a plan takes it
up or when it is fixed.

## The tuned reader reads a lone ニ as 二 (2026-11-26, as it stands 2026-11-28)

- The count side is fixed: `s1.key()` folds a same-shape glyph of another script onto its
  kana (`s1.LOOK`, 11-28), so such a read is a hit in the score and in the read's counts.
  ー / 一 is not folded, and a ュ read as 그 stays a miss (그 is ユ).
- The loss side is not: v8_preview reads ニ as 二 on 44 of 47 of `split_1126_0910`'s lone
  crops and ろ as 3 on 11 of 26
  ([reader_v8](reports/reader_v8_2026_11_28.md)), and the window loss asks the reader for
  ニ on a lone-glyph crop. `hayai_only` gave such a row hayai's term alone; hayai is off
  from 11-28 (the user) and no run uses the key.
  `sgrad_1128_1116` does not show the tuned reader's gradient on ニ or ろ standing apart
  from the other rows, and does not say what it draws.
- `g1.py` (the glyph stage, the kanji next) has no fold: its `same()` takes the kana and
  its small form only.
- Possible fix on the reader's side: the `reader_split` crops are a review source of
  `project/ocr_reader` that its training does not read yet.

## `g1.py`'s `start_from` does not compare the reader (2026-11-28)

- `start_records()` reuses an earlier run's `start` arm when `rows`, `conf_min`,
  `fold_small` and `reader_attn` match. The reader's version is not in the check, so a
  glyph-stage run under v8_preview would take a start read made by v7. Every archived
  glyph-stage run was read by v7.
- The crop is not in the check either: from 11-29 the line cuts the reader's tight crop
  (README, Rules), and an archived start read was made on the 12 % crop.
- Touches: the first glyph-stage run after 11-28 (the kanji).
