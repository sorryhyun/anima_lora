# Issues — the cjk_rl line

Problems found that are not fixed and that no plan item covers yet. One entry each: what was
seen, where it was counted, what it touches. An entry leaves this file when a plan takes it
up or when it is fixed.

## `g1.py`'s `start_from` does not compare the reader (2026-11-28)

- `start_records()` reuses an earlier run's `start` arm when `rows`, `conf_min`,
  `fold_small` and `reader_attn` match. The reader's version is not in the check, so a
  glyph-stage run under v8_preview would take a start read made by v7. Every archived
  glyph-stage run was read by v7.
- The crop is not in the check either: from 11-29 the line cuts the reader's tight crop
  (README, Rules), and an archived start read was made on the 12 % crop.
- Touches: the first glyph-stage run after 11-28 (the kanji).
