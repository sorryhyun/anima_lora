# The kana rows on pages of other ratios (2026-11-29)

`shape_1129_2120` (`probes/shape_read.py`, forward only): kmix's 16 kana rows read on the
read scenes at four page shapes inside 768²'s token count. Settings, question and gate are
in the config header. The read is Claude's, on the counts and on い's sheet, labelled.

## Facts

- Every loop, probe and bank screen of the line renders at `glyph_g0.SHAPE`, 768² (2 304
  tokens). The four shapes (2 301 and 2 304 tokens) ran on the one compiled graph 768²
  uses, a read group at 1.93 – 1.98 s (768²: 1.88 – 1.89 s in `klast_1129_1930`).
- 256 pages a shape (16 glyphs × scenes 6 / 12 / 45 / 15 × seeds 0 – 3), beside
  `klast_1129_1930`'s start arm at 768² (the same rows, head, scenes and seeds; its saved
  pages read again give solo 188 against the record's 187). Pages are not paired across
  shapes. Bars: spread unknown; 256 pages at 0.73 have a binomial sd of about 7.
  `results/20261129-2124-shape_read-shape_1129_2120/` (local; `sheets/`, a glyph a file).

  | page (W × H) | solo | on_page | no box | under 0.6 | extra a page | picked box, side px | picked box, share of the page |
  |---|--:|--:|--:|--:|--:|--:|--:|
  | 768 × 768 (record) | 187 | 211 | 9 | 20 | 0.93 | 58.9 | 0.0059 |
  | 624 × 944 | 191 | 234 | 5 | 13 | 1.40 | 47.1 | 0.0038 |
  | 576 × 1024 | 200 | 226 | 11 | 10 | 0.82 | 48.4 | 0.0040 |
  | 944 × 624 | 164 | 200 | 8 | 27 | 0.78 | 53.9 | 0.0049 |
  | 1024 × 576 | 173 | 194 | 24 | 25 | 0.44 | 46.8 | 0.0037 |

- Solo by read scene, of 64:

  | scene | 768 × 768 | 624 × 944 | 576 × 1024 | 944 × 624 | 1024 × 576 |
  |---|--:|--:|--:|--:|--:|
  | 6 | 50 | 51 | 56 | 56 | 57 |
  | 12 | 52 | 53 | 54 | 50 | 47 |
  | 45 | 44 | 55 | 44 | 23 | 23 |
  | 15 | 41 | 32 | 46 | 35 | 46 |
  | 6, 12, 15 (of 192) | 143 | 136 | 156 | 141 | 150 |

  Scene 45 holds 21 of 1024 × 576's 24 pages with no box.
- Solo by glyph, 768² / 624 × 944 / 576 × 1024 / 944 × 624 / 1024 × 576: し 7 / 8 / 14 /
  8 / 10, い 14 / 12 / 14 / 13 / 8, こ 3 / 4 / 2 / 6 / 6; the rest are in `result.json`.
- Claude's read of い's sheet, labelled: scene 45's wide pages frame the figure lying
  across the page with a small bubble at an edge, and its tall pages keep the bubble
  beside the head as 768² does.
- Not separated (the config header): the detector letterboxes a page onto 640 px, so a
  1 024 px side is seen at 0.63 of its size against 768's 0.83.

## Interpretation

- Rows taught on 768² pages write their glyph on tall and wide pages at 768²'s level on
  three of the four read scenes. The wide pages' lower totals are scene 45's, so they
  read as that scene's layout on a wide page and not as the rows failing on a ratio.
- A ratio changes a scene's layout more than it changes the glyph: per-scene counts move
  by up to 21 of 64 with the shape, in both directions (scene 45 up on 624 × 944, down
  on the wide pages; scene 15 down on 624 × 944).
- The picked box is smaller on every other shape (47 – 54 px against 59), with solo
  level or higher on the tall ones, so the glyph's size in this range is not what limits
  the read.
- For the next rows this makes shapes a spread of layouts a scene, at no cost in time or
  graphs, and a scene's fitness becomes a property of (scene, shape): a bank for the
  glyph stage would be screened a shape.
