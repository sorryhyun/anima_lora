# The bank's scene search, and the crop's move (2026-11-29)

`bscene_1129_1150` (`probes/bank_scenes.py`, forward only) and `cropr_1129_1150`
(`probes/crop_read.py`). Settings, questions and gates are in the two config headers. The
read of the meter is Claude's, on the tables and on two of the five row sheets; the
admission and the draw's rule are proposed and not decided.

# The scene search

## Facts

- 4 032 pages in 38.4 min: 128 new scenes (text-free captions nobody screened, all 73
  folders in them) and the 16 training scenes, 4 seeds each (576 cells), each cell on its
  no-clause page and six strings. kmix's rows, the reader v8 on its tight crop. SAM3's
  pass 8.5 min: a `speech bubble` box on 3 861 of the 4 032 pages.
  `results/20261129-1233-bank_scenes-bscene_1129_1150/` (`cells.json`, `scenes.json` with
  the prompts, `sheets/`), pages under `output/cjk_rl/bank_scenes/bscene_1129_1150/`, the
  384 candidates in `assets/bscene_1129_1150.json` (all local).
- Positions hit over asked, a cell's two strings a bin. Bars: the 16 training scenes'
  cells; spread unknown.

  | cells | n | scenes | 2 – 4 | 5 – 8 | 9 – 12 | pages with no box | glyphs drawn over asked | letters outside the picked box, a page |
  |---|--:|--:|--:|--:|--:|--:|--:|--:|
  | new | 512 | 128 | 0.386 | 0.316 | 0.235 | 0.051 | 1.01 | 2.83 |
  | training scenes | 64 | 16 | 0.428 | 0.323 | 0.245 | 0.055 | 0.86 | 0.70 |

- A new cell's no-clause page letters nothing on 320 of 512 (the training scenes' 49 of
  64). New scenes by their clean cells of four: 12 with none, 22, 21, 36 and 37 with one
  to four.
- Set A's strings against set B's over the 576 cells: 0.606, inside a scene 0.464
  (`lscreen_1128_1206` on the wide crop and v8_preview: 0.668 and 0.464). A scene holds
  0.28 of the variance of a cell's bubble area and 0.37 of its share over the six strings.
- A cell's bubble (SAM3's box holding the picked box, the median of its six string pages)
  is 0.026 of the page at the median, quartile cuts 0.015 / 0.026 / 0.039, from 0.003 to
  0.194. 510 of the 512 new cells have one.
- The two meters, by bin. `bubble` is the share of the cell's two strings of the bin
  against its bubble area; `reads` is the bin's set B string against the cell's three set
  A strings.

  | bin | bubble | bubble, inside a scene | reads | reads, inside a scene |
  |---|--:|--:|--:|--:|
  | 2 – 4 | 0.281 | 0.111 | 0.388 | 0.240 |
  | 5 – 8 | 0.324 | 0.186 | 0.490 | 0.371 |
  | 9 – 12 | 0.377 | 0.285 | 0.482 | 0.309 |

  The two meters correlate at 0.503. Set B's share on both together, standardised
  coefficients (reads, log bubble area): 0.283 and 0.198, 0.404 and 0.165, 0.402 and 0.156.
- By the bubble's size, all 574 cells with a bubble:

  | bubble, share of the page | cells | 2 – 4 | 5 – 8 | 9 – 12 | glyphs drawn over asked |
  |---|--:|--:|--:|--:|--:|
  | 0.003 – 0.009 | 57 | 0.184 | 0.132 | 0.114 | 0.40 |
  | 0.009 – 0.015 | 86 | 0.288 | 0.210 | 0.184 | 0.61 |
  | 0.015 – 0.026 | 144 | 0.388 | 0.288 | 0.216 | 0.86 |
  | 0.026 – 0.039 | 143 | 0.455 | 0.417 | 0.279 | 1.09 |
  | 0.039 – 0.053 | 86 | 0.481 | 0.389 | 0.293 | 1.37 |
  | 0.053 – 0.194 | 58 | 0.468 | 0.386 | 0.297 | 1.67 |

- Pages whose picked box stands tall, by quartile of the bubble's height over width:
  0.04, 0.21, 0.84, 0.96.
- New cells under rules a cell could be admitted by (the floor is the first quartile cut):

  | rule | cells | scenes | 2 – 4 | 5 – 8 | 9 – 12 | letters outside the picked box |
  |---|--:|--:|--:|--:|--:|--:|
  | all | 512 | 128 | 0.386 | 0.316 | 0.234 | 2.83 |
  | bubble ≥ 0.015 | 387 | 122 | 0.434 | 0.362 | 0.263 | 2.89 |
  | and at most one of six pages with no box | 373 | 120 | 0.444 | 0.371 | 0.266 | 2.98 |
  | and at most 2 letters outside the picked box | 286 | 106 | 0.459 | 0.375 | 0.264 | 0.26 |
  | and a clean no-clause page | 182 | 90 | 0.435 | 0.363 | 0.251 | 0.20 |

  The third rule's 286 cells come with 38 of the training scenes' 64 under the same rule;
  189 of the 286 have a bubble over the median. A rule on the reads, counted on strings it
  did not pick by (bubble ≥ 0.015, at most 2 letters outside, set A share 0.3 or over):
  210 cells of 101 scenes, set B at 0.694 / 0.472 / 0.231 against all cells' 0.543 / 0.335
  / 0.167.
- The list (`bank_scenes.py --cells`, the config's `[bank]`): the third rule's counts come
  out with the floor at the first quartile cut as the cells hold it, 0.0153 (0.015 gives
  289 new cells), and `large` at the median, 0.0257. 324 cells of 121 scenes, 286 new of
  106 and 38 of 15 training scenes; 212 of them large, 189 new and 23.
  `output/cjk_rl/bank_scenes/bscene_1129_1150/bank.json`, the 106 scenes' prompts in
  `assets/bank_scenes.json` (both local). Written again the same day without the scenes
  whose prompt holds a token of the vocab pack (2001 and 2074, 8 cells, 6 of them large;
  2111 had no cell; the `~` of a title tag is the `~` row): 316 cells of 119 scenes, 278
  new of 104; 206 large, 183 new and 23. The SAM3 pass on `anime_tools` 0.18.1's
  `Sam3Grounder` gave the smoke run's 112 pages the same 191 boxes as before.
- Claude's read of the sheets `rows_000` and `rows_032` (the eight scenes of the smallest
  bubbles and the four of the largest; SAM3's boxes drawn, the labels visible): the red
  boxes sit on the bubbles on every page viewed, a page of several bubbles has each boxed,
  and the largest-bubble rows hold two pages with EN-like filler in the bubble.

## Interpretation

- New scenes nobody picked by hand read at about the training scenes' level, so the pool
  widens from 16 scenes of 8 folders to over a hundred without a hand screen. What they
  bring with them is text of their own: four times the letters outside the picked box.
- The bubble's size works as a floor and not as a scale. Under about 0.015 of the page a
  cell draws half the glyphs asked and reads badly at every length; over the median the
  read is flat and the page starts to letter more than was asked. Nothing in it is
  specific to a length: a small bubble is as bad for a short string as for a long one.
  The header's first branch is met in its letter (the shares rise with the bubble, inside
  a scene too), and a draw of strings onto cells by length's rank has no support beyond
  keeping long strings off the bottom quartile.
- A cell's own read of other strings is the stronger meter in every bin and carries most
  of what the bubble does. Three strings a cell give it, which the search already holds.
- The seed carries about two thirds of what a cell is, so admitting scenes and drawing a
  fresh seed a string would keep most of the pages the bank is meant to leave out.
- A bank of 286 cells on 8 000 strings is 28 strings a cell, where the micro arm had 8.
  The remaining two thirds of the candidates would bring it to about 9.

# The crop's move

## Facts

- `cropr_1129_1150`: 1 728 string pages of 72 of the search's scenes, 4.2 min, v8. Each
  page's detector boxes read on the crop the line cut until 11-29 (`wide`, 12 % a side)
  and on the reader's own (`tight`), both from the saved page.
  `results/20261129-1246-crop_read-cropr_1129_1150/` (local).

  | bin | pages | wide | tight | pages with a box at 0.6: wide / tight | tight over / under / level |
  |---|--:|--:|--:|--:|--:|
  | 2 – 4 | 576 | 0.384 | 0.391 | 464 / 465 | 36 / 31 / 509 |
  | 5 – 8 | 576 | 0.310 | 0.307 | 475 / 475 | 35 / 40 / 501 |
  | 9 – 12 | 576 | 0.231 | 0.230 | 487 / 490 | 62 / 75 / 439 |
  | all | 1 728 | 0.287 | 0.287 | 1 426 / 1 430 | 133 / 146 / 1 449 |

- The run's stored read (tight, on the page before it was saved): 0.287.
- `smoke_gate.toml`'s smoke ran through its end save and read on the tight crop
  (`results/20261129-1247-s1-smoke_smoke_gate/`, 24 groups, peak 11.63 GiB).
- Verdict on the counts: level.

## Interpretation

- The crop moves a page's read on one page in six and no count. The line's records before
  11-29 can be read beside those after it at the precision they were read at.
