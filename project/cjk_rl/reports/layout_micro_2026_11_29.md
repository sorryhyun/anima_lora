# The layout bank's micro arm (2026-11-29)

`lbank_1129_1040` against `lctrl_1129_1040` (`src/s1.py`): step 2 of [idea.md](../idea.md)
at the size the user set (11-29: an arm in 30 min). Settings, question and gate are in the
two config headers, which differ in `[cells] set` alone. The counts are level, and so is
the user's read of two of the 36 sheets.

## Facts

- Both runs: kmix's rows, 512 strings on 64 cells (8 a cell), the reader v8 (`anime_tools`
  0.18.0's default), no hayai term. Training 17.8 min (bank) and 18.2 min (control), a job
  27 min, peak 13.07 GiB. `results/20261129-1127-s1-lbank_1129_1040/`,
  `results/20261129-1059-s1-lctrl_1129_1040/`, rows under `output/cjk_rl/g1/<run>/`
  (local).
- The first smoke stopped at `s1.py`'s `cfg["hayai_weight"]`, read by the window loss with
  hayai off; the key is now read with `.get`. The second smoke ran `[cells]` through its
  end save and read (`smoke_lbank_1129_1040`, 24 groups, the scenes in the list's order).
- Val strings, positions hit (36 strings, the 4 read scenes at seeds 0 and 1, 288 pages):

  | arm | 2 – 4 | 5 – 8 | 9 – 12 | all | whole string with marks | glyphs drawn over asked |
  |---|--:|--:|--:|--:|--:|--:|
  | start (either run) | 0.537 | 0.405 | 0.249 | 0.350 | 16 | 0.86 |
  | control `g0512` | 0.520 | 0.420 | 0.251 | 0.353 | 16 | 0.87 |
  | bank `g0512` | 0.503 | 0.436 | 0.237 | 0.347 | 13 | 0.92 |

- The two runs' `start` arms (the same rows rendered and read twice) hold the same reads on
  468 of their 468 pages.
- The end rows paired by page, bank minus control, a string its mean over its 8 pages
  (`probes/arm_pair.py`, `results/20261129-1127-arm_pair-lbank_1129_1040-lctrl_1129_1040/`,
  local):

  | bin | strings | mean ± se | over / under / level |
  |---|--:|--:|--:|
  | 2 – 4 | 12 | −0.022 ± 0.047 | 5 / 6 / 1 |
  | 5 – 8 | 12 | +0.023 ± 0.025 | 6 / 4 / 2 |
  | 9 – 12 | 12 | −0.012 ± 0.019 | 4 / 8 / 0 |
  | all | 36 | −0.003 ± 0.018 | 15 / 18 / 3 |

- The kana alone (scene 6, seed 0, 164 pages): 97 at the start, 99 (bank) and 101
  (control) at the end; the two end arms differ on 2 kana (の, ら). The same rows on the
  same scene and seed under v8_preview: 99 (`sread_1128_1110`'s start arm, another render).
- The training side, over a run's 512 groups:

  | | bank | control |
  |---|--:|--:|
  | positions hit, mean a group | 0.478 | 0.419 |
  | the same, groups 1 – 256 / 257 – 512 | 0.454 / 0.503 | 0.429 / 0.410 |
  | pages with no box | 6 | 19 |
  | row-renders (rows backed) | 1 461 | 1 575 |
  | row steps / rows stepped | 41 / 29 | 46 / 30 |
  | steps under full length (`taper`) | 8 | 4 |

  No row returned by `[back]`; the most steps a row took is 4 in both.
- Blind sheets of the two end arms, a val string a file (36): the arm_pair folder's
  `sheets/`, `key.json` the draw. Claude viewed one (`あたしゃ`), labels blind, and takes
  no verdict from it.
- The user's read (11-29), blind, of two sheets, a page pair a letter in the sheet's order
  (scene 6, 12, then 45, 15, seeds 0 and 1): `ーなに?` "abaa--a-", `あぐあぐ` "baab--b-".
  By `key.json` (A the control, B the bank on both): the control 6, the bank 4, neither 6
  of 16 page pairs.
- Verdict on the counts: level.

## Interpretation

- Neither arm left the start rows on the val pages (0.350 to 0.347 and 0.353), so the pair
  does not separate the bank from its control: at 41 – 46 row steps the training is under
  what 36 strings resolve. The config headers say as much of this size; level here is not
  a read of a longer arm.
- The screen's premise carries to v8 and to other strings on the training side: the bank's
  pages hit more positions and leave fewer pages with no box.
- With `skip_hit` a page that already reads backs fewer rows, so the bank spends fewer
  row-renders a string (1 461 against 1 575) and steps fewer rows. A longer bank arm pays
  for its cleaner pages in gradient count.
- The start arms agreeing page for page means a read's repeat is not what blurs the pair;
  the spread is across strings, and more val strings a bin is what narrows it.
- Kana alone under v8 stand where they did under v8_preview (97 against 99 of 164, two
  renders).
