# Reports — the runs done

Every run and probe of the line with its report (moved here from `plan.md` and the line's
README on 2026-11-28): the runs in order, the report files, and what the reports say. The
sentence stage's reports are in this folder, the GRPO and glyph stages' in
`../archive/reports/`. What comes next is in [plan.md](../plan.md); how the method works is
in the line's [README](../README.md).

## Runs

Items 1 – 6 and their reports and configs are in `../archive/`. Solo is of 256 held-out pages
(16 glyphs, 4 read scenes, 4 seeds), the start rows first;
items 4 and 6 are of 2 624 (164 glyphs). The GRPO stage's runs (11-13) are in the
archive table below.

| item | what | run | report | number | verdict |
|---|---|---|---|---|---|
| – | G0a – c: the tagless frame, the terms' spread, the pixel head against the VAE | `probes/glyph_g0.py` | [glyph_g0](../archive/reports/glyph_g0_2026_11_25.md) | pixel head against VAE: sign test p ≥ 0.19 on every term | – |
| – | the scene pool and the crossed grid | `probes/glyph_scenes.py` | [glyph_scenes](../archive/reports/glyph_scenes_2026_11_25.md) | 25 of 128 candidates selected; solo EN 0.57, hiragana 0.27, kanji 0.05 | – |
| 1 | G-D's path, and G0d | `g0d_1125_1119` | [gd_g0d](../archive/reports/gd_g0d_2026_11_25.md) | the last step's ce gradient five decades over Adam's ε (bar: two) | passed |
| 2 | G1's micro arm: 16 rows, 8 steps | `g1micro_1125_1148` | [g1micro](../archive/reports/g1micro_2026_11_25.md) | solo 59 → 132 | adopted on the user's read |
| – | hayai v2.7 beside the tuned reader | `hayai_1125_1234`, `g0h_1125_1243` | [reader_pair](../archive/reports/reader_pair_2026_11_25.md), [hayai_g0](../archive/reports/hayai_g0_2026_11_25.md) | hayai counts the micro arm 60 → 125; the two row gradients' cosine 0.21 | – |
| – | the reader side of a group, timed | `room_1125_1324` | [reader_room](../archive/reports/reader_room_2026_11_25.md) | 0.75 s a group | – |
| – | `reader_compile` + `skip_lone_read` in the loop, the read's ce a group and its saves on threads | `timea_1126_1240`, `timeb_1126_1238`, `timec_1126_1247` | [reader_room](../archive/reports/reader_room_2026_11_25.md), third part | a training group 3.25 → 2.90 s, a read group 2.20 → 1.99 s | – |
| – | a one-box training page left unread (`skip_lone_read`) | `room_1125_2155`, `lone_1125_2200` (smoke) | [reader_room](../archive/reports/reader_room_2026_11_25.md), second part | read 0.317 → 0.148 s a group; same box and image gradient on 256 of 256 pages | – |
| 3 | G1 long: 16 rows, 24 steps, hayai's term | `g1long_1125_1335` | [g1long](../archive/reports/g1long_2026_11_25.md) | solo 59 → 136 → 175 → 199 at 8, 16, 24 steps | adopted on the user's read |
| – | the 24-step rows on the base model, sign prompt | `sign_1125_1504` | [g1long](../archive/reports/g1long_2026_11_25.md), second part | 4 glyphs, 2 seeds | – |
| 3b | the row line: the rows' walk, their place in the table, forward reads | `line_1125_1517`, `line_1125_1527` | [row_line](../archive/reports/row_line_2026_11_25.md) | solo at twice the 8-step displacement 122, at the other rows' mean displacement 112, at a drawn direction 59 | – |
| 3c | G1 from the shared start: 16 rows, 8 steps | `g1shared_1125_1538` | [g1shared](../archive/reports/g1shared_2026_11_25.md) | solo 112 → 148 → 156 at 0, 4, 8 steps (hayai 104 → 147 → 167) | adopted on the user's read |
| 4 | G2a: the 81 hiragana and the 83 katakana, 6 steps from the shared start, small kana folded | `g2a_1125_1642` | [g2a](../archive/reports/g2a_2026_11_25.md) | solo 743 → 1 322 → 1 686 → 1 785 at the start, the shifted start, 4, 6 steps (hayai 835 → 1 420 → 1 762 → 1 840) | – |
| – | g2a's rows read with no bubble tag | `plain_1125_2249` | [plain](../archive/reports/plain_2026_11_25.md) | 16 rows, solo of 256 plain pages 22 → 93; on scene 35 0 → 4 of 64 | – |
| – | EN words on the same scenes, both frames | `enplain_1125_2258`, `enbubble_1125_2258` | [plain](../archive/reports/plain_2026_11_25.md) | 16 words, solo of 256: plain 71, bubble 104 | – |
| – | the plain screen: new scenes by their EN count with no bubble tag | `pscreen_1125_2306` | [pscreen](../archive/reports/pscreen_2026_11_25.md) | 160 scenes, EN solo 0.205; 24 at 8 of 16 or more | – |
| – | 16 rows in the plain and bubble frames on 12 of the plain screen's scenes, 6 steps | `mix_1125_2338` | [mix](../archive/reports/mix_2026_11_26.md) | solo of 512 a frame, this run against g2a's rows: plain 202 against 238, bubble 297 against 329 | – |
| 6 | G2b: the kana from jp_v1's rows, 16 steps, with `taper`, `[back]`, `near_score` | `g2b_1126_0058` | [g2b](../archive/reports/g2b_2026_11_26.md) | solo 743 → 1 118 → 1 393 → 1 566 → 1 716 at 4, 8, 12, 16 steps (g2a 1 686 and 1 785 at 4 and 6); rows against g2a's 6-step rows 64 up, 76 down | – |
| – | the crops the two readers split on | `split_1126_0910` | [g2b](../archive/reports/g2b_2026_11_26.md), second part | 2 002 crops: hayai only 1 308, tuned only 694 | – |
| 7 | the kana rows: g2b's 16-step rows with ten of g2a's (っ え グ ざ ヂ の な ゥ や at 6 steps, ヒ at 4) | `kmix_1126_1158` (`archive/probes/rows_mix.py`) | – | ten rows where g2b reads 5 or more of 16 under g2a | adopted on the user's read |
| 7 | kana strings on jp_v1's and kmix's rows, forward only | `wread_1126_1207` | [sent_prep](sent_prep_2026_11_26.md) | the whole string alone 23 → 86 of 384 pages, none at 5 – 8 glyphs | – |
| 7 | a render's text swapped at a step | `tswap_1126_1209` | [sent_prep](sent_prep_2026_11_26.md) | B alone at k 0 / 2 / 3: a glyph 80 / 71 / 14, 2 glyphs 63 / 46 / 10 | – |
| 7 | a clause of two or three short strings, on the read scenes and on the pool's two-string templates | `wmulti_1126_1252`, `enmulti_1126_1258`, `tread_1126_1306` | [multi_read](multi_read_2026_11_26.md) | kana pairs with both strings read: 0 of 288 pages on the read scenes, 0 of 96 on the templates | – |
| 7 | the sentence micro arm: 400 groups of kana strings from kmix's rows, the backward over two steps | `sentm_1126_1331` | [sentm](sentm_2026_11_26.md) | val strings' positions hit 0.345 → 0.331 of 288 pages; kana alone 351 → 354 of 656 | – |
| 7 | which way the micro arm's string pages are lettered | `probes/orient_read.py` on `sentm_1126_1331` | [sentm](sentm_2026_11_26.md), second part | start rows: 73 tall, 250 wide of 384 | – |
| 7 | a row's gradient a render: its glyph alone, a string, its own positions' tokens | `sgrad_1126_1436` | [sentw](sentw_2026_11_26.md), second part | renders of a row agree at 0.032 / 0.003 / 0.016 (last step) | – |
| 7 | a quote token's cross-attention as its glyph's place | `aloc_1126_1501` | [sentw](sentw_2026_11_26.md), third part | a token's window read holds its glyph on 0.335 of 1 744 tokens, another token's 0.073 | – |
| 7 | the gradient of a glyph read on its attention window | `sgrad_1126_1511` | [sentw](sentw_2026_11_26.md), fourth part | 0.016 through two steps; every glyph's window summed −0.001 | – |
| 7 | the sentence micro arm on the window loss, a backward a row | `sentw_1126_1528` | [sentw](sentw_2026_11_26.md), fifth part | val strings' positions hit 0.345 → 0.422 of 288 pages (sentm 0.331); kana alone 351 → 345 of 656 | passed |
| 7 | a line break in the quote: none, a line feed, the literal backslash-n | `qbreak_1126_1751` | [sent_scale](sent_scale_2026_11_26.md), second part | the read breaks after the asked glyph on 0.024 / 0.024 / 0.063 of the pages with a box | – |
| 7 | the reader's line break as a break row's gradient, through four steps | `bgrad_1126_1806` | [sent_scale](sent_scale_2026_11_26.md), fifth part | renders of different strings agree at −0.003 ± 0.003 (the last two steps), 0.004 ± 0.006 (all four) | – |
| 7 | the same from a space's row: the pack's U+3000, T5's `▁` | `bgradw_1126_1815`, `bgradt_1126_1815` | [sent_scale](sent_scale_2026_11_26.md), last part | all four steps: 0.000 ± 0.003, −0.002 ± 0.003; the read breaks after the asked glyph on 0 and 2 of 96 | – |
| 7 | a page's own wrap as the label of a break's place: the denoising error by place, and its gradient on a break row | `bplace_1126_1840` | [sent_scale](sent_scale_2026_11_26.md), last part | 17 pages kept of 480; the error at the true place under another place's on 0.560 / 0.577 / 0.578 of the pairs (a row, a line feed, the literal spelling; null 0.513 / 0.496 / 0.481); the row's gradient across strings −0.012 ± 0.014 | – |
| 7 | the sentence run at scale: 8 000 strings at a seed, 64 renders a row, the window loss | `sents_1126_1856` | [sents](sents_2026_11_26.md) | val strings' positions hit 0.345 → 0.385 → 0.391 of 288 pages at 4 000 groups and the end (sentw 0.422); kana alone 351 → 361 of 656 | – |
| – | what fixes a page's bubble: the (scene, seed), the string, the steps before σ 0.75 | `lhold_1127_1851` | [layout_hold](layout_hold_2026_11_27.md) | own pages' picked boxes within 0.1 of the side: 0.80 – 0.83 at one (scene, seed), 0.18 – 0.20 at another seed; a k = 2 swap page's bubble IoU 0.97 to A's, 0.64 – 0.68 to B's | – |
| 7 | the break-place probe on the run at scale's rows | `bplace_1126_2131` | [sents](sents_2026_11_26.md), last part | 5 pages kept of 144 when stopped | stopped at 36 of 120 strings |
| 8 | the glyph stage's reader-split crops read by v8_preview | `output/cjk_rl/reader_split/split_1126_0910/reread_v8_1128/` (local) | [reader_v8](reader_v8_2026_11_28.md) | 2 002 crops: ニ read 二 on 44 of 47 (v7 44), ユ read 그 on 1 of 19 (v7 12) | – |
| 8 | the run at scale's rows read under v8_preview, the key with the look-alike fold | `sread_1128_1110` | [reader_v8](reader_v8_2026_11_28.md), third part | val strings' positions hit 0.340 → 0.391 of 288 pages at kmix's rows and the end rows (v7 0.345 → 0.391) | – |
| 8 | the break-place probe on the run at scale's rows, to its end | `bplace_1128_1110` | [reader_v8](reader_v8_2026_11_28.md), fourth part | 24 pages kept of 480; the row's gradient across strings −0.004 ± 0.010 | – |
| 8 | the window loss's two readers backed apart | `sgrad_1128_1116` | [reader_v8](reader_v8_2026_11_28.md), last part | a row's renders agree at 0.013 with hayai's term, 0.010 on the tuned reader's alone (ten rows, paired 0.003 ± 0.005) | – |
| 9 | the layout bank's screen: 16 training scenes × 16 seeds on eight long strings | `lscreen_1128_1206` | [layout_screen](layout_screen_2026_11_28.md) | positions hit on the four check strings: a scene's four picked cells 0.520, all 256 cells 0.459, four at random 0.451 | – |
| 10 | the layout bank's micro arm: 512 strings on the screen's `bank` cells against its `control` cells, from kmix's rows, the reader v8 | `lbank_1129_1040`, `lctrl_1129_1040` (`probes/arm_pair.py`) | [layout_micro](layout_micro_2026_11_29.md) | val strings' positions hit 0.350 → 0.347 (bank), 0.353 (control) of 288 pages; bank minus control over 36 strings −0.003 ± 0.018; kana alone 97 → 99, 101 of 164 | level |
| 11 | one graph a step for a render's cotangents (`one_graph`), against a graph a cotangent on the same renders | `gcheck_1129_1150`, `gone_1129_1150` (smokes) | [one_graph](one_graph_2026_11_29.md) | 79 row gradients: relative difference 0.0118 (the null 0.0123); a group 1.8 s against 2.4 s, peak 11.63 against 12.04 GiB | passed |
| 12 | the bank's scene search: 128 new text-free scenes and the 16 training scenes × 4 seeds on a no-clause page and six strings, SAM3's bubble boxes | `bscene_1129_1150` | [bank_scenes](bank_scenes_2026_11_29.md) | positions hit at 2 – 4 / 5 – 8 / 9 – 12 glyphs: new cells 0.386 / 0.316 / 0.235, the training scenes' 0.428 / 0.323 / 0.245; a cell's share against its bubble area 0.28 – 0.38, against its read of other strings 0.39 – 0.49 | – |
| 12 | the same boxes read on the 12 % crop and on the reader's tight crop | `cropr_1129_1150` | [bank_scenes](bank_scenes_2026_11_29.md), second part | 1 728 pages: positions hit 0.287 and 0.287; tight over / under on 133 / 146 pages | level |
| 13 | the reader's loss gradient on a page against fp32: bf16 and the fp32 stream v8 was trained on | `rstream_1129_1340` | [reader_stream](reader_stream_2026_11_29.md) | 96 pages: relative distance 0.246 on bf16, 0.116 on `fp32_lean` (a bf16 repeat 0.010); reads as fp32's 87 and 92 of 96 | passed |
| 14 | the sentence run at scale with the bank: 8 000 strings on 316 cells, 96 renders a row, v8 on its tight crop and stream | `sents_1129_1330` | [sents_bank](sents_2026_11_29.md) | val strings' positions hit 0.341 → 0.371 → 0.376 of 288 pages at 4 000 groups and the end (6 178), the end minus the start by string 0.028 ± 0.017; kana alone 340 → 342 of 656 | – |
| 14 | a row's windows on a backward shared with other positions' | `sgrad_1129_1640` | [sents_bank](sents_2026_11_29.md), third part | a row's renders agree at 0.013 on its own windows, 0.002 – 0.003 with the nearest or farthest other position's, 0.002 with every position's; the missed positions alone 0.028 | – |
| 15 | the page at the σ 0.75 step's own x̂₀, read beside the last step's | `xread_1129_1746` | [x0_page](x0_page_2026_11_29.md) | 288 pages: positions hit 0.226 on VAE(step 2's x̂₀), 0.351 on VAE(last), 0.341 on the head's last page | passed |
| 15 | a pixel head at σ 0.5 and 0.75 on m15v11, read on the same renders as the policy's head | `x1s75d_1129_1804` (`project/pixel_decoder/configs/`), `xhead_1129_1804` | [x0_page](x0_page_2026_11_29.md), second part | the head against the VAE at step 2: 27.41 → 34.09 dB, at the last step 35.74 → 35.36; step 2's page hits 0.234 of positions (the VAE's 0.226) | passed |
| 15 | a row's gradient from the σ 0.75 step's own page, a glyph alone and in a string | `sgrad_1129_1905` | [x0_page](x0_page_2026_11_29.md), third part | renders of a row agree at 0.030 on that page and 0.025 on the last (a glyph alone), 0.007 and 0.007 (a string's windows); the two pages' parts across renders 0.026 and 0.010 | – |
| 15 | a lone glyph's row taught on the σ 0.75 step's own page (`early = "only"`) against the last page, 16 kana from kmix's rows, 8 steps | `kearly_1129_1930`, `klast_1129_1930` | [x0_page](x0_page_2026_11_29.md), fourth part | solo of 256 read pages: 187 at the start, 188 on the last page's loss, 200 on step 2's page's (6 of the 12 on こ); spread unknown | level |
| 15 | a row's gradient on the two pages at each arm's end rows, seven rows beside kmix's | `sgradl_1129_1935`, `sgrade_1129_1935` | [x0_page](x0_page_2026_11_29.md), fourth part | a string's positions hit on step 2's page 45 / 51 / 54 of 188 (kmix's / `klast`'s / `kearly`'s rows); `win_early` 0.010 / 0.003 / 0.014, `win_prev` 0.004 / −0.004 / −0.003 | level |
| – | kmix's 16 kana rows read on pages of other ratios inside 768²'s tokens (forward only) | `shape_1129_2120` | [shape_read](shape_read_2026_11_29.md) | solo of 256: 187 at 768², 191 and 200 on 624 × 944 and 576 × 1024, 164 and 173 on 944 × 624 and 1024 × 576; read scene 45 is 44 → 23 of 64 on both wide pages; spread unknown | – |
| – | the 164 kana from kmix's rows, 4 steps on `early = "only"`, pages of 15 ratios, small kana as themselves | `kshape_1129_2135` | [kshape](kshape_2026_11_30.md) | solo of 2 624, start → 4 steps: 1 556 → 1 651 at 768², 1 490 → 1 626 at 624 × 944; the 20 small kana 13 → 9 and 14 → 12 of 320; spread unknown | – |
| 14 | the sentence run on pages of nine ratios from kshape's 4-step rows: 12 000 strings, `max_steps = 16` (`sents_1129_2240`, the same config stopped at 6 000 groups, is its twin) | `sents_1130_0647` | [sents_shape](sents_2026_11_30.md) | val strings' positions hit 0.355 → 0.397 → 0.390 of 288 pages at 6 000 groups and the end (10 854); the end minus the start by string 0.033 ± 0.024, twin gap at 6 000 0.030 ± 0.024; kana alone 383 → 369 → 362 of 656 | level |

- The glyph pair of item 15 (`kearly_1129_1930`): the counts read level; the user's read
  (11-29) is that there are grounds for `early` in the glyph stage, あ cleaner under it.
- Item 15's verdicts are Claude's reads against the bar each config header fixed before
  the read; the user's read of the sheets is not recorded.
- The verdicts on items 2, 3 and 3c are the user's, in each report's Facts. Item 3c's is the
  call for item 4: the shared start at 6 steps.
- `sentw_1126_1528`'s verdict is the user's (11-26), given on the counts with one of the 36
  blind sheets read (4 pages to 4); in the report's Facts.
- kmix is a data build, no arm: the ten rows where g2b's 16-step solo is under g2a's 6-step
  solo by 5 or more of 16 under both readers, taken from g2a on the user's read of their ten
  blind sheets (11-26: "다 그대로 가져와도 되겠다", "히는 4스텝"); the config header holds
  the counts.
- hayai's term at weight 0.2 is the user's call (11-25), made on the two hayai reports.
- Item 4 ran on the user's calls (11-25): 6 steps a row from the shared start, the two
  scripts in one run, and the small kana folded onto their full-size glyphs (`fold_small`)
  after a first submit (`g2a_1125_1630`) was stopped 6 min in. Its 28 rows in a group (17 not
  learned, 9 past their glyph, 12 a reader's problem) are in the report.
- Item 6's full sheets (g2a's 6-step rows against g2b's 16-step rows, 164 files, sent 11-26):
  no read recorded beyond kmix's ten.

## Reports

### This folder (the sentence stage)

| report | runs | what |
|---|---|---|
| [sent_prep](sent_prep_2026_11_26.md) | `wread_1126_1207`, `tswap_1126_1209` | kana strings on kmix's rows; a render's text swapped at a step; the quote's characters and the labels |
| [multi_read](multi_read_2026_11_26.md) | `wmulti_1126_1252`, `enmulti_1126_1258`, `tread_1126_1306` | a clause of two or three short strings: no kana pair page of 288 with both read |
| [sentm](sentm_2026_11_26.md) | `sentm_1126_1331` | the sentence micro arm on the string's cross-entropy: val positions hit 0.345 → 0.331; pages wide where labels stand in columns |
| [layout_hold](layout_hold_2026_11_27.md) | `lhold_1127_1851` | a (scene, seed) holds the bubble's place across strings; the bubble is set by σ 0.75 |
| [sentw](sentw_2026_11_26.md) | `sgrad_*`, `aloc_1126_1501`, `sentw_1126_1528` | the window loss and its micro arm: val positions hit 0.345 → 0.422; passed |
| [sent_scale](sent_scale_2026_11_26.md) | `qbreak_1126_1751`, `bgrad*_1126_18*`, `bplace_1126_1840` | before the run at scale: line breaks in the quote, a break row's gradient, a page's own wrap as label (17 pages of 480) |
| [reader_v8](reader_v8_2026_11_28.md) | `sread_1128_1110`, `bplace_1128_1110`, `sgrad_1128_1116` | the line under v8_preview: val positions hit 0.340 → 0.391 (v7 0.345 → 0.391); ニ read 二 on 44 of 47 lone crops; 24 break pages kept of 480; a row's renders agree at 0.013 with hayai's term and 0.010 without |
| [layout_screen](layout_screen_2026_11_28.md) | `lscreen_1128_1206` | the layout bank's screen: a scene's four picked cells read the check strings at 0.520, all 256 cells at 0.459 |
| [layout_micro](layout_micro_2026_11_29.md) | `lbank_1129_1040`, `lctrl_1129_1040` | the layout bank's micro arm at 512 strings an arm, under v8: val positions hit 0.347 against 0.353 (start 0.350); the training pages hit 0.478 against 0.419 |
| [one_graph](one_graph_2026_11_29.md) | `gcheck_1129_1150`, `gone_1129_1150` | the backward on one graph a step: the row gradients inside the null, a group a quarter shorter, no memory added |
| [bank_scenes](bank_scenes_2026_11_29.md) | `bscene_1129_1150`, `cropr_1129_1150` | the bank's scene search: new scenes read at the training scenes' level; the bubble's size as a floor (under 0.015 of the page a cell draws half the glyphs asked); the crop's move from 12 % to the reader's tight crop, level |
| [reader_stream](reader_stream_2026_11_29.md) | `rstream_1129_1340` | the reader on its training stream (`reader_stream`): a page's gradient 0.116 from fp32 against bf16's 0.246 |
| [sents_bank](sents_2026_11_29.md) | `sents_1129_1330`, `sgrad_1129_1640` | the run at scale with the bank: val positions hit 0.341 → 0.376, kana alone 340 → 342; a row's step read from the log (its drift walks as directions with no shared part); the probe on a shared backward |
| [x0_page](x0_page_2026_11_29.md) | `xread_1129_1746`, `x1s75d_1129_1804`, `xhead_1129_1804`, `sgrad_1129_1905`, `kearly_1129_1930`, `klast_1129_1930`, `sgradl_1129_1935`, `sgrade_1129_1935` | the σ 0.75 step's own page: the string reads there at 0.64 of the last step's count; a pixel head for that step, 34.09 dB to the VAE on the policy's states; `s1.py`'s `early` key, not run in a sentence loop; a row's gradient from that page (a glyph alone 0.030 against the last step's 0.025, a string 0.007 against 0.007); a glyph pair on that page's loss (solo 200 against 188 of 256, start 187) and the probe on its rows |
| [shape_read](shape_read_2026_11_29.md) | `shape_1129_2120` | kmix's kana rows at 2:3 and 9:16, both ways, on 2 304 tokens: solo by shape, by read scene and by glyph, the picked box's size a shape |
| [kshape](kshape_2026_11_30.md) | `kshape_1129_2135` | the kana rows after 4 steps on mixed page ratios: the read at 768² and 624 × 944 by arm, kana size, read scene and glyph, the training log by shape and scene, わ's and ゃ's sheets |
| [sents_shape](sents_2026_11_30.md) | `sents_1130_0647`, `sents_1129_2240` | the sentence run on pages of nine ratios, 12 000 strings, `max_steps = 16`: val positions hit 0.355 → 0.390 against a twin gap of the same size, kana alone 383 → 362 (hiragana); the training pages by shape |
| [sents](sents_2026_11_26.md) | `sents_1126_1856`, `bplace_1126_2131` | the run at scale: val positions hit 0.345 → 0.391 (sentw 0.422), kana alone 351 → 361; its rows as a pack; the break-place probe on them, stopped |

### `../archive/reports/` (the GRPO and glyph stages)

| report | runs | what |
|---|---|---|
| [ruler_turbo](../archive/reports/ruler_turbo_2026_11_13.md) | – | the 64-string ruler on base / merged14 / merged14 + v3: the soup loses the string, the turbo is a fair proxy |
| [p0](../archive/reports/p0_2026_11_13.md) | – | GRPO's P0: sampler (SDE a = 0.7), group spread, cost of one update |
| [p1](../archive/reports/p1_2026_11_13.md) | – | P1: 300 GRPO groups on the rows change nothing on the ruler |
| [reward_reader](../archive/reports/reward_reader_2026_11_13.md) | – | the reader beside the update: int8 / fp8 dropped, group-batched read, tuned reader only |
| [position_read](../archive/reports/position_read_2026_11_25.md) | – | the ruler's reads aligned per bubble: hits by position, substitutions, the EN references |
| [turbo_read](../archive/reports/turbo_read_2026_11_25.md) | – | fresh renders on `m15v11`: the ruler at four seeds, a kanji grid |
| [glyph_g0](../archive/reports/glyph_g0_2026_11_25.md) | – | the tagless frame with and without `speech bubble`, the terms' spread, the pixel head against the VAE |
| [glyph_scenes](../archive/reports/glyph_scenes_2026_11_25.md) | – | the scene pool picked by render (25 of 128), every glyph on four scenes |
| [gd_g0d](../archive/reports/gd_g0d_2026_11_25.md) | `g0d_1125_1119` | G-D's path built and checked: memory, seconds, the row gradient's size and direction |
| [g1micro](../archive/reports/g1micro_2026_11_25.md) | `g1micro_1125_1148` | 16 rows, 8 steps: solo 59 → 132 of 256 |
| [reader_pair](../archive/reports/reader_pair_2026_11_25.md) | `hayai_1125_1234` | hayai v2.7 beside the tuned reader on g1micro's pages: solo 60 → 125 |
| [hayai_g0](../archive/reports/hayai_g0_2026_11_25.md) | `g0h_1125_1243` | hayai's cross-entropy on G1's path: the two row gradients' sizes and cosine |
| [g1long](../archive/reports/g1long_2026_11_25.md) | `g1long_1125_1335`, `sign_1125_1504` | 16 rows, 24 steps: solo 59 → 136 → 175 → 199; the rows on the base model in a sign prompt |
| [reader_room](../archive/reports/reader_room_2026_11_25.md) | `room_*`, `lone_1125_2200`, `time{a,b,c}_*` | the reader side of a group timed; `skip_lone_read`; `reader_compile`: a group 3.25 → 2.90 s |
| [row_line](../archive/reports/row_line_2026_11_25.md) | `line_1125_1517`, `line_1125_1527` | a step against a walk on noise; the rows at twice their displacement (122) and at the others' mean displacement (112) |
| [g1shared](../archive/reports/g1shared_2026_11_25.md) | `g1shared_1125_1538` | from the shared start: solo 112 → 148 → 156 at 0, 4, 8 steps |
| [g2a](../archive/reports/g2a_2026_11_25.md) | `g2a_1125_1642` | the 164 kana, 6 steps from the shared start: solo 743 → 1 322 → 1 686 → 1 785 of 2 624 |
| [plain](../archive/reports/plain_2026_11_25.md) | `plain_1125_2249`, `en{plain,bubble}_1125_2258` | g2a's rows with no bubble tag: 22 → 93 of 256; EN words 71 (bubble 104) |
| [pscreen](../archive/reports/pscreen_2026_11_25.md) | `pscreen_1125_2306` | 160 scenes by their EN count with no bubble tag: 0.205 of renders |
| [mix](../archive/reports/mix_2026_11_26.md) | `mix_1125_2338` | 16 rows trained in both frames: under g2a's in both (plain 202 / 238, bubble 297 / 329 of 512) |
| [g2b](../archive/reports/g2b_2026_11_26.md) | `g2b_1126_0058`, `split_1126_0910` | the kana from jp_v1's rows, 16 guarded steps: solo 743 → 1 716; 2 002 crops the two readers split on |

## What the reports say

The glyph stage:

- 16 rows read alone on 59 of 256 held-out pages before and on 136, 175 and 199 after 8, 16
  and 24 steps ([g1long](../archive/reports/g1long_2026_11_25.md)). On the base model in a sign prompt
  (8 renders) the trained rows letter one clean glyph.
- A step's direction is mostly noise, and the noise costs little; twice the step loses. A
  trained row keeps its length and its neighbours and turns about 15°; part of the turn is
  common to all rows, and that part alone lifts a row that spent no render
  ([row_line](../archive/reports/row_line_2026_11_25.md)).
- From the shared start a row needs 4 – 6 steps fewer, and a row that already reads can be
  pushed past its glyph by the fixed step ([g1shared](../archive/reports/g1shared_2026_11_25.md)).
- The 164 kana rows read alone on 0.28 of held-out pages before, 0.50 at the shared start and
  0.68 after 6 steps ([g2a](../archive/reports/g2a_2026_11_25.md)); from jp_v1's rows with no shared
  start, 0.65 after 16 guarded steps, and a few (え, っ, の) do not start
  ([g2b](../archive/reports/g2b_2026_11_26.md)).
- Without the `speech bubble` tag the rows read at about EN's level, and the model letters
  EN on a fifth of plain pages ([plain](../archive/reports/plain_2026_11_25.md),
  [pscreen](../archive/reports/pscreen_2026_11_25.md), [mix](../archive/reports/mix_2026_11_26.md)).

The sentence stage:

- kmix's rows already carry into short strings, and the read falls with length; most of what
  a page letters is set in the step σ 0.75 → 0.5 ([sent_prep](sent_prep_2026_11_26.md)).
- A clause of two strings draws one bubble with the two strings' kana mixed, in EN as well
  ([multi_read](multi_read_2026_11_26.md)).
- The string's cross-entropy through two steps moves nothing; string pages come out wide where
  the labels stand in columns ([sentm](sentm_2026_11_26.md)).
- A glyph's cross-entropy on its own attention window moves the read of strings
  ([sentw](sentw_2026_11_26.md)).
- A line break in the quote does not move the wrap, and the reader's line break gives a break
  row no shared direction ([sent_scale](sent_scale_2026_11_26.md)).
- A (scene, seed) holds a page's bubble across strings, and the last two steps' text does
  not move it ([layout_hold](layout_hold_2026_11_27.md)).
- At 64 renders a row the window loss lifts the read of strings less than the micro arm did
  and leaves the kana alone where they were; the row budget ends the run before the strings
  do ([sents](sents_2026_11_26.md)).
- Under v8_preview the run at scale's rows read as they did under v7, a lone ニ is still 二
  to the reader, and hayai's term adds no agreement to a row's window gradient
  ([reader_v8](reader_v8_2026_11_28.md)).
- A cell's read of long strings is its own on strings it was not picked on, inside a scene
  as well ([layout_screen](layout_screen_2026_11_28.md)).
- At 512 strings an arm neither the bank's cells nor the control's move the read of val
  strings off the start rows; the bank's training pages hit more positions and back fewer
  rows ([layout_micro](layout_micro_2026_11_29.md)).
- Scenes nobody picked by hand read strings at the hand-picked scenes' level and letter
  more text of their own; a cell's bubble size is a floor for every length, and its read
  of other strings is the stronger meter. The reader's tight crop reads as the 12 % crop
  did ([bank_scenes](bank_scenes_2026_11_29.md)).

## Records with no report of their own

Kept from planning, to 2026-11-26.

- The return replayed on logged scores (the rows then move as logged): drop 4 with no floor,
  with `over` 0.5, and drop 6 with `over` 0.5 give 21, 18 and 11 returns on
  `g1long_1125_1335`'s 384 steps, 5, 3 and 3 on `g1shared_1125_1538`'s 128 (あ at step 8
  under each).
- Two things were filed as "past the glyph". A row that reads is moved a full step by the few
  renders that fail (ぬ in `g1long_1125_1335`: 14 – 16 of 16 at steps 12 – 16, 7 – 11 at
  steps 21 – 24). A row that doubles its glyph (タ, ミ, こ in `g2a_1125_1642`) never read over
  9, 6 and 4 of 16 on the training side.
- `reader_attn = "sdpa"` was added to `g2a_1125_1642`'s config on 11-26: it ran before
  FlashAttention 2 became the default, and `start_from` compares the key.
- g2a's 6-step rows as a pack (the user, 11-25): `anima_cjk_vocab_pack_jp_v1_g2a`
  (`models/vocab_packs/`, local; linked into ComfyUI's `models/vocab_packs` for
  `AnimaVocabPackLoader`), baked from the run's `rows.pt` onto `anima_cjk_vocab_pack_punct`
  with `scripts/toolkits/bake_vocab_pack.py --glyph_route`. It is `jp_v1` with the 164 kana
  rows replaced (no other row and no routing map differs).
- `sents_1126_1856`'s end rows as a pack (the user, 11-26):
  `anima_cjk_vocab_pack_jp_v1_sents`, baked and linked the same way from the run's
  `rows.pt`. It is `jp_v1` with 170 rows replaced: the 164 kana and `ー 。 、 ~ … ♥`.
- `sents_1129_1330`'s end rows as a pack (the user, 11-29):
  `anima_cjk_vocab_pack_jp_v1_sents_1129`, baked and linked the same way; the same 170
  rows replaced.
