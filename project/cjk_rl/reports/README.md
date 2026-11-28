# Reports — the runs done

Every run and probe of the line with its report, moved here from `plan.md` on 2026-11-28.
The sentence stage's reports are in this folder, the GRPO and glyph stages' in
`../archive/reports/`. What is running and what comes next is in [plan.md](../plan.md).

## Runs

Items 1 – 6 and their reports and configs are in `../archive/`. Solo is of 256 held-out pages
(16 glyphs, 4 read scenes, 4 seeds), the start rows first;
items 4 and 6 are of 2 624 (164 glyphs). The GRPO stage's runs (11-13) are in the line's
[README](../README.md), under its archive table.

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
