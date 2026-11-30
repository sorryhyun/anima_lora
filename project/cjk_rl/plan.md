# Plan

What the line is doing now, what comes next, what is open and what is parked. How a run
goes is in [README.md](README.md); the runs done, with their numbers and verdicts, are in
[reports/README.md](reports/README.md) and the reports. A run's settings, question and gate
go in its config header (`configs/<handle>_mmdd_hhmm.toml`) when it is submitted, and this
file then names the run.

## Now (2026-11-29)

### Facts

- The line cuts the reader's tight crop from 11-29 (README, Rules); every count below was
  read on the 12 % crop. The same boxes read both ways hit 0.287 and 0.287 of positions
  (`cropr_1129_1150`, level; [bank_scenes](reports/bank_scenes_2026_11_29.md)).
- The bank's scene search ran at a third of its candidates (`bscene_1129_1150`, the
  user's size): 128 new scenes and the 16 training scenes at 4 seeds. New cells hit 0.386
  / 0.316 / 0.235 of positions at 2 – 4 / 5 – 8 / 9 – 12 glyphs, the training scenes'
  cells 0.428 / 0.323 / 0.245. Under a bubble of 0.015 of the page a cell draws 0.40 –
  0.61 of the glyphs asked; 286 new cells of 106 scenes pass a bubble of 0.015, at most
  one page of six with no box and at most 2 letters outside the picked box
  ([bank_scenes](reports/bank_scenes_2026_11_29.md)).
- The reader is v8 from 11-29 (`anime_tools` 0.18.0's default; the pin is 0.18.1 from
  11-29, the line on its `OcrReader.crop_rect` / `encode` and `Sam3Grounder`, a smoke of
  `smoke_gate.toml` the same before and after); the runs before it read
  under v8_preview ([reader_v8](reports/reader_v8_2026_11_28.md)) or v7. hayai's term is
  off (the user, 11-28: "ㅇㅋ hayai는 끄자"); `configs/smoke_gate.toml` holds the settings
  of a sentence run as they stand.
- The layout bank's screen ran (`lscreen_1128_1206`): 256 cells, a scene's four cells of
  the highest count on four strings read four other strings at 0.520 of positions, all
  cells at 0.459, four drawn at random at 0.451
  ([layout_screen](reports/layout_screen_2026_11_28.md)).
- Its micro arm ran at the size the user set (11-29: "arm당 30분으로 줄여서 결과를 본다음
  2번으로 진행하고 싶어"), 512 strings an arm from kmix's rows: `lbank_1129_1040` against
  `lctrl_1129_1040`, val positions hit 0.347 against 0.353 from 0.350 at the start, level
  on the counts ([layout_micro](reports/layout_micro_2026_11_29.md)). The user's read of
  two of its sheets: the control 6, the bank 4, neither 6 of 16 page pairs.

- The backward runs on one graph a step for a render's rows (`one_graph`; the user, 11-29:
  "main run 돌리기 전에 한번 테스트하고 결과 좋으면 main run에 반영하는걸로"): the row
  gradients inside the null, a group 1.8 s against 2.4 s
  ([one_graph](reports/one_graph_2026_11_29.md)). `smoke_gate.toml` holds the key. A run
  on it stopped where the first render to back a row backed one row; `s1.py` turns
  torch's donated buffers off under the key (the same report).
- The reader runs on the stream it was trained on (`reader_stream = "fp32_lean"`; the
  user, 11-29: "ocr 추론에도 적용하면 안되나? 그게 실제로 gradient quality를 바꿀텐데"):
  a page's loss gradient sits 0.116 from fp32's against bf16's 0.246, the reads at the
  same counts ([reader_stream](reports/reader_stream_2026_11_29.md)). Every run before
  it read and backed on bf16. From 11-29 evening it is `gd.Reader`'s default and a
  config needs no key (README, Rules).
- The bank's list is written and `s1.py` draws from it: 316 cells of 119 scenes, 206 of
  them large ([bank_scenes](reports/bank_scenes_2026_11_29.md)).
  `configs/sents_1129_1330.toml` is the run at scale's config; its smoke ran the two
  rounds on new scenes through the end save and read.
- The first submit of the run (job `20261129-133606-4fa58c`) stopped 12.4 min in, after
  its start read, on the loop's assertion that a caption's rows are its string's: scenes
  2001 and 2074 carry a title tag with an ASCII `~`, which the tokenizer gives the `~`
  row. `bank_scenes.py --cells` now leaves out a scene whose prompt holds a token of
  the vocab pack (2001, 2074 and 2111, which had no cell), and `s1.py` stops before its
  start read on such a scene, a smoke included. The 8 000 strings on their cells pass
  the assertion on the tokenizer alone.

### Interpretation

- At 512 strings neither arm leaves the start rows, so the bank is not separated from its
  control and is not adopted. Its premise holds on the training pages (0.478 of positions
  hit against 0.419), and with `skip_hit` those pages back fewer rows.

## Next

0. `kshape_1129_2135` ran (11-30, `reports/kshape_2026_11_30.md`): solo over the start on
   both read shapes, so by its header's rule the 4-step rows are the candidate start and
   `sents_1129_2240` runs from them. The user's calls on its read: the rows as a start
   (the sheets are theirs to read), わ (down, 18 → 7 of 32) and the small kana (still read
   as the full-size glyph alone on a page). The kanji's shifted start from these rows
   needs the displacement counted from jp_v1's rows (a CPU build, as kmix was).
0b. `bshape_1129_2240` ran (11-30; the user, 11-29: "sent 에서 사용할 layout bank 고르는거
   하자. 다만 사용할 해상도가 좀 다양화되긴 해야해. 현재의 1:1는... 50개만 쓰는걸로"):
   141 scenes × 8 ratios, 6 768 pages in 61.7 min, bubbles on 6 478. The list
   (`output/cjk_rl/bank_scenes/bshape_1129_2240/bank.json`, local): 586 cells of 122
   scenes, 290 of them large; a shape's cells 576 × 1024 44, 624 × 944 78, 656 × 896 73,
   704 × 832 61, 768² 50, 832 × 704 63, 896 × 656 69, 944 × 624 82, 1024 × 576 66. The 50
   square cells by `[bank.square]`'s rule (a cell a scene, the scene's best by positions
   hit, the 50 highest) are Claude's proposal; the list and the rule are the user's call.
   Not written up as a report yet (`results/20261130-0238-bank_scenes-bshape_1129_2240/`,
   local). `s1.py`'s `[cells]` takes a cell's shape; its read is still at 768².
0c. `sents_1130_0647` ran (11-30, 10 854 groups of its 12 000 strings,
   [sents_shape](reports/sents_2026_11_30.md)): the sentence run on that bank from
   kshape's 4-step rows, `max_steps = 16` (the user, 11-29: "그거 끝나면 마지막으로 sent도
   돌리자. 저번에 8000 max 6 이었던거같은데 12000 max 16으로 올리는걸로"), no `early` (the
   user, 11-30: "일단 지금거 결과 보고 생각하자"). It is `sents_1129_2240` again (stopped
   at string 8 624 on a dot run the pack leaves to T5, fixed in `s1.py`'s `in_pack`), so
   the two runs' reads at 6 000 groups are a twin. Val positions hit 0.355 → 0.397 →
   0.390 at 6 000 and the end; by string the end minus the start 0.033 ± 0.024 against a
   twin gap of 0.030 ± 0.024; the kana alone 383 → 369 → 362 of 656. The user on the
   read: "흠 일단 오케이". The blind sheets are unread.
1. The run at scale, with the bank: `sents_1129_1330` ran (11-29, 6 178 groups of its
   8 000 strings): val strings' positions hit 0.341 → 0.371 → 0.376 at 4 000 groups and
   the end, the kana alone 340 → 349 → 342 of 656
   ([sents_bank](reports/sents_2026_11_29.md)). Its blind sheets
   (`results/20261129-1650-s1-sents_1129_1330/sheets/`, local): the user read four
   (11-29; three katakana strings' at the start rows 10, the end rows 6, neither 8 of 24
   page pairs, and `なんじゃあこいつ` at 1, 4, 3), no verdict; the read decides whether the rows are the candidate of item 4. Proposed beside it and not
   decided: the same recipe with `max_steps = 12` (the same report, second part). What
   follows is how the run was set.
   Submitted 11-29 13:36 on the
   user's word ("바로 학습 시작하자") and again at 13:56 on the list without the two
   scenes (above; job `20261129-135601-b298ea`, its smoke `20261129-135416-1fb5f0`
   through the end save and read).
   `smoke_gate.toml`'s
   settings (`sents_1126_1856`'s recipe on the norm 13 strings, v8 on its tight crop, no
   hayai term, the one-graph backward, the reader on its fp32 stream) from kmix's rows with `max_steps = 6` and 8 000
   strings (the user, 11-29: "시작 row는 kmix, max_steps 는 음 .... 6 으로 하자 ㅋㅋ").
   - The bank (the user, 11-29, on `bscene_1129_1150`'s read: "286개 정도면 main run 6
     steps 일단 가나 문장 돌리기엔 뭐... 해볼만해보여. 이대로 메인런 plan 갱신하자"): a
     cell is in with a bubble of 0.015 of the page or over, at most one of its six
     string pages with no box, and at most 2 letters a page outside the picked box. 286
     new cells of 106 scenes. The clean no-clause page is not asked, and the other 256
     candidates do not run first.
   - The training scenes' 38 cells under the same rule join them (324 cells of 121
     scenes; 316 of 119 with scenes 2001 and 2074 out). This is Claude's default, not
     the user's word.
   - The draw: a string of 5 glyphs or more goes round the cells whose bubble is over the
     median (0.026 of the page; 189 of the 286 and 23 of the 38; 183 and 23 in the
     list as it stands), a string of 2 – 4 round all of them. On the run's 8 000 strings
     (3 217 of 2 – 4 glyphs, 4 783 longer) a large cell takes 33 or 34 strings and
     another cell 10 or 11.
   - Saves and reads at 4 000 groups and the end, on the read scenes as before (6, 12,
     45, 15; no cell is on their folders). Read as `sents_1126_1856` was: val strings'
     positions hit by length bin and the kana alone at the start rows and each save,
     blind sheets of the start rows against the end rows, the user's read. About 3.5 h
     (the config's header).
2. The rest of the bank's candidates (256 scenes in `assets/bscene_1129_1150.json`,
   about 75 min; `n = 384` goes on from the scenes on disk), if the run at scale shows
   cells worn by their 25 strings. Not planned.
3. A break's place: a label that does not need every line end read (the lines' glyph
   counts, the tokens' attention centres) is what `bplace_1128_1110` leaves to propose.
   Not designed.
4. Ship (the user, 11-26): the rows trained from kmix, if they read well, go out as a v2
   preview with the kana alone; kmix itself is not the release. The kanji come after, as a
   matter of scale, and do not hold the preview. The blind sheets of `sents_1126_1856` and
   the user's own renders on the pack (`anima_cjk_vocab_pack_jp_v1_sents`) have no read
   recorded.

Beside these: `sgrad_1129_1640` ran (the user, 11-29: "probe는 한번 해보자 혹시
모르니깐"), whether a row's windows can share a backward with other positions'. No
grouping keeps the row's direction (a row alone 0.013, with another position 0.002 –
0.003, one backward a render 0.002), so the backward a row stays
([sents_bank](reports/sents_2026_11_29.md), third part). Proposed from it and not decided:
a pair of micro arms on `back_steps` 1 against 2 (the step before the last adds no
agreement the probe can read), which would pay for `max_steps = 12`.

### The loss on the σ 0.75 step's own page

Facts:

- The user (11-29): the ×1 pixel head's range up to σ 0.75 has this line as a second
  purpose, a gradient at the step σ 0.75 → 0.5; the read of that step's page first, then
  the head, and the gradient looked at in a sentence smoke.
- The page reads and the head exists ([x0_page](reports/x0_page_2026_11_29.md)):
  VAE(step 2's x̂₀) hits 0.226 of val positions against the last step's 0.351
  (`xread_1129_1746`); the head `x1s75d_1129_1804` (σ 0.5 and 0.75 on m15v11;
  `models/pixel_heads/anima_pixel_decoder_turbo_s75.safetensors`, local) is 34.09
  dB from the VAE at step 2 on the policy's states and 35.36 at the last step
  (`xhead_1129_1804`).
- `s1.py` takes `pixel_head` and `early` (`"add"`: the window loss on step 2's page
  through that step alone, summed with the last page's part through the last step
  alone; `"only"`: step 2's part alone). `configs/smoke_early.toml` is its smoke
  (`--smoke`); it has not run (the user, 11-29: "4번은 안해도 돼").
- The last page's loss reaches step 2 through the last step's backward at an agreement
  across renders of 0.007 ± 0.005 (`sgrad_1126_1511`) and 0.000 ± 0.005
  (`sgrad_1129_1640`); the last step's own part reads 0.010 – 0.014.

- A row's gradient from that page (`sgrad_1129_1905`, the user, 11-29: "한번 체크해보자
  0.75에서 되나"; [x0_page](reports/x0_page_2026_11_29.md), third part): a glyph alone
  agrees across renders at 0.030 ± 0.006 on step 2's page and 0.025 ± 0.005 on the last,
  the two parts across renders at 0.026; a string's windows 0.007 ± 0.005 and 0.007 ±
  0.006, their sum (`"add"`) 0.017 ± 0.009 against `back_steps = 2`'s 0.010 ± 0.010.
  `probes/sent_grad.py` takes `early`.
- The glyph-stage pair on that page's loss (the user, 11-29: "let's keep going! or,
  maybe we can try control / treatment from kmix, not v1?";
  [x0_page](reports/x0_page_2026_11_29.md), fourth part): `kearly_1129_1930`
  (`early = "only"`) against `klast_1129_1930`, 16 kana from kmix's rows, 8 steps a row.
  Solo of 256 read pages: 187 at the start, 188 (`klast`) and 200 (`kearly`) at 8 steps,
  6 of the 12 on こ; spread unknown. `g1.py` takes `early`, `pixel_head` and `[start]`.
  The user's read (11-29): "일단은 glyph stage 에 early를 쓸 근거는 있다 정도?", and on
  あ, "영어 없이 깨끗하게 쓴 쪽은 early 라고 생각해". A group takes 3.37 s against 2.83.
- The gradient probe on each arm's end rows (`sgradl_1129_1935`, `sgrade_1129_1935`,
  seven rows, beside kmix's own renders of them): step 2's page hits 45 / 51 / 54 of a
  string's 188 positions (kmix's / `klast`'s / `kearly`'s rows); `win_early` 0.010 ±
  0.006 / 0.003 ± 0.003 / 0.014 ± 0.010, `win_prev` 0.004 ± 0.010 / −0.004 ± 0.002 /
  −0.003 ± 0.002.

Interpretation:

- A lone glyph's gradient on
  step 2's page is the last step's in agreement and direction. A string's is no clearer
  on that page than on the last.
- `"add"` costs a row what `back_steps = 2` costs it (two step backwards) and one more
  reader forward and backward a window; `"only"` costs what `back_steps = 1` costs. So
  the key is an arm beside the `back_steps` 1 against 2 pair above, read on the same
  counts, and what it is for is the signal at the step where a page's lettering is set
  (`tswap_1126_1209`), not the time.
- The pair's read, by `sgrade_1129_1935`'s rule: the three row sets (kmix's, `klast`'s,
  `kearly`'s) are level on a string's step 2 parts, so no sentence arm on `early` is
  proposed from it. A lone glyph's row is taught on step 2's page no worse than on the
  last; the read has no twin, so the 12 pages are not called a gain.
- A string's parts are weak where its glyph is off the page (under half of a string's
  positions hit against nine tenths of a lone glyph's, under every row set). On that
  reading the limit is set before σ 0.75, where neither page's loss reaches.
- Decided (the user, 11-29): the glyph stage's next rows, the kanji first, take
  `early = "only"` ("The kanji" under Open). No twin of the pair is planned.
- Open, the user's: whether the sentence smoke on `early` still runs, `"add"` or
  `"only"`, and whether a page with no text at step 2 (62 of 288) takes the detector's
  term there.

## Open (the user's calls)

The sentence stage:

- A cap on a row's steps beside the guards (frequent rows such as い, っ, ん, ー take many
  more steps than rare ones).
- The mix of lengths in the draw, and when strings over 12 glyphs come in.
- `♡` at ship: its row is left as jp_v1 has it; a fold of `♡` to `♥` in the pack would send
  both to the trained row.
- Captions of several short strings in one clause (the user, 11-26: "짧은 단어 여러개
  들어가는 케이스도 있으면 어떨까 해"). On the read scenes the model draws one bubble for
  two strings, and the pool's two-string templates draw two boxes whether one string or two
  are asked ([multi_read](reports/multi_read_2026_11_26.md)). Before it can go into the draw:
  scenes that draw a bubble a string (new text-free scenes screened by EN pairs, as
  `pscreen_1125_2306` screened the plain frame); the loss on such a page (each string on a box
  of its own by `reward.match`, and what a string with no box takes); its share of the groups.
- Vertical lettering (the user, 11-26): strings of three glyphs or more that are not SFX-like
  should come out in columns, with the prompt as it is; a label gives the way it stood
  (`orient`). Levers named and not tried: a render weighted by whether its box stands that
  way, `back_steps = 4`, scenes with tall bubbles. The tall pages' lower count is the model's
  lettering, not the reader's (the user, 11-26), so no reader-side fix comes first.

Before the v2 preview ships (from the archived glyph proposal's G3, not run): the rows
against jp_v1's in the ruler's frame on `m15v11` (`turbo_read.py`'s ruler part), on the base
and merged15 at 28 steps (rows that help the stack and hurt the base ship as a pack for that
stack), and the ruler's short bin for composition. The user's read of the sheets decides
each.

The kanji (after the kana sentences):

- 1 410 frequent kanji, 6 steps each from a start shifted by the mean displacement of kmix's
  rows (`[start_shift]`, `save = "mix"`): about 29 h of training, and a read of all of them
  22 560 renders an arm, about 3.3 h. At 4 steps (most of the kana's gain), or on the cheaper
  step under Parked, is the user's call. `skip_lone_read` takes about 0.17 s off a 3.04 s
  group; with `reader_compile` a group came to 2.90 s (`timeb_1126_1238`).
- The loss is `early = "only"` (the user, 11-29: "다음 glyph (kanji 등) 는 early ... 그걸로
  정리하자"; README, Rules). The times above are the last step's: a group under `"only"`
  took 3.37 s against 2.83 (`kearly_1129_1930`), and `early` does not take
  `skip_lone_read`.
- Not known, and the first kanji config's precondition: whether step 2's page alone
  teaches a row whose pages do not yet hold its glyph. The pair's rows were kmix's, which
  already wrote theirs (187 of 256 read pages solo at the start). On renders whose last
  page missed the glyph, `early` across renders read −0.032 ± 0.012 at kmix's rows (50
  renders of 6 rows) and +0.078 ± 0.009 at `kearly`'s (17 of 5), both splits made after
  the run. Claude's proposal: a micro of 16 kanji from the shifted start, `"only"`
  against the last step (about 32 min an arm), before the long run; the user's call.

- Page shapes (README, Rules: the user's calls of 11-29). `g1.py` takes `shapes` and
  `read_shapes`; shapes of 2 304 tokens or under share 768²'s graph and time; the reader
  is on `fp32_lean` in `g1.py` already (`gd.STREAM`). The kanji config takes
  `kshape_1129_2135`'s shapes and read.
- The read's size (README, Rules: shorter than `kshape_1129_2135`'s 42 min an arm).
  Decided (the user, 11-29): two read scenes in place of four, about 21 min an arm for
  the 164 kana at two shapes. Proposed by Claude, not decided: the two are 6 and 45 (45
  is the scene whose count moved with the page's ratio in `shape_1129_2120`); for the
  1 410 kanji a drawn sample of glyphs besides, the same sample at every save.
- A layout bank for this stage, proposed by Claude and not decided: the sentence bank's
  cells are a (scene, seed) at 768² and do not carry to another shape (a seed's noise is
  drawn at the page's shape), and a ratio moves a scene's count by up to 21 of 64
  ([shape_read](reports/shape_read_2026_11_29.md)), so the list would be (scene, shape)
  pairs, seeds free as now. `kshape_1129_2135`'s `groups.jsonl` gives the 16 training
  scenes' pairs with no further render; the bank's 119 scenes would need a screen (about
  45 min), the user's call.

The glyph stage's leftovers:

- The shapes the two scripts share (へ べ ぺ / ヘ ベ ペ) are look-alikes in a step's score
  (`near_score`) and are not folded; from 11-29 the small kana are handled the same way
  (README, Rules).
- The detector's misses on large one- and two-stroke glyphs (く ノ ヘ ロ ン), and how such
  pages are counted.
- The plain frame (the user, 11-25: no lettering without `speech bubble` on ComfyUI renders
  of the g2a pack): leave the kana on the bubble frame's recipe, or a plain-frame arm of its
  own scenes and share of renders. g2a's rows carry to plain captions at about EN's level;
  `mix_1125_2338` read under g2a's rows in both frames.

## Parked

- A step that shrinks with the mean gradient's norm (the user left it out, 11-25); the step
  tapers by the row's training-side count instead.
- A term for text outside the picked box, for rows that double their glyph. It is a page term,
  which the rules leave out; offered on 11-26, not taken up.
- The no-box term off for a row once its glyph reads; offered on 11-26, not taken up.
- The shared part kept as its own vector that every row's renders train: the cheaper step the
  kanji may need.
- G1's permuted-label control: not run.
- The x_3 cache: set for the runs after the micro arm and dropped the same day (the user,
  11-25). Its cost is not measured.
- The GRPO stage's other arms (A: rows plus an llm_adapter LoRA; R-credit; the SFX track):
  [archive/proposal.md](archive/proposal.md). Its arm D is what the line runs now.
