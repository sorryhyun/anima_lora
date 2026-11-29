# DRaFT-emb, sentence stage — each row taught on its own glyph inside a string

A draft (2026-11-29). [draft_emb.md](draft_emb.md) is the method on one glyph a caption;
this note collects what the line added or changed when the quote became a string: what each
piece is, the run or probe it came from, and what is still open. How a run goes step by step
is in [README.md](README.md) (Sentence RL), what comes next in [plan.md](plan.md), every run
in [reports/README.md](reports/README.md). The run at scale with the bank
(`sents_1129_1330`) ran; its counts are in the runs table and in
[sents_bank](reports/sents_2026_11_29.md), its sheets have no read.

## What a string adds

The glyph stage has one trained row a caption, so a render's whole loss is that row's, the
last step reaches what decides the glyph, and any bubble has room for it. A string breaks
each of the three:

- Credit. Every row of the quote is trained, and one loss on the box does not say which row
  a missed glyph belongs to.
- Reach. Which text a page letters is set in the step σ 0.75 → 0.5, before the one step the
  glyph stage differentiates. Where the bubble is and how the string stands are set earlier
  still.
- Room. A page drawn for no string in particular often has no place for a long one.

## What changed from the glyph stage

| | glyph stage (`src/g1.py`) | sentence stage (`src/s1.py`) | from |
|---|---|---|---|
| the quote | one glyph | a string of 2 – 12 kana and marks, the reader's labels | `probes/sent_strings.py` |
| rows trained a render | one | every row in the quote | – |
| loss | the glyph's cross-entropy on the picked crop | each glyph's cross-entropy on its own window | `sentw_1126_1528` |
| a glyph's place | the picked box | the peak of its token's cross-attention inside the box | `aloc_1126_1501` |
| backward | the last step, once a render | the last two steps, once a row | `tswap_1126_1209`, `sgrad_1126_1511` |
| what is not backed | a one-box page is not read (`skip_lone_read`) | a position the read already hits (`skip_hit`) | `sents_1126_1856` |
| a row's budget | steps a row, 4 groups a step | 16 renders that backed it a step, `max_steps` | `sents_1126_1856` |
| training pages | 16 scenes, new seeds | the bank's cells, a (scene, seed) screened for room | `bscene_1129_1150` |
| the read | a glyph alone (`solo`) | positions hit, the whole string, the kana alone | README |
| start rows | jp_v1's, or the shared start | kmix's (the glyph stage's rows) | `kmix_1126_1158` |
| reader | v7 on bf16, 12 % crop, hayai's term beside it | v8 on its fp32 stream, its tight crop, no second term | `rstream_1129_1340`, `cropr_1129_1150`, `sgrad_1128_1116` |
| graphs a step | one a render | one a render for all its rows (`one_graph`) | `gone_1129_1150` |

## The pieces

Each: what it is, then what was measured for it.

### Credit: the window loss

For each position of the string whose glyph has a row, the loss is the reader's
cross-entropy of that glyph alone on a square window around the place its own quote token
attends to (`src/loc.py`: blocks 13 – 15 at σ 0.75 and 0.5, the peak inside the picked box,
1.3 glyph sides). A row's windows are summed and pulled back alone, so a row takes the
gradient of its own glyph only.

- The string's cross-entropy on the box, through two steps, 400 groups: val positions hit
  0.345 → 0.331 of 288 pages (`sentm_1126_1331`, [sentm](reports/sentm_2026_11_26.md)).
- A row's renders agree on its direction at 0.032 on its glyph alone, 0.003 on a string's
  cross-entropy and 0.016 on its own positions' tokens (the last step, `sgrad_1126_1436`).
- A token's window holds its glyph on 0.335 of 1 744 tokens, another token's on 0.073
  (`aloc_1126_1501`). One adjacent pair in three shares a window.
- The window loss gives a row an agreement of 0.016 through two steps; every glyph's window
  summed and backed once gives −0.001 (`sgrad_1126_1511`).
- The micro arm on it, 400 groups: val positions hit 0.345 → 0.422, the kana alone
  351 → 345 of 656; passed, the user's verdict (`sentw_1126_1528`,
  [sentw](reports/sentw_2026_11_26.md)).

### The second step

The backward covers σ 0.75 → 0.5 → 0 (`back_steps = 2`, the user's call, 11-26). The two
steps' embedding cotangents are summed before the rows.

- With a render's text swapped at step k, the second text read alone at k = 0 / 2 / 3: a
  glyph on 80 / 71 / 14 pages, 2 glyphs on 63 / 46 / 10 (`tswap_1126_1209`,
  [sent_prep](reports/sent_prep_2026_11_26.md)).
- kmix's rows before any sentence training: the whole string alone on 86 of 384 pages
  (jp_v1's rows 23), none at 5 – 8 glyphs (`wread_1126_1207`, the same report).

### The cut and the budget

- A page's read is aligned to the string (a longest common subsequence over glyph keys,
  look-alikes of another script folded). A position on the alignment is a hit, and with
  `skip_hit` it takes no window and no backward: a glyph that reads stops being pushed on
  that page.
- A row steps when 16 renders that backed it are in. A render that leaves a row nothing to
  back counts in the row's score and not in its 16.
- `taper`, `[back]` and `near_score` guard a row by its own training-side score, as in the
  glyph stage. `max_steps` passes a row over at that many steps, and a string whose rows are
  all at the cap is no group.
- `sents_1126_1856` (`max_steps = 4`): 2 768 of the 8 000 strings were passed over, the
  first at string 669; the five rows most strings hold were at 4 steps by group 587; 481
  steps on 154 of 172 rows, none returned by `[back]`; the largest drift 0.104 row norms
  ([sents](reports/sents_2026_11_26.md)). `sentw_1126_1528` had no cap, and its `ー` drifted
  0.32 row norms.

### What the two steps do not reach

- A page's bubble is set by σ 0.75 and held by its (scene, seed) whatever the string
  (`lhold_1127_1851`, [layout_hold](reports/layout_hold_2026_11_27.md); the numbers are in
  draft_emb.md).
- A line break in the quote does not move the wrap: the read breaks after the asked glyph on
  0.024 / 0.024 / 0.063 of pages with none, a line feed, a literal `\n` (`qbreak_1126_1751`).
  A break row's gradient from the reader's line break has no shared direction across
  strings: −0.003 ± 0.003 through two steps, 0.004 ± 0.006 through four (`bgrad_1126_1806`,
  [sent_scale](reports/sent_scale_2026_11_26.md)).
- A page's own wrap as the label of a break's place: 24 pages kept of 480, the row's
  gradient across strings −0.004 ± 0.010 (`bplace_1128_1110`,
  [reader_v8](reports/reader_v8_2026_11_28.md)).
- String pages at the start rows stand wide on 250 and tall on 73 of 384, where the labels
  stand in columns ([sentm](reports/sentm_2026_11_26.md), second part).
- A clause of two strings draws one bubble: both strings read on 0 of 288 pages
  ([multi_read](reports/multi_read_2026_11_26.md)).

### The layout bank

The loop does not teach a layout; it chooses the pages the gradient is taken on. A cell is
a (scene, seed) with its bubble's size, and a string of 5 glyphs or more is drawn onto the
cells with a large bubble ([idea.md](idea.md)).

- The screen: a scene's four picked cells read four other strings at 0.520 of positions,
  all 256 cells at 0.459, four at random at 0.451 (`lscreen_1128_1206`).
- The micro arm, 512 strings an arm: val positions hit 0.347 (bank) and 0.353 (control)
  from 0.350, the pair −0.003 ± 0.018 over 36 strings, level. The training pages hit 0.478
  against 0.419 of positions, and the bank backed 1 461 row-renders against 1 575
  (`lbank_1129_1040`, `lctrl_1129_1040`, [layout_micro](reports/layout_micro_2026_11_29.md)).
- The scene search: 128 new text-free scenes hit 0.386 / 0.316 / 0.235 of positions at
  2 – 4 / 5 – 8 / 9 – 12 glyphs, the 16 training scenes 0.428 / 0.323 / 0.245; under a
  bubble of 0.015 of the page a cell draws 0.40 – 0.61 of the glyphs asked. The list in
  use: 316 cells of 119 scenes, 206 large (`bscene_1129_1150`,
  [bank_scenes](reports/bank_scenes_2026_11_29.md)).
- The bank is in the run at scale for the spread of prompts it gives (the user, 11-29), not
  on the micro arm's read.

### The reader and the backward under the loop

| change | measured | run |
|---|---|---|
| reader v7 → v8 | the same rows read 0.340 → 0.391 under v8_preview, 0.345 → 0.391 under v7 | `sread_1128_1110` |
| 12 % crop → the reader's tight crop | 0.287 and 0.287 of positions on the same boxes, level | `cropr_1129_1150` |
| bf16 → the fp32 stream the reader was trained on | a page's loss gradient 0.116 from fp32's against 0.246 (a bf16 repeat 0.010) | `rstream_1129_1340` |
| a second reader's term off (the user, 11-28) | a row's renders agree at 0.013 with it, 0.010 without | `sgrad_1128_1116` |
| one graph a step for a render's rows | 79 row gradients 0.0118 apart (the null 0.0123); a group 1.8 s against 2.4 s | `gcheck_1129_1150`, `gone_1129_1150` |

## The runs

Val strings' positions hit are of 288 pages. The first three rows were read by v7 with
hayai's term in the loss, the last two by v8 without it; a count is compared within one
reader.

| run | what | val positions hit | kana alone | verdict |
|---|---|---|---|---|
| `sentm_1126_1331` | the string's cross-entropy on the box, 400 groups | 0.345 → 0.331 | 351 → 354 of 656 | – |
| `sentw_1126_1528` | the window loss, a backward a row, 400 groups | 0.345 → 0.422 | 351 → 345 | passed |
| `sents_1126_1856` | at scale: 8 000 strings, `max_steps = 4` | 0.345 → 0.385 → 0.391 | 351 → 361 | – |
| `lbank_1129_1040`, `lctrl_1129_1040` | 512 strings on the bank's cells and on control cells | 0.350 → 0.347, 0.353 | 97 → 99, 101 of 164 | level |
| `sents_1129_1330` | at scale with the bank, `max_steps = 6` | 0.341 → 0.371 → 0.376 | 340 → 342 | – |

More of `sents_1126_1856` ([sents](reports/sents_2026_11_26.md)):

- By val string, the end minus the start: 0.048 ± 0.016 over 36 strings, 23 up and 10 down.
- The whole string with its marks: 9 → 14 pages, 13 of the 14 at 2 – 4 glyphs and one at
  5 – 8.
- At 5 – 8 glyphs, glyphs drawn over asked 0.94 → 1.07; counted in the closest box over the
  glyphs asked, glyphs the string holds drawn more often than it holds them 0.056 → 0.032,
  glyphs the string does not hold 0.513 → 0.635.
- The training side: a 4-step row's score of 16 by step 5.21, 5.13, 5.14, 5.44; training
  pages' positions hit by 1 000 groups 0.361, 0.360, 0.354, 0.372, 0.358.
- Claude's read of two sheets, arm labels not visible: neither row letters the string on
  any of the 16 pages. The user's sheets have no read recorded.

`sents_1129_1330` differs from `sents_1126_1856` in seven things at once (its config
header): `max_steps` 4 → 6, the bank's cells, the one-graph backward, no hayai term, the
norm 13 strings, v8 on its tight crop, and the fp32 stream.

## Open (the user's calls)

In [plan.md](plan.md), Open: a cap on a row's steps beside the guards, the mix of lengths
and strings over 12 glyphs, captions of several short strings, vertical lettering, the
backward halved by reading the loss off the σ 0.75 step's own x̂₀, and a label for a
break's place.

## Questions (Claude's)

Doubts about the stage, none of them measured unless a run is named. Each ends with the
check that would answer it.

1. Does the read follow how far the rows moved, more than how many strings they saw?
   `sentw_1126_1528` let its frequent rows take 10 steps or more and read 0.422;
   `sents_1126_1856` held every row to 4 steps over 13 times the groups and read 0.391;
   the two arms of 11-29 took 41 – 46 row steps in all and stayed at the start. If the gain
   is a curve over a row's drift, `max_steps` is the knob that matters and the string count
   past the cap buys nothing. Check: the val read against the rows' mean drift over the
   saves on disk, with `sents_1129_1330`'s two saves as the next points.
2. Why do the training pages not show the gain? Over `sents_1126_1856` the val read rose
   0.046 while the training pages' positions hit stayed at 0.36 and a row's own score at
   5.2 – 5.4 of 16. The val read is paired (the same strings, scenes and seeds at each
   save) and the training read is not. Check: in `sents_1129_1330` a large cell takes 33 or
   34 strings, so a cell's positions hit over the run is a paired series on the training
   side. The config reads a fall on it as worn cells; a rise would be the first learning
   curve of the stage.
3. Nothing in the loss speaks against text nobody asked for. The line's aim includes no
   invented dialogue. The window loss asks for a token's glyph where the token attends and
   `skip_hit` stops at a hit; neither sees a glyph outside the alignment. At 5 – 8 glyphs
   the glyphs a string does not hold went 0.513 → 0.635 while positions hit rose. The term
   for text outside the picked box is parked as a page term. Check: that count beside
   positions hit in every read, as a row of the gate and not a detail of one bin.
4. What does a window ask for where the glyph was not drawn? A glyph that is not drawn has
   no place, a token's window holds its glyph on a third of tokens, and with `skip_hit` the
   backward goes only to the missed positions, where the place is least sure. The loss then
   asks the reader for the glyph on whatever the peak landed on, often a neighbour's
   pixels. Check: a row's gradient agreement split by whether its window reads any glyph
   and by whether it shares the window with a neighbour (`probes/sent_grad.py`).
5. Are the rows the bottleneck for a whole string? Positions hit is what moved; a whole
   string at 5 – 8 glyphs went from 0 pages to 1. Order, count and room are not a row's to
   give, since a row is the same at every position. Check, with no render: the whole-string
   count at 5 – 8 on the screen's best cells (`lscreen_1128_1206`'s records). If the pages
   with the most room still letter almost no long string whole, the limit is on the
   denoiser's side, where the archived arm A (rows plus an llm_adapter LoRA) was aimed.
6. Does a glyph-stage row carry "alone"? The glyph stage rewards a glyph lettered by
   itself, and the stage starts from those rows. Check: a micro arm from jp_v1's rows plus
   the shared displacement beside one from kmix's rows.
7. The sentence rows on the base are not read at all. The transfer reads before the v2
   preview are not run (plan.md), and the cfg doubt of draft_emb.md's first question applies
   to a string at least as much as to a glyph.
