# cjk_rl — OCR-reward training of the JA vocab-pack rows

The line teaches the Japanese rows of the CJK vocab pack to letter what a caption asks for.
A row is one row of the T5-side embedding table that the pack adds to `llm_adapter.embed`,
one row a glyph. The rows are trained on a loss an OCR reader takes on the model's own
renders, with the 4-step turbo student as the generator. The target is sentence fidelity:
the asked string, in order, at its length, with no invented dialogue around it.

This file describes how the method works and holds the line's rules. What comes next is in
[plan.md](plan.md); every run done, with its report and numbers, is in
[reports/README.md](reports/README.md). [draft_emb.md](draft_emb.md) is a note on the
method (the conditions it rests on, open points, related work),
[draft_emb_sent.md](draft_emb_sent.md) the same for the sentence stage (a draft), and
[idea.md](idea.md) a proposal for the sentence stage.

## The method

```
caption ──► rows ──► LLM adapter ──► DiT, 4 Euler steps ──► pixel head ──► page
            ▲                         (σ 1 → 0.9 → 0.75 → 0.5 → 0)           │
            │                                                                ▼
            └──── gradient through the last one or two steps ◄──── detector + OCR reader's loss
```

- Trained: the rows of the glyphs in the run, nothing else. A row as the model sees it is
  its pack row (`anima_cjk_vocab_pack_punct`) plus a delta; the delta starts at jp_v1's
  (`seed_1008`) or at an earlier run's rows. Lengths are in row norms, the mean norm of a
  pack row (206.26).
- Frozen: the DiT (`m15v11`: merged15 plus the turbo v1.1 delta), the pixel head, the text
  detector (AnimeText) and the reader.
- The generator is the distilled student, not the base model. Its last step alone covers σ
  0.5 → 0, where a glyph's strokes are still open, so one or two differentiated steps reach
  what decides the glyph. The student and the base read the same table, so a row taught on
  the student is used on the base at its ordinary sampler.
- The reward is not a sampled score. The reader's cross-entropy of the asked text on the
  crop where it was drawn is differentiated back to the rows (the line calls this path
  G-D). The line began with GRPO on a scalar read (`src/grpo.py`); that stage moved
  nothing and its records are in `archive/`.

Two stages share this path and differ in what a caption holds and which row a loss
belongs to: the glyph stage (one trained glyph a caption) and the sentence stage (a string,
every row in it trained).

## What every run does

Code: `src/gd.py` (`Policy`: the render and its step-by-step backward; `Reader`: the read
and the loss on a page tensor).

1. Render. The caption is `<scene>. Text reads as "<text>".`, the scene a text-free scene
   prompt with `speech bubble` in it and no text tag (the bubble frame). A scene prompt
   holds no token of the vocab pack (`glyph_scenes.pack_tokens`): every pack row of a
   caption is taken as its quote's. 4 Euler steps, cfg
   1, shift 3, 768² (a glyph run with `shapes` draws each group's page from a list of
   ratios at about 2 300 tokens), decoded by the pixel head. The steps run with no graph and every
   step's input is kept.
2. Read. The page is read as any page is: the detector finds the boxes and the reader
   reads each. One box is picked (`gd.pick`): among boxes read at confidence 0.6 or over,
   the one closest to the asked text; with none at 0.6, the best of the rest.
3. Loss. A page with a box takes the reader's teacher-forced cross-entropy of the asked
   text on the crop cut from the page tensor. A page with no box takes −log of the
   detector's top text score, its signal to draw at all. Nothing is asked of the rest of
   the page.
4. Backward. The image's cotangent goes back one step at a time: a differentiated step is
   run again with a graph on its saved input, and its cotangent is pulled to the text
   embedding and, where an earlier step follows, to that step's input. One step's graph is
   alive at a time. The embedding's cotangent goes through the LLM adapter to the rows.
5. Row step. A render's gradient on a row is clipped to a norm of 0.12 and added to the
   row's sum. When 16 renders that hold the row are in (`accum`), their mean joins the
   row's momentum (0.7) and the row moves 0.03 row norms against the momentum's direction,
   whatever the gradient's size. With `max_steps` a row at that many steps is passed over.
6. Guards. The cross-entropy keeps falling after a glyph reads and the step has a fixed
   length, so a row is stopped by its own training-side count. A step's renders are drawn
   at the row as it stood before the step, so their count reads that row. Each guard is
   off when absent from a config.
   - `near_score`: a read of a look-alike (the same kana with another voiced mark, へ / ヘ
     across the scripts, and in a glyph run without `fold_small` the kana's other size)
     counts that much of an exact read in the step's score.
   - `taper`: the step's length is 0.03 row norms times min(1, 2 (1 − score / renders)):
     full while half the renders or fewer read, none when all of them do.
   - `[back]`: a row whose score over its last 2 steps falls more than `drop` under its
     best 2-step score returns to the row it stood at then, with its momentum cleared.
     With `over` a 2-step score is a best only above that share of its renders.
7. The read of record. Scenes are 25 text-free prompts picked by render
   (`assets/glyph_scenes.json`), split by artist folder into 16 training scenes and 4 read
   scenes. A run reads its start rows and its saves on the read scenes at fixed seeds, by
   the sampled read and not by the loss, and writes blind sheets (the arms as rows A / B in
   a drawn order).

The reader runs on FlashAttention 2 (`reader_attn`) and, with `reader_compile`, compiled
for the loss forward and backward. It runs on the fp32 residual stream it was trained on
(`fp32_lean`), read and loss alike, in every loop and probe of the line;
`reader_stream = "bf16"` in a config is the all-bf16 model `anime_tools` loads by
default. A second reader's term (hayai v2.7 on the same crop,
`hayai_weight`) is in the code and off (Rules).

## Glyph-level RL (`src/g1.py`)

The unit is one glyph: the quote holds one trained row, so a render's whole loss belongs
to that row.

- A group is one glyph on one training scene at 4 seeds. A pass is every (glyph, training
  scene) once, shuffled, each pass on new seeds; a row steps after 4 of its groups.
- Only the last step (σ 0.5 → 0) is differentiated, once a render. The three steps before
  it run as one forward each for the group.
- The loss is the reader's cross-entropy of the glyph on the picked crop, or the
  detector's term.
- With `early = "only"` (and a `pixel_head` trained at σ 0.75) the loss is read on the
  page of the step before the last, the head's image of that step's own x̂₀, on the last
  page's picked box, and backed through that step alone; the last step then runs without
  a graph, for the read the guards count. `"add"` sums the two pages' parts.
- `[start]` begins the rows at a saved run's (`whole`: every row that run holds).
- `[start_shift]`: part of what a row learns is common to all rows (letter one glyph,
  plainly, alone). A row can begin at its start plus the mean displacement of an earlier
  run's rows, its own left out, and then needs fewer steps of its own.
- `fold_small`: a small kana drawn alone cannot be told from its full-size glyph, so with
  this key the pair is one glyph to the loss and the read. Every glyph run up to 11-29 had
  it. Without it a small kana is its own target and the other size is a look-alike
  (`near_score`); the runs from `kshape_1129_2135` on are set so (Rules).
- `shapes`: a group's page is drawn round a list of shapes by its glyph, its scene and
  the pass, so a row meets each ratio in turn and a scene is drawn at each. Shapes inside
  768²'s tokens share its compiled graph and its time. `read_shapes` are the shapes the
  read runs every page at; `groups.jsonl` holds a line a training group with its scene
  and shape.
- `skip_lone_read`: a training page with one box is not read, since the box is the pick
  either way.
- The read: every glyph on the read scenes at 4 seeds. A page counts as `solo` when a box
  reads exactly the glyph, `on_page` when some box holds it, and carries `extra`, the
  letters read beyond the glyph's. The next glyph's `solo` on the same pages is the null.

A lone glyph is the unit the reader is surest of, and still not every glyph can be decided
alone: a small kana against its full size, the shapes the two scripts share, a katakana
against the kanji of its shape (ニ and 二). Those need a string around them.

## Sentence RL (`src/s1.py`)

The quote holds a string and every row in it is trained. The stage starts from the glyph
stage's rows. Its problem is credit: a string's cross-entropy on the box spreads over every
row in the quote, and renders then agree on no row's direction. The stage gives each glyph
a loss of its own on the place its own token draws.

- Rows: the 164 kana and the marks that have a row (`ー`, `。`, `、`, `～`, the dot run,
  `♥`, `「`, `」`). `!` and `?` are T5's own tokens. A small kana is trained as itself.
- Strings: the OCR reader's training labels as its rule normalises them, lengths 2 – 12,
  kana and marks only, the ruler's 5-grams and `$CHARACTER_REF_EXCLUDE` held out
  (`probes/sent_strings.py` → a local file the config names). `[draw]` leaves out strings
  heavy in `ー` / `~`. The read's strings come from the reader's val split and are in no
  train label.
- A group is one string on one training scene at `train_seeds` seeds. A string is drawn
  once and the scenes go round. With `[cells]` a string is rendered on a cell of a list,
  a cell a (scene, seed) picked by `probes/layout_screen.py` or `probes/bank_scenes.py`,
  and the list's scenes are the training scenes. A cell can hold a page shape of its own
  (`[scene, seed, W, H]`); without one its page is 768². The strings go round the list in their
  order; with `long_set` a string of `long_from` glyphs or more goes round that set's
  cells and a shorter one round `set`'s.
- Where a glyph is (`src/loc.py`). During the render a hook keeps the cross-attention from
  the image tokens to each quote token that has a row, on blocks 13 – 15 at the steps σ
  0.75 and 0.5. A glyph's place is the peak of its token's map inside the picked box, and
  its window is a square around it of 1.3 glyph sides, the side taken from the box and the
  string's length.
- What the page already reads. The picked box's read is aligned to the string (a longest
  common subsequence over glyph keys): a position on the alignment is a hit, a position
  only a look-alike holds is near. A glyph key (`s1.key`) folds a dot run to `…`, either
  heart to one, a long dash to `ー`, and a same-shape glyph of another script to its kana
  (`s1.LOOK`: 二 as ニ, 3 as ろ, 그 as ユ).
- The loss (`loss = "window"`, `window_rows = "each"`). For each position of the string
  whose glyph has a row, the reader's cross-entropy of that glyph alone on its window. With
  `skip_hit` a position the page's read already hits takes no window and no backward. A
  page with no box takes the detector's term, to every row in the quote.
- The backward covers the last two steps (`back_steps = 2`, σ 0.75 → 0.5 → 0), a backward
  a row: a row's windows are summed and pulled back alone, so the row takes the gradient
  of its own glyph only. The two steps' embedding cotangents are summed before the rows.
- With `one_graph` a render's rows go back through one graph a step: the step's forward
  runs once a render, and each row's cotangent takes a backward on it. The run turns
  torch's donated buffers off, which a compiled graph backed more than once needs.
- With `early` (off in every sentence run so far) the windows are also read on the page of the
  step before the last: the pixel head's image of that step's own x̂₀, from a head
  trained at σ 0.75 (`pixel_head`), each row's windows backed through that step alone.
  `"add"` sums it with the last page's part, which then goes back through the last step
  alone; `"only"` leaves the last page's part out. The last page is what is read,
  picked and scored either way.
- A row steps when 16 renders that backed it are in, whatever strings they were. A render
  that leaves a row nothing to back (every position of its glyph hit) is in the row's
  score and not in its 16. With `max_steps` a string whose rows are all at the cap is
  passed over and is no group, so a run can end under its `groups`.
- A row's score for the guards: over the step's renders, the positions of its glyph the
  aligned read hits, a look-alike counting `near_score`.
- The read, at the start rows and each save: val strings by length (2 – 4, 5 – 8, 9 – 12),
  train labels the run did not train on, and the 164 kana alone. Per class and length: the
  whole string alone with and without its marks, the positions hit, the glyphs drawn over
  the glyphs asked. Blind sheets, a val string a file.
- `[reread]` makes a config read another run's saves on its own pages and train nothing;
  `--read_end` reads a finished run's last rows.

What the two differentiated steps do not reach: where the bubble is and how large, how
many bubbles a page has, and whether a string stands in rows or columns are set before σ
0.75, and a line break in the quote does not move where a page wraps. The stage therefore
teaches the glyphs of a string on whatever layout the render gives. The layout bank of
[idea.md](idea.md) chooses which layouts the gradient is taken on; it does not train one.

## Rules

Every read is the tuned PaddleOCR-VL-1.6 reader (`anime_tools.ocr.reader.OcrReader`, the
package's default: v8 from 2026-11-29, v8_preview on 11-28, v7 before); stock VL16 is not a reader. A
count is compared within one reader's reads.

The reader is given a detector box as it was trained on it: `anime_tools`' tight margin
(4 px at most), the one `OcrReader.crop_rect` gives, in the read (`Readers(tight=True)`) and in the loss (`gd.Reader.rect`). The
user, 2026-11-29: "crop 여백은 음.... 그냥 바꾸자. 학습된 모델과 동작을 맞추는게
맞는거같아". Every read before that, under any reader, was on 12 % of the box a side, and
`cropr_1129_1150` read the same boxes both ways at one level (0.287 of positions on
each). The window loss's crop is the attention window and did not change.

The reader runs on its training stream, `fp32_lean`, unless a config says otherwise
(`gd.STREAM`; the user, 2026-11-29: "ㅇㅇ fp32_lean 으로 하자"). A config written
before that with no `reader_stream` key ran on bf16; run again, it takes the new default.

The glyph stage's next rows (the kanji and what follows) are taught on the σ 0.75 step's
own page, `early = "only"`, in place of the last step. The user, 2026-11-29: "다음 glyph
(kanji 등) 는 early, 그러니까... 기존 0.5->0 에서 0.75->0.5 만 학습하는게 되려나? 그걸로
정리하자". What it rests on: `kearly_1129_1930` against `klast_1129_1930`
([x0_page](reports/x0_page_2026_11_29.md), fourth part), kana rows that already wrote
their glyph.

The glyph stage's pages take many ratios, and the read of record is 768² and one tall page
(624 × 944). The user, 2026-11-29: "토큰만 … 상한으로 두고 ratio를 다양화하면 어떨까
싶어", the cap "2300? 정도로", "9:16 16:9 사이에서 조금 더 다양화하자. 세로형도 있으면
좋아", "세로 하나 뭐 추가해서 read of record 하면 되겠네". What it rests on:
`shape_1129_2120` ([shape_read](reports/shape_read_2026_11_29.md)).

A glyph run's read is sized smaller than `kshape_1129_2135`'s, which took about 42 min an
arm (164 glyphs × 4 scenes × 4 seeds at two shapes). The user, 2026-11-29: "read가 40분이나
걸리는건 좀... 다음에 할땐 좀 줄이자", "scene은 어차피 held out 이니까 scene 2개로
줄이자": the next glyph run reads on two of the four read scenes.

A small kana is not folded onto its full-size glyph: it is trained and read as itself, and
the other size counts as a look-alike. No other fold or reader-side repair for look-alikes
is planned (the lone ニ read as 二, ろ as 3). The user, 2026-11-29: "작은 가나는 가나랑
완전히 동일취급하지 말고, 음... '유사하게' 취급하는 방식이 있었던것 같은데 그걸로 하자.
그리고 다른 기존의 유사 취급 방식 (issues.md) 은 버리자. 어차피 문맥에 따라 알아서 ocr
모델이 그래디언트 주는걸로 확인했으니". `s1.key()`'s fold of a same-shape glyph of another
script (`s1.LOOK`) is still in the sentence loop's counts.

The line (the user's calls, 2026-11-13):

- The goal is the intended sentence (order, length, no invented text), not crisper glyphs.
  Rewards and reads are sequence-level. SFX is in scope and needs a style guard.
- Prompt pool: every caption with a JA text / SFX clause, only the quoted strings swapped. It
  holds out the ruler's images and 5-grams and the `$CHARACTER_REF_EXCLUDE` tags. No rating
  filter.
- Rows can learn order: order reaches the DiT through the adapter's RoPE over the T5 stream.
- For GRPO (archived): SDE a = 0.7; arm A starts with the `src/grpo.py` fixes (summed log π,
  G 16 – 24) and is a sample-count fallback, not an order fix.

The glyph stage (the user's calls, 2026-11-25 – 26):

- G-D is the arm; GRPO on the glyph reward is out.
- Scenes come from artists whose captions hold little text, or from captions that had no OCR
  clause, picked by the relaxed rule of
  [glyph_scenes](archive/reports/glyph_scenes_2026_11_25.md). Training and read scenes are split by
  artist folder.
- A box read under a confidence of about 0.6 counts as nothing drawn. A page with no box
  takes the detector's own score as its signal to draw.
- No page term in the loss. No x_3 cache.
- hayai v2.7's cross-entropy on the same crop at weight 0.2 (two readers for robustness),
  for the runs up to 11-26. Off from 11-28 (the user, on `sgrad_1128_1116`: "ㅇㅋ hayai는
  끄자"): a config leaves `hayai_weight` out, and the read then has no hayai count.
- The shifted start is not read as an arm of its own (`read_shift = true` reads it).
- A row is guarded by its own training-side count: `taper`, `[back]` with `over` 0.5,
  `near_score` 0.5.
- Words are real words only, no random strings.

The sentence stage (the user's calls, 2026-11-26):

- Kana words and sentences come before the kanji.
- The read's strings come from the reader's val split and are in no train label.
- The backward covers the last two steps.
- Every page is read (`skip_lone_read` does not apply: the breaks and the score need it).
- A sentence run's read does not need the blind sheets (the user, 2026-11-29, after four
  of `sents_1129_1330`'s sheets went the way of the reader's positions hit on each: "적어도
  align되는건 맞긴하네 metric이랑 내가 보는거랑", "blind가 필수는 아닌거같아"). The counts
  are reported as the read; the sheets are still written and the user reads them when
  they want to.

## Files

- [plan.md](plan.md) — where the line stands, what comes next, what is open, what is parked.
- [reports/README.md](reports/README.md) — every run and probe done, with its report, number
  and verdict; the report files; what the reports say.
- [issues.md](issues.md) — what was found and is not fixed or planned yet.
- [draft_emb.md](draft_emb.md) — the method as a note: the conditions it seems to need,
  open points, related work.
- [draft_emb_sent.md](draft_emb_sent.md) — the same for the sentence stage, a draft: what
  the stage added to the glyph stage's method, the run each piece came from, open questions.
- [idea.md](idea.md) — the layout bank for the sentence loop.
- `src/` — the loops and the path (below).
- `probes/`, `reports/` — the sentence stage's, and the probes the live code imports or
  the open items use.
- `configs/` — the configs [plan.md](plan.md) names (running, queued, a parent of one of
  those, or a record an open item rests on), the standing smokes and kmix's build. A
  run's settings, question and gate are its config's header. A config whose run is
  reported and that the plan no longer names is in `archive/configs/` (the user,
  2026-11-29: "configs 정리좀 하자"); `g1.config_file()` finds either.
- `archive/` — the GRPO and glyph stages' records: the superseded proposals, the sentence
  stage's planning file, `archive/reports/`, `archive/configs/` and `archive/probes/`
  (probes no live code imports). Archived probes are not kept runnable where they sit;
  `git mv` one back to run it.
- `assets/` — scene prompts (`glyph_scenes.json`, `plain_scenes.json`, `bank_scenes.json`,
  gitignored) and small run inputs.
- `results/` (gitignored) — one directory a probe run; renders under `output/cjk_rl/`.

### src/ and probes/

| file | what |
|---|---|
| `src/pool.py` | P1's prompt pool: training captions with each quoted OCR string swapped for another of its length → `output/cjk_rl/pool/pool.json` |
| `src/reward.py` | GRPO's read terms: r_seq over every asked string (one bubble each), g_p over all of them |
| `src/grpo.py` | the GRPO loop (arm R) |
| `src/gd.py` | G-D's path: the policy with a step-by-step backward to the rows; the reader's cross-entropy and the detector's score on a page tensor |
| `src/g1.py` | the glyph loop and its read |
| `src/s1.py` | the sentence loop and its read |
| `src/loc.py` | a glyph's place on a generated page from the quote tokens' cross-attention |
| `probes/turbo_read.py`, `position_read.py` (CPU) | the render and read every loop and probe imports; the ruler and a kanji grid on `m15v11` (the transfer read before the v2 preview); the ruler's reads per position |
| `probes/glyph_g0.py`, `glyph_scenes.py` | the frame, captions and scenes the loops import |
| `probes/grpo_p0.py` | GRPO's P0; `turbo_read.py` takes its SDE sampler |
| `probes/plain_scenes.py` | scenes screened by their EN count (the screen a multi-string scene pool would reuse) |
| `probes/base_sign.py` | a save's rows on another model of the ruler's table, in a prompt of its config (the transfer read) |
| `probes/row_line.py`, `g2_rows.py` (CPU) | a run's saved rows read with no training (`wread_1126_1207` ran on it); a run's rows sorted into the plan's groups with labelled sheets |
| `probes/layout_hold.py` | own and swapped-text pages with each page's boxes and bubble kept: what a (scene, seed) and the early steps fix of a layout |
| `probes/layout_screen.py` | the layout bank's screen: every (training scene, seed) on the same long strings, and the cell lists `s1.py`'s `[cells]` takes |
| `probes/bank_scenes.py` | the bank's scene search: new text-free scenes at a few seeds on a no-clause page and strings of three lengths, SAM3's bubble boxes on the kept pages, a row a cell and a scene; `--cells` writes the list `s1.py`'s `[cells]` takes and the bank's scenes; with `shapes` a cell is a (scene, seed, shape) |
| `probes/crop_read.py` | the same detector boxes read on the line's crop and on the reader's own |
| `probes/x0_read.py` | a render read on the last step's page and on an earlier step's own x̂₀ (the VAE, the pixel head): whether a page is legible there, and a head's decode on the policy's states |
| `probes/shape_read.py` | a run's rows read on pages of other sizes and ratios beside a g1 run's arm at 768² |
| `probes/reader_stream.py` | the reader's loss gradient on saved pages against fp32, on bf16 and on its fp32 stream |
| `probes/arm_pair.py` (CPU) | two `s1.py` runs on the read pages they share: the end rows paired by page, the two start reads as the read's repeat, blind sheets of the two end arms |
| `probes/word_read.py`, `multi_read.py` (CPU), `templ_read.py` | string pages per position; clauses of several strings; pool templates of two dialogue strings |
| `probes/sent_strings.py` (CPU), `orient_read.py`, `text_swap.py` | the sentence loop's strings from the reader's labels; which way string pages are lettered; a render's text swapped at a step |
| `probes/sent_grad.py`, `attn_loc.py` | a row's gradient a render by step and by loss; whether a quote token's attention window holds its glyph |
| `probes/quote_break.py`, `break_grad.py`, `break_place.py` | whether a page wraps where the quote breaks; a break row's gradient from the reader's line break; the denoising error at a page's own wrap |
| `archive/probes/` | `gd_g0d.py` (G-D's row gradient), `hayai_g0.py` (hayai's loss on G1's path), `reader_pair.py` / `reader_split.py` (both readers on the same crops; the crops they split on), `reader_room.py` (the reader side of a group timed), `reader_batch.py` (GRPO's reward reader), `row_walk.py` / `row_geom.py` (CPU; how far rows moved, where they sit in the table), `rows_mix.py` (CPU; kmix's row mix) |
