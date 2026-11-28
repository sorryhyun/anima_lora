# Plan

What the line is doing now, what comes next, what is open and what is parked. How a run
goes is in [README.md](README.md); the runs done, with their numbers and verdicts, are in
[reports/README.md](reports/README.md) and the reports. A run's settings, question and gate
go in its config header (`configs/<handle>_mmdd_hhmm.toml`) when it is submitted, and this
file then names the run.

## Now (2026-11-28)

### Facts

- The line was taken up on v8_preview (`anime_tools` 0.17.0's default; the user, 11-28:
  "ㅇㅋ 1234 해보자"). The look-alike fold is in `s1.key()`, the run at scale's rows read
  again (`sread_1128_1110`), the strings are drawn again on the labels at norm 13
  (`sent_strings_s1126_n13`), and the two items held from 11-26 ran (`bplace_1128_1110`,
  `configs/smoke_gate.toml` under `--smoke`): [reader_v8](reports/reader_v8_2026_11_28.md).
- hayai's term is off from here (the user, 11-28, on `sgrad_1128_1116`: "ㅇㅋ hayai는
  끄자"). `configs/smoke_gate.toml`, the settings of the next run, holds no `hayai_weight`.
- The layout bank's screen ran (`lscreen_1128_1206`): 256 cells, a scene's four cells of
  the highest count on four strings read four other strings at 0.520 of positions, all
  cells at 0.459, four drawn at random at 0.451
  ([layout_screen](reports/layout_screen_2026_11_28.md)).
- The micro arm on those cells is planned and not queued (the user, 11-28: "마이크로 arm은
  일단 plan으로만 달아놓자"). `s1.py` takes a cell list by `[cells]`; that path has run
  under no smoke yet.

### Interpretation

- Nothing the line measured under v7 turns under v8_preview, and neither the read nor the
  window loss's gradient needs hayai. What goes with it is the one place it named ニ where
  the tuned reader names 二 ([issues.md](issues.md)).
- A cell's room is its own and can be picked: the screen's gate for the micro arm is met.

## Next

1. The layout bank's micro arm ([idea.md](idea.md), step 2), planned. Two runs of `s1.py`
   on `smoke_gate.toml`'s settings from kmix's rows, 1 600 strings at a seed each
   (`sentw_1126_1528`'s render count), differing in `[cells]` alone: `bank` against
   `control` of `lscreen_1128_1206`'s `cells.json` (64 cells each, four a scene). Read on
   val strings at the read scenes, which no screen saw: positions hit by length bin, the
   kana alone, the two arms' end rows against each other on the same pages; 24 val strings
   a bin proposed, since the gap to find is small. Level with the control is no adoption.
   About 1 h an arm (37 min of training, two reads of 13 min). Before it is submitted:
   a `--smoke` of `[cells]`, and the user's calls on what the design leaves open:
   - the start rows: kmix's (the micro arms so far) or `sents_1126_1856`'s end rows;
   - the recipe: the run at scale's (`skip_hit`, a seed a string, `max_steps = 4`) as
     written here, or `sentw_1126_1528`'s (four seeds a string, no cap);
   - the control: four cells a scene at random, 18 of which are bank cells, or drawn from
     the cells the bank left.
2. If the micro arm reads over its control: the draw by room in the run at scale
   (idea.md, step 3), with SAM3's box as a cell's room (the screen's pages are kept).
   If level: the run at scale's recipe again with a larger `max_steps` is the other arm
   proposed on 11-28.
3. A break's place: a label that does not need every line end read (the lines' glyph
   counts, the tokens' attention centres) is what `bplace_1128_1110` leaves to propose.
   Not designed.
4. Ship (the user, 11-26): the rows trained from kmix, if they read well, go out as a v2
   preview with the kana alone; kmix itself is not the release. The kanji come after, as a
   matter of scale, and do not hold the preview. The blind sheets of `sents_1126_1856` and
   the user's own renders on the pack (`anima_cjk_vocab_pack_jp_v1_sents`) have no read
   recorded.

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
- Half the backward by reading the loss off the σ 0.75 step's own x̂₀
  ([sentw](reports/sentw_2026_11_26.md), last part). Not looked at.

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

The glyph stage's leftovers:

- The shapes the two scripts share (へ べ ぺ / ヘ ベ ペ) folded as the small kana are, in the
  read and the loss. The read can be recounted from `records.json` with no render.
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
