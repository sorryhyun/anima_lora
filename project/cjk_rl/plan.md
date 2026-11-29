# Plan

What the line is doing now, what comes next, what is open and what is parked. How a run
goes is in [README.md](README.md); the runs done, with their numbers and verdicts, are in
[reports/README.md](reports/README.md) and the reports. A run's settings, question and gate
go in its config header (`configs/<handle>_mmdd_hhmm.toml`) when it is submitted, and this
file then names the run.

## Now (2026-11-29)

### Facts

- The reader is v8 from 11-29 (`anime_tools` 0.18.0's default); the runs before it read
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
  ([one_graph](reports/one_graph_2026_11_29.md)). `smoke_gate.toml` holds the key.

### Interpretation

- At 512 strings neither arm leaves the start rows, so the bank is not separated from its
  control and is not adopted. Its premise holds on the training pages (0.478 of positions
  hit against 0.419), and with `skip_hit` those pages back fewer rows.

## Next

1. The run at scale, settled and not submitted (the user, 11-29: "시작 row는 kmix,
   max_steps 는 음 .... 6 으로 하자 ㅋㅋ 이대로 플랜 갱신점"). `smoke_gate.toml`'s
   settings (`sents_1126_1856`'s recipe on the norm 13 strings, v8, no hayai term, the
   one-graph backward) from kmix's rows with `max_steps = 6` and 8 000 strings at a seed
   each, no `[cells]`: by the micro arm's gate the bank is not in it. Saves and reads at
   4 000 groups and the end. Read as `sents_1126_1856` was: val strings' positions hit by
   length bin and the kana alone at the start rows and each save, blind sheets of the
   start rows against the end rows, the user's read. About 3 h, from that run's seconds a
   group. Its config is written when the user says to submit.
2. The bank on a wider scene pool, not designed (the user, 11-29: "bank는 다양한 prompt를
   말풍선 크기 기준으로 사용할 수 있다는 점에서 좋지 않나"). The screen admits scenes
   nobody picked by hand, and a string is drawn onto a cell by its bubble's size
   (idea.md, step 3; SAM3's box on the kept pages). The micro arm measured neither. It
   starts with a forward-only screen of new scenes (18 min a 256 cells), whose scenes keep
   off the read scenes' artist folders and letter nothing of their own.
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
