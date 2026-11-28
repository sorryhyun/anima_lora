# ocr_reader — main / sub: open questions and pending work

Definitions, labeling and normalization: [`README.md`](README.md). A finished item
leaves this file; the facts behind each item and the reports are in `_archive/ocr_reader/mainsub/`
(local; `mainsub_plan_2026_11_27.md` is this file before the cut).

## Open, for the user

- "Largest" when a dense block meets a few large glyphs: `AosugiruHaru_031_20` unreviewed
  (proposed main `ググッ`, the ranking list as sub), the same case as the reviewed
  `GarakutayaManta_006_34`.
- When a sub counts as complete. Most `OCR2:` positives are unreviewed ruby reads.
- How a main / sub read is scored. The v7 gates read per kind (COO SFX / speech, doujin SFX, K3);
  the val subs are unreviewed ruby reads.
- How the `OCR2:` sub text enters a caption (`anime_tools` reads `OCR:` only).
- The line-break pass on val outside the speech manifest: proposed, not decided.
- Labels holding text outside a `part` crop (ガ / カ, 下だ！！).

## Next version

- `mainsub_1127_2337` goes to the Hub as `v8_preview/` (the user, 2026-11-28; report
  `_archive/ocr_reader/mainsub/reports/mainsub_1127_2337.md`). v8 itself centres on the `OCR2:` sub
  reads (the user, 2026-11-28). `anime_tools` v0.17.0 reads with `v8_preview` by default (v7 opt-in);
  the trainer pin is on it.
- `mainsub_1128_1413` (the user, 2026-11-28): `mainsub_1127_2337`'s command on the labels after
  `review_1128a`–`e`, 3 epochs at home, daemon job `20261128-141349-1c6403`. When it ends: the four
  gates `mainsub_1127_2337` was read on, then a look at label quality and at the eval metrics. A
  change to the eval goes in only if that look calls for one (the user). Done: the gates read level
  with `mainsub_1127_2337`; the runaway judgment is gone from `ko_read.py`, the eval scoring and
  the review page (the user, 2026-11-28: of 81 flagged rows, 46 were read right, none of the eval
  ones looped).

- `hito_v4_ko` trains from the next run on (the user, 2026-11-28: every row, the labels to be
  looked at later): `load_mainsub(hito_ko=True)`, on in the trainer (`--no_hito_ko` for the set
  before it), `OCR:` rows only, no `OCR2:` row (my call, not asked back). Its labels took the
  dot fix (199 rows) and the line breaks of `mainsub_1128_1413`'s reads (4,621 rows; 4,707 now
  hold a break); 996 labels differ from that read by a character, and 1,886 are one line because
  the read is. The rows whose bubble is already a `swaprelax_v5` label are gone (the user,
  2026-11-28): 3,090 of 6,904, 3,814 left (`dedup_hito.py` under `dots_1128/`, dropped rows in
  `hito_dedup.tsv` there, the manifest before it `manifest_pseudo_hito_v4.pre_dedup.parquet`).
  A row went when a label of the same gallery page reads the same (2,585 exactly, 421 within
  read distance 0.2, 61 in punctuation only, 19 as two labels joined), or one of another page
  does exactly at 8 characters or more (4).
- `hito_v4_ko` agent check (the user, 2026-11-28): after the user's review, ranks 549–1148 of
  the page's `lowest logprob` sort on `mainsub_1128_1413`'s reads (all 600 read as labelled,
  conf 0.87–0.9996), one Sonnet agent per 50 rows on a brief built from the user's hito edits
  (`output/ocr/hito_v4_ko/agents_1128/`, `brief.md`). 65 rows changed (dots, spaces, ㅜ / ㅡ,
  hearts, a misread syllable, line order); 58 applied (`review_1128_agents_hito.tsv`), 3 of them
  with a sub, listed in `assets/manifest_reviewed.tsv` with the 531 rows read as labelled and the 2 kept to the user's edit (all start reviewed on the page). Held in
  `held.tsv`: the 9 at conf `low` (5 changed, 4 kept), judged by Claude and applied with the
  second pass. That pass started past the rows the user had read: ranks 9–90 were the user's
  (`review_1128i`), and 463 rows where the read differs from the label, ranks 0–540, had no review.
- Second agent pass (the user, 2026-11-28): those 463 rows, one Sonnet agent per 47 on a brief
  centred on dot counts (`output/ocr/hito_v4_ko/agents_1128b/`). The crop sided with the read on
  441, the label on 16, neither on 6; 456 labels changed (`review_1128_agents_hito_b.tsv`, the 5
  low-confidence rows and the 9 held ones settled by Claude). All 463 and the 9 are in
  `manifest_reviewed.tsv`. After it, 87 hito_v4_ko labels still differ from the read, every one
  reviewed by the user or an agent pass (mostly labels the passes changed after the read).
- The dot reading (`…` against `...`, the dot count, a closing period, the space after a run):
  `output/ocr/swaprelax_v5/dots_1128/` (`dotfix.py`, `dotfix_run.py`, `dotfix_hito.py`,
  `breaks_hito.py`, `dedup_hito.py`), not yet under `labeling/`. Applied: swaprelax_v5 296 rows, hito_v4_ko 199.
  About 1,370 swaprelax_v5 and 1,050 hito_v4_ko labels holding dots got no call.

## Work not done

- Unreviewed subs: the ruby subs outside the training quarter (they do not train), the 3,429
  non-ruby unreviewed subs, a rule for furigana group spacing.
- `hayai disagrees` tiers 2 (distance ≤ 0.4, about 620) and 3 (same length, other glyphs, about
  2,900). `BEMADER_P_047_27` and `ToutaMairimasu_037_11` (furigana untyped) wait for the user.
- Manga109 test SFX rows v7 misses that `sfxpc_1121_0117` reads (156 against 108), and the 11
  non-empty `OCR2:` answers on the 292 crops. Not read.
- Mains out of train `OCR:` until reviewed: 1,082 waiting on a line-break proposal (the rows
  `linebreak_read.py` did not pass: readers split 516, a mark column in doubt 502, fewer lines
  than ink columns 28, a far read 36), all on the `linebreak suspicious` sort; 162 in
  `assets/m109_break_held.tsv`.
- `output/ocr/linebreak/reviewed_break_fixes.tsv` (local): 23 reviewed mains whose breaks both
  readers contradict and Claude read as the readers', in `apply_review.py`'s form. Waits for the
  user.
- `reader_split_mainsub.tsv` is not read by training.
- Label fixes not made: 19 mains of 9–14 characters missing a printed mark
  (`output/ocr/linebreak/agent/speech9/missing_marks.tsv`); the main-in-sub repeat check does not
  fold full-width digits (`HarukaRefrain_002_11`); `AosugiruHaru_028_21` main covers part of the
  SFX.
- Shelved (the user: furigana and line breaks first): finding the crops with text among the
  ~20k SFX-only `OCR2:` negatives.
