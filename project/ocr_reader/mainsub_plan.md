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
