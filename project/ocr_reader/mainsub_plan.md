# ocr_reader — main / sub: open questions and pending work

Definitions, labeling and normalization: [`README.md`](README.md). A finished item leaves this
file; facts, reports and earlier versions of this file are in `_archive/ocr_reader/` (local).

## Open, for the user

- "Largest" when a dense block meets a few large glyphs: `AosugiruHaru_031_20` unreviewed
  (proposed main `ググッ`, the ranking list as sub), the same case as the reviewed
  `GarakutayaManta_006_34`.
- When a sub counts as complete. Most `OCR2:` positives are unreviewed ruby reads.
- How a main / sub read is scored. The gates read per kind (COO SFX / speech, doujin SFX, K3);
  the val subs are unreviewed ruby reads.
- How the `OCR2:` sub text enters a caption (`anime_tools` reads `OCR:` only).
- Labels holding text outside a `part` crop (ガ / カ, 下だ！！).

## Next version

- v8 (`mainsub_1129_0115`) is on the Hub (`v8/`) and `anime_tools`' default (v0.18.0; `v8_preview` opt-in).
  v8 drops more trailing hearts on doujin SFX than v8_preview (402 against 430 / 593, heart kept in
  402 against 439 of 496 reads); `mainsub_1128_1413` does not, so `hito_v4_ko` or the 745-row `…`
  fix is the candidate cause, not tested.

## Work not done

- Unreviewed subs: the ruby subs outside the training quarter (they do not train), the non-ruby
  unreviewed subs, a rule for furigana group spacing.
- `hayai disagrees` tiers 2 (distance ≤ 0.4, about 620) and 3 (same length, other glyphs, about
  2,900). `BEMADER_P_047_27` and `ToutaMairimasu_037_11` (furigana untyped) wait for the user.
- Mains out of `OCR:` until reviewed: 1,003 `wait` and 43 `held` (`m109_labels.tsv`
  `main_out`; the page's `main not trained` sort).
- mainsub_det reads of `mainsub_1128_1413` against the labels: 2,914 rows differ in characters
  (`output/ocr/eval/mainsub_det_reads_mainsub_1128_1413.parquet`, on the page's `sure but
  disagrees` sort).
- `reader_split_mainsub.tsv` is not read by training.
- Label fixes not made: 19 mains of 9–14 characters missing a printed mark
  (`output/ocr/linebreak/agent/speech9/missing_marks.tsv`); `AosugiruHaru_028_21` main covers part
  of the SFX.
- Shelved: finding the crops with text among the ~20k SFX-only `OCR2:` negatives.
