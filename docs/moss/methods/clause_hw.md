# clause_hw — position clauses on RoPE's h / w axes

On by default in the t2i LoRA recipe (`clause_hw = 1.0`, `configs/moss/lora.toml`). Training only:
generation and the epoch sample renders (`sample_prompts`) run without it.

MOSS puts every text token at RoPE `(h, w) = (0, 0)`. With `clause_hw`, the tags of each position
clause (`On the left, black hair, …`) take the centre of the clause's 3×3 cell instead, times
`clause_hw` (1 = a third of the grid side per cell). The clause's header (`On the left`), every other
token and the `f` axis are unchanged. `--clause_header` moves the header with its tags, the form
trained before 2026-11-20; a LoRA stamps `clause_header`, and one without the stamp moved it.
After SpaG-DiT's CDPE; design in [../proposal/cdpe_text_grounding.md](../proposal/cdpe_text_grounding.md).
Code: `library/moss/training/grounding.py`; the value is stamped in the LoRA metadata.

`clause_centres = "<captions>/_position_report"` (off by default) replaces the cell centre with the
centroid of the subject's SAM3 mask, read from the position stage's analysis tree
(`_position_report/analysis/<stem>.{json,png}`, written by `scripts/moss/captions.py`). The position
names are the subjects' order among themselves, so a cell centre and the subject can sit apart: 0.087
of the side on each axis on caststation (79 clauses), 0.13 horizontally on ama (150). A clause
without a record keeps its cell. Stamped as `clause_centres = sam3_mask`. On caststation it did not
beat the cell (below), so the recipe keeps the cell.

## When it acts

- Only on captions that carry position clauses (`anime_tools.captions.position_clauses`). A `tags` or
  `text` cache with clauses gets it on its full captions. On a `layout_json` cache the full captions are
  JSON, so only the plain-caption steps (`plain_caption_rate`) can move.
- A cache with no clause in any full caption prints a notice and trains as before.
- It refuses `preserve_weight` and a `token_split` cache. Under `distill` the student's caption
  moves and the teacher's forward (image + caption) keeps every text row at `(0, 0)`. The GUI's
  self-distill recipe resets it to 0.

## Evidence

From our private runs:

| Set | Arms | Read |
|---|---|---|
| ama mitsuki, `tags` cache, 8 epochs | `amathin` vs its same-config retrain `amathinr` vs `amahw` (clause_hw 1); 8 seeds × 4 general tag prompts + 4 clause prompts | hw judged better on colour, tone, shape and material (a small margin); left / right placement already correct in every arm |
| caststation casbox, 480 steps | control, retrain, clause_hw 0.25 / 1.0, clause_hw 1 + `text_box_hw` 1 | general renders not different from the retrain; one Miku text-logo effect at 1.0 that did not survive adding text boxes |
| caststation casbox, 480 steps (2026-11-20) | cell vs SAM3 mask centroid; header moving vs staying; 24 blind pairs each | placement: the user 11 / 11, two other reads 15 / 5 for the cell, every read splitting by prompt kind (centroid on clause prompts, cell on plain tags). Header: an agent's blind read 13 / 6 for the moving header; the user settled on the staying one |

The ama read set `clause_hw = 1.0`; the user's decision on 2026-11-20 set the header to stay. Renders: `output/tests/ama_clause/`; configs: `_archive/configs/pe_lora/`.
