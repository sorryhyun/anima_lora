---
name: captions
description: Caption pipeline — position-clause grammar (never hand-split a caption), make caption-autotag modes, and the caption steps of make preprocess / preprocess-te (position clauses, OCR, correction). Load before parsing/editing captions or caption code, running one of these targets, or touching the caption preprocess stages.
---

# Caption pipeline (trainer-side wiring)

The caption code lives in the **`anime_tools`** package. Grammar details,
`--caption_drop_groups` resolution order, autotag modes, the v2 position-clause move
rules and gates, and the tuning defaults are in
`../anime_tools/.claude/skills/captions/SKILL.md` (evidence:
`../anime_tools/docs/position_captions.md`) — **read it before editing caption code.**
What stays trainer-side is below.

## Caption grammar

The no-hand-split rule and its parser: root `CLAUDE.md` § Captions. The **period**
delimits clauses; commas separate tags *inside* one. `anime_tools.captions.shuffle` is the
training-time shuffle / `@no-artist` grammar (`library.anima.training` re-exports it).

## Trainer targets (each builds an `anime_tools` request object)

Request and stage mechanics (`ARGS` → `request_with_args`, the shared tagger load,
`release_models()`): `anime-tools` skill.

| Target | Request (stage id) | Notes |
|---|---|---|
| `make caption-autotag` | `AutotagRequest` (`autotag`) | dry-run default; `ARGS="--mode missing\|merge\|overwrite"`; `ARGS="--apply"` then **`make preprocess-te`**. `make preprocess` runs the `missing` mode by itself. Writes the **revised** caption (`resized/`), master read-only |
| `make preprocess ARGS="--only position"` | `PositionRequest` (`position`) | SAM3 → tagger → v2 rewrite in the **thin** format (`library/preprocess/position_format.py`: thin bag, bind_males, free groups, mask_dilate 16, cap 32, no novel tags — the MOSS format, Anima since 2026-11-15; the step's own flags override a field, e.g. `--flatten`); writes, `--dry_run` plans; GPU, runs as a daemon job |
| `make preprocess ARGS="--only ocr"` | `OcrRequest` (`ocr`) | writes `post_image_dataset/ocr/{stem}.ocr.txt`, no caption |
| `make preprocess ARGS="--only combine"` | `library/preprocess/caption_tree.py::combine_ocr` | attaches those lines to the caption and its variants; named like this it also replaces an edited text clause |
| `make preprocess-te` | autotag (`missing`) → position → captions → ocr → combine → TE `--overwrite` | the captions in full, then every embedding, one daemon job. Writes the derived tree, never the master; `--dry_run` plans the captions. `--skip_position` / `--skip_ocr` keep what is on disk; `--no_te` stops before the encode; `--only te` encodes the captions as they are; `--ocr_min_det` / `--ocr_min_glyph` are the combine floors |
| `make preprocess ARGS="--only captions"` | `CorrectRequest` (`correct`) | corrects the revised caption in place (mirrors the master only for an image with none) + `.variants.txt` under `post_image_dataset/resized/`; `--caption_drop_groups` |
| `make preprocess ARGS="--only index"` | plain CLI `anime_tools.captions.index` | `post_image_dataset/captions/caption_index.json` (`--out` spelled by the trainer) |
| `python -m anime_tools.tagger.cli.{autotag,main,build_ckpt}` | plain CLIs, no target | single image / vocab build and predict / backbone ckpt |

Step wiring (`scripts/tasks/preprocess.py::_Chain`), every step on unless its knob is off:
autotag **first** (right after resize; `caption_autotag`), then position clauses
(`caption_position_clauses`), then `captions`: the implied cut (`drop_groups --implied`,
`caption_implied`: `long hair` beside `very long hair`), correction and variants; then OCR
and combine (`caption_ocr`), then TE. `captions` runs after position, whose rewrite drops
the variant sidecars, and before combine, which reads only captions already in `resized/`
and writes the text clause onto the variant lines too. Tag-order correction itself stays off
(`caption_correct_order`): it lowercases prose and moves a leading trigger word. Chain order
is pinned by `tests/test_preprocess_tasks.py`; the request fields the trainer
sets are pinned by `tests/test_anime_tools_cli_contract.py`. TE caches **are** mtime-aware
(`library/preprocess/text.py::_cache_is_current` re-encodes a stem whose cache is older
than its caption `.txt` or `.variants.txt`), so `make preprocess ARGS="--only te"` after a
caption edit picks up exactly the stems that changed; `make preprocess-te ARGS="--only te"`
re-encodes all, for what mtime cannot see (a vocab-pack change). An edited caption needs its
`.variants.txt` rebuilt too (`--only captions,combine,te`): a stale one keeps training the
old text. Once an image has a revised caption, a
hand-edit of its master no longer reaches it — edit the revised caption, or delete it to
re-mirror.

## What a rerun does

`make preprocess` runs position and OCR with `skip_done=True`: the stages themselves leave out
the images they finished, unless the pixels, the settings or the caption changed since
(`anime_tools/stages/_done.py`; records `.position_done.jsonl` in `resized/` and
`.ocr_done.jsonl` in `ocr/`). `_Chain` asks `anime_tools.stages.images_left(req)` before it
looks for a model, so a step with nothing left fetches and skips nothing. `preprocess-te` and a
step named in `--only` do not set the field, and update the same record.

- A caption that has position clauses is bound again only under `skip_done`, for new pixels or
  settings, and only if the stage wrote the clauses and nobody edited the caption since. A full
  run leaves it alone: `--only position --flatten`, then `--only position`, rebinds everything.
- A tree with no record: captions with position clauses stay, an OCR sidecar newer than its
  image counts as read, the rest is done once.
- A new pass that rewrites captions between position and TE has to pass its change on
  (`follow_rows` in the package) or position takes it for an edit; one that only touches the
  text clause does not.

## The OCR clause

`with_ocr_clause` (`anime_tools.captions.ocr_sidecar`) is the one place an
`{stem}.ocr.txt` meets a caption. In the package's own workspace the **export** stage calls
it (`--combine_ocr`); the trainer's captions already live in `post_image_dataset/resized`, so
the `combine` step calls it there (`library/preprocess/caption_tree.py`), honours
`--path_pattern`, and rewrites only files that change.

The combine replaces the text clause it wrote when the sidecar is newer than the caption, and
removes it when a new read finds no text. It tells its own clause by its hand (`combine`) in
`{stem}.history.txt`, or by the clause being what the sidecar spells. A clause somebody typed or
edited stays, and a deleted one stays away, until `preprocess-te` or `--only combine`; the
caption they replace goes to `.history.txt`. Two floors decide which lines
reach a caption (`--ocr_min_det` 0.5, `--ocr_min_glyph` 16.0) — the sidecar always keeps
every line. **A dry run of the full chain reports the combine against the sidecars already
on disk**, not against what its own OCR step would have written.

`configs/clause_vocabulary.yaml` is the user-editable clause policy; the package
ships an identical default used when the file is absent from the curation home.
