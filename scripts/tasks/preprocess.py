"""``make preprocess`` and its narrower forms: images and captions in, caches out.

One chain (:data:`STEPS`) builds everything training reads. ``preprocess`` runs
it whole, ``--only`` / ``--skip`` pick steps, and ``preprocess-te`` is its
caption half plus a full text re-encode. A step whose model cannot be had is
skipped and named in the summary; any other failure ends the run.

The curation stages (resize, autotag, position clauses, OCR, caption correction)
are ``anime_tools`` request objects run through ``_common.execute_stage``; the
trainer never spells a flag, and a user's ``ARGS`` go through the request's
own parser (``request_with_args``). The VAE / TE / PE caches are trainer-side
scripts.
"""

from __future__ import annotations

import os
from pathlib import Path

from ._common import (
    PY,
    ROOT,
    _path,
    _resolve_run_mode,
    execute_stage,
    gui_stage_values,
    in_daemon_job,
    request_from_form,
    request_with_args,
    run,
    run_command,
    stage_by_id,
)

STEPS: tuple[str, ...] = (
    "resize",
    "autotag",
    "vae",
    "demote",
    "position",
    "captions",
    "ocr",
    "combine",
    "te",
    "index",
    "pe",
)
"""The chain, in the order it runs.

Autotag comes before anything that reads a caption. ``captions`` follows
``position`` because a position rewrite drops the variant sidecars, and precedes
``combine`` because that reads only captions already in ``resized/`` (after
``captions`` every image has one there) and writes the OCR clause onto the
variant lines too."""

CAPTION_STEPS = ("autotag", "position", "captions", "ocr", "combine")
_CPU_STEPS = frozenset({"resize", "captions", "combine", "index"})
_REQUIRED_CACHES = ("vae", "te", "pe")
"""Steps training cannot start without: the run exits non-zero when one was
skipped, so a chained training job does not start on a partial cache."""


# Subfolders are walked by default. Stems must stay unique across the tree —
# cache filenames are stem-keyed and flat.
def _resize_form() -> dict | None:
    """The GUI's resize stage form (``PREPROCESS_STAGES_JSON``), or ``None``
    from a plain shell."""
    form = gui_stage_values().get("resize")
    return form if isinstance(form, dict) else None


def _config_target_res() -> tuple[int, ...] | None:
    """The configured free-fit tiers, or ``None`` for the package default
    (a single 1024 tier — a bare ``[1024]`` collapses to it too).

    GUI auto-chain env (``TARGET_RES``, space/comma separated) wins over the
    GUI's resize form, which wins over the merged config. Unknown edges are
    dropped rather than aborting on a config typo.
    """
    from library.datasets.buckets import ALLOWED_TARGET_RES

    env_tr = os.environ.get("TARGET_RES")
    form = _resize_form()
    if env_tr is not None:
        raw = env_tr.replace(",", " ").split()
    elif form is not None and form.get("target_res"):
        raw = form["target_res"]
    else:
        from ._common import _path_overrides

        raw = _path_overrides().get("target_res")
    if not raw:
        return None
    edges = raw if isinstance(raw, (list, tuple)) else [raw]
    try:
        edges = [int(e) for e in edges]
    except (TypeError, ValueError):
        return None
    edges = [e for e in edges if e in ALLOWED_TARGET_RES]
    if not edges or edges == [1024]:
        return None
    return tuple(edges)


def _target_res_args(extra) -> list[str]:
    """``--target_res E1 E2 …`` for the trainer-side scripts that take it
    (``reconcile_caches.py``). ``[]`` when ``--target_res`` is already in
    ``extra`` (CLI wins) or the config is the default single tier."""
    if "--target_res" in extra:
        return []
    edges = _config_target_res()
    return ["--target_res", *(str(e) for e in edges)] if edges else []


def _preprocess_path_pattern_args(extra) -> list[str]:
    """``--path_pattern <glob>`` for GUI preprocess subset filtering.

    CLI ARGS wins when it already carries a path-pattern flag. GUI submits
    ``PREPROCESS_PATH_PATTERN`` separately so training keeps its own
    ``path_pattern`` independent.
    """
    if "--path_pattern" in extra or "--path-pattern" in extra:
        return []

    from ._common import _path_overrides

    raw = os.environ.get("PREPROCESS_PATH_PATTERN")
    if raw is None:
        raw = _path_overrides().get("preprocess_path_pattern")
    pattern = str(raw or "").strip()
    if not pattern or pattern == "*":
        return []
    return ["--path_pattern", pattern]


def _preprocess_path_pattern() -> str:
    """The GUI/config subset scope as a request field (``"*"`` = everything)."""
    args = _preprocess_path_pattern_args([])
    return args[1] if args else "*"


def _resolved_path_pattern(extra) -> str:
    """The subset scope a curation stage runs under: an explicit
    ``--path_pattern`` in ``extra`` wins, else the env/config one, else ``*``."""
    for i, tok in enumerate(extra):
        if tok in {"--path_pattern", "--path-pattern"}:
            if i + 1 >= len(extra):
                raise SystemExit(f"{tok} requires a value")
            return str(extra[i + 1])
    return _preprocess_path_pattern()


def _boolish(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _floatish(*values, default: float = 0.0) -> float:
    """First value that parses as a float, else ``default``. A blank env var
    (GUI writes ``""`` for an empty field) falls through rather than raising."""
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        try:
            return float(text)
        except ValueError:
            continue
    return float(default)


def _sigma_demote_routes(extra) -> list[str]:
    """The σ-demote routes (``["N:D", …]``) to chain, or ``[]`` when off.

    Enable with ``sigma_demote = true`` (the certified ``1024:896`` route), a
    ``"N:D"`` string for another route, or a comma list to emit several
    siblings in one pass (the stacked router needs both routes' keys present).
    Env ``SIGMA_DEMOTE`` wins over the merged config. An explicit
    ``--sigma_demote`` in ``ARGS`` means this invocation IS a demote run
    already — never chain a second one.
    """
    if "--sigma_demote" in extra:
        return []
    raw = os.environ.get("SIGMA_DEMOTE")
    if raw is None:
        from ._common import _path_overrides

        raw = _path_overrides().get("sigma_demote")
    if raw is None or raw is False:
        return []
    if raw is True:
        return ["1024:896"]
    text = str(raw).strip()
    if not text or text.lower() in {"0", "false", "no", "off"}:
        return []
    if text.lower() in {"1", "true", "yes", "on"}:
        return ["1024:896"]
    routes = []
    for part in text.split(","):
        route = part.strip()
        if not route:
            continue
        if ":" not in route:
            print(
                f"  [preprocess] ignoring sigma_demote entry {route!r} — expected "
                'true/false or "NATIVE:DEMOTE" (e.g. "1024:896", or a comma '
                'list "1024:896,1024:768" for the stacked router)'
            )
            continue
        if route not in routes:  # a repeated route would just re-scan the corpus
            routes.append(route)
    return routes


def _pop_explicit_demote_routes(extra) -> tuple[list[str], list[str]]:
    """Pull an explicit ``--sigma_demote`` out of ``extra``, splitting a comma
    list into one route per pass (``cache_latents.py`` only parses a single
    ``NATIVE:DEMOTE``). Returns ``(routes, cleaned_extra)``."""
    routes: list[str] = []
    cleaned: list[str] = []
    i = 0
    while i < len(extra):
        tok = extra[i]
        if tok in {"--sigma_demote", "--sigma-demote"}:
            if i + 1 >= len(extra):
                raise SystemExit(f"{tok} requires a value (e.g. 1024:896)")
            for part in str(extra[i + 1]).split(","):
                route = part.strip()
                if route and route not in routes:
                    routes.append(route)
            i += 2
            continue
        cleaned.append(tok)
        i += 1
    return routes, cleaned


CAPTION_INDEX_PATH = "post_image_dataset/captions/caption_index.json"
STEP_KNOBS = {
    "autotag": "caption_autotag",
    "position": "caption_position_clauses",
    "ocr": "caption_ocr",
}
"""step → its on/off key in the config chain (env: the same name upper-cased;
``--<key>`` / ``--no_<key>`` on the command line)."""
DEFAULT_OCR_DIR = "post_image_dataset/ocr"
"""The OCR sidecar tree (``{stem}.ocr.txt``), mirroring the resized layout.
Overridable as ``ocr_dir`` in the config chain."""


def _caption_correction_config(extra) -> tuple[dict[str, object], list[str]]:
    """Caption correction flags/config for preprocess-time TE caching.

    CLI ARGS wins over env/config. Returned ``extra`` has these flags removed
    so resize/cache scripts that don't know them never see unknown arguments.
    """

    from ._common import _path_overrides

    overrides = _path_overrides()
    env_drop_groups = os.environ.get("CAPTION_DROP_GROUPS")
    config: dict[str, object] = {
        "correct_order": _boolish(overrides.get("caption_correct_order"), False),
        "insert_no_artist": _boolish(overrides.get("caption_insert_no_artist"), False),
        "trigger_word": str(overrides.get("caption_trigger_word", "")).strip(),
        "trigger_at_front": _boolish(overrides.get("caption_trigger_at_front"), False),
        # Tag groups stripped at mirror time (GH #95) — comma-separated slugs
        # / taxonomy-path prefixes, see anime_tools.captions.tag_drop_groups.
        "drop_groups": str(
            env_drop_groups
            if env_drop_groups is not None
            else _drop_groups_override(overrides.get("caption_drop_groups"))
        ).strip(),
        # The three GPU caption steps: on unless the config or env says off.
        # Each writes the derived caption (`resized/`) or its own sidecar tree,
        # never the master.
        **{
            step: _boolish(
                os.environ.get(key.upper()), _boolish(overrides.get(key), True)
            )
            for step, key in STEP_KNOBS.items()
        },
        # Cut a tag a more specific one already says, over the revised
        # captions, after the position pass and before the variant sidecars.
        "implied": _boolish(
            os.environ.get("CAPTION_IMPLIED"),
            _boolish(overrides.get("caption_implied"), True),
        ),
        "autotag_min_confidence": _floatish(
            overrides.get("caption_autotag_min_confidence"), default=0.0
        ),
        # The caption stages see only this dict, not `extra`: without the scope
        # here a --path_pattern run would rewrite every caption.
        "path_pattern": _resolved_path_pattern(extra),
    }
    mode = str(overrides.get("caption_autotag_mode") or "missing").strip()
    if config["autotag"] and mode != "missing":
        print(
            f"  [preprocess] caption_autotag_mode = {mode!r} is not used here: autotag "
            "fills images with no caption. Rewrite existing captions with "
            f'`make caption-autotag ARGS="--mode {mode} --apply"`.'
        )
    # Mirror the GUI `correct` form's knobs so the run-or-skip logic sees one
    # dict (the request itself is built in `_run_captions`).
    correct_form = gui_stage_values().get("correct")
    if isinstance(correct_form, dict):
        config["correct_form"] = correct_form
        config["correct_order"] = not _boolish(correct_form.get("no_correct"), False)
        config["insert_no_artist"] = _boolish(
            correct_form.get("caption_insert_no_artist"), False
        )
        config["trigger_word"] = str(
            correct_form.get("caption_trigger_word") or ""
        ).strip()
        config["trigger_at_front"] = _boolish(
            correct_form.get("caption_trigger_at_front"), False
        )
        config["drop_groups"] = str(
            correct_form.get("caption_drop_groups") or ""
        ).strip()

    knob_flags = {
        f"__{prefix}{key}": (step, value)
        for step, key in STEP_KNOBS.items()
        for prefix, value in (("", True), ("no_", False))
    }
    cleaned: list[str] = []
    i = 0
    while i < len(extra):
        tok = extra[i]
        if tok in {"--caption_correct_order", "--caption-correct-order"}:
            config["correct_order"] = True
            i += 1
        elif tok in {"--no_caption_correct_order", "--no-caption-correct-order"}:
            config["correct_order"] = False
            i += 1
        elif tok in {"--caption_insert_no_artist", "--caption-insert-no-artist"}:
            config["insert_no_artist"] = True
            i += 1
        elif tok in {
            "--no_caption_insert_no_artist",
            "--no-caption-insert-no-artist",
        }:
            config["insert_no_artist"] = False
            i += 1
        elif tok in {"--caption_trigger_at_front", "--caption-trigger-at-front"}:
            config["trigger_at_front"] = True
            i += 1
        elif tok in {
            "--no_caption_trigger_at_front",
            "--no-caption-trigger-at-front",
        }:
            config["trigger_at_front"] = False
            i += 1
        elif tok in {"--caption_drop_groups", "--caption-drop-groups"}:
            if i + 1 >= len(extra):
                raise SystemExit(f"{tok} requires a comma-separated group list")
            config["drop_groups"] = str(extra[i + 1]).strip()
            i += 2
        elif tok.replace("-", "_") in knob_flags:
            step, value = knob_flags[tok.replace("-", "_")]
            config[step] = value
            i += 1
        elif tok in {
            "--caption_autotag_min_confidence",
            "--caption-autotag-min-confidence",
        }:
            if i + 1 >= len(extra):
                raise SystemExit(f"{tok} requires a value")
            config["autotag_min_confidence"] = _floatish(extra[i + 1], default=0.0)
            i += 2
        elif tok in {"--caption_trigger_word", "--caption-trigger-word"}:
            if i + 1 >= len(extra):
                raise SystemExit(f"{tok} requires a value")
            config["trigger_word"] = str(extra[i + 1]).strip()
            i += 2
        else:
            cleaned.append(tok)
            i += 1

    return config, cleaned


def _autotag_request(config: dict[str, object], extra=()):
    """The ``AutotagRequest`` of the chain's ``autotag`` step: images with no
    caption only. Rewriting captions that exist is ``make caption-autotag``."""
    from anime_tools.stages.requests import AutotagRequest

    req = AutotagRequest(
        **_stage_roots(),
        path_pattern=_stage_path_pattern(config),
        mode="missing",
        min_confidence=float(config.get("autotag_min_confidence") or 0.0),
        apply=not config.get("dry_run"),
        device=config.get("device"),
    )
    return request_with_args(req, extra, prog=_step_prog("autotag"))


def _step_prog(step: str) -> str:
    return f"make preprocess --only {step}"


def _stage_roots() -> dict[str, str]:
    """The ``src`` / ``dst`` roots every caption stage binds."""
    return {
        "src": _path("source_image_dir", "image_dataset"),
        "dst": _path("resized_image_dir", "post_image_dataset/resized"),
    }


def _position_request(config: dict[str, object], extra=()):
    """The ``PositionRequest`` of the chain's ``position`` step: the thin clause
    format of ``position_format`` as the base, ``extra`` on top (``--flatten``
    undoes the clauses)."""
    from anime_tools.stages.requests import PositionRequest

    from library.preprocess.position_format import position_fields

    req = PositionRequest(
        **_stage_roots(),
        path_pattern=_stage_path_pattern(config),
        apply=not config.get("dry_run"),
        device=config.get("device"),
        **position_fields(),
    )
    return request_with_args(req, extra, prog=_step_prog("position"))


def _implied_request(config: dict[str, object]):
    """The ``DropGroupRequest`` that cuts a tag a more specific one already says
    (`long hair` beside `very long hair`, `bow` beside a bowtie) from the
    revised captions."""
    from anime_tools.stages.requests import DropGroupRequest

    return DropGroupRequest(
        **_stage_roots(),
        path_pattern=_stage_path_pattern(config),
        apply=not config.get("dry_run"),
        implied=True,
    )


def _caption_correction_enabled(config: dict[str, object]) -> bool:
    """Run the caption-rewrite pass when ANY caption-rewriting knob is set.

    It is the only path that injects the trigger word / ``@no-artist``, so
    those knobs need it even with order correction off.
    """
    return bool(
        config.get("correct_order")
        or str(config.get("trigger_word") or "").strip()
        or config.get("insert_no_artist")
        or str(config.get("drop_groups") or "").strip()
    )


def _drop_groups_override(value) -> str:
    """``caption_drop_groups`` from the TOML chain: a string or a list."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ",".join(str(v) for v in value)
    return str(value)


def _caption_correction_fields(config: dict[str, object]) -> dict[str, object]:
    """The ``CorrectRequest`` fields the correction knobs set — only the ones
    that differ from the request default, so ``{}`` means "nothing to
    correct" (the passthrough mirror)."""
    fields: dict[str, object] = {}
    if config.get("insert_no_artist"):
        fields["caption_insert_no_artist"] = True
    trigger = str(config.get("trigger_word") or "").strip()
    if trigger:
        fields["caption_trigger_word"] = trigger
    if config.get("trigger_at_front"):
        fields["caption_trigger_at_front"] = True
    drop = str(config.get("drop_groups") or "").strip()
    if drop:
        fields["caption_drop_groups"] = drop
    return fields


def _config_freefit_max_ratio() -> float | None:
    """``freefit_max_ratio`` from env (GUI auto-chain) or the merged config;
    ``None`` leaves the package default."""
    from ._common import _path_overrides

    raw = os.environ.get("FREEFIT_MAX_RATIO")
    if raw is None:
        raw = _path_overrides().get("freefit_max_ratio")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _resize_crop_fields() -> dict[str, object]:
    """``ResizeRequest`` crop fields from the merged config chain, only when
    they differ from the package default."""
    from library.preprocess.resize_preview import (
        DEFAULT_RESIZE_CROP_ANCHOR,
        RESIZE_CROP_ANCHORS,
        normalize_crop_margins,
    )

    from ._common import _path_overrides

    overrides = _path_overrides()
    fields: dict[str, object] = {}
    anchor = str(overrides.get("resize_crop_anchor") or DEFAULT_RESIZE_CROP_ANCHOR)
    anchor = anchor.strip()
    if anchor in RESIZE_CROP_ANCHORS and anchor != DEFAULT_RESIZE_CROP_ANCHOR:
        fields["resize_crop_anchor"] = anchor
    margins = normalize_crop_margins(overrides.get("resize_crop_margins"))
    values = tuple(margins[key] for key in ("top", "right", "bottom", "left"))
    if any(value > 0 for value in values):
        fields["resize_crop_margins"] = values
    return fields


# ``--curation_decisions <path>`` is the one resize flag the package's
# ``ResizeRequest`` has no field for that the trainer still honours (it becomes
# the request's ``skip`` set).
_CURATION_DECISIONS_FLAGS = ("--curation_decisions", "--curation-decisions")


def _pop_curation_decisions_arg(extra) -> tuple[list[str], str | None]:
    """Split ``--curation_decisions <path>`` out of ``ARGS``.

    Returns ``(cleaned, curation_decisions_path)``; everything else is left
    for the request's own parser.
    """
    cleaned: list[str] = []
    decisions: str | None = None
    i = 0
    while i < len(extra):
        tok = extra[i]
        if tok in _CURATION_DECISIONS_FLAGS:
            if i + 1 >= len(extra):
                raise SystemExit(f"{tok} requires a path")
            decisions = str(extra[i + 1])
            i += 2
            continue
        cleaned.append(tok)
        i += 1
    return cleaned, decisions


def _resize_request(
    src: str,
    dst: str,
    extra,
    *,
    path_pattern: str | None = None,
    target_res: tuple[int, ...] | None = None,
    prog: str = "make preprocess --only resize",
):
    """The ``ResizeRequest`` for ``src`` → ``dst``: trainer paths/config as the
    base, the user's ``ARGS`` applied through the request's own parser, the
    GUI's curation decisions as ``skip``."""
    from anime_tools.stages.requests import ResizeRequest

    cleaned, decisions = _pop_curation_decisions_arg(extra)
    skips = _curation_skips(src, Path(decisions) if decisions else None)
    form = _resize_form()
    if form is not None:
        # The GUI's resize form carries the geometry (tiers, crop, clamp,
        # overwrite, workers); the trainer fills the roots, the scope, the
        # walk and the curation skips.
        overrides: dict[str, object] = {
            "recursive": True,
            "excluded_dir": EXCLUDED_DIR,
        }
        if skips:
            overrides["skip"] = skips
        req = request_from_form(
            "resize",
            form,
            roots={"src": src, "dst": dst},
            settings={"path_pattern": path_pattern or "*"},
            **overrides,
        )
        return request_with_args(req, cleaned, prog=prog)
    fields: dict[str, object] = {
        "src": src,
        "dst": dst,
        "recursive": True,
        "excluded_dir": EXCLUDED_DIR,
        "path_pattern": path_pattern or "*",
        **_resize_crop_fields(),
    }
    if target_res:
        fields["target_res"] = tuple(target_res)
    ratio = _config_freefit_max_ratio()
    if ratio is not None:
        fields["freefit_max_ratio"] = ratio
    if skips:
        fields["skip"] = skips
    try:
        req = ResizeRequest(**fields)
    except ValueError as exc:
        raise SystemExit(f"resize config: {exc}") from exc
    return request_with_args(req, cleaned, prog=prog)


from library.datasets.curation_actions import EXCLUDED_DIR  # noqa: E402


def _curation_decisions_path() -> Path:
    path = Path(
        _path("curation_decisions", "post_image_dataset/curation_decisions.json")
    )
    return path if path.is_absolute() else ROOT / path


def _curation_skips(src: str, decisions_path: Path | None = None) -> tuple[str, ...]:
    """The images curation leaves out of preprocessing, as ``ResizeRequest.skip``
    entries (paths relative to ``src``): the GUI's decision file (``skip`` /
    ``move``) plus the anime_tools workspace exclusions. The trainer's own
    exclusion ledger is read by the stage through ``excluded_dir``."""
    from library.datasets.curation_actions import (
        load_curation_decisions,
        workspace_excluded_rels,
    )

    skips: set[str] = set(workspace_excluded_rels())
    path = decisions_path or _curation_decisions_path()
    if path.is_file():
        decisions = load_curation_decisions(path, source_dir=src)
        skips.update(
            rel
            for rel, decision in decisions.items()
            if decision.get("action") in {"skip", "move"}
        )
    return tuple(sorted(skips))


def _repa_pe_encoder() -> str | None:
    """The REPA vision encoder to cache, or ``None`` when REPA is off.

    Reads ``use_repa`` / ``repa_encoder`` from the merged config chain, so a
    ``use_repa=true`` run caches its PE sidecars in the preprocess pass.
    """
    from ._common import _path_overrides

    overrides = _path_overrides()
    raw = overrides.get("use_repa")
    # TOML/snapshot bools arrive as real bools; tolerate a stringified value too.
    enabled = raw is True or str(raw).strip().lower() in ("1", "true", "yes")
    if not enabled:
        return None
    encoder = str(overrides.get("repa_encoder") or "pe_spatial").strip()
    return encoder or "pe_spatial"


def _pop_resize_only_args(extra) -> list[str]:
    """Strip resize-only flags from ``extra`` before cache stages run — the
    VAE/TE/PE stages read whatever latent shapes are already on disk and must
    never see resize-only argparse flags."""
    cleaned: list[str] = []
    it = iter(extra)
    for tok in it:
        if tok in {
            "--target_res",
            "--resize_crop_margins",
            "--resize-crop-margins",
        }:
            for nxt in it:
                if nxt.startswith("--"):
                    cleaned.append(nxt)
                    break
            continue
        if tok in {"--resize_crop_anchor", "--resize-crop-anchor"}:
            next(it, None)
            continue
        if tok in {"--freefit_max_ratio", "--freefit-max-ratio"}:
            next(it, None)
            continue
        cleaned.append(tok)
    return cleaned


def _pop_retired_lowres_args(extra) -> list[str]:
    """``ARGS`` minus the retired low-res filter flags (``--min_pixels N``,
    ``--drop_lowres``, ``--no_drop_lowres``): the resize stage has no pixel
    floor."""
    cleaned = _drop_option_with_value(list(extra), {"--min_pixels"})
    cleaned = [a for a in cleaned if a not in ("--no_drop_lowres", "--drop_lowres")]
    if len(cleaned) != len(extra):
        print(
            "  [preprocess] --min_pixels / --drop_lowres / --no_drop_lowres are "
            "retired: resize keeps every image (exclude one from the Image tab)."
        )
    return cleaned


def _drop_option_with_value(extra, names: set[str]) -> list[str]:
    cleaned: list[str] = []
    i = 0
    while i < len(extra):
        if extra[i] in names:
            i += 2
            continue
        cleaned.append(extra[i])
        i += 1
    return cleaned


def _run_resize(extra, *, chained: bool = False):
    """Resize the caption master into the bucket tree — the ``anime_tools``
    resize stage as a ``ResizeRequest`` (config chain + GUI env as the base,
    ``ARGS`` on top, the GUI's curation decisions as ``skip``).

    ``chained``: the VAE step follows with the same ``ARGS``, so the re-crop
    warning below does not apply.
    """
    extra = _pop_retired_lowres_args(extra)
    req = _resize_request(
        _path("source_image_dir", "image_dataset"),
        _path("resized_image_dir", "post_image_dataset/resized"),
        extra,
        path_pattern=_preprocess_path_pattern(),
        target_res=_config_target_res(),
    )
    _execute("resize", req)
    if req.overwrite and not chained:
        # A re-crop rewrites the PNG at the same bucket, and the latent / PE
        # skips key on bucket / sidecar existence, not pixels, so they would
        # keep the old crop. `--reconcile` misses it too.
        print(
            "  [preprocess] --overwrite re-wrote resized images: the latent and PE "
            "caches still hold the old crop. Re-encode them with "
            '`make preprocess ARGS="--only vae --overwrite"` (and `--only pe '
            "--overwrite`, if you cache PE features)."
        )


def _run_reconcile(extra):
    """Remove caches stale for the configured ``target_res`` (dry-run by default).

    ``--delete`` in ``extra`` actually removes. ``target_res`` comes from the
    merged config (same as resize); an explicit ``--target_res`` in ``ARGS``
    wins. Run after adding/dropping a tier so preprocess + mask regenerate
    only the images whose bucket moved.
    """
    # _target_res_args returns [] both for a bare [1024]/absent config and when
    # ARGS already carries --target_res; inject the 1024 default only for the former.
    tr_args = _target_res_args(extra)
    if not tr_args and "--target_res" not in extra:
        tr_args = ["--target_res", "1024"]
    run(
        [
            PY,
            "scripts/preprocess/reconcile_caches.py",
            "--image-dir",
            _path("source_image_dir", "image_dataset"),
            "--resized-dir",
            _path("resized_image_dir", "post_image_dataset/resized"),
            "--cache-dir",
            _path("lora_cache_dir", "post_image_dataset/lora"),
            "--mask-dir",
            _path("mask_dir", "post_image_dataset/masks"),
            *tr_args,
            *extra,
        ]
    )


def _run_vae(extra, *, demote: bool = True):
    """VAE latents, then the σ-demote siblings ``sigma_demote`` configures."""
    pp_args = _preprocess_path_pattern_args(extra)
    run(
        [
            PY,
            "scripts/preprocess/cache_latents.py",
            "--dir",
            _path("resized_image_dir", "post_image_dataset/resized"),
            "--cache_dir",
            _path("lora_cache_dir", "post_image_dataset/lora"),
            "--vae",
            "models/vae/qwen_image_vae.safetensors",
            "--batch_size",
            "1",
            "--chunk_size",
            "0",
            "--recursive",
            "--no_half_vae",
            *pp_args,
            *extra,
        ]
    )
    # sigma_demote in preprocess.toml chains the demote emit(s) here so a
    # --sigma_lowres run never trains against a stale/missing demoted cache.
    for route in _sigma_demote_routes(extra) if demote else ():
        print(f"  [preprocess] sigma_demote={route} → emitting demoted sibling latents")
        _run_demote_pass(route, extra)


def _run_demote_pass(route: str, extra) -> None:
    """One ``cache_latents.py`` pass emitting a single route's demoted siblings."""
    pp_args = _preprocess_path_pattern_args(extra)
    run(
        [
            PY,
            "scripts/preprocess/cache_latents.py",
            "--dir",
            _path("resized_image_dir", "post_image_dataset/resized"),
            "--cache_dir",
            _path("lora_cache_dir", "post_image_dataset/lora"),
            "--vae",
            "models/vae/qwen_image_vae.safetensors",
            "--batch_size",
            "1",
            "--chunk_size",
            "0",
            "--recursive",
            "--no_half_vae",
            "--sigma_demote",
            route,
            *pp_args,
            *extra,
        ]
    )


def _run_demote(extra):
    """Emit σ-demote sibling latents (e.g. 1024→896) for ``--sigma_lowres``.

    Same VAE-load path as the ``vae`` step; appends a ``demoted_{H}x{W}``
    key inside each native-tier image's existing npz. Idempotent. Requires
    the ``vae`` step to have run first.

    Routes come from ``sigma_demote`` in ``configs/preprocess.toml`` (or the
    ``SIGMA_DEMOTE`` env var); a comma list like ``"1024:896,1024:768"`` emits
    both siblings the stacked router (``--sigma_lowres_route2``) needs.
    ``--sigma_demote N:D[,N:D…]`` overrides (probe a new route before
    shipping it); default is the certified ``1024:896``.
    """
    routes, extra = _pop_explicit_demote_routes(extra)
    if not routes:
        routes = _sigma_demote_routes(extra) or ["1024:896"]
    for route in routes:
        if len(routes) > 1:
            print(f"  [preprocess] sigma_demote={route} → emitting demoted siblings")
        _run_demote_pass(route, extra)


_QWEN3_TOKENIZER = "models/text_encoders/qwen_3_06b_base.safetensors"


def _variant_settings() -> tuple[str, str, str]:
    """Caption-variant knobs: env override → preprocess.toml → default.

    Returns ``(shuffle_variants, tag_dropout_rate, tag_randomize_rate)`` as raw
    strings (forwarded straight to the script). CAPTION_SHUFFLE_VARIANTS /
    CAPTION_TAG_DROPOUT_RATE / CAPTION_TAG_RANDOMIZE_RATE let the GUI tune
    these without editing config.
    """
    shuffle = os.environ.get("CAPTION_SHUFFLE_VARIANTS") or _path(
        "caption_shuffle_variants", "4"
    )
    dropout = os.environ.get("CAPTION_TAG_DROPOUT_RATE") or _path(
        "caption_tag_dropout_rate", "0.1"
    )
    # Identity-randomized r-family tag regularization; 0.0 = off (no r-family
    # written).
    randomize = os.environ.get("CAPTION_TAG_RANDOMIZE_RATE") or _path(
        "caption_tag_randomize_rate", "0.0"
    )
    return str(shuffle), str(dropout), str(randomize)


def _float_or_zero(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _captions_enabled(config: dict[str, object]) -> bool:
    """Does anything write into the revised captions? With every caption knob
    off the text encode reads the masters directly."""
    return (
        _caption_correction_enabled(config)
        or int(_float_or_zero(_variant_settings()[0])) > 0
        or bool(config.get("implied"))
        or any(config.get(step) for step in STEP_KNOBS)
    )


def _run_captions(config: dict[str, object], extra=()) -> None:
    """The implied-tag cut, then correction, over the revised captions.

    The correct stage also mirrors the master for every image that has no
    revised caption and writes the shuffle / dropout variant sidecars. With no
    correction knob set it runs as ``--no_correct``: v0 is the caption verbatim.
    """
    apply = not config.get("dry_run")
    if config.get("implied"):
        # Before the correct stage, so its variant sidecars carry the cut. An
        # unchanged caption keeps its mtime, so its TE cache stays current.
        print("  [preprocess] implied tags: cut from the revised captions")
        _execute("drop_groups", _implied_request(config))
    from anime_tools.stages.requests import CorrectRequest

    correct = _caption_correction_enabled(config)
    shuffle, dropout, randomize = _variant_settings()
    n_variants = int(_float_or_zero(shuffle))
    trainer_fields: dict[str, object] = {"recursive": True}
    if n_variants > 0:
        trainer_fields["caption_shuffle_variants"] = n_variants
        trainer_fields["caption_tag_dropout_rate"] = _float_or_zero(dropout)
        trainer_fields["caption_tag_randomize_rate"] = _float_or_zero(randomize)
        # Identity-randomize needs the tokenizers. The curation stage loads them
        # from directories only, so the trainer resolves them here.
        if _float_or_zero(randomize) > 0.0 and n_variants >= 2:
            from library.anima.weights import qwen3_tokenizer_dir, t5_tokenizer_dir

            trainer_fields["qwen3"] = qwen3_tokenizer_dir(_QWEN3_TOKENIZER)
            trainer_fields["t5_tokenizer_path"] = t5_tokenizer_dir()
    path_pattern = _stage_path_pattern(config)
    form = config.get("correct_form")
    if isinstance(form, dict):
        # The form supplies the long tail (tag_csv, …); the rewrite knobs come
        # from the config dict, so an explicit CLI flag still wins.
        req = request_from_form(
            "correct",
            form,
            roots=_stage_roots(),
            settings={"path_pattern": path_pattern},
            apply=apply,
            no_correct=not correct,
            caption_insert_no_artist=bool(config.get("insert_no_artist")),
            caption_trigger_word=str(config.get("trigger_word") or ""),
            caption_trigger_at_front=bool(config.get("trigger_at_front")),
            caption_drop_groups=str(config.get("drop_groups") or ""),
            **trainer_fields,
        )
    else:
        fields: dict[str, object] = {
            **_stage_roots(),
            "path_pattern": path_pattern,
            "apply": apply,
            **trainer_fields,
        }
        if correct:
            fields.update(_caption_correction_fields(config))
        else:
            fields["no_correct"] = True
        try:
            req = CorrectRequest(**fields)
        except ValueError as exc:
            raise SystemExit(f"caption correction: {exc}") from exc
    _execute("correct", request_with_args(req, extra, prog=_step_prog("captions")))


def _te_argv(extra, *, resized: bool) -> list[str]:
    """``cache_text_embeddings.py`` flags. ``resized`` encodes the revised
    captions; else the masters, limited to the images that were resized."""
    shuffle, dropout, randomize = _variant_settings()
    resized_dir = _path("resized_image_dir", "post_image_dataset/resized")
    if resized:
        source = ["--dir", resized_dir]
    else:
        source = [
            "--dir",
            _path("source_image_dir", "image_dataset"),
            "--match_images_from",
            resized_dir,
        ]
    # CJK vocab pack from the config chain ("" = off): the caches must be
    # encoded through the same pack train.py / inference.py will route with.
    vocab_pack = _path("vocab_pack", "")
    return [
        *(["--vocab_pack", vocab_pack] if vocab_pack else []),
        *source,
        "--cache_dir",
        _path("lora_cache_dir", "post_image_dataset/lora"),
        "--qwen3",
        _QWEN3_TOKENIZER,
        "--dit",
        "models/diffusion_models/anima-base-v1.0.safetensors",
        # Ignored where a {stem}.variants.txt sidecar exists.
        "--caption_shuffle_variants",
        shuffle,
        "--caption_tag_dropout_rate",
        dropout,
        "--caption_tag_randomize_rate",
        randomize,
        "--recursive",
        *_preprocess_path_pattern_args(extra),
        *extra,
    ]


def _run_te(extra, *, resized: bool) -> None:
    run(
        [
            PY,
            "scripts/preprocess/cache_text_embeddings.py",
            *_te_argv(extra, resized=resized),
        ]
    )


def _pe_encoder(extra) -> tuple[str, list[str]]:
    """``(encoder, extra without --encoder)`` for the ``pe`` step: the flag, else
    the encoder REPA is configured with, else ``pe_spatial``."""
    from ._common import _path_overrides

    encoder = str(_path_overrides().get("repa_encoder") or "").strip() or "pe_spatial"
    cleaned: list[str] = []
    it = iter(extra)
    for tok in it:
        if tok == "--encoder":
            encoder = next(it, "")
            if not encoder:
                raise SystemExit("--encoder requires a value (pe_spatial or pe)")
        else:
            cleaned.append(tok)
    return encoder, cleaned


def _run_pe(encoder: str, extra) -> None:
    """Vision-encoder features of the resized images, beside the other caches.

    ``pe_spatial`` (dense patch tokens) is what REPA aligns to; ``pe``
    (PE-Core) is what CMMD validation reads, with its dataset-mean centroid
    (``post_image_dataset/ip_adapter/anima_pe_centroid_pe.safetensors``).
    """
    run(
        [
            PY,
            "scripts/preprocess/cache_pe_encoder.py",
            "--dir",
            _path("resized_image_dir", "post_image_dataset/resized"),
            "--cache_dir",
            _path("lora_cache_dir", "post_image_dataset/lora"),
            "--encoder",
            encoder,
            "--recursive",
            *(["--centroid"] if encoder == "pe" else []),
            *extra,
        ]
    )


def _run_index(extra):
    """Build the method-agnostic typed-tag caption index.

    Walks caption sidecars under the source dir, classifies tags into
    character / copyright / artist / count via the Anima Tagger vocab, and
    writes ``post_image_dataset/captions/caption_index.json``. Pure data, no
    GPU. Consumed by the IP-Adapter distinct-pair sampler, artist balancing,
    and dataset analytics. Regenerate when the dataset or vocab changes.
    """
    pp_args = _preprocess_path_pattern_args(extra)
    run(
        [
            PY,
            "-m",
            "anime_tools.captions.index",
            "--src",
            _path("source_image_dir", "image_dataset"),
            # The package defaults to its own workspace/ tree; the trainer's
            # readers (train.py, configs/easycontrol/*.toml) read it here.
            "--out",
            CAPTION_INDEX_PATH,
            *pp_args,
            *extra,
        ]
    )


def _stage(stage_id: str):
    return stage_by_id(stage_id)


def _execute(stage_id: str, req) -> None:
    """Run one curation stage: in-process under a daemon job, else a child.
    An in-process GPU stage leaves its model cached (autotag → position share
    one tagger); ``_release_stage_models`` frees it before a trainer child."""
    execute_stage(_stage(stage_id), req)
    if stage_id in _GPU_STAGES and in_daemon_job():
        _MODELS_RESIDENT.add(stage_id)


_GPU_STAGES = {"autotag", "position", "ocr"}
_MODELS_RESIDENT: set[str] = set()


def _release_stage_models() -> None:
    """Drop the tagger / SAM3 an in-process caption stage left resident so
    the VAE / TE child that follows gets the VRAM. No-op from a shell (each
    stage was its own child) and when nothing ran."""
    if not _MODELS_RESIDENT:
        return
    from anime_tools.stages import release_models

    release_models()
    _MODELS_RESIDENT.clear()


def _caption_request(cls, extra, *, prog: str, **fields):
    """A standalone caption target's request: trainer paths + the env/config
    subset scope (+ ``fields``) as the base, the user's ``ARGS`` on top (an
    explicit ``--path_pattern`` there overrides the scope, once)."""
    req = cls(
        src=_path("source_image_dir", "image_dataset"),
        dst=_path("resized_image_dir", "post_image_dataset/resized"),
        path_pattern=_preprocess_path_pattern(),
        **fields,
    )
    return request_with_args(req, extra, prog=prog)


def _caption_autotag_request(extra):
    """The ``AutotagRequest`` for ``make caption-autotag ARGS=…`` — shared
    with the in-pipeline stage's paths/scoping so the two can't drift."""
    from anime_tools.stages.requests import AutotagRequest

    return _caption_request(AutotagRequest, extra, prog="make caption-autotag ARGS=")


def _ocr_dir() -> str:
    """The OCR sidecar tree — ``ocr_dir`` from the merged config chain, under the
    GUI's ``path_scope`` when the resized tree is scoped, so two scopes holding
    the same file name do not share a sidecar."""
    root = Path(_path("ocr_dir", DEFAULT_OCR_DIR))
    resized = Path(_path("resized_image_dir", "post_image_dataset/resized"))
    try:
        scope = (ROOT / resized).relative_to(ROOT / "post_image_dataset" / "resized")
    except ValueError:
        return str(root)
    return str(root / scope)


def _ocr_request(config: dict[str, object], extra=()):
    """The ``OcrRequest`` of the chain's ``ocr`` step.

    Writes ``{stem}.ocr.txt`` under ``ocr_dir`` and touches no caption. Knobs
    stay at the package default except ``strip_symbols``: the trainer keeps the
    pictographs (``♡`` on a line is part of what it says here; the package drops
    them unless ``--keep_symbols``). The floors that decide what reaches a
    caption are applied by the combine step, so the sidecar keeps every line.
    """
    from anime_tools.stages.requests import OcrRequest

    req = OcrRequest(
        dst=_path("resized_image_dir", "post_image_dataset/resized"),
        ocr_dir=_ocr_dir(),
        path_pattern=_stage_path_pattern(config),
        apply=not config.get("dry_run"),
        device=config.get("device"),
        strip_symbols=bool(config.get("strip_symbols")),
    )
    return request_with_args(req, extra, prog=_step_prog("ocr"))


def _tree_args(config: dict[str, object]) -> tuple[Path, Path, dict[str, object]]:
    """``(resized, source, {overlay, pattern})`` for the ``caption_tree`` passes."""
    from anime_tools.workspace import DEFAULT_ROOTS

    roots = _stage_roots()
    return (
        ROOT / roots["dst"],
        ROOT / roots["src"],
        {
            "overlay": ROOT / DEFAULT_ROOTS["master"],
            "pattern": _stage_path_pattern(config),
        },
    )


def _images_left(req) -> list[str]:
    """What a position or OCR run would take to its models, less the images
    ``skip_done`` leaves out (the package keeps that record). No model needed."""
    from anime_tools.stages import images_left

    os.environ.setdefault("ANIMA_HOME", str(ROOT))
    return images_left(req)


def _stage_path_pattern(config: dict[str, object]) -> str:
    """Subset scope stashed by :func:`_caption_correction_config`, else the
    env/config pattern."""
    pattern = config.get("path_pattern")
    return str(pattern) if pattern else _preprocess_path_pattern()


def cmd_caption_autotag(extra):
    """Auto-tag the dataset with the Anima Tagger (GPU, daemon-routed).

    Writes the revised caption under ``post_image_dataset/resized/``, never the
    ``image_dataset/`` master. ``--mode missing`` (default) only fills in
    uncaptioned images, which ``make preprocess`` does by itself; ``merge``
    appends novel tags to every caption while keeping its position clauses;
    ``overwrite`` replaces the caption outright. Dry-run by default;
    ``ARGS="--apply"`` writes. Follow it with ``make preprocess-te``.
    """
    from ._common import _resolve_run_mode, run_command

    mode, extra = _resolve_run_mode(extra)
    req = _caption_autotag_request(extra)
    run_command(
        "caption-autotag", ["-m", _stage("autotag").module, *req.to_argv()], mode=mode
    )


# Fetched on demand: the caption index it gates feeds the i2i pair builders.
_CAPTION_INDEX_VOCAB = "models/captioners/anima-tagger-pixai/vocab.json"
_PE_ROWS = {"pe": ("pe_core",), "pe_spatial": ("pe_spatial",)}


def _stage_rows(stage_id: str) -> tuple[str, ...]:
    """The catalog rows a curation stage cannot run without."""
    from library import downloads as DL

    # The soft prompt is optional: SAM3 falls back to a text prompt.
    return tuple(
        a.id
        for a in DL.curation_catalog()
        if stage_id in a.stages and a.id != "soft_prompt"
    )


def _te_rows() -> tuple[str, ...]:
    from library import downloads as DL

    pack = _path("vocab_pack", "")
    shipped = pack and (ROOT / pack) == DL.default_vocab_pack_prefix()
    return ("anima_te", "anima_dit", *(("vocab_pack",) if shipped else ()))


def _missing_model(rows) -> object | None:
    """Fetch the catalog rows that are not installed. Returns the first that is
    still missing afterwards, ``None`` when every one is there."""
    from library import downloads as DL

    for row_id in rows:
        asset = DL.by_id()[row_id]
        if asset.installed:
            continue
        DL.fetch_all([asset])
        asset = DL.by_id()[row_id]
        if not asset.installed:
            return asset
    return None


class _Chain:
    """One run: the steps asked for, the caption config, and what was skipped."""

    def __init__(self, args, extra, *, default_steps, full: bool = False):
        self.named = args.only or ()
        steps = set(self.named or default_steps) - set(args.skip)
        if args.dry_run:
            steps &= set(CAPTION_STEPS)
        self.demote = "demote" not in args.skip
        if "vae" not in steps and "demote" not in self.named:
            steps.discard("demote")
        self.steps = steps
        # A step named with --only, and all of preprocess-te, redoes every image.
        self.full = full
        # For the combine: images with no revised caption when the run began, the
        # ones OCR read, and those of them whose text clause was an OCR one.
        self.fresh: set[Path] = set()
        self.read: set[Path] = set()
        self.ours: set[Path] = set()
        self.done: set[str] = set()
        self.skipped: list[tuple[str, str, str]] = []

        scoped = ["--path_pattern", args.path_pattern] if args.path_pattern else []
        self.config, extra = _caption_correction_config([*extra, *scoped])
        self.config.update(
            dry_run=args.dry_run,
            device=args.device,
            strip_symbols=args.strip_symbols,
            ocr_min_det=args.ocr_min_det,
            ocr_min_glyph=args.ocr_min_glyph,
        )
        # `extra` for the scripts and resize; `own` for a step named alone, whose
        # request already has the scope.
        self.extra = _pop_retired_lowres_args(extra)
        self.own = self.extra[: len(self.extra) - len(scoped)]
        takers = {"resize", "vae", "te"} & steps
        if self.own and len(self.named) != 1 and not takers:
            raise SystemExit(
                f"unrecognised arguments: {' '.join(self.own)}\n"
                "Only resize, vae and te take flags in a run of several steps; name "
                "one step with --only to give it its own flags."
            )

    def own_args(self, step: str) -> list[str]:
        """The user's leftover flags, for the one step ``--only`` names."""
        return self.own if tuple(self.named) == (step,) else []

    def scoped_args(self, step: str) -> list[str]:
        """The same with ``--path_pattern``, for a script step."""
        return self.extra if tuple(self.named) == (step,) else []

    def wants(self, step: str) -> bool:
        """Selected, and not turned off by its knob (``--only`` overrides one)."""
        if step not in self.steps:
            return False
        if step in self.named:
            return True
        if step == "captions":
            return _captions_enabled(self.config)
        if step == "pe":
            return _repa_pe_encoder() is not None
        knob = "ocr" if step == "combine" else step
        return bool(self.config.get(knob, True)) if knob in STEP_KNOBS else True

    def ready(self, step: str, rows) -> bool:
        """Have the step's models, fetching what is missing. A model that cannot
        be had is noted for the summary and the step is left out."""
        asset = _missing_model(rows)
        if asset is None:
            return True
        fix = f"make download-model ARGS={asset.id}"
        if asset.gated:
            fix = f"accept the terms at {asset.gated}, `hf auth login`, then {fix}"
        self.skipped.append((step, f"{asset.title} is missing", fix))
        print(f"  [preprocess] SKIPPED {step}: {asset.title} is missing. Get it: {fix}")
        return False

    def redo(self, step: str) -> bool:
        return self.full or step in self.named

    def captioned(self) -> list:
        from library.preprocess.caption_tree import captioned

        resized, source, tree = _tree_args(self.config)
        return list(captioned(resized, source, **tree)) if resized.is_dir() else []

    # -- the steps, in chain order ------------------------------------------

    def run(self, *, overwrite_te: bool = False) -> None:
        if self.wants("resize"):
            _run_resize(self.extra, chained="vae" in self.steps)
        if self.wants("combine"):
            self.fresh = {c.image for c in self.captioned() if c.path != c.revised}
        if self.wants("autotag"):
            self.autotag()
        # The later steps read on-disk shapes and take no resize flag.
        downstream = _pop_resize_only_args(self.extra)
        self.latents(downstream)
        if self.wants("position"):
            self.position()
        # The tagger and SAM3 are done with; OCR and the encoders want the VRAM.
        _release_stage_models()
        if self.wants("captions"):
            self.captions()
        if self.wants("ocr"):
            self.ocr()
        if self.wants("combine"):
            self.combine()
        _release_stage_models()
        if self.wants("te"):
            self.text(downstream, overwrite=overwrite_te)
        if self.wants("index"):
            self.index()
        if self.wants("pe"):
            encoder, own = _pe_encoder(self.scoped_args("pe"))
            if self.ready("pe", _PE_ROWS.get(encoder, ())):
                _run_pe(encoder, own)
        self.summary()

    def autotag(self) -> None:
        from library.preprocess.caption_tree import has_uncaptioned

        resized, source, tree = _tree_args(self.config)
        # Asked first: a captioned dataset needs neither the tagger nor its fetch.
        if resized.is_dir() and not has_uncaptioned(resized, source, **tree):
            print("  [preprocess] autotag: every image has a caption")
            self.done.add("autotag")
            return
        if self.ready("autotag", _stage_rows("autotag")):
            print("  [preprocess] autotag: Anima Tagger → images with no caption")
            _execute("autotag", _autotag_request(self.config, self.own_args("autotag")))
            self.done.add("autotag")

    def latents(self, extra) -> None:
        if not self.wants("vae") and not self.wants("demote"):
            return
        _release_stage_models()
        step = "vae" if self.wants("vae") else "demote"
        if not self.ready(step, ("anima_vae",)):
            return
        if step == "vae":
            _run_vae(extra, demote=self.demote)
        else:
            _run_demote(extra)

    def position(self) -> None:
        from dataclasses import replace

        req = _position_request(self.config, self.own_args("position"))
        # --flatten and --from_report only edit text: no model, and all of it.
        if not (req.flatten or req.from_report):
            req = replace(req, skip_done=not self.redo("position"))
            left = _images_left(req)
            if not left:
                print("  [preprocess] position: nothing to do")
                self.done.add("position")
                return
            if not self.ready("position", _stage_rows("position")):
                return
            print(f"  [preprocess] position: SAM3 + tagger over {len(left)} captions")
        _execute("position", req)
        self.done.add("position")

    def captions(self) -> None:
        from anime_tools.captions.correction import find_tag_csv

        rows = () if find_tag_csv(ROOT) else _stage_rows("correct")
        if self.ready("captions", rows):
            _run_captions(self.config, self.own_args("captions"))
            self.done.add("captions")

    def ocr(self) -> None:
        from dataclasses import replace

        from library.preprocess.caption_tree import clause_is_ocr

        req = _ocr_request(self.config, self.own_args("ocr"))
        req = replace(req, skip_done=not self.redo("ocr"))
        left = _images_left(req)
        if not left:
            print("  [preprocess] ocr: nothing to do")
            self.done.add("ocr")
            return
        if not self.ready("ocr", _stage_rows("ocr")):
            return
        resized, ocr_dir = ROOT / req.dst, ROOT / req.ocr_dir
        read = {resized / rel for rel in left}
        if self.wants("combine"):
            self.ours = {
                c.image
                for c in self.captioned()
                if c.image in read and clause_is_ocr(c, resized, ocr_dir)
            }
        print(
            f"  [preprocess] ocr: AnimeText + VL reader over {len(left)} images "
            f"→ {req.ocr_dir}"
        )
        _execute("ocr", req)
        self.done.add("ocr")
        if req.apply:
            self.read = read

    def combine(self) -> None:
        from library.preprocess.caption_tree import combine_ocr

        floors = {
            "min_det": self.config.get("ocr_min_det"),
            "min_glyph": self.config.get("ocr_min_glyph"),
        }
        floors = {k: v for k, v in floors.items() if v is not None}
        changed = combine_ocr(
            self.captioned(),
            ROOT / _path("resized_image_dir", "post_image_dataset/resized"),
            ROOT / _ocr_dir(),
            fresh=self.fresh,
            read=self.read,
            ours=self.ours,
            # Another floor is for the lines already attached too.
            full=self.redo("combine") or bool(floors),
            apply=not self.config.get("dry_run"),
            **floors,
        )
        self.done.add("combine")
        verb = "would change" if self.config.get("dry_run") else "updated"
        print(f"  [preprocess] combine: {changed} captions {verb}")

    def text(self, extra, *, overwrite: bool) -> None:
        """Encode the revised captions. With every caption knob off and no
        caption step run, ``make preprocess`` encodes the masters."""
        resized = overwrite or bool(self.done) or _captions_enabled(self.config)
        if resized and "captions" not in self.done:
            from library.preprocess.caption_tree import mirror_missing

            tree_dir, source, tree = _tree_args(self.config)
            copied = mirror_missing(tree_dir, source, **tree)
            print(f"  [preprocess] te: {copied} captions copied from the masters")
        if overwrite and "--overwrite" not in extra:
            extra = [*extra, "--overwrite"]
        if self.ready("te", _te_rows()):
            _run_te(extra, resized=resized)

    def index(self) -> None:
        """Built from the source captions: its readers need which tags an image
        has, not their order."""
        vocab = _path("caption_index_vocab", _CAPTION_INDEX_VOCAB)
        if os.path.exists(vocab) or self.ready("index", ("tagger",)):
            # Whole dataset in a chain: a subset would replace the full index.
            _run_index(self.scoped_args("index"))

    def summary(self) -> None:
        if self.config.get("dry_run"):
            print("  [preprocess] dry run: nothing written, no cache built.")
        if not self.skipped:
            return
        print("\n  [preprocess] skipped, for want of a model:")
        for step, why, fix in self.skipped:
            print(f"    {step}: {why}. Get it: {fix}")
        print("  Then run `make preprocess` again: finished caches are kept.")
        lost = [s for s, _, _ in self.skipped if s in _REQUIRED_CACHES]
        if lost:
            raise SystemExit(
                f"  [preprocess] training needs these caches: {', '.join(lost)}"
            )


def _step_list(value: str) -> tuple[str, ...]:
    import argparse

    names = tuple(n for n in value.replace(",", " ").split() if n)
    unknown = [n for n in names if n not in STEPS]
    if unknown or not names:
        raise argparse.ArgumentTypeError(
            f"unknown step {', '.join(unknown) or '(none)'}; steps: {', '.join(STEPS)}"
        )
    return names


def _chain_args(target: str, extra) -> tuple:
    """``(namespace, leftover flags)`` for ``preprocess`` / ``preprocess-te``."""
    import argparse

    ap = argparse.ArgumentParser(
        prog=f"make {target} ARGS=", add_help=False, allow_abbrev=False
    )
    steps = ap.add_argument_group("steps", ", ".join(STEPS))
    steps.add_argument("--only", type=_step_list, help="run these steps (comma list)")
    steps.add_argument("--skip", type=_step_list, default=(), help="leave these out")
    steps.add_argument("--skip_position", action="store_true")
    steps.add_argument("--skip_ocr", action="store_true")
    steps.add_argument("--no_te", action="store_true", help="captions, no encode")
    ap.add_argument(
        "--dry_run",
        action="store_true",
        help="plan the caption steps; nothing else runs and nothing is written",
    )
    # Accepted and ignored: the steps write unless --dry_run.
    ap.add_argument("--apply", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--path_pattern", "--path-pattern", help="subset glob")
    ap.add_argument("--device", help="device of the caption models")
    ap.add_argument("--ocr_min_det", type=float, help="detector floor of a line")
    ap.add_argument("--ocr_min_glyph", type=float, help="glyph floor of a line, px")
    ap.add_argument(
        "--strip_symbols",
        action="store_true",
        help="drop pictographs (♡ ★ ♪) from the OCR reads",
    )
    if target == "preprocess":
        ap.add_argument(
            "--reconcile",
            action="store_true",
            help="only list caches stale for the configured target_res",
        )
        ap.add_argument(
            "--delete", action="store_true", help="with --reconcile: remove them"
        )
    ap.add_argument("-h", "--help", action="help")
    args, rest = ap.parse_known_args(extra)
    if getattr(args, "delete", False) and not args.reconcile:
        ap.error("--delete goes with --reconcile")
    args.skip = {
        *args.skip,
        *(["position"] if args.skip_position else []),
        *(["ocr"] if args.skip_ocr else []),
        *(["te"] if args.no_te else []),
    }
    return args, rest


_JOB_ENV = (
    "PRESET",
    "METHOD",
    "METHODS_SUBDIR",
    "CONFIG_FILE",
    "TARGET_RES",
    "FREEFIT_MAX_RATIO",
    "SIGMA_DEMOTE",
)


def _job_env() -> dict[str, str]:
    """The env knobs these steps read, for the daemon job (which captures only
    its own prefixes)."""
    return {
        k: v
        for k, v in os.environ.items()
        if k in _JOB_ENV or k.startswith(("CAPTION_", "PREPROCESS_"))
    }


def _queue_chain(target: str, mode: str, extra, chain: _Chain) -> bool:
    """Submit the run as one daemon job, which re-enters the target: the caption
    stages then share a process, so SAM3 and the tagger load once. False when it
    should run here: ``--inline``, already inside a job, or no step that uses the
    GPU."""
    if mode == "inline" or in_daemon_job() or not chain.steps - _CPU_STEPS:
        return False
    # Stall watchdog off: a first-use model fetch prints nothing for minutes.
    run_command(
        target,
        ["tasks.py", target, "--inline", *extra],
        mode=mode,
        stall_timeout=0,
        extra_env=_job_env(),
    )
    return True


def cmd_preprocess(extra):
    """Build everything training reads from image_dataset/. Steps, in order:

      resize     images → post_image_dataset/resized/ (native aspect, token bands)
      autotag    tag the images that have no caption (Anima Tagger)
      vae        latents, then the demote siblings
      demote     σ-lowres siblings alone (sigma_demote; runs inside vae)
      position   "On the left, <tags>." clauses (SAM3 + tagger), only for new or
                 changed images and captions
      captions   implied-tag cut, correction, shuffle variants
      ocr        read the text in new or changed images → post_image_dataset/ocr/
      combine    attach the OCR lines to the captions as text clauses; a text
                 clause you edited stays
      te         text embeddings, only for captions that changed
      index      caption_index.json for the i2i pair builders
      pe         vision features, only with use_repa = true (or named)

    Captions are rewritten in post_image_dataset/resized/, never in
    image_dataset/. A model that is missing is downloaded; if it cannot be (SAM3
    is gated), its step is skipped and listed at the end.

    A step named with --only does every image again. Position clauses you wrote or
    edited stay in either case.

      make preprocess ARGS="--only vae,te"
      make preprocess ARGS="--skip ocr,position"
      make preprocess ARGS="--only pe --encoder pe"      one step takes its own flags
      make preprocess ARGS="--only position --flatten"   undo the position clauses
      make preprocess ARGS="--dry_run"                   plan the caption steps
      make preprocess ARGS="--reconcile"                 list caches stale after a
                                                         target_res change; --delete
                                                         removes them

    Turn a step off for good in configs/preprocess.toml: caption_autotag,
    caption_position_clauses, caption_ocr, caption_implied. Other flags go to
    resize, vae and te. Runs as one daemon job (--queue detaches, --inline stays
    in this terminal).
    """
    mode, extra = _resolve_run_mode(extra)
    args, rest = _chain_args("preprocess", extra)
    if args.reconcile:
        scope = ["--path_pattern", args.path_pattern] if args.path_pattern else []
        _run_reconcile([*rest, *scope, *(["--delete"] if args.delete else [])])
        return
    chain = _Chain(args, rest, default_steps=STEPS)
    if not _queue_chain("preprocess", mode, extra, chain):
        chain.run()


def cmd_preprocess_te(extra):
    """Rebuild the captions in full, then re-encode every text embedding.

    The caption steps of `make preprocess` (autotag, position, captions, ocr,
    combine) over every image in post_image_dataset/resized/, done before or not,
    then the TE cache with --overwrite. A caption that has position clauses keeps
    them (`make preprocess ARGS="--only position --flatten"` takes them off first);
    an edited text clause is replaced by the OCR read, and the old caption goes to
    the image's .history.txt.

      make preprocess-te ARGS="--skip_position --skip_ocr"   text only, no SAM3 / OCR
      make preprocess-te ARGS="--only te"                    re-encode the captions as
                                                             they are
      make preprocess-te ARGS="--no_te"                      captions only
      make preprocess-te ARGS="--dry_run"                    plan the captions
      make preprocess-te ARGS="--skip_position --skip_ocr --ocr_min_det 0.6"
                                                             re-attach the OCR lines
                                                             under another floor

    --path_pattern and --device apply to every step, --strip_symbols and the
    --ocr_min_* floors to OCR; other flags go to the TE script. Runs as one daemon
    job.
    """
    mode, extra = _resolve_run_mode(extra)
    args, rest = _chain_args("preprocess-te", extra)
    chain = _Chain(args, rest, default_steps=(*CAPTION_STEPS, "te"), full=True)
    if _queue_chain("preprocess-te", mode, extra, chain):
        return
    if "te" in chain.steps:
        # Before the GPU passes: a mistyped flag would otherwise surface after them.
        from scripts.preprocess.cache_text_embeddings import build_parser

        build_parser().parse_args(_te_argv(chain.extra, resized=True))
    chain.run(overwrite_te=True)


def cmd_preprocess_config(extra):
    """Preprocess the exact directories named in a ``--dataset_config`` TOML.

    Unlike ``cmd_preprocess`` (repo's standard ``image_dataset/`` ->
    ``post_image_dataset/`` layout), this drives off the same dataset config
    the *training* job will consume, so one file fully describes an ad-hoc
    job. For each ``[[datasets.subsets]]`` it bucket-resizes ``--src`` into
    that subset's ``image_dir`` (source never modified), caches VAE latents,
    then caches text embeddings (captions read from ``--src``).

    ``--src`` is required because a config's ``image_dir`` is the post-resize
    dir training reads, not the originals. ``--vae``/``--qwen3``/``--dit``
    override the config-resolved model paths (e.g. the ComfyUI trainer node
    points these at ComfyUI's own ``folder_paths``).

    Usage: ``preprocess-config --dataset_config <path> --src <dir>
    [--vae <path>] [--qwen3 <path>] [--dit <path>] [extra…]``
    (remaining args forward to the resize step).
    """
    import toml

    args = list(extra)
    cfg_path: str | None = None
    src_dir: str | None = None
    vae_path = _path("vae", "models/vae/qwen_image_vae.safetensors")
    qwen3_path = _path("qwen3", "models/text_encoders/qwen_3_06b_base.safetensors")
    dit_path = _path(
        "pretrained_model_name_or_path",
        "models/diffusion_models/anima-base-v1.0.safetensors",
    )
    rest: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--dataset_config" and i + 1 < len(args):
            cfg_path = args[i + 1]
            i += 2
        elif args[i] == "--src" and i + 1 < len(args):
            src_dir = args[i + 1]
            i += 2
        elif args[i] == "--vae" and i + 1 < len(args):
            vae_path = args[i + 1]
            i += 2
        elif args[i] == "--qwen3" and i + 1 < len(args):
            qwen3_path = args[i + 1]
            i += 2
        elif args[i] == "--dit" and i + 1 < len(args):
            dit_path = args[i + 1]
            i += 2
        else:
            rest.append(args[i])
            i += 1
    if not cfg_path or not src_dir:
        raise SystemExit(
            "preprocess-config requires --dataset_config <path> and --src <dir>"
        )

    # Retry through a transient PermissionError: a real-time scanner (Windows
    # Defender) can briefly lock a just-created config file.
    import time

    last_err: OSError | None = None
    for attempt in range(10):
        try:
            cfg = toml.load(cfg_path)
            break
        except PermissionError as e:
            last_err = e
            time.sleep(0.2 * (attempt + 1))
    else:
        raise SystemExit(
            f"could not read {cfg_path} after retrying (last error: {last_err}). "
            "If this persists, exclude the dataset/temp dir from your antivirus."
        )
    subsets = [
        sub
        for ds in (cfg.get("datasets") or [])
        for sub in (ds.get("subsets") or [])
        if sub.get("image_dir")
    ]
    if not subsets:
        raise SystemExit(f"no [[datasets.subsets]] with image_dir in {cfg_path}")

    for sub in subsets:
        image_dir = sub["image_dir"]
        cache_dir = sub.get("cache_dir") or image_dir
        # cache_latents.py keys caches by on-disk size.
        _execute(
            "resize",
            _resize_request(
                src_dir,
                image_dir,
                rest,
                prog="make preprocess-config ARGS=",
            ),
        )
        run(
            [
                PY,
                "scripts/preprocess/cache_latents.py",
                "--dir",
                image_dir,
                "--cache_dir",
                cache_dir,
                "--vae",
                vae_path,
                "--batch_size",
                "2",
                "--chunk_size",
                "64",
                "--recursive",
            ]
        )
        # Captions are read from --src.
        run(
            [
                PY,
                "scripts/preprocess/cache_text_embeddings.py",
                "--dir",
                src_dir,
                "--cache_dir",
                cache_dir,
                "--qwen3",
                qwen3_path,
                "--dit",
                dit_path,
                "--recursive",
            ]
        )
