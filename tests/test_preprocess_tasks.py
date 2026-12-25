from __future__ import annotations

import os

import pytest


def _entry(cmd: list[str]) -> str:
    """The child's entry: the module of a ``-m`` invocation (the ``anime_tools``
    caption stages) or the script path (trainer-side cache scripts)."""
    return cmd[2] if cmd[1] == "-m" else cmd[1]


def _stages_env(monkeypatch, **forms) -> None:
    """The GUI's stage forms (``PREPROCESS_STAGES_JSON``) for a run."""
    import json

    monkeypatch.setenv("PREPROCESS_STAGES_JSON", json.dumps(forms))


def _patch_run(monkeypatch, fn) -> None:
    """Stub both child launches: ``preprocess.run`` (the trainer-side cache
    scripts) and ``_common.run`` (what ``execute_stage`` uses for a curation
    stage from a shell). Also pin the shell path — a suite running as a daemon
    job would otherwise run the stages in-process."""
    from scripts.tasks import _common, preprocess

    monkeypatch.setattr(preprocess, "run", fn)
    monkeypatch.setattr(_common, "run", fn)
    monkeypatch.delenv("ANIMA_DAEMON_JOB_DIR", raising=False)


def test_caption_correction_enabled_when_only_trigger_or_no_artist_set():
    from scripts.tasks.preprocess import _caption_correction_enabled

    base = {
        "correct_order": False,
        "insert_no_artist": False,
        "trigger_word": "",
        "trigger_at_front": False,
    }
    # Nothing set → no rewrite pass.
    assert not _caption_correction_enabled(base)
    # Trigger word alone must still run the pass (the bug: it was being dropped).
    assert _caption_correction_enabled({**base, "trigger_word": "@trig"})
    # Whitespace-only trigger does not count.
    assert not _caption_correction_enabled({**base, "trigger_word": "   "})
    # Insert-no-artist alone also requires the pass.
    assert _caption_correction_enabled({**base, "insert_no_artist": True})


def _stub_overrides(monkeypatch, overrides: dict) -> None:
    """Pin the merged-config read both builders fall back to when env is unset."""
    from scripts.tasks import _common

    monkeypatch.setattr(_common, "_path_overrides", lambda: dict(overrides))


def test_gui_forms_fold_into_the_caption_config(monkeypatch):
    """A ``correct`` form sets the rewrite knobs the chain reasons about
    (``no_correct`` inverted into ``correct_order``); a CLI flag still wins."""
    from scripts.tasks.preprocess import (
        _caption_correction_config,
        _caption_correction_enabled,
    )

    monkeypatch.delenv("CAPTION_DROP_GROUPS", raising=False)
    _stages_env(
        monkeypatch,
        correct={
            "no_correct": True,
            "caption_trigger_word": "@form",
            "caption_insert_no_artist": False,
            "caption_drop_groups": "",
        },
    )
    config, _ = _caption_correction_config([])
    assert config["correct_order"] is False
    assert config["trigger_word"] == "@form"
    assert config["correct_form"]["caption_trigger_word"] == "@form"
    # A trigger word still needs the correction pass.
    assert _caption_correction_enabled(config)

    config, _ = _caption_correction_config(["--caption_trigger_word", "@cli"])
    assert config["trigger_word"] == "@cli"


def test_resize_form_drives_the_resize_request(monkeypatch, tmp_path):
    """The GUI's resize form carries the geometry; the trainer fills the
    roots / walk / skips."""
    from scripts.tasks import _common, preprocess

    monkeypatch.setattr(preprocess, "_path", lambda key, default: default)
    monkeypatch.setattr(_common, "_path_overrides", lambda: {"target_res": [512]})
    monkeypatch.setattr(
        preprocess, "_curation_decisions_path", lambda: tmp_path / "none"
    )
    for name in ("TARGET_RES", "PREPROCESS_PATH_PATTERN"):
        monkeypatch.delenv(name, raising=False)
    _stages_env(
        monkeypatch,
        resize={
            "target_res": [1024, 896],
            # a form saved before anime_tools 0.7.5: the stale dest is ignored
            "min_pixels": 250000,
            "resize_crop_anchor": "top",
            "resize_crop_margins": [5.0, 0.0, 0.0, 0.0],
            "freefit_max_ratio": 3.0,
            "overwrite": True,
            "workers": 2,
        },
    )
    built = []
    monkeypatch.setattr(preprocess, "_execute", lambda sid, req: built.append(req))

    preprocess._run_resize([])

    (req,) = built
    assert req.target_res == (1024, 896)  # the form, not the config's [512]
    assert not hasattr(req, "min_pixels")
    assert req.resize_crop_anchor == "top"
    assert req.resize_crop_margins == (5.0, 0.0, 0.0, 0.0)
    assert req.freefit_max_ratio == 3.0
    assert req.overwrite and req.workers == 2
    assert req.recursive
    assert req.src == "image_dataset" and req.path_pattern == "*"


def test_sigma_demote_routes_comma_list_feeds_the_stacked_router(monkeypatch):
    """The stacked router (--sigma_lowres_route2) needs BOTH routes' sibling
    keys; one comma-listed config value must emit one pass per route, in
    order, deduplicated."""
    from scripts.tasks.preprocess import _sigma_demote_routes

    _stub_overrides(monkeypatch, {})
    monkeypatch.setenv("SIGMA_DEMOTE", "1024:896, 1024:768 ,1024:896")
    assert _sigma_demote_routes([]) == ["1024:896", "1024:768"]


def _demote_passes(monkeypatch, extra) -> list[str]:
    """Run the demote step with the subprocess stubbed; return the routes
    each `cache_latents.py` invocation actually received."""
    from scripts.tasks import preprocess as pp

    seen: list[str] = []

    def fake_run(cmd):
        assert "--sigma_demote" in cmd
        seen.append(cmd[cmd.index("--sigma_demote") + 1])

    monkeypatch.setattr(pp, "run", fake_run)
    monkeypatch.setattr(pp, "_path", lambda key, default="": default)
    pp._run_demote(list(extra))
    return seen


def test_demote_step_emits_every_configured_route(monkeypatch):
    """`--only demote` honors the same comma list as the vae step — otherwise the stacked router's deep route silently degrades because
    only 1024:896 ever landed on disk."""
    _stub_overrides(monkeypatch, {"sigma_demote": "1024:896,1024:768"})
    monkeypatch.delenv("SIGMA_DEMOTE", raising=False)
    monkeypatch.delenv("PREPROCESS_PATH_PATTERN", raising=False)

    assert _demote_passes(monkeypatch, []) == ["1024:896", "1024:768"]


# ----- the chain ------------------------------------------------------------------

_STEP_OF = {
    "anime_tools.stages.cli.resize_images": "resize",
    "anime_tools.stages.cli.autotag_captions": "autotag",
    "anime_tools.stages.cli.position_captions": "position",
    "anime_tools.stages.cli.drop_group_captions": "implied",
    "anime_tools.stages.cli.correct_captions": "correct",
    "anime_tools.stages.cli.ocr_captions": "ocr",
    "anime_tools.captions.index": "index",
    "scripts/preprocess/cache_text_embeddings.py": "te",
    "scripts/preprocess/cache_pe_encoder.py": "pe",
    "scripts/preprocess/reconcile_caches.py": "reconcile",
}

CAPTIONS_ORDER = ["autotag", "position", "implied", "correct", "ocr", "combine"]


class _Calls:
    """What a stubbed run launched: step names in order, and each one's argv."""

    def __init__(self):
        self.order: list[str] = []
        self.argv: dict[str, list[str]] = {}
        self.missing: set[str] = set()
        self.fail_on: str | None = None

    def run(self, cmd, **_kw):
        entry = _entry(cmd)
        step = _STEP_OF.get(entry)
        if entry == "scripts/preprocess/cache_latents.py":
            step = "demote" if "--sigma_demote" in cmd else "vae"
        assert step, cmd
        if step == self.fail_on:
            raise SystemExit(3)
        self.order.append(step)
        self.argv[step] = cmd

    def combine(self, *_a, **kw):
        self.order.append("combine")
        self.argv["combine"] = kw
        return 0


@pytest.fixture
def chain(monkeypatch, tmp_path):
    """Every launch and model probe of the chain stubbed, over a home of its own
    that holds one image with work for each caption step."""
    from library.preprocess import caption_tree
    from scripts.tasks import preprocess

    calls = _Calls()
    monkeypatch.setattr(preprocess, "ROOT", tmp_path)
    monkeypatch.setenv("ANIMA_HOME", str(tmp_path))
    image = tmp_path / "post_image_dataset/resized/a/1.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"pixels")
    image.with_suffix(".txt").write_text("2girls, smile")
    _patch_run(monkeypatch, calls.run)
    for name in list(os.environ):
        if name.startswith(("CAPTION_", "PREPROCESS_")) or name in preprocess._JOB_ENV:
            monkeypatch.delenv(name)
    _stub_overrides(monkeypatch, {"sigma_demote": "1024:896"})
    monkeypatch.setattr(preprocess, "_path", lambda key, default: default)
    monkeypatch.setattr(preprocess, "_repa_pe_encoder", lambda: None)
    monkeypatch.setattr(
        preprocess, "_curation_decisions_path", lambda: tmp_path / "none"
    )
    monkeypatch.setattr(preprocess, "_CAPTION_INDEX_VOCAB", str(tmp_path / "vocab"))
    monkeypatch.setattr(caption_tree, "has_uncaptioned", lambda *_a, **_k: True)
    monkeypatch.setattr(caption_tree, "mirror_missing", lambda *_a, **_k: 0)
    monkeypatch.setattr(caption_tree, "combine_ocr", calls.combine)

    from library import downloads as DL

    def missing(rows):
        row = next((r for r in rows if r in calls.missing), None)
        return DL.by_id()[row] if row else None

    monkeypatch.setattr(preprocess, "_missing_model", missing)
    return calls


def _preprocess(*args):
    from scripts.tasks import preprocess

    preprocess.cmd_preprocess(["--inline", *args])


def _preprocess_te(*args):
    from scripts.tasks import preprocess

    preprocess.cmd_preprocess_te(["--inline", *args])


@pytest.mark.core
def test_preprocess_runs_every_step_in_order(chain, monkeypatch):
    from scripts.tasks import preprocess

    monkeypatch.setattr(preprocess, "_repa_pe_encoder", lambda: "pe_spatial")
    _preprocess()

    assert chain.order == [
        "resize",
        "autotag",
        "vae",
        "demote",
        "position",
        "implied",
        "correct",
        "ocr",
        "combine",
        "te",
        "index",
        "pe",
    ]
    for step in ("autotag", "position", "implied", "correct", "ocr"):
        assert "--apply" in chain.argv[step], step
    assert "reconcile" not in chain.order
    # Autotag fills images with no caption; TE stays mtime-aware.
    assert "--mode" not in chain.argv["autotag"]
    assert "--keep_symbols" in chain.argv["ocr"]
    assert (
        "--skip_done" in chain.argv["position"] and "--skip_done" in chain.argv["ocr"]
    )
    te = chain.argv["te"]
    assert "--overwrite" not in te
    assert te[te.index("--dir") + 1] == "post_image_dataset/resized"
    pe = chain.argv["pe"]
    assert pe[pe.index("--encoder") + 1] == "pe_spatial"


def test_pe_runs_only_with_repa_or_by_name(chain):
    _preprocess()
    assert "pe" not in chain.order
    _preprocess("--only", "pe", "--encoder", "pe", "--path_pattern", "a/*")
    assert chain.order[-1] == "pe"
    pe = chain.argv["pe"]
    assert pe[pe.index("--encoder") + 1] == "pe" and "--centroid" in pe
    assert pe[pe.index("--path_pattern") + 1] == "a/*"


@pytest.mark.core
def test_a_missing_model_skips_only_its_own_step(chain, capsys):
    chain.missing = {"sam3", "ocr_reader_18_v1_2"}
    _preprocess()

    assert "position" not in chain.order and "ocr" not in chain.order
    assert chain.order[:4] == ["resize", "autotag", "vae", "demote"]
    assert chain.order[4:] == ["implied", "correct", "combine", "te", "index"]
    summary = capsys.readouterr().out.split("skipped, for want of a model:")[1]
    assert "position: " in summary and "make download-model ARGS=sam3" in summary
    assert "hf auth login" in summary  # SAM3 is gated
    assert "ocr: " in summary and "ARGS=ocr_reader_18_v1_2" in summary


def test_a_skipped_cache_fails_the_run_after_the_rest(chain):
    """Training cannot start without latents, so a chained job must not."""
    chain.missing = {"anima_vae"}
    with pytest.raises(SystemExit) as exc:
        _preprocess()
    assert "vae" in str(exc.value)
    assert "te" in chain.order and "vae" not in chain.order


@pytest.mark.core
@pytest.mark.parametrize("step", ["position", "ocr", "te"])
def test_an_error_inside_a_stage_ends_the_run(chain, step):
    chain.fail_on = step
    with pytest.raises(SystemExit) as exc:
        _preprocess()
    assert exc.value.code == 3
    assert "index" not in chain.order


def test_missing_model_fetches_and_reports_what_is_still_missing(monkeypatch):
    from types import SimpleNamespace

    from library import downloads as DL
    from scripts.tasks import preprocess

    rows = {
        "here": SimpleNamespace(id="here", installed=True),
        "gets": SimpleNamespace(id="gets", installed=False),
        "fails": SimpleNamespace(id="fails", installed=False),
    }
    fetched = []

    def fetch_all(assets, **_kw):
        for a in assets:
            fetched.append(a.id)
            a.installed = a.id == "gets"
        return []

    monkeypatch.setattr(DL, "by_id", lambda: rows)
    monkeypatch.setattr(DL, "fetch_all", fetch_all)
    assert preprocess._missing_model(("here", "gets")) is None
    assert preprocess._missing_model(("here", "fails")).id == "fails"
    assert fetched == ["gets", "fails"]


def test_every_step_model_row_is_in_the_catalog():
    from library import downloads as DL
    from scripts.tasks import preprocess as P

    rows = {
        step: P._stage_rows(step) for step in ("autotag", "position", "correct", "ocr")
    }
    assert set(rows["autotag"]) == {"tagger", "tagger_backbone"}
    assert "sam3" in rows["position"]
    assert set(rows["ocr"]) == {"ocr_reader_18_v1_2", "animetext_det"}
    named = [r for ids in rows.values() for r in ids]
    named += [*P._te_rows(), *(r for ids in P._PE_ROWS.values() for r in ids)]
    assert all(r in DL.by_id() for r in (*named, "anima_vae", "tagger"))


@pytest.mark.parametrize("source", ["config", "env", "flag"])
@pytest.mark.parametrize(
    "key, gone",
    [
        ("caption_autotag", {"autotag"}),
        ("caption_position_clauses", {"position"}),
        ("caption_ocr", {"ocr", "combine"}),
    ],
)
def test_an_explicit_off_knob_is_honoured(chain, monkeypatch, source, key, gone):
    args = []
    if source == "config":
        _stub_overrides(monkeypatch, {key: False})
    elif source == "env":
        monkeypatch.setenv(key.upper(), "0")
    else:
        args = [f"--no_{key}"]
    _preprocess(*args)
    assert not gone & set(chain.order)
    assert set(CAPTIONS_ORDER) - gone <= set(chain.order)

    # The same in preprocess-te, and a step named by hand still runs.
    chain.order.clear()
    _preprocess_te(*args)
    assert not gone & set(chain.order)
    chain.order.clear()
    step = min(gone - {"combine"})
    _preprocess("--only", step, *args)
    assert chain.order == [step]


def test_only_and_skip_pick_steps(chain):
    _preprocess("--only", "vae,te", "--skip", "demote")
    assert chain.order == ["vae", "te"]
    chain.order.clear()
    _preprocess("--skip", "ocr,position,vae")
    # Skipping OCR still attaches the lines already read; demote goes with vae.
    assert chain.order == [
        "resize", "autotag", "implied", "correct", "combine", "te", "index",
    ]  # fmt: skip
    chain.order.clear()
    _preprocess("--only", "demote")
    assert chain.order == ["demote"]


def test_unknown_steps_and_stray_flags_are_errors(chain, capsys):
    with pytest.raises(SystemExit):
        _preprocess("--only", "latents")
    assert "unknown step latents" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        _preprocess("--only", "position,ocr", "--flatten")
    assert "--flatten" in str(exc.value)
    assert chain.order == []


def test_a_step_named_alone_takes_its_own_flags(chain):
    # --flatten only edits text, so it needs no model.
    chain.missing = {"sam3"}
    _preprocess("--only", "position", "--flatten", "--mask_dilate", "7")
    assert chain.order == ["position"]
    argv = chain.argv["position"]
    assert "--flatten" in argv and argv[argv.index("--mask_dilate") + 1] == "7"


@pytest.mark.core
def test_path_pattern_scopes_every_step_once(chain, monkeypatch):
    from library.preprocess import caption_tree

    walks = []
    walk = caption_tree.captioned

    def captioned(*args, **scope):
        walks.append(scope["pattern"])
        return walk(*args, **scope)

    monkeypatch.setattr(caption_tree, "captioned", captioned)
    _preprocess("--path_pattern", "a/*", "--overwrite")
    for step, argv in chain.argv.items():
        if step == "combine":
            continue  # over the images the walk found
        elif step == "index":
            # A subset would replace the index of the whole dataset.
            assert "--path_pattern" not in argv
        else:
            assert argv.count("--path_pattern") == 1, step
            assert argv[argv.index("--path_pattern") + 1] == "a/*"
    assert walks and set(walks) == {"a/*"}
    assert "--overwrite" in chain.argv["vae"] and "--overwrite" in chain.argv["te"]


def test_reconcile_runs_alone_and_deletes_only_when_told(chain):
    _preprocess("--reconcile")
    assert chain.order == ["reconcile"]
    assert "--delete" not in chain.argv["reconcile"]
    _preprocess("--reconcile", "--delete")
    assert "--delete" in chain.argv["reconcile"]
    with pytest.raises(SystemExit):
        _preprocess("--delete")


def test_autotag_is_not_loaded_for_a_captioned_dataset(chain, monkeypatch):
    from library.preprocess import caption_tree

    monkeypatch.setattr(caption_tree, "has_uncaptioned", lambda *_a, **_k: False)
    chain.missing = {"tagger"}
    _preprocess("--only", "autotag")
    assert chain.order == []


@pytest.mark.core
def test_te_reads_the_masters_only_with_every_caption_knob_off(chain, monkeypatch):
    from scripts.tasks import preprocess

    monkeypatch.setattr(preprocess, "_variant_settings", lambda: ("0", "0.0", "0.0"))
    off = {
        "caption_autotag": False,
        "caption_position_clauses": False,
        "caption_ocr": False,
        "caption_implied": False,
    }
    _stub_overrides(monkeypatch, off)
    _preprocess("--skip", "vae")
    assert chain.order == ["resize", "te", "index"]
    te = chain.argv["te"]
    assert te[te.index("--dir") + 1] == "image_dataset"
    assert te[te.index("--match_images_from") + 1] == "post_image_dataset/resized"

    # Any one of them on writes into resized/, so that tree is encoded.
    _stub_overrides(monkeypatch, {**off, "caption_position_clauses": True})
    _preprocess("--only", "position,captions,te")
    te = chain.argv["te"]
    assert te[te.index("--dir") + 1] == "post_image_dataset/resized"
    assert "--match_images_from" not in te
    assert "--no_correct" in chain.argv["correct"]


# ----- preprocess-te ---------------------------------------------------------------


@pytest.mark.core
def test_preprocess_te_rebuilds_captions_then_encodes_with_overwrite(chain):
    _preprocess_te()
    assert chain.order == [*CAPTIONS_ORDER, "te"]
    for step in ("position", "ocr"):
        assert "--skip_done" not in chain.argv[step]
        _preprocess("--only", step)
        assert "--skip_done" not in chain.argv[step]
    te = chain.argv["te"]
    assert te.count("--overwrite") == 1
    assert te[te.index("--dir") + 1] == "post_image_dataset/resized"

    _preprocess_te("--overwrite", "--skip_position", "--skip_ocr")
    assert chain.order[-5:] == ["autotag", "implied", "correct", "combine", "te"]
    assert chain.argv["te"].count("--overwrite") == 1


@pytest.mark.core
def test_preprocess_te_dry_run_and_no_te_stop_before_the_encode(chain):
    _preprocess_te("--dry_run")
    assert chain.order == CAPTIONS_ORDER
    assert chain.argv.pop("combine")["apply"] is False
    assert not any("--apply" in argv for argv in chain.argv.values())
    chain.order.clear()
    _preprocess_te("--no_te")
    assert chain.order == CAPTIONS_ORDER
    assert "--apply" in chain.argv["position"]


def test_preprocess_te_routes_its_flags(chain):
    _preprocess_te(
        *("--ocr_min_det", "0.6", "--ocr_min_glyph", "20", "--strip_symbols"),
        *("--device", "cuda:1", "--caption_trigger_word", "@t", "--batch_size", "4"),
    )
    combine = chain.argv["combine"]
    assert (combine["min_det"], combine["min_glyph"]) == (0.6, 20.0)
    # The package strips pictographs by default and the trainer keeps them.
    assert "--keep_symbols" not in chain.argv["ocr"]
    for step in ("autotag", "position", "ocr"):
        argv = chain.argv[step]
        assert argv[argv.index("--device") + 1] == "cuda:1", step
    correct = chain.argv["correct"]
    assert correct[correct.index("--caption_trigger_word") + 1] == "@t"
    te = chain.argv["te"]
    assert te[te.index("--batch_size") + 1] == "4" and "--device" not in te


def test_preprocess_te_rejects_a_typo_before_any_stage(chain):
    with pytest.raises(SystemExit):
        _preprocess_te("--bach_size", "4")
    assert chain.order == []


# ----- one daemon job ---------------------------------------------------------------


def test_gpu_steps_go_to_one_daemon_job(chain, monkeypatch):
    from scripts.tasks import preprocess

    jobs = []
    monkeypatch.setattr(
        preprocess, "run_command", lambda label, argv, **kw: jobs.append((argv, kw))
    )
    monkeypatch.setenv("CAPTION_OCR", "0")
    preprocess.cmd_preprocess_te(["--queue", "--skip_position"])
    ((argv, kw),) = jobs
    assert argv == ["tasks.py", "preprocess-te", "--inline", "--skip_position"]
    assert kw["mode"] == "detach" and kw["stall_timeout"] == 0
    assert kw["extra_env"]["CAPTION_OCR"] == "0"
    assert chain.order == []

    # No GPU step: here. Already inside a job: here too, or it would wait on itself.
    preprocess.cmd_preprocess(["--only", "resize,captions"])
    assert chain.order == ["resize", "implied", "correct"]
    monkeypatch.setenv("ANIMA_DAEMON_JOB_DIR", "/tmp/job")
    monkeypatch.setattr(preprocess, "_execute", lambda *_a: None)
    preprocess.cmd_preprocess(["--only", "te"])
    assert len(jobs) == 1 and chain.order[-1] == "te"


# ----- caption_tree ------------------------------------------------------------------


def test_caption_tree_mirrors_the_masters(tmp_path):
    from library.preprocess.caption_tree import has_uncaptioned, mirror_missing

    source, resized = tmp_path / "src", tmp_path / "resized"
    for d in (resized / "a", source / "a"):
        d.mkdir(parents=True)
    for rel in ("a/1.png", "a/2.png"):
        (resized / rel).write_bytes(b"pixels")
    (source / "a/1.txt").write_text("1girl, smile")
    assert has_uncaptioned(resized, source)
    (source / "a/2.txt").write_text("1boy")
    assert not has_uncaptioned(resized, source)
    (resized / "a/2.txt").write_text("1boy, solo")
    assert mirror_missing(resized, source) == 1
    assert (resized / "a/1.txt").read_text() == "1girl, smile"
    assert (resized / "a/2.txt").read_text() == "1boy, solo"


# ----- position format, implied cut -----------------------------------------------------


def test_position_step_uses_the_thin_format(monkeypatch):
    """The clause format is the base; the step's own flags still win."""
    from library.preprocess.position_format import position_fields
    from scripts.tasks import preprocess

    monkeypatch.setattr(preprocess, "_path", lambda key, default: default)
    req = preprocess._position_request({"path_pattern": "*"})
    for key, value in position_fields().items():
        assert getattr(req, key) == value, key
    req = preprocess._position_request({"path_pattern": "*"}, ["--mask_dilate", "0"])
    assert req.mask_dilate == 0


def test_implied_cut_can_be_turned_off(chain, monkeypatch):
    _preprocess("--only", "captions")
    assert chain.order == ["implied", "correct"]
    assert "--implied" in chain.argv["implied"]
    chain.order.clear()
    monkeypatch.setenv("CAPTION_IMPLIED", "0")
    _preprocess("--only", "captions")
    assert chain.order == ["correct"]


# ----- target table -------------------------------------------------------------------


@pytest.mark.core
def test_every_moved_name_prints_a_command_that_exists(capsys, monkeypatch):
    import importlib.util
    import re
    import shlex
    import sys

    import tasks
    from library import downloads as DL
    from scripts.tasks import preprocess

    assert not set(tasks.MOVED) & set(tasks.COMMANDS)
    for name, command in tasks.MOVED.items():
        monkeypatch.setattr(sys, "argv", ["tasks.py", name, "--flag", "a b"])
        with pytest.raises(SystemExit) as exc:
            tasks.main()
        assert exc.value.code
        err = capsys.readouterr().err
        assert command in err and "--flag 'a b'" in err

        words = shlex.split(re.sub(r"<[^>]*>", "x", command))
        if words[0] == "python":
            if words[1] == "-m":
                assert importlib.util.find_spec(words[2]), command
            else:
                assert (preprocess.ROOT / words[1]).is_file(), command
            continue
        assert words[0] == "make" and words[1] in tasks.COMMANDS, command
        args = next((w[5:].split() for w in words if w.startswith("ARGS=")), [])
        if words[1] == "preprocess":
            preprocess._chain_args("preprocess", args)
        elif words[1] == "download-model" and args and args != ["x"]:
            DL.resolve(args)


def test_every_target_resolves_and_help_lists_it_once(capsys, monkeypatch):
    import sys

    import tasks

    for name, (fn, line) in tasks.COMMANDS.items():
        assert callable(fn.resolve()), name
        assert "\n" not in line and len(line) <= 85, name
        assert fn.resolve().__doc__, name
    assert set(tasks._HEADINGS) <= set(tasks.COMMANDS)
    monkeypatch.setattr(sys, "argv", ["tasks.py", "--help"])
    with pytest.raises(SystemExit):
        tasks.main()
    out = capsys.readouterr().out
    for name in tasks.COMMANDS:
        assert sum(row.split()[:1] == [name] for row in out.splitlines()) == 1, name
