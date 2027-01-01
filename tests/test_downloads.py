"""The model catalog and the download targets that drive it.

The behaviour worth pinning is the *wiring*: rows land where loaders look, every
target resolves to real ids, and a present file is not re-fetched. Downloading itself is ``anime_tools``' tested
code — mock at the ``Asset.fetch`` boundary rather than at the hub.
"""

from __future__ import annotations

import pytest

from library import downloads as DL


def test_the_two_catalog_halves_have_disjoint_ids():
    """``by_id`` merges them; a collision would silently shadow a row."""
    trainer = {a.id for a in DL.catalog()}
    curation = {a.id for a in DL.curation_catalog()}
    assert not (trainer & curation)
    assert len(DL.by_id()) == len(trainer) + len(curation)


def test_every_group_and_the_default_set_name_real_rows():
    """A typo in ``GROUPS`` is a make target that downloads nothing."""
    known = set(DL.by_id())
    for group, ids in DL.GROUPS.items():
        assert set(ids) <= known, group
    assert set(DL.DEFAULT_SET) <= known
    assert "mit" not in DL.GROUPS


def test_every_alias_and_pack_resolves():
    """``resolve`` precedence is alias → pack → row; every token of the first
    two kinds must land on rows, and the two ``pe`` meanings must differ."""
    for name in (*DL.GROUP_ALIASES, *DL.by_pack()):
        assert DL.resolve([name]), name
    # The make target `pe` is both towers; the pack `pe` is PE-Core alone.
    assert [a.id for a in DL.resolve(["pe"])] == ["pe_core", "pe_spatial"]
    assert [a.id for a in DL.by_pack()["pe"]] == ["pe_core"]
    # `tagger` the alias (checkpoint only) shadows `tagger` the pack.
    assert [a.id for a in DL.resolve(["tagger"])] == ["tagger"]
    assert len(DL.by_pack()["tagger"]) > 1


def test_every_visible_row_belongs_to_a_listed_pack():
    """The GUI renders by pack: a row with a pack id that is not in ``PACKS``
    would silently vanish from both tabs."""
    pack_ids = {p.id for p in DL.PACKS}
    for a in DL.full_catalog():
        assert a.pack in pack_ids, a.id
    assert DL.PACKS[: len(DL.TRAINER_PACKS)] == DL.TRAINER_PACKS
    assert [p.id for p in DL.TRAINER_PACKS] == [
        "anima",
        "anima-dit-int8",
        "anima-pixel-head",
        "anima-vae-sorry",
        "pe",
        "cjk",
        "moss-base",
        "moss-sft",
        "moss-dit-int8",
        "moss-te-int8",
        "moss-te-fp8",
        "moss-te-bf16",
    ]
    assert not (set(DL.HIDDEN_PACKS) & pack_ids)


@pytest.mark.core
def test_the_first_run_set_is_the_mandatory_set():
    """v2 default: masking is opt-in, so SAM3 must not be in a fresh install's
    path — its gated repo was the first-run failure this removes. The CJK vocab
    pack is the opposite: base.toml enables it, so the set must install it."""
    assert "sam3" not in DL.DEFAULT_SET
    assert "vocab_pack" in DL.DEFAULT_SET
    assert "mit_text" not in DL.DEFAULT_SET
    assert "mit_text" not in DL.by_id()
    # …and the rows a default preprocess actually needs are.
    assert {"anima_dit", "anima_te", "anima_vae", "tagger"} <= set(DL.DEFAULT_SET)


@pytest.mark.core
def test_rows_land_where_the_loaders_look():
    """The catalog's one rule: a path a loader owns separately is a Download
    button that writes where the loader will not look."""
    from library.anima import vocab_pack
    from library.vision import encoders

    rows = DL.by_id()
    assert encoders._default_pe_model_id() == str(DL.default_pe_core_path())
    assert rows["pe_core"].dest / DL.PE_CORE_FILENAME == DL.default_pe_core_path()

    assert vocab_pack.PACK_REPO == rows["vocab_pack"].repo
    assert vocab_pack.DEFAULT_PACK_PREFIX.startswith(f"models/{DL.VOCAB_PACK_DIR}/")
    assert rows["vocab_pack"].dest == DL.default_vocab_pack_dir()
    from library.env import anima_home, resolve_under_home

    assert (
        resolve_under_home(vocab_pack.DEFAULT_PACK_PREFIX)
        == DL.default_vocab_pack_prefix()
        == anima_home() / "models" / DL.VOCAB_PACK_DIR / DL.VOCAB_PACK_STEM
    )


@pytest.mark.core
def test_moss_rows_land_where_library_moss_looks():
    """``library/moss`` reads every part from ``<variant>/<subfolder>``; the TE,
    VAE and tokenizer only ever from Base, so SFT ships its DiT alone."""
    from library.moss import requests as moss

    rows = DL.by_id()
    for variant in moss.VARIANTS:
        root = moss.variant_dir(None, variant)
        assert rows[f"moss_{variant}_root"].dest == root
        assert rows[f"moss_{variant}_transformer"].dest == root / "transformer"
    base = moss.variant_dir(None, "base")
    for part in ("text_encoder", "vae", "tokenizer", "scheduler"):
        assert rows[f"moss_base_{part}"].dest == base / part
        assert f"moss_sft_{part}" not in rows
    # the default text_encoder=int8 never reads the 16.8 GB bf16 TE
    assert "moss_base_text_encoder" not in DL.GROUPS["moss-base"]
    assert DL.GROUPS["moss-te-bf16"] == ("moss_base_text_encoder",)
    assert not set(DL.GROUPS["moss-base"]) & set(DL.DEFAULT_SET)
    assert not set(DL.GROUPS["moss-sft"]) & set(DL.DEFAULT_SET)


@pytest.mark.core
def test_anima_rows_land_on_the_base_config_defaults():
    """``configs/base.toml`` points training at these three exact paths."""
    import tomllib
    from library.env import anima_home

    cfg = tomllib.loads((anima_home() / "configs" / "base.toml").read_text("utf-8"))
    rows = DL.by_id()
    configured = {
        "anima_dit": cfg["pretrained_model_name_or_path"],
        "anima_te": cfg["qwen3"],
        "anima_vae": cfg["vae"],
    }
    for row_id, rel in configured.items():
        row = rows[row_id]
        landed = row.dest / row.files[0].rsplit("/", 1)[-1]
        assert landed == anima_home() / rel, row_id
    # v2: the CJK pack ships enabled, so its default prefix must be exactly
    # where the ``vocab_pack`` row lands (and where the loader auto-fetches).
    assert cfg["vocab_pack"] == f"models/{DL.VOCAB_PACK_DIR}/{DL.VOCAB_PACK_STEM}"
    assert anima_home() / cfg["vocab_pack"] == DL.default_vocab_pack_prefix()
    for name in rows["vocab_pack"].files:
        assert (rows["vocab_pack"].dest / name).with_suffix("") == (
            DL.default_vocab_pack_prefix()
        )


def test_fetch_skips_an_installed_row(monkeypatch):
    """Idempotency contract (GH #21): a re-run verifies, it does not re-fetch.

    Rows that move files out of ``hf``'s ``--local-dir`` layout would otherwise
    re-pull the whole repo, because the hub no longer sees them where it looks.
    """
    asset = DL.by_id()["sam3"]
    monkeypatch.setattr(type(asset), "installed", property(lambda _self: True))
    monkeypatch.setattr(
        type(asset), "fetch", lambda *_a, **_k: pytest.fail("re-fetched")
    )

    assert DL.fetch(asset, log=lambda _m: None) is False


def test_fetch_all_continues_past_a_failure_and_reports_it():
    """One gated repo without granted access must not abort the row beside it."""
    fetched: list[str] = []

    class _Row:
        def __init__(self, title, ok):
            self.title, self._ok, self.installed = title, ok, False
            self.repo = self.location = "-"
            self.dest = None

        def fetch(self, _log):
            if not self._ok:
                raise FileNotFoundError("gated")
            fetched.append(self.title)

    failed = DL.fetch_all(
        [_Row("a", True), _Row("b", False), _Row("c", True)], log=lambda _m: None
    )

    assert fetched == ["a", "c"]
    assert failed == ["b"]


def test_download_targets_name_rows_that_exist(monkeypatch):
    """``download-models`` and every alias fetch something — the failure mode is
    a command that prints nothing and exits 0."""
    from scripts.tasks import downloads

    picked: list[list[str]] = []
    monkeypatch.setattr(
        DL,
        "fetch_all",
        lambda assets, **_kw: picked.append([a.id for a in assets]) or [],
    )
    downloads.cmd_download_models([])
    for alias in DL.GROUP_ALIASES:
        downloads.cmd_download_model([alias])
    assert len(picked) == 1 + len(DL.GROUP_ALIASES)
    assert all(picked)


def test_download_model_takes_variants_beside_rows(monkeypatch):
    from scripts.tasks import downloads

    rows, variants = [], []
    monkeypatch.setattr(
        DL, "fetch_all", lambda assets, **_kw: rows.extend(a.id for a in assets) or []
    )
    monkeypatch.setattr(
        downloads, "_fetch_variants", lambda names, _extra: variants.extend(names)
    )
    name = next(iter(downloads.ANIMA_VARIANTS))
    downloads.cmd_download_model(["sam3", name])
    assert rows == ["sam3"] and variants == [name]
    with pytest.raises(SystemExit, match="no-such-model"):
        downloads.cmd_download_model(["no-such-model"])


def test_every_title_key_exists_in_every_language():
    """A missing key silently falls back to English — worst for the KR/JA/ZH
    users who are most of the base."""
    pytest.importorskip("PySide6")
    from gui.i18n import TRANSLATIONS
    from gui.dialogs.system import _PACK_KEYS, _TITLE_KEYS

    extra = (
        "curation_models_intro",
        "models_tab_anima",
        "models_tab_moss",
        "moss_models_intro",
        "models_first_run_installed",
        "models_tab_curation",
        "models_download_missing",
        "models_all_installed",
        "models_used_by",
        "models_download_pack",
        "models_redownload_pack",
    )
    pack_keys = [k for key in _PACK_KEYS.values() for k in (key, f"{key}_desc")]
    for lang, table in TRANSLATIONS.items():
        for key in (*_TITLE_KEYS.values(), *pack_keys, *extra):
            assert key in table, f"{lang}: {key}"
        assert "model_mit" not in table, lang
    # Every pack the trainer shows has a translated title (the fallback is the
    # catalog's English title, which the KR/JA/ZH users should not see).
    assert set(_PACK_KEYS) == {p.id for p in DL.PACKS}


def test_inference_model_paths_read_env(monkeypatch, tmp_path):
    """``inference.py`` and the ``make test`` argv take ``ANIMA_*``; a flag still wins."""
    from library import env
    from library.inference.args import build_default_args
    from scripts.tasks._common import INFERENCE_BASE

    monkeypatch.setattr("library.downloads.load_dotenv", lambda: {})
    for name in ("ANIMA_DIT", "ANIMA_TEXT_ENCODER", "ANIMA_VAE"):
        monkeypatch.delenv(name, raising=False)
    argv = INFERENCE_BASE[2:]
    args = build_default_args(argv)
    assert args.vae.endswith("models/vae/qwen_image_vae.safetensors")
    assert args.dit.endswith("anima-base-v1.0.safetensors")
    assert args.text_encoder.endswith("qwen_3_06b_base.safetensors")

    monkeypatch.setenv("ANIMA_VAE", "models/vae/other.safetensors")
    monkeypatch.setenv("ANIMA_DIT", str(tmp_path / "dit.safetensors"))
    args = build_default_args(argv)
    assert args.vae == str(env.anima_home() / "models/vae/other.safetensors")
    assert args.dit == str(tmp_path / "dit.safetensors")
    assert build_default_args([*argv, "--vae", "x.safetensors"]).vae == "x.safetensors"
