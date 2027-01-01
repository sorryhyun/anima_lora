"""Trainer-side model catalog — the Anima half of the download surface.

The curation half is :mod:`anime_tools.downloads`: one
:class:`~anime_tools.downloads.Asset` per checkpoint (tagger, SAM3, PE-Spatial,
the tag KB, the OCR stack…) carrying repo, files, destination and an **offline**
installed probe. This module adds the rows only the trainer needs — the Anima
base weights, PE-Core, the CJK vocab pack — as the same ``Asset`` kind, so
``make download-model`` and the GUI read one list.

Both halves land under ``<repo>/models`` because ``ANIMA_HOME`` is pinned to
this checkout (below, and in ``scripts/tasks/_common.py``).

Rows group into **packs** (:class:`~anime_tools.downloads.Pack`): the
trainer's ``anima`` / ``pe`` / ``cjk`` plus the package's, minus
:data:`HIDDEN_PACKS`. ``make download-model`` and the GUI's pack buttons
address packs, legacy make-target aliases or row ids through :func:`resolve`.

Same rule as the package's: **this is the single source of truth for weight
locations.** ``library/vision/encoders.py`` and ``library/anima/vocab_pack.py``
import their defaults from here; a loader must not spell its own path, or the
Download button writes somewhere the loader does not look.
"""

from __future__ import annotations

import os
from pathlib import Path

from library.env import anima_home, load_dotenv, resolve_under_home

# Pin the package's home to the trainer's *before* anything reads a catalog:
# ``curation_home()`` falls back to ``ANIMA_HOME`` and then to the CWD, so an
# ``import anima_lora`` from another directory would otherwise probe the
# curation rows at ``./models``. An explicit ANIME_TOOLS_HOME still wins.
if not os.environ.get("ANIMA_HOME"):
    os.environ["ANIMA_HOME"] = str(anima_home())

from anime_tools.downloads import (  # noqa: E402
    PACKS as _CURATION_PACKS,
    Asset,
    Pack,
    catalog as _package_catalog,
)


def models_dir() -> Path:
    """``<repo home>/models`` — where every row below lands."""
    return anima_home() / "models"


# Anima base: DiT + text encoder + VAE from one repo's ``split_files/`` tree.
# Three rows because they land in three directories (``Asset`` flattens into a
# single ``dest``).
ANIMA_REPO = "circlestone-labs/Anima"
ANIMA_DIT_FILE = "anima-base-v1.0.safetensors"
ANIMA_TE_FILE = "qwen_3_06b_base.safetensors"
ANIMA_VAE_FILE = "qwen_image_vae.safetensors"
# The base DiT with its block linears in int8 (GPTQ forward copies); read by
# ``library/anima/int8.py`` under ``--int8``. The name is the DiT's stem plus
# ``_int8_gptq``, which is how it is found beside the DiT.
ANIMA_DIT_INT8_REPO = "sorryhyun/anima-base-v1.0-int8"
ANIMA_DIT_INT8_FILE = "anima-base-v1.0_int8_gptq.safetensors"

# Pixel head: decodes the DiT's last features to RGB in place of the VAE
# (``library/anima/pixel_head.py``, ``inference.py --decoder pixel_head``).
ANIMA_PIXEL_HEAD_REPO = "sorryhyun/anima-pixel-decoder"
# The Hub keeps one folder per output scale (``x1/``, ``x2/``, ``multi/``). The ×1 rows land
# in ``models/pixel_heads/``, the ×2 row in ``models/vae/``.
ANIMA_PIXEL_HEADS_DIR = "pixel_heads"
ANIMA_PIXEL_HEAD_SUBFOLDER = "x1"
ANIMA_PIXEL_HEAD_FILE = "anima_pixel_decoder_base.safetensors"
# v2 of the base: from scratch against the VAE decode at every point (base DiT σ 0 – 0.136,
# turbo v5 at σ 0.5); picked like the sharp file.
ANIMA_PIXEL_HEAD_BASE_V2_FILE = "anima_pixel_decoder_base_v2.safetensors"
# The base with a GAN finish; never a default, picked with --pixel_head / PIXEL_HEAD=.
ANIMA_PIXEL_HEAD_SHARP_FILE = "anima_pixel_decoder_sharp.safetensors"
# RGBA preview: RGB and alpha from one readout, base points only; picked like the sharp file.
ANIMA_PIXEL_HEAD_RGBA_FILE = "anima_pixel_decoder_rgba_preview.safetensors"
# The ×2 file (``--pixel_scale 2``): decodes and 2× upscales in one readout, no ×1 output.
ANIMA_PIXEL_HEAD_X2_SUBFOLDER = "x2"
ANIMA_PIXEL_HEAD_X2_FILE = "anima_pixel_head_x2.safetensors"

# The VAE tuned to keep fine texture, encoder and decoder; never a default, picked with
# ``--vae`` / ``ANIMA_VAE``. Latents cached with it stay apart from the released VAE's.
ANIMA_VAE_SORRY_REPO = "sorryhyun/anima-vae-sorry"
ANIMA_VAE_SORRY_FILE = "anima_vae_sorry.safetensors"

# PE-Core-L14-336 — global/CLIP-aligned vision features (CMMD validation
# only). PE-Spatial, the REPA/grouping tower, is the package's row.
PE_CORE_REPO = "facebook/PE-Core-L14-336"
PE_CORE_FILENAME = "PE-Core-L14-336.pt"
PE_DIR = "pe"

# CJK vocab pack — a text-encoder asset, not an adapter. The repo's
# ``tokenizer_qwen3/`` is for pipelines without a Qwen3 tokenizer of their own;
# this one reuses the text encoder's, so it is not fetched.
VOCAB_PACK_REPO = "sorryhyun/anima-vocab-pack-cjk"
VOCAB_PACK_STEM = "anima_cjk_vocab_pack_jp_v2"
VOCAB_PACK_DIR = "vocab_packs"


# MOSS-Image (OpenMOSS, Apache-2.0) — not Anima; the ``library/moss/`` line.
# One diffusers folder per variant under ``models/moss_image/``. SFT is a fine-tune
# of Base with identical TE / VAE / tokenizer, so the SFT pack is its DiT
# alone and ``library/moss/loader.py`` always reads those three from Base. The bf16
# TE is its own pack: the default ``text_encoder=int8`` never reads it. Requests can
# name single files (ComfyUI's) in place of these: ``library/moss/weights.py``.
MOSS_DIR = "moss_image"
MOSS_VARIANT_DIRS = {"base": "MOSS-Image-Base", "sft": "MOSS-Image-SFT"}
MOSS_REPOS = {
    "base": "OpenMOSS-Team/MOSS-Image-Base",
    "sft": "OpenMOSS-Team/MOSS-Image-SFT",
}
_MOSS_DIT_SHARDS = 3
_MOSS_TE_SHARDS = 4
# The same TE as one quantized file (``library/moss/fp8.py`` / ``int8.py``, ComfyUI's
# mixed-precision format) plus its ``config.json``; ``text_encoder=int8`` (the
# default) / ``fp8`` loads it instead of the bf16 shards. Tokenizer still comes
# from Base.
MOSS_TE_FP8_REPO = "sorryhyun/MOSS-Image-Qwen3.5-9B-fp8"
MOSS_TE_FP8_FILE = "qwen35_9b_fp8_e4m3fn.safetensors"
MOSS_TE_FP8_DIR = "fp8"
MOSS_TE_INT8_REPO = "sorryhyun/MOSS-Image-Qwen3.5-9B-int8"
MOSS_TE_INT8_FILE = "qwen35_9b_int8_convrot.safetensors"
MOSS_TE_INT8_DIR = "int8"
# Base's DiT with its block linears in int8 (GPTQ forward copies); read by
# ``library/moss/dit_int8/base.py``, the ``TrainRequest.int8`` default.
MOSS_DIT_INT8_REPO = "sorryhyun/MOSS-Image-Base-int8"
MOSS_DIT_INT8_FILE = "moss_image_base_int8_gptq.safetensors"


def default_anima_path(kind: str) -> Path:
    """The ``inference.py`` default for an unset ``--dit`` / ``--text_encoder`` /
    ``--vae`` (``dit`` / ``te`` / ``vae``): ``ANIMA_DIT`` / ``ANIMA_TEXT_ENCODER`` /
    ``ANIMA_VAE`` (``.env`` included), else ``<models_dir>/<kind dir>/<file>``."""
    load_dotenv()
    env = {"dit": "ANIMA_DIT", "te": "ANIMA_TEXT_ENCODER", "vae": "ANIMA_VAE"}[kind]
    if override := os.environ.get(env):
        return resolve_under_home(override)
    name = {"dit": ANIMA_DIT_FILE, "te": ANIMA_TE_FILE, "vae": ANIMA_VAE_FILE}[kind]
    return models_dir() / kind_dir(kind) / name


def default_pixel_head_path() -> Path:
    """``<models_dir>/pixel_heads/anima_pixel_decoder_base.safetensors`` — the ×1
    pixel head."""
    return models_dir() / ANIMA_PIXEL_HEADS_DIR / ANIMA_PIXEL_HEAD_FILE


def default_pe_core_path() -> Path:
    """``<models_dir>/pe/PE-Core-L14-336.pt`` — what ``library/vision`` loads."""
    return models_dir() / PE_DIR / PE_CORE_FILENAME


def default_moss_dir() -> Path:
    """``<models_dir>/moss_image`` — holds ``MOSS-Image-Base/`` and
    ``MOSS-Image-SFT/``; ``library/moss/requests.py`` resolves variants under it."""
    return models_dir() / MOSS_DIR


def default_moss_te_fp8_dir() -> Path:
    """``<models_dir>/moss_image/fp8`` — ``config.json`` + the fp8 TE file."""
    return default_moss_dir() / MOSS_TE_FP8_DIR


def default_moss_te_int8_dir() -> Path:
    """``<models_dir>/moss_image/int8`` — ``config.json`` + the INT8 TE file."""
    return default_moss_dir() / MOSS_TE_INT8_DIR


def default_vocab_pack_dir() -> Path:
    """``<models_dir>/vocab_packs`` — the dir ``vocab_pack`` in
    ``configs/base.toml`` points a stem into."""
    return models_dir() / VOCAB_PACK_DIR


def default_vocab_pack_prefix() -> Path:
    """``<models_dir>/vocab_packs/anima_cjk_vocab_pack_jp_v2`` — the path prefix
    (no suffix) ``configs/base.toml`` ships as ``vocab_pack`` and the loader's
    auto-fetch recognises as the shipped pack."""
    return default_vocab_pack_dir() / VOCAB_PACK_STEM


# The trainer's packs — what a "Download pack" button on the Anima tab is a
# button *for*. The package's own (tagger / tags / masking / ocr / grouping)
# follow them in ``PACKS``; a row's ``pack`` is one of these ids.
TRAINER_PACKS: tuple[Pack, ...] = (
    Pack(
        "anima",
        "Anima base",
        "The DiT, the Qwen3-0.6B text encoder and the Qwen-Image VAE — every "
        "training and inference run needs all three.",
    ),
    Pack(
        "anima-dit-int8",
        "Anima INT8 DiT",
        "Anima base's DiT with its block linears in int8 GPTQ (~2.4 GB), for "
        "--int8: fetched on first use.",
    ),
    Pack(
        "anima-pixel-head",
        "Anima pixel head",
        "Decoders (~95 MB each, ×1 and ×2) that turn the DiT's last-step features "
        "into the image in place of the VAE, for --decoder pixel_head: fetched on "
        "first use.",
    ),
    Pack(
        "anima-vae-sorry",
        "Anima VAE, tuned for texture",
        "The Qwen-Image VAE with its encoder and decoder tuned to keep fine texture "
        "(~510 MB). Optional: picked with --vae, never a default.",
    ),
    Pack(
        "pe",
        "PE-Core",
        "PE-Core-L14-336: the CMMD validation metric (use_cmmd, off by default). "
        "REPA caches PE-Spatial instead — the Grouping pack.",
    ),
    Pack(
        "cjk",
        "CJK vocab pack",
        "Extra text-encoder rows for Japanese / Korean / Chinese caption and "
        "prompt spans. On by default since v2; English text is unchanged "
        "either way.",
    ),
    Pack(
        "moss-base",
        "MOSS-Image Base",
        "MOSS-Image-Base (not Anima): the 5B DiT, the FLUX.2 VAE and the tokenizer — "
        "~10 GB. The MOSS line's LoRA substrate; the text encoder is a pack of its own.",
    ),
    Pack(
        "moss-sft",
        "MOSS-Image SFT",
        "MOSS-Image-SFT's DiT alone (~10 GB); it reuses Base's text encoder, VAE "
        "and tokenizer.",
    ),
    Pack(
        "moss-dit-int8",
        "MOSS-Image INT8 DiT",
        "MOSS-Image Base's DiT with its 252 block linears in int8 GPTQ (~5 GB), the "
        "default int8 training base: fetched on first use.",
    ),
    Pack(
        "moss-te-int8",
        "MOSS-Image INT8 text encoder",
        "The Qwen3.5-9B text encoder in INT8 W8A8 (~9.2 GB instead of 16.8 GB), "
        "the default text_encoder=int8: all 32 layers fit on a 16 GB card. The "
        "tokenizer still comes from the Base pack.",
    ),
    Pack(
        "moss-te-fp8",
        "MOSS-Image fp8 text encoder",
        "The Qwen3.5-9B text encoder in fp8 (~9.2 GB instead of 16.8 GB) for "
        "text_encoder=fp8: all 32 layers fit on a 16 GB card. The tokenizer "
        "still comes from the Base pack.",
    ),
    Pack(
        "moss-te-bf16",
        "MOSS-Image bf16 text encoder",
        "The Qwen3.5-9B text encoder as MOSS-Image-Base ships it (16.8 GB), for "
        "text_encoder=bf16: fetched on first use.",
    ),
)

# Package packs the trainer does not offer: not listed, resolved or downloaded
# from here.
HIDDEN_PACKS: tuple[str, ...] = ("translate",)

PACKS: tuple[Pack, ...] = (
    *TRAINER_PACKS,
    *(p for p in _CURATION_PACKS if p.id not in HIDDEN_PACKS),
)
"""Display order: the trainer's packs, then the package's that survive
:data:`HIDDEN_PACKS`. ``make download-model`` and the GUI accept a pack id
wherever they accept a row id."""

PACK_BY_ID: dict[str, Pack] = {p.id: p for p in PACKS}


def _anima_row(kind: str, filename: str, title: str, used_by: str) -> Asset:
    """One of the three Anima base weights.

    The repo path rides in ``files`` rather than ``subfolder`` so the flatten in
    ``Asset.fetch`` lands it directly on the config's default path.
    """
    return Asset(
        id=f"anima_{kind}",
        pack="anima",
        title=title,
        repo=ANIMA_REPO,
        files=(f"split_files/{kind_dir(kind)}/{filename}",),
        dest=models_dir() / kind_dir(kind),
        used_by=used_by,
        notes="Path is a `configs/base.toml` default; the three together are "
        "~5 GB and every training and inference run needs all of them.",
    )


def _moss_row(variant, part, title, files, used_by, *, pack="", optional=(), notes=""):
    """One subfolder of a MOSS diffusers repo. ``Asset`` flattens into ``dest``,
    so each subfolder (``transformer/``, ``text_encoder/``…) is its own row with
    ``subfolder`` set; ``part=""`` is the repo root."""
    root = default_moss_dir() / MOSS_VARIANT_DIRS[variant]
    return Asset(
        id=f"moss_{variant}_{part or 'root'}",
        pack=pack or f"moss-{variant}",
        title=title,
        repo=MOSS_REPOS[variant],
        files=tuple(files),
        optional=tuple(optional),
        subfolder=part,
        dest=root / part if part else root,
        used_by=used_by,
        notes=notes,
    )


def _moss_rows() -> tuple[Asset, ...]:
    dit = (
        "config.json",
        "diffusion_pytorch_model.safetensors.index.json",
        *(
            f"diffusion_pytorch_model-{i:05d}-of-{_MOSS_DIT_SHARDS:05d}.safetensors"
            for i in range(1, _MOSS_DIT_SHARDS + 1)
        ),
    )
    root = ("model_index.json", "pipeline_moss_image.py")
    used = "library/moss (scripts/moss/*)"
    return (
        _moss_row(
            "base",
            "",
            "MOSS-Image Base — index + reference pipeline",
            root,
            used,
            optional=("LICENSE", "README.md"),
            notes="pipeline_moss_image.py is the reference library/moss/model.py "
            "is vendored from; nothing loads it at run time.",
        ),
        _moss_row(
            "base",
            "transformer",
            "MOSS-Image Base DiT (5B)",
            dit,
            f"{used} · the LoRA training substrate",
            notes="~10.2 GB bf16.",
        ),
        _moss_row(
            "base",
            "text_encoder",
            "Qwen3.5-9B text encoder (MOSS)",
            (
                "config.json",
                "model.safetensors.index.json",
                *(
                    f"model-{i:05d}-of-{_MOSS_TE_SHARDS:05d}.safetensors"
                    for i in range(1, _MOSS_TE_SHARDS + 1)
                ),
            ),
            f"{used} · text_encoder=bf16 (TE caching and prompt encoding)",
            pack="moss-te-bf16",
            notes="~16.8 GB bf16, layer-offloaded onto the card. The default is the INT8 "
            "file; this one is fetched on first use.",
        ),
        _moss_row(
            "base",
            "vae",
            "FLUX.2 VAE (MOSS)",
            ("config.json", "diffusion_pytorch_model.safetensors"),
            f"{used} · latent caching and decoding (Base and SFT)",
        ),
        _moss_row(
            "base",
            "tokenizer",
            "Qwen3.5 tokenizer (MOSS)",
            ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"),
            f"{used} · TE caching and prompt encoding",
        ),
        _moss_row(
            "base",
            "scheduler",
            "MOSS-Image scheduler config",
            ("scheduler_config.json",),
            used,
        ),
        Asset(
            id="moss_dit_int8",
            pack="moss-dit-int8",
            title="MOSS-Image Base DiT, INT8 GPTQ",
            repo=MOSS_DIT_INT8_REPO,
            files=(MOSS_DIT_INT8_FILE,),
            dest=default_moss_dir(),
            used_by=f"{used} · TrainRequest.int8, the default (forward copies)",
            notes="~5 GB. The 252 block linears INT8 ConvRot with offline GPTQ, the "
            "rest bf16. Base only; a fingerprint of the first and last block linears refuses any other DiT.",
        ),
        Asset(
            id="moss_te_int8",
            pack="moss-te-int8",
            title="Qwen3.5-9B text encoder, INT8 W8A8 (MOSS)",
            repo=MOSS_TE_INT8_REPO,
            files=("config.json", MOSS_TE_INT8_FILE),
            optional=("README.md",),
            dest=default_moss_te_int8_dir(),
            used_by=f"{used} · text_encoder=int8, the default (TE caching and prompt encoding)",
            notes="~9.2 GB. Decoder linears INT8 ConvRot (Hadamard-rotated, per-row "
            "scale; SmoothQuant 0.5 + activation-aware GPTQ), int8 activations; "
            "embedding rel. L2 ~0.10 vs bf16 on the calibration eval split, as fp8 "
            "(our private calibration eval), ~1.7x fp8's encode speed.",
        ),
        Asset(
            id="moss_te_fp8",
            pack="moss-te-fp8",
            title="Qwen3.5-9B text encoder, fp8 (MOSS)",
            repo=MOSS_TE_FP8_REPO,
            files=("config.json", MOSS_TE_FP8_FILE),
            optional=("README.md",),
            dest=default_moss_te_fp8_dir(),
            used_by=f"{used} · text_encoder=fp8 (TE caching and prompt encoding)",
            notes="~9.2 GB. Decoder linears float8_e4m3fn (per-tensor scale, "
            "GPTQ-rounded), the rest as in Base; embedding rel. L2 ~0.05 vs bf16. "
            "Also loads in ComfyUI's MOSS-Image Load Qwen3.5.",
        ),
        _moss_row(
            "sft",
            "",
            "MOSS-Image SFT — index + reference pipeline",
            root,
            used,
            optional=("LICENSE", "README.md"),
        ),
        _moss_row(
            "sft",
            "transformer",
            "MOSS-Image SFT DiT (5B)",
            dit,
            f"{used} · --model sft",
            notes="~10.2 GB bf16. TE / VAE / tokenizer come from the Base pack.",
        ),
    )


def kind_dir(kind: str) -> str:
    """``models/`` subdirectory for an Anima base component."""
    return {
        "dit": "diffusion_models",
        "te": "text_encoders",
        "vae": "vae",
    }[kind]


def catalog() -> tuple[Asset, ...]:
    """The trainer's own rows, rebuilt per call so they follow the home."""
    return (*anima_catalog(), *moss_catalog())


def moss_catalog() -> tuple[Asset, ...]:
    return _moss_rows()


def anima_catalog() -> tuple[Asset, ...]:
    return (
        _anima_row(
            "dit",
            ANIMA_DIT_FILE,
            "Anima base DiT",
            "every training and inference run",
        ),
        _anima_row(
            "te",
            ANIMA_TE_FILE,
            "Qwen3-0.6B text encoder",
            "text-embedding caching · every run",
        ),
        _anima_row(
            "vae",
            ANIMA_VAE_FILE,
            "Qwen-Image VAE",
            "latent caching · decoding samples",
        ),
        Asset(
            id="anima_dit_int8",
            pack="anima-dit-int8",
            title="Anima base DiT, INT8 GPTQ",
            repo=ANIMA_DIT_INT8_REPO,
            files=(ANIMA_DIT_INT8_FILE,),
            dest=models_dir() / kind_dir("dit"),
            used_by="--int8 (forward copies)",
            notes="~2.4 GB. The block linears INT8 ConvRot with offline GPTQ, the "
            "rest bf16. A fingerprint of the first and last block linears refuses any DiT that differs "
            "in them, so the 40-block Anima-2.9B needs its own file or round to nearest.",
        ),
        Asset(
            id="anima_pixel_head",
            pack="anima-pixel-head",
            title="Anima pixel head (decoder)",
            repo=ANIMA_PIXEL_HEAD_REPO,
            files=(ANIMA_PIXEL_HEAD_FILE,),
            subfolder=ANIMA_PIXEL_HEAD_SUBFOLDER,
            dest=models_dir() / ANIMA_PIXEL_HEADS_DIR,
            used_by="inference.py --decoder pixel_head (PIXEL=1 on make test / gen)",
            notes="~95 MB. Reads the DiT's last-step features and writes RGB in "
            "place of the VAE decode; trained on the base DiT at shift-3 Euler "
            "20-50 steps and the 4-step turbo LoRA. Fetched on first use.",
        ),
        Asset(
            id="anima_pixel_head_base_v2",
            pack="anima-pixel-head",
            title="Anima pixel head base v2",
            repo=ANIMA_PIXEL_HEAD_REPO,
            files=(ANIMA_PIXEL_HEAD_BASE_V2_FILE,),
            subfolder=ANIMA_PIXEL_HEAD_SUBFOLDER,
            dest=models_dir() / ANIMA_PIXEL_HEADS_DIR,
            used_by="inference.py --decoder pixel_head --pixel_head <this file> (PIXEL=1 PIXEL_HEAD=…)",
            notes="~95 MB. The ×1 head trained from scratch against the VAE decode at every "
            "point: closer to the VAE decode than the base file (base DiT, any last-step "
            "σ up to 0.136; the v5 turbo). Screentone dots come out as smooth grey.",
        ),
        Asset(
            id="anima_pixel_head_sharp",
            pack="anima-pixel-head",
            title="Anima pixel head sharp (GAN finish)",
            repo=ANIMA_PIXEL_HEAD_REPO,
            files=(ANIMA_PIXEL_HEAD_SHARP_FILE,),
            subfolder=ANIMA_PIXEL_HEAD_SUBFOLDER,
            dest=models_dir() / ANIMA_PIXEL_HEADS_DIR,
            used_by="inference.py --decoder pixel_head --pixel_head <this file> (PIXEL=1 PIXEL_HEAD=…)",
            notes="~95 MB. The ×1 head with a GAN finish at the base points: sharper "
            "detail, further from the VAE decode; on the turbo it decodes like the base file.",
        ),
        Asset(
            id="anima_pixel_head_rgba",
            pack="anima-pixel-head",
            title="Anima pixel head RGBA (preview)",
            repo=ANIMA_PIXEL_HEAD_REPO,
            files=(ANIMA_PIXEL_HEAD_RGBA_FILE,),
            subfolder=ANIMA_PIXEL_HEAD_SUBFOLDER,
            dest=models_dir() / ANIMA_PIXEL_HEADS_DIR,
            used_by="inference.py --decoder pixel_head --pixel_head <this file> (PIXEL=1 PIXEL_HEAD=…)",
            notes="~95 MB. Preview. The ×1 head with a fourth output channel: a render on "
            "a white or light simple background comes out as a transparent PNG. Trained "
            "on the base DiT at shift-3 Euler 20-50 steps only, on character cutouts.",
        ),
        Asset(
            id="anima_pixel_head_x2",
            pack="anima-pixel-head",
            title="Anima pixel head ×2 (decoder + 2× upscale)",
            repo=ANIMA_PIXEL_HEAD_REPO,
            files=(ANIMA_PIXEL_HEAD_X2_FILE,),
            subfolder=ANIMA_PIXEL_HEAD_X2_SUBFOLDER,
            dest=models_dir() / kind_dir("vae"),
            used_by="inference.py --decoder pixel_head --pixel_scale 2 (PIXEL=1 PIXEL_SCALE=2)",
            notes="~100 MB. The ×1 head plus a second 2× stage: one readout writes the "
            "image at twice the latent's pixel size; no ×1 output. Trained on the base "
            "DiT at shift-3 Euler 20-50 steps only. Fetched on first use.",
        ),
        Asset(
            id="anima_vae_sorry",
            pack="anima-vae-sorry",
            title="Anima VAE, tuned for texture",
            repo=ANIMA_VAE_SORRY_REPO,
            files=(ANIMA_VAE_SORRY_FILE,),
            dest=models_dir() / kind_dir("vae"),
            used_by="--vae models/vae/anima_vae_sorry.safetensors (or ANIMA_VAE)",
            notes="~510 MB, fp32. Decodes any Anima latent. Training on its encoder needs a "
            "latent cache of its own, in another folder than the released VAE's. The encoder "
            "changed on 2027-01-01 (the decoder did not): --force updates an earlier file, whose "
            "caches do not mix with the new one's.",
        ),
        Asset(
            id="pe_core",
            pack="pe",
            title="PE-Core-L14-336",
            repo=PE_CORE_REPO,
            files=(PE_CORE_FILENAME,),
            dest=models_dir() / PE_DIR,
            used_by="CMMD validation metric (use_cmmd)",
            notes="Global/CLIP-aligned features. The REPA and grouping tower is "
            "PE-Spatial, a separate row.",
        ),
        Asset(
            id="vocab_pack",
            pack="cjk",
            title="CJK vocab pack",
            repo=VOCAB_PACK_REPO,
            files=(f"{VOCAB_PACK_STEM}.safetensors", f"{VOCAB_PACK_STEM}.json"),
            dest=default_vocab_pack_dir(),
            used_by="Japanese / Korean / Chinese caption and prompt spans "
            "(on by default since v2)",
            notes="~285 MB. `vocab_pack` in configs/base.toml points here by "
            'default (`""` turns it off); the loader fetches this row itself '
            "when the default is missing. Changing the pack needs "
            "`make preprocess-te ARGS='--only te'` for CJK captions; EN-only "
            "captions are unchanged either way.",
        ),
    )


def curation_catalog() -> tuple[Asset, ...]:
    """The ``anime_tools`` rows — tagger, SAM3, OCR, the tag KB — minus the
    packs in :data:`HIDDEN_PACKS`."""
    return tuple(a for a in _package_catalog() if a.pack not in HIDDEN_PACKS)


def full_catalog() -> tuple[Asset, ...]:
    """Both halves, trainer rows first. Ids are unique across the two."""
    return (*catalog(), *curation_catalog())


def by_id() -> dict[str, Asset]:
    return {a.id: a for a in full_catalog()}


def by_pack(rows: tuple[Asset, ...] | None = None) -> dict[str, tuple[Asset, ...]]:
    """Rows bucketed by pack — :data:`PACKS` order, catalog order inside each,
    packs with no rows left out. ``rows`` defaults to :func:`full_catalog`."""
    rows = full_catalog() if rows is None else rows
    out: dict[str, tuple[Asset, ...]] = {}
    for pack in PACKS:
        picked = tuple(a for a in rows if a.pack == pack.id)
        if picked:
            out[pack.id] = picked
    return out


# Names ``make download-model ARGS=…`` takes (the guidebooks use them) that are not pack ids, or mean something other than the pack of
# the same name:
#
# * ``pe`` — PE-Core *and* PE-Spatial; the ``pe`` pack is PE-Core alone.
# * ``tagger`` — the checkpoint row only (also the ``make preprocess``
#   auto-fetch), never the gated backbone; the GUI's pack button spells the
#   ``tagger`` pack's rows.
GROUP_ALIASES: dict[str, tuple[str, ...]] = {
    "anima": ("anima_dit", "anima_te", "anima_vae"),
    "pe": ("pe_core", "pe_spatial"),
    "pe-spatial": ("pe_spatial",),
    "sam3": ("sam3",),
    "tagger": ("tagger",),
    "tagger-model": ("tagger", "tagger_backbone"),
    "danbooru-tags": ("danbooru_tags", "danbooru_tags_en"),
    "vocab-pack": ("vocab_pack",),
}

# Every multi-row token ``resolve`` accepts: the packs (pack id → its rows),
# overlaid with the aliases above where the names collide. Ids only — the
# rows themselves are rebuilt per call so they follow the home.
GROUPS: dict[str, tuple[str, ...]] = {
    **{pid: tuple(a.id for a in rows) for pid, rows in by_pack().items()},
    **GROUP_ALIASES,
}

# What a first-run `make download-models` fetches — the mandatory set: the
# Anima base, PE-Spatial (the REPA feature cache), the tagger checkpoint, the
# tag KB, and the CJK vocab pack, because ``configs/base.toml`` enables it. Not
# "everything missing": SAM3 is gated (``make
# download-model ARGS=sam3``), the tagger backbone and the OCR reader are fetched
# by the first ``make preprocess`` that needs them, and
# PE-Core only serves CMMD (off by default; its loader fetches it on first use).
DEFAULT_SET: tuple[str, ...] = (
    "anima_dit",
    "anima_te",
    "anima_vae",
    "pe_spatial",
    "vocab_pack",
    "tagger",
    "danbooru_tags",
    "danbooru_tags_en",
)


def resolve(names: list[str] | tuple[str, ...]) -> list[Asset]:
    """Tokens → rows, in catalog order, deduped.

    A token is looked up as a legacy alias (:data:`GROUP_ALIASES`) first, then
    as a pack id (:data:`PACKS`), then as a row id — so ``pe`` keeps its
    two-tower make-target meaning and ``ocr`` expands to the pack. Raises
    ``KeyError`` naming an unknown token.
    """
    assets = by_id()
    packed = by_pack()
    picked: list[str] = []
    for name in names:
        if name in GROUP_ALIASES:
            ids = GROUP_ALIASES[name]
        elif name in packed:
            ids = tuple(a.id for a in packed[name])
        elif name in assets:
            ids = (name,)
        else:
            raise KeyError(
                f"unknown model id {name!r} — known ids: {', '.join(assets)}; "
                f"packs: {', '.join(packed)}; aliases: {', '.join(GROUP_ALIASES)}"
            )
        unknown = [i for i in ids if i not in assets]
        if unknown:
            raise KeyError(
                f"{name!r} names rows the catalog does not have: {', '.join(unknown)}"
            )
        picked.extend(i for i in ids if i not in picked)
    order = list(assets)
    return [assets[i] for i in sorted(picked, key=order.index)]


def _prune_empty(root: Path | None) -> None:
    """Drop the empty ``split_files/…`` scaffolding ``hf`` leaves behind after
    :meth:`Asset.fetch` flattens a repo-path row into ``dest``."""
    if root is None or not root.is_dir():
        return
    for path in sorted(root.rglob("*"), key=lambda p: -len(p.parts)):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def fetch(asset: Asset, log=print, force: bool = False) -> bool:
    """Download one row unless it is already installed. True if it fetched.

    Skip-if-present is the idempotency contract (GH #21): several rows move
    files out of ``hf``'s ``--local-dir`` layout, so the hub would re-pull
    gigabytes on a re-run that only meant to verify.
    """
    if asset.installed and not force:
        log(f"  ✓ {asset.title} already present (pass --force to re-download)")
        return False
    log(f"\n{asset.title}  [{asset.repo}] → {asset.location}")
    asset.fetch(log)
    _prune_empty(asset.dest)
    return True


def fetch_all(assets: list[Asset], log=print, force: bool = False) -> list[str]:
    """Fetch every row, continuing past failures. Returns the titles that failed.

    One gated repo without granted access (SAM3, the tagger backbone) must not
    abort the rows beside it.
    """
    failed: list[str] = []
    for asset in assets:
        try:
            fetch(asset, log=log, force=force)
        except Exception as exc:  # noqa: BLE001 — reported per row at the end
            failed.append(asset.title)
            log(f"  ✗ {asset.title} failed: {type(exc).__name__}: {exc}")
    return failed
