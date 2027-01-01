"""Typed requests for the MOSS-Image jobs: caching, generation, LoRA training.

Torch-free, for the GUI forms and the sidecar CLIs (``scripts/moss/``); the argv
round-trip and ``--config`` layering are ``library.lines.requests.Request``.

Model directory: ``--model_dir`` if given, else ``ANIMA_MOSS_MODEL_DIR`` (env or
``.env``), else ``models/moss_image`` under the repo home. It holds one diffusers
folder per variant, ``MOSS-Image-Base/`` and ``MOSS-Image-SFT/`` (``transformer/``,
``text_encoder/``, ``vae/``, ``tokenizer/``, ``scheduler/``); SFT differs from Base
in ``transformer/`` only. ``dit`` / ``te_file`` / ``vae`` replace one part each with a
single safetensors file (``library/moss/weights.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from library.downloads import MOSS_DIR as MODEL_DIR_NAME
from library.downloads import MOSS_VARIANT_DIRS as VARIANT_DIRS
from library.downloads import default_moss_dir
from library.env import resolve_under_home
from library.lines.requests import Request, env_model_dir
from library.lines.requests import request_field as _f
from library.lines.requests import resolve_model_dir as _resolve_model_dir

MODEL_DIR_ENV = "ANIMA_MOSS_MODEL_DIR"
VARIANTS = tuple(VARIANT_DIRS)
# LoRA alpha when the request leaves it unset (lokr / loha fall back to rank).
LORA_ALPHA = 128.0
# The reference sampler's defaults (``MOSSImagePipeline.__call__``).
DEFAULT_STEPS = 50
DEFAULT_CFG = 3.0
DEFAULT_UNCOND_SKIP = (22,)
DEFAULT_SHIFT = 5.0
# Qwen3.5-9B weights for the text pass (``library/moss/loader.py::TE_PRECISIONS``).
DEFAULT_TEXT_ENCODER = "int8"
# per-target signed token mean of Base's block linear inputs
CHANNEL_MEAN = "library/moss/calibration/channel_mean.safetensors"
TEXT_ENCODERS = ("int8", "fp8", "bf16")
# library/moss/token_split.py
TOKEN_SPLITS = ("off", "syllable")
# library/moss/prompt_tail.py
PROMPT_TAILS = ("off", "sure")
_TE_HELP = (
    "int8 (default; INT8 W8A8 decoder linears, ~9.2 GB, fetched on first use), fp8 "
    "(float8_e4m3fn weight-only, ~9.2 GB, fetched on first use) or bf16 (the reference "
    "shards). Both quantized files embed ~0.10 rel. L2 from bf16; int8 encodes ~1.7x "
    "faster than fp8"
)


def default_model_dir() -> Path:
    """``ANIMA_MOSS_MODEL_DIR`` if set, else ``<repo home>/models/moss_image``."""
    return env_model_dir(MODEL_DIR_ENV, default_moss_dir())


def resolve_model_dir(model_dir: str | Path | None) -> Path:
    return _resolve_model_dir(model_dir, default_model_dir)


def variant_dir(model_dir: str | Path | None, variant: str) -> Path:
    """The diffusers folder of one variant (``base`` / ``sft``)."""
    return resolve_model_dir(model_dir) / VARIANT_DIRS[variant]


_DIT_HELP = (
    "single-file MOSS-Image DiT (.safetensors) in place of the model folder's, such as "
    "ComfyUI's moss_image_base_bf16 / _int8_convrot or a fine-tune; an int8 file is also "
    "the int8 base's forward copies. model still names the variant it derives from "
    "(default: $ANIMA_MOSS_DIT with model base, else the folder)"
)
_TE_FILE_HELP = (
    "single-file Qwen3.5-9B (.safetensors) in place of text_encoder's own, such as "
    "ComfyUI's qwen3.5_9b_int8_convrot or _bf16; the file's weights decide the precision. "
    "Another file re-encodes the TE cache: generate with the one the LoRA's cache used "
    "(default: $ANIMA_MOSS_TE; catalog = text_encoder's own whatever the env says)"
)
_VAE_HELP = (
    "single-file FLUX.2 VAE (.safetensors) in place of the model folder's, such as "
    "ComfyUI's flux2-vae_small (the folder's own) or flux2-vae (the same encoder, a "
    "larger decoder). Cached latents and saved images are not redone when it changes "
    "(default: $ANIMA_MOSS_VAE, else the folder)"
)
_MODEL_DIR_HELP = f"folder holding MOSS-Image-Base/ and MOSS-Image-SFT/ (default: ${MODEL_DIR_ENV} or models/{MODEL_DIR_NAME})"


def missing_weights(req: Request) -> Path | None:
    """The first weight path ``req`` needs that is not there and that no loader fetches
    (the text encoder and the tokenizer are), or None."""
    from library.moss.weights import dit_path, te_path, vae_path

    paths = []
    if hasattr(req, "te_file"):
        paths.append(te_path(req.te_file))
    if hasattr(req, "dit"):
        folder = variant_dir(req.model_dir, req.model) / "transformer"
        paths.append(dit_path(req) or folder / "config.json")
    # training decodes its sample renders only
    samples = getattr(req, "sample_every_epochs", 1) or req.sample_at_first
    if hasattr(req, "vae") and samples and not getattr(req, "skip_latents", False):
        folder = variant_dir(req.model_dir, "base") / "vae"
        paths.append(vae_path(req.vae) or folder / "config.json")
    return next((p for p in paths if p is not None and not p.is_file()), None)


@dataclass
class CacheRequest(Request):
    """Precache Qwen3.5-9B text embeddings and FLUX.2 VAE latents for a training folder."""

    SCRIPT: ClassVar[str] = "scripts/moss/cache.py"

    src: str = _f(
        "post_image_dataset/resized",
        "folder of images + .txt captions, subfolders included (default: the "
        "Anima resized tree, whose captions are the revised ones; a caption there "
        "with no resized image uses its image_dataset/ original)",
    )
    out: str = _f("post_image_dataset/moss", "cache folder (two files per image, flat)")
    pairs: str = _f(
        "",
        "i2i pair list instead of src: an i2i_tasks staging tree's pairs.jsonl "
        "(rows stem / target / cond / caption, paths relative to the file). Each "
        "target is cached as usual and its cond as {stem}.moss_ref",
        advanced=True,
    )
    ref_scale: int = _f(
        1,
        "with pairs: the reference latent's sides are the target's divided by "
        "this, rounded to multiples of 16 (1 = full size)",
        advanced=True,
    )
    ref_scale_alt: int = _f(
        0,
        "with pairs: half the pairs, picked by a hash of the stem, take this "
        "ref_scale instead (0 = every pair at ref_scale)",
        advanced=True,
    )
    ref_aspect: str = _f(
        "target",
        "with pairs: target = the reference is cropped to the target's aspect; "
        "native = it keeps its own aspect at the target's area / ref_scale^2 "
        "(generate with the same value)",
        advanced=True,
        choices=("target", "native"),
    )
    resolution: int = _f(
        1024,
        "pixel-area cap as a square edge: 1024 means at most ~1024^2 pixels at "
        "the image's own aspect, both sides multiples of 16; never upscaled",
    )
    caption_format: str = _f(
        "layout_json",
        "what the TE encodes: the Anima caption mapped onto MOSS's layout-JSON "
        "prompt (anime_tools.captions.layout_json; needs the danbooru tag CSV), or "
        "the .txt verbatim, or tags = the .txt with its flat tags in the USERGUIDE "
        "order (quality, score, meta, year, character, series, artist, then the "
        "count tag and general tags; clauses kept), or fixed = fixed_caption for "
        "every image (an i2i task whose edit the reference carries; generate with "
        "that caption). layout_json leaks the set's attributes onto other "
        "characters less than plain tags; generate with the same form",
        choices=("text", "layout_json", "tags", "fixed"),
    )
    fixed_caption: str = _f(
        "",
        "with caption_format fixed: the text every image encodes, verbatim "
        "('' = the empty prompt, which is also CFG's uncond)",
        advanced=True,
    )
    text_boxes: bool = _f(
        True,
        "each OCR'd line of a text clause gets its box from anime_tools' OCR tree "
        "(post_image_dataset/ocr, mirroring the resized tree), as abs_centralized "
        "yxyx on the cache canvas: layout_json puts it in the text item's bbox, tags "
        'after the quote (Japanese text reads as "…" [y0,x0,y1,x1])',
    )
    overwrite: bool = _f(False, "re-encode even when the cache is current")
    skip_text: bool = _f(False, "skip the text-encoder pass")
    skip_latents: bool = _f(False, "skip the VAE pass")
    caption_variants: bool = _f(
        False,
        "also encode the caption variants of the Anima caption step "
        "({stem}.variants.txt beside each caption: v1, v2, … = tag orders shuffled "
        "behind the head tags, with tag dropout) as embeds_v1…, each mapped by "
        "caption_format; train with caption_variant_rate (uniform over the caption "
        "and its N variants at N/(N+1))",
    )
    distill_teacher: bool = _f(
        False,
        "also write the self-distillation teacher embeds TrainRequest.distill reads "
        "(each image + its captions through the TE's vision tower, "
        "{stem}.moss_vis.safetensors; scripts/moss/distill_cache.py with this "
        "text_encoder). Only changed files re-encode; ~1 min per 30 images after the "
        "TE loads",
    )
    save_crops: bool = _f(
        False, "also write the exact pixels each latent was encoded from", advanced=True
    )
    vae_dtype: str = _f(
        "fp16",
        "VAE encode dtype. fp16 is within 0.2%% of fp32's latent in half the time",
        choices=("fp16", "fp32", "bf16"),
        advanced=True,
    )
    max_text_tokens: int = _f(
        4096, "TE truncation length (the model's own limit)", advanced=True
    )
    text_encoder: str = _f(
        DEFAULT_TEXT_ENCODER,
        f"Qwen3.5-9B weights for the text pass: {_TE_HELP}. Switching re-encodes the TE cache",
        choices=TEXT_ENCODERS,
        advanced=True,
    )
    token_split: str = _f(
        "off",
        "syllable: every Hangul syllable its own token form (library/moss/token_split.py). "
        "Switching re-encodes the captions holding Hangul; the LoRA stamps it",
        choices=TOKEN_SPLITS,
        advanced=True,
    )
    prompt_tail: str = _f(
        "sure",
        "assistant-turn tail after the template's <think>: sure (default) closes the "
        "think block and starts the answer 'Sure,'; off = the pipeline's prompt (the "
        "i2i configs pin it). library/moss/prompt_tail.py. Switching re-encodes the "
        "TE cache; the LoRA stamps it",
        choices=PROMPT_TAILS,
        advanced=True,
    )
    te_file: str = _f("", _TE_FILE_HELP, advanced=True)
    vae: str = _f("", _VAE_HELP, advanced=True)
    model_dir: str = _f("", _MODEL_DIR_HELP, advanced=True)


@dataclass
class ColorizeCacheRequest(Request):
    """Build the colorize cache: the B&W page is the VAE reference (and, with
    ``vision``, enters the TE through the vision tower); the colour original is the
    target."""

    SCRIPT: ClassVar[str] = "scripts/moss/colorize_cache.py"

    out: str = _f(
        "post_image_dataset/moss/i2i_colorize_control_1k",
        "cache folder (flat; held-out pairs in <out>/holdout/ with holdout.json); "
        "the default is the v5 cache",
    )
    n: int = _f(1667, "illustration pairs to train on (staging page + resized target)")
    manga: int = _f(1667, "manga_color pages to add (0 = illustrations only)")
    holdout: int = _f(8, "illustration pairs held out for the eval")
    manga_holdout: int = _f(
        4, "manga works held out, one page each; no edition of them trains"
    )
    resolution: int = _f(
        1024,
        "pixel-area cap as a square edge (native aspect, multiples of 16, never "
        "upscaled)",
    )
    ref_scale: int = _f(
        1,
        "the reference latent's sides are the target's divided by this, rounded to "
        "multiples of 16 (generate with the same value); v2 used 2",
    )
    variants: int = _f(
        4,
        "captions control: draws per page (embeds + embeds_v1 … embeds_v{variants-1}). "
        "captions ocr: sparse captions + 1, embeds_v1 … embeds_v{variants-1} hold the "
        "OCR layout over the colour caption, odd k with tag_dropout of its tags "
        "dropped, even k with all of them (a comic page keeps one comic tag); odd "
        "for an even split. At least 3",
    )
    tag_dropout: float = _f(
        0.8,
        "share of the colour caption's tags an odd-k sparse caption drops; "
        "captions control: share of the pool every draw drops",
    )
    captions: str = _f(
        "control",
        "ocr: the OCR layout over the full / sparse / bare colour caption (v4). "
        "control (v5): an illustration draws from its colour + series tags (bare: empty); "
        "a manga page is always comic plus a box-only text item per OCR line swap_text's "
        "keep_line keeps, "
        "and draws from a box per character with its hair / eye / clothing colours (SAM3 + "
        "Anima Tagger on the colour target; bare: no characters). embeds and every "
        "embeds_v{k} are draws dropping tag_dropout of the pool, embeds_plain the "
        "bare caption for plain_caption_rate. Needs vision off",
        choices=("ocr", "control"),
    )
    vision: bool = _f(
        False,
        "the page enters the TE through the vision tower ahead of every caption; "
        "off = the captions alone, no embeds_plain",
    )
    seed: int = _f(0, "RNG seed of the pair draw, holdout and sparse captions")
    holdout_json: str = _f(
        "",
        "hold out the pages of this holdout.json (its stem / condition / target) "
        "instead of the drawn ones; their stems and manga works never train",
        advanced=True,
    )
    train_json: str = _f(
        "",
        "train on exactly the stems of this JSON (a list, or an object's keys: "
        "another cache's ocr.json) instead of drawing n + manga; holdout stems "
        "are left out",
        advanced=True,
    )
    staging: str = _f(
        "post_image_dataset/i2i/colorize/staging",
        "the mangafied pages (make i2i-stage TASK=colorize); each pairs with the same "
        "path under resized",
        advanced=True,
    )
    resized: str = _f(
        "post_image_dataset/resized",
        "colour targets with their .txt captions",
        advanced=True,
    )
    manga_dir: str = _f(
        "post_image_dataset/i2i/colorize/manga_color",
        "manga pages as {staging,resized}/<lang>/{anchor}_{lang}_{page}.png",
        advanced=True,
    )
    text_encoder: str = _f(
        "int8",
        f"Qwen3.5-9B weights for every encode, with the vision tower in bf16: {_TE_HELP}. "
        "v3 to v5 are int8 (v2 moss_colorize_3k_ocr was fp8); generate with the same",
        choices=TEXT_ENCODERS,
        advanced=True,
    )
    te_file: str = _f("", _TE_FILE_HELP, advanced=True)
    vae: str = _f("", _VAE_HELP, advanced=True)
    model_dir: str = _f("", _MODEL_DIR_HELP, advanced=True)


@dataclass
class DistillCacheRequest(Request):
    """Teacher embeds for ``TrainRequest.distill``: each training image through the
    TE's vision tower ahead of every caption the student draws
    (``{stem}.moss_vis.safetensors`` beside the TE file; ``library/moss/distill.py``)."""

    SCRIPT: ClassVar[str] = "scripts/moss/distill_cache.py"

    cache: str = _f("", "the training cache folder (flat, as cache.py wrote it)")
    tail: str = _f(
        "off",
        "assistant-turn tail on the teacher's prompt (library/moss/prompt_tail.py); "
        "independent of the student cache's",
        choices=PROMPT_TAILS,
    )
    overwrite: bool = _f(False, "re-encode every teacher file")
    text_encoder: str = _f(
        "int8",
        f"Qwen3.5-9B weights, vision tower bf16: {_TE_HELP}. Match the student cache",
        choices=TEXT_ENCODERS,
        advanced=True,
    )
    te_file: str = _f("", _TE_FILE_HELP, advanced=True)
    model_dir: str = _f("", _MODEL_DIR_HELP, advanced=True)


@dataclass
class GenerateRequest(Request):
    """Render prompts with MOSS-Image (Base or SFT), optionally with a LoRA."""

    SCRIPT: ClassVar[str] = "scripts/moss/generate.py"

    prompt: str = _f(
        "An anime illustration of a girl with long silver hair and red eyes, "
        "wearing a black school uniform, sitting on a classroom windowsill at "
        "sunset, cherry blossom petals drifting outside the window, detailed cel "
        "shading, soft rim light.",
        "prompt (ignored when prompts_file or example is set)",
        multiline=True,
    )
    negative_prompt: str = _f("", "negative prompt (the pipeline default is empty)")
    prompt_format: str = _f(
        "layout_json",
        "layout_json = an Anima-format prompt mapped onto MOSS's layout JSON, as "
        "the cache's caption_format does; tags = the tags put in the USERGUIDE "
        "order, as caption_format tags does; text = as typed, for a prompt already "
        "in JSON or a LoRA cached as text (not applied to example)",
        choices=("text", "layout_json", "tags"),
    )
    model: str = _f("base", "which DiT", choices=VARIANTS)
    lora: str = _f(
        "",
        "LoRA from scripts/moss/train.py (empty = none); a Base LoRA also loads on SFT",
    )
    lora_multiplier: float = _f(1.0, "LoRA strength; 0.0 is the base model exactly")
    lora_sigma_min: float = _f(
        0.0,
        "the LoRA is on only at steps with sigma >= this, the base model below "
        "(0 = every step)",
        advanced=True,
    )
    lora_sigma_max: float = _f(
        1.0,
        "the LoRA is on only at steps with sigma <= this (1 = every step)",
        advanced=True,
    )
    width: int = _f(1024, "multiple of 16")
    height: int = _f(1024, "multiple of 16")
    steps: int = _f(
        DEFAULT_STEPS, "denoising steps (the snapped grid can return fewer)"
    )
    cfg: float = _f(DEFAULT_CFG, "CFG scale; 1.0 = no uncond forward")
    sampler: str = _f(
        "er_sde",
        "er_sde = ER-SDE-Solver-3 on the same σ grid, noise seeded by the prompt's "
        "seed (sharper line work, no extra forwards); euler = the pipeline's ODE",
        choices=("euler", "er_sde"),
    )
    uncond_skip: str = _f(
        ",".join(map(str, DEFAULT_UNCOND_SKIP)),
        "comma-separated DiT blocks the uncond branch skips ('' = plain CFG); "
        "the pipeline default replaces the negative with a block-22-skipped "
        "prediction, still two forwards per step",
    )
    seed: int = _f(
        42, "seed of the first prompt (+1 per prompt); fp32 noise from a CPU generator"
    )
    out_dir: str = _f("output/tests", "images + manifest.json land here")
    ref_image: str = _f(
        "",
        "i2i reference: an image, a folder of images or a glob (one job per image and "
        "prompt). The output keeps its aspect, area capped at width x height; the "
        "LoRA's stamped ref_timestep / ref_isolate apply",
    )
    ref_prompts: bool = _f(
        False,
        "with ref_image: each reference takes its prompt from the .txt beside it, "
        "named after the image up to its first dot (<page>.src.webp -> <page>.txt); "
        "prompt and prompts_file are ignored",
        advanced=True,
    )
    seeds: str = _f(
        "",
        "comma-separated seeds: every job renders once per seed (replaces seed and "
        "its +1 per prompt)",
        advanced=True,
    )
    ref_scale: int = _f(
        1,
        "with ref_image: the reference latent's sides are the output's divided by "
        "this, multiples of 16. Match the cache the LoRA trained on (sanitize and "
        "colorize 1; colorize v2 used 2)",
    )
    ref_aspect: str = _f(
        "target",
        "with ref_image: target = the reference is cropped to the output's aspect; "
        "native = it keeps its own aspect at the output's area / ref_scale^2. Match "
        "the cache (character_ref: native)",
        advanced=True,
        choices=("target", "native"),
    )
    ref_vision: bool = _f(
        False,
        "with ref_image: the reference also enters the TE through its vision tower, "
        "ahead of the prompt, as the colorize v2 cache encoded the page. An empty prompt "
        "is then the page alone",
    )
    prompts_file: str = _f(
        "",
        "one prompt per line, or a .json list of strings (multi-line prompts); overrides prompt",
        advanced=True,
    )
    example: str = _f(
        "",
        "comma-separated Space gallery parameters.json files to replay; each sets "
        "its own prompt / negative / size / cfg / seed / uncond skip",
        advanced=True,
    )
    batched: bool = _f(
        False,
        "cond + uncond in one masked forward instead of two: ~25%% slower at "
        "1024² (the key mask takes SDPA off flash) and matches the reference only "
        "within bf16 noise",
        advanced=True,
    )
    clause_hw: float = _f(
        0.0,
        "the cond prompt's position-clause tokens at their 3×3 cell's centre on "
        "RoPE's h / w axes, as TrainRequest.clause_hw does in training; the uncond "
        "prompt stays at (0, 0). 0 = off. Per-sample forward only",
        advanced=True,
    )
    text_box_hw: float = _f(
        0.0,
        "the cond prompt's boxed text lines (\"…\" [y0,x0,y1,x1]) at their box's "
        "centre on RoPE's h / w axes, as TrainRequest.text_box_hw does in training. "
        "0 = off. Per-sample forward only",
        advanced=True,
    )
    shift: float = _f(
        DEFAULT_SHIFT, "scheduler shift (pipeline default)", advanced=True
    )
    decode_only: bool = _f(
        False,
        "decode every latent already in <out_dir>/latents/ to PNG and exit (no "
        "text encoder, no DiT)",
        advanced=True,
    )
    compile: bool = _f(
        True,
        "torch.compile each block with dynamic shapes, after the LoRA is applied: "
        "1.37x at 1024² with or without Spectrum, a few seconds of compile once per "
        "job. --no-compile for eager",
        advanced=True,
    )
    int8: str = _f(
        "on",
        "on (default) runs the frozen DiT's 252 block linears as int8 GEMMs, forward "
        "copy only, the bf16 weight dropped: 6.3 against 10.7 GiB at 1024², 11-15 "
        "against 22 s. Needs --blocks_to_swap 0 and refuses loha; off = the bf16 DiT. "
        "docs/moss/optimization/int8.md",
        choices=("off", "on"),
        advanced=True,
    )
    int8_file: str = _f(
        "",
        "scripts/moss/dit_gptq.py file with the calibrated forward copies. Empty: on "
        "Base the "
        "catalog's moss_dit_int8, fetched on first use; on SFT round to nearest. "
        "rtn = round to nearest",
        advanced=True,
    )
    int8_mean: str = _f(
        "on",
        "on takes a calibrated per-channel mean off each int8 kernel's input before it "
        "rounds, and adds W times it back: 0.81-0.86 of the prediction error on t2i and "
        "i2i, at level time, 2-3%% more with a LoRA. Base with stream fp32 only; SFT "
        "runs without. The means: library/moss/calibration/channel_mean.safetensors",
        choices=("off", "on"),
        advanced=True,
    )
    stream: str = _f(
        "fp32",
        "residual stream precision: fp32 (default) runs the stream, modulation, norms, "
        "embedders and head in fp32 around the block GEMMs, which then take and give fp16 "
        "on the int8 base and off it (+1.5%% time, +0.6 GB; renders move a few /255 in "
        "detail, text and fingers come out better). bf16 = bf16 throughout",
        choices=("bf16", "fp32"),
        advanced=True,
    )
    blocks_to_swap: int = _f(
        0,
        "DiT blocks held on CPU and streamed in per forward (0: all resident); "
        "sets expandable_segments. An fp32 stream with a full-size i2i reference "
        "needs 10 (peak 13.5 GiB, +10%% time)",
        advanced=True,
    )
    spectrum: bool = _f(
        True,
        "Spectrum: forecast the last block's image tokens on most steps instead of "
        "running the 42 blocks (library/moss/spectrum.py); --no-spectrum runs every "
        "step in full",
    )
    spectrum_window_size: float = _f(
        2.0, "initial window N: a full forward every floor(N) steps", advanced=True
    )
    spectrum_flex_window: float = _f(
        0.5,
        "growth of N after each full forward: 0.25 / 0.5 / 1.0 = 22 / 19 / 16 full "
        "forwards of 50 steps",
        advanced=True,
    )
    spectrum_warmup: int = _f(6, "leading steps that always run full", advanced=True)
    spectrum_stop_caching_step: int = _f(
        -1, "full forwards from this step on (-1 = steps - 3)", advanced=True
    )
    spectrum_w: float = _f(
        0.3, "Chebyshev / Taylor blend (1.0 = pure Chebyshev)", advanced=True
    )
    spectrum_m: int = _f(3, "Chebyshev degree", advanced=True)
    spectrum_lam: float = _f(0.1, "ridge regularisation", advanced=True)
    spectrum_low_hold: float = _f(
        0.5,
        "on a forecast step, the low band of the guided x0 (this share of the DCT "
        "coefficients along each side of the /8 grid) comes from the last full step; "
        "0 = forecast only",
        advanced=True,
    )
    spectrum_remove_noise: bool = _f(
        True,
        "on a forecast step, take the noise er_sde injected out of the forecast's x0",
        advanced=True,
    )
    dave: str = _f(
        "",
        "DAVE same-prompt diversity: attenuate the image tokens' per-channel mean on "
        "a block pool during the first steps. '' = off, 'auto' = the shipped MOSS "
        "mask, 'lo-hi' = blocks lo..hi, or a dave_alpha.npz path (library/moss/dave.py)",
    )
    dave_strength: float = _f(
        0.3, "fraction of the mean removed on a pooled block (0 = off, 1 = all)"
    )
    dave_tau: float = _f(
        0.10, "attenuate the first tau of the steps (at least one)", advanced=True
    )
    cns: str = _f(
        "",
        "er_sde only: CNS recolors the sampler's injected noise "
        "(docs/inference/cns.md). 'auto' = the shipped γ for the variant at the "
        "calibrated cfg nearest the job's (3 / 4 / 5), else an npz path; '' = off. "
        "ComfyUI's er_sde_cns on MOSS is 'auto' at strength 1",
    )
    cns_strength: float = _f(1.0, "scale on the CNS γ", advanced=True)
    text_encoder: str = _f(
        DEFAULT_TEXT_ENCODER,
        f"Qwen3.5-9B weights for the prompts: {_TE_HELP}",
        choices=TEXT_ENCODERS,
        advanced=True,
    )
    token_split: str = _f(
        "auto",
        "auto: what the LoRA stamps, else off. off / syllable force it "
        "(library/moss/token_split.py); ref_vision needs off",
        choices=("auto", *TOKEN_SPLITS),
        advanced=True,
    )
    prompt_tail: str = _f(
        "auto",
        "auto: what the LoRA stamps (unstamped: off); no LoRA: sure; ref_vision: "
        "off. off / sure force it, on cond and uncond (library/moss/prompt_tail.py)",
        choices=("auto", *PROMPT_TAILS),
        advanced=True,
    )
    dit: str = _f("", _DIT_HELP, advanced=True)
    te_file: str = _f("", _TE_FILE_HELP, advanced=True)
    vae: str = _f("", _VAE_HELP, advanced=True)
    model_dir: str = _f("", _MODEL_DIR_HELP, advanced=True)

    @property
    def int8_centred(self) -> bool:
        """Whether the int8 kernels round their inputs less the calibrated means
        (``CHANNEL_MEAN``): on Base, whose means they are, not on SFT or a fine-tune."""
        from library.moss.weights import on_base

        return (
            self.int8_mean == "on"
            and self.int8 != "off"
            and self.stream == "fp32"
            and on_base(self)
        )


@dataclass
class TrainRequest(Request):
    """Train a LoRA on a precached folder with flow matching."""

    SCRIPT: ClassVar[str] = "scripts/moss/train.py"
    # The block's six bias-free linears, as a fullmatch over qualified names.
    TARGETS: ClassVar[str] = r"layers\.\d+\.proj\.(q|k|v|o|ffn_up_gate|ffn_down)"

    cache: str = _f(
        "post_image_dataset/moss", "cache folder written by scripts/moss/cache.py"
    )
    output: str = _f(
        "output/ckpt_moss/moss_lora.safetensors",
        "LoRA output path (a .json run report lands beside it)",
    )
    model: str = _f("base", "which DiT to train on", choices=VARIANTS)
    epochs: int = _f(8, "passes over the cache")
    max_steps: int = _f(0, "stop after this many steps (0 = epochs decide)")
    algo: str = _f(
        "lora",
        "adapter: lora, or LyCORIS lokr (Kronecker product) / loha (Hadamard "
        "product of two rank-r pairs)",
        choices=("lora", "lokr", "loha"),
    )
    rank: int = _f(32, "LoRA rank (lokr: rank of the larger Kronecker factor)")
    alpha: float | None = _f(
        None,
        f"LoRA alpha; scale = alpha / rank. Default {LORA_ALPHA:g} for lora (scale 4 "
        "at rank 32), = rank for lokr / loha. lokr ignores it "
        "when the rank reaches half the larger factor's side and both factors are full",
    )
    mod_rank: int = _f(
        0,
        "> 0: also adapt shared_block_modulation (the timestep's shift / scale / gate, "
        "one Linear shared by all 42 blocks) at this rank, Anima's adaln_rank. 0 = off",
        advanced=True,
    )
    mod_alpha: float | None = _f(
        None,
        "alpha of the mod_rank adapter. Default alpha · sqrt(mod_rank / rank), "
        "Anima's adaln √r law (90.5 at rank 32 / alpha 128 / mod_rank 16)",
        advanced=True,
    )
    factor: int = _f(
        -1,
        "lokr only: cap on the small Kronecker factor's side (-1 = near-square "
        "split; LyCORIS's usual 4 / 8 / 16 give a larger full-rank w2)",
    )
    down_init: str = _f(
        "kaiming",
        "lora only, down-projection init: kaiming or weight_svd (the base weight's "
        "top-r right singular vectors / sqrt 3, Anima's SVD-Down). Kaiming is the "
        "default: the SVD basis feeds 4-6x more input DC into the adapter, and under "
        "muon the output DC shift is 0.43 with kaiming vs 1.24 "
        "(private experiment). weight_svd_nodc: the SVD basis "
        "of W with the calibrated input DC direction (channel_mean) projected out, "
        "so down · x̄ = 0 at init",
        choices=("kaiming", "weight_svd", "weight_svd_nodc"),
    )
    up_init: str = _f(
        "zero",
        "lora only, up-projection init: zero, or grad: before the first step, "
        "grad_init_samples backward passes at the base weights (no update) sum each "
        "up's gradient, then up = the top-rank left singular vectors of that sum "
        "(the set's shared output directions; each column at the kaiming down's "
        "row norm 1/sqrt 3) and down = 0, so the run still starts at Base. "
        "The sketch reads the flow loss alone, draws from its own RNGs and is "
        "saved as <output stem>/<stem>_init.safetensors (init_lora takes it back "
        "and skips the sketch). Stamped as up_init (private experiment)",
        choices=("zero", "grad"),
        advanced=True,
    )
    grad_init_samples: int = _f(
        160,
        "up_init grad: backward passes in the sketch (0.77 s each on the int8 "
        "plan with blocks 21-41). Fitted on 80 / 160 passes, the top 8 directions "
        "hold 0.47 / 0.50 of a held-out half's shared gradient (private experiment)",
        advanced=True,
    )
    init_lora: str = _f(
        "",
        "a LoRA file (one of this trainer's saves) the adapters start from instead of "
        "down_init / up_init; its algo, rank, alpha and targets must match the run's. "
        "The file's name is stamped in the LoRA metadata",
        advanced=True,
    )
    svd_slice: int = _f(
        0,
        "lora + down_init weight_svd[_nodc] only: seed down from the base weight's right singular "
        "vectors [k·r, (k+1)·r) instead of the top-r. Slices of one basis are "
        "mutually orthogonal, so LoRAs trained on different slices own disjoint "
        "input subspaces (Anima's svd_slice, docs/anima/methods/svd-down-lora.md). "
        "Stamped as ss_svd_slice. 0 = the top-r",
        advanced=True,
    )
    svd_slice_count: int = _f(
        0,
        "> 0 interleaves the slices: slice k takes singular vectors {k, k+N, "
        "k+2N, …}, so every slice gets one of the top-N directions instead of "
        "slice 0 holding the whole top of the spectrum. Needs svd_slice < N. "
        "0 = contiguous",
        advanced=True,
    )
    svd_drop_loud: int = _f(
        0,
        "lora + down_init weight_svd[_nodc] only: also project the k input channels "
        "with the largest calibrated mean|x| (channel_stats) out of the SVD basis, "
        "so their down columns start at zero. On MOSS k=1 is ch 42 into "
        "ffn_up_gate, a quarter of the nodc init's channel leverage there. "
        "Stamped as svd_drop_loud",
        advanced=True,
    )
    channel_stats: str = _f(
        "library/moss/calibration/channel_stats.safetensors",
        "per-target mean|x| calibration for svd_drop_loud (from "
        "calibration/moss_channel_stats.py on Base, private checkout)",
        advanced=True,
    )
    channel_mean: str = _f(
        CHANNEL_MEAN,
        "per-target signed token-mean x̄ for down_init weight_svd_nodc (from "
        "calibration/moss_channel_stats.py on Base, private checkout)",
        advanced=True,
    )
    lr: float = _f(
        5e-5,
        "learning rate (5e-5 for rank 32 / alpha 128 under muon)",
    )
    optimizer: str = _f(
        "muon",
        "muon: Newton–Schulz-orthogonalised updates on the adapter matrices "
        "(Moonlight lr scaling 0.2·sqrt(max(m, n)), so AdamW's lr carries over; "
        "MOSS was pretrained with Muon–AdamW; needs 2D adapter weights, so "
        "lokr / loha take adamw). adamw: the earlier default",
        choices=("adamw", "muon"),
        advanced=True,
    )
    warmup_ratio: float = _f(0.05, "linear warmup, as a fraction of all steps")
    grad_accum: int = _f(
        1,
        "samples per optimizer update (gradient accumulation; samples keep their "
        "own shapes, so this is the only way past batch 1). Steps, epochs and the "
        "loss log still count samples; warmup counts updates",
    )
    save_every_epochs: int = _f(
        0,
        "also save every N epochs into <output dir>/<name>/<name>_eN (0 = final only)",
    )
    save_every_steps: int = _f(
        0,
        "also save every N steps into <output dir>/<name>/<name>_sN (0 = off); the "
        "live weights until the EMA starts, the EMA after",
        advanced=True,
    )
    sample_prompts: str = _f(
        "",
        "prompts rendered during training, one per line, or the path of a .txt "
        "(one per line) / .json (list of strings) file. Written in the cache's "
        "caption form (sample_prompt_format). Encoded once at the start; renders "
        "land in <output dir>/<name>/samples/",
        multiline=True,
    )
    sample_every_epochs: int = _f(
        0,
        "render sample_prompts every N epochs and after the last one (0 = off). "
        "The weights rendered are the ones the epoch save holds (the EMA once it "
        "has started)",
    )
    sample_at_first: bool = _f(
        False, "also render sample_prompts before the first step", advanced=True
    )
    sample_width: int = _f(1024, "sample width, multiple of 16", advanced=True)
    sample_height: int = _f(1024, "sample height, multiple of 16", advanced=True)
    sample_steps: int = _f(
        28,
        "sample denoising steps (ER-SDE, two forwards a step under CFG)",
        advanced=True,
    )
    sample_cfg: float = _f(
        DEFAULT_CFG, "sample CFG (uncond skips block 22, as generate)", advanced=True
    )
    sample_seed: int = _f(
        42, "seed of the first sample prompt (+1 per prompt)", advanced=True
    )
    sample_prompt_format: str = _f(
        "auto",
        "auto = the cache's caption_format; layout_json / tags convert an "
        "Anima-format prompt as generate's prompt_format does; text = as typed",
        choices=("auto", "text", "layout_json", "tags"),
        advanced=True,
    )
    caption_dropout: float = _f(
        0.0,
        "probability of training a step on the empty-prompt embedding (CFG's "
        "uncond), read from library/moss/asset/empty_prompt.safetensors",
    )
    plain_caption_rate: float = _f(
        0.2,
        "probability of training a step on the plain Anima caption instead of its "
        "layout JSON; only a caption_format=layout_json cache carries the plain one",
    )
    caption_variant_rate: float = _f(
        0.0,
        "probability of training a step on one of the TE file's tag-dropped "
        "caption variants (embeds_v1…, drawn uniformly) instead of its full "
        "caption. Drawn only when the plain caption was not, so on a sample with "
        "a plain caption the share of variant steps is (1 - plain_caption_rate) "
        "x this. Only a cache built with variants carries them",
        advanced=True,
    )
    delta_rows: str = _f(
        "all",
        "which joint-sequence rows the adapter delta applies to: all; text (the "
        "whole TE context); caption (the context minus the 3 prefix and 7 suffix "
        "template rows); trigger (the rows whose tokens overlap --trigger in the "
        "caption the step trains on, found with the tokenizer at start; an "
        "empty prompt has none). Anything but all is an attention-path "
        "constraint: the image is then reached only through its reads of those "
        "text rows. Stamped as delta_rows",
        choices=("all", "text", "caption", "trigger"),
        advanced=True,
    )
    trigger: str = _f(
        "",
        "the trigger string, as written in the captions (e.g. '@channel "
        "(caststation)'); needed by delta_rows=trigger and stamped with it",
        advanced=True,
    )
    preserve_weight: float = _f(
        0.0,
        "weight of the trigger-preservation term: on the same noisy latent and "
        "σ, the MSE between the LoRA's and the base model's prediction for the "
        "trigger-stripped caption (embeds / embeds_plain in "
        "{stem}.moss_te_neg.safetensors, written by "
        "a private script (trigger_neg_cache.py), which also re-encodes the "
        "full caption into embeds_pos / embeds_plain_pos so the pair shares one "
        "encoder; the main term then trains on those). Pulls the delta onto "
        "whatever distinguishes the two captions, i.e. the trigger rows. Costs "
        "one no-grad and one grad forward per step. 0 = off",
        advanced=True,
    )
    distill: str = _f(
        "off",
        "self-distillation target (docs/moss/proposal/self_distill_lora.md): the "
        "student regresses on the DiT's velocity at the same noisy latent with the "
        "target image in the TE ahead of the caption (the cache's "
        "{stem}.moss_vis.safetensors, scripts/moss/distill_cache.py) instead of "
        "noise - latent. base: the teacher is Base (multiplier 0); ema: an EMA "
        "shadow of the LoRA at distill_ema_decay. One extra no-grad forward per step",
        choices=("off", "base", "ema"),
        advanced=True,
    )
    distill_sigma_min: float = _f(
        0.0,
        "with distill: the teacher target only on steps with sigma >= this, the "
        "flow target below (no teacher forward there). 0 = every step",
        advanced=True,
    )
    distill_sigma_ramp: float = _f(
        0.0,
        "with distill_sigma_min: the teacher's share rises linearly from 0 at "
        "distill_sigma_min - ramp to full at distill_sigma_min, the flow target "
        "taking the rest. 0 = a hard switch",
        advanced=True,
    )
    distill_ema_decay: float = _f(
        0.9999, "per-update decay of the distill ema teacher", advanced=True
    )
    distill_mix: float = _f(
        0.0,
        "with distill: weight of the flow target in the regression target, "
        "mix·(noise - latent) + (1 - mix)·teacher; 0 = pure distillation",
        advanced=True,
    )
    distill_add: float = _f(
        0.0,
        "with distill: on teacher steps keep the flow target and add the teacher "
        "MSE at this weight (1 = the same gradient norm on the prediction as the "
        "flow term; scaled by sqrt(flow MSE / teacher MSE) each step) instead of "
        "replacing it; distill_mix is then unused. 0 = replace",
        advanced=True,
    )
    distill_balance: bool = _f(
        False,
        "with distill and distill_add 0 (replace): scale the teacher MSE by "
        "sqrt(flow MSE / teacher MSE) each step, so a teacher step's gradient on the "
        "prediction has the norm of the flow step it replaces (unscaled, ~0.2x at "
        "sigma >= 0.95 on caststation)",
        advanced=True,
    )
    distill_gate: bool = _f(
        False,
        "with distill: on a teacher step keep the teacher target (replace, with "
        "distill_mix 0 and no ramp) or the added teacher term (distill_add) only "
        "when the teacher's own flow MSE is below the student's on that sample; a "
        "plain flow step otherwise",
        advanced=True,
    )
    distill_extra_sigma: float = _f(
        0.0,
        "with distill: a second term every step, the teacher target at a sigma "
        "drawn uniformly from [this, 1] on the same image and caption (one more "
        "no-grad and one grad forward). Its own RNG streams, so the main term's "
        "sigma and noise match a run without it. 0 = off",
        advanced=True,
    )
    distill_extra_weight: float = _f(
        1.0,
        "with distill_extra_sigma: the extra term's weight relative to the main "
        "term's; 1 = its gradient on the prediction has the main term's norm "
        "(scaled by sqrt(main loss / extra loss) each step)",
        advanced=True,
    )
    ref_timestep: float = _f(
        0.0,
        "timestep (1000·σ) whose block modulation the reference tokens get (a "
        "cache with *.moss_ref files); 0 = clean, as the reference is. Negative = "
        "the image's timestep. Stamped in the LoRA metadata",
        advanced=True,
        task="i2i",
    )
    ref_isolate: bool = _f(
        False,
        "the reference tokens attend only to themselves; image and text still "
        "attend to them. Stamped in the LoRA metadata",
        advanced=True,
        task="i2i",
    )
    ref_pos: str = _f(
        "aligned",
        "RoPE placement of the reference: aligned = over the image (each reference "
        "token on the image region it covers; edits of the same picture), offset = "
        "beside it, one image width to the right (a reference whose content sits "
        "elsewhere, e.g. character_ref), canvas = beside it at r = 0, image and "
        "reference centred as the two panels of one picture. Stamped in the LoRA "
        "metadata",
        choices=("aligned", "offset", "canvas"),
        advanced=True,
        task="i2i",
    )
    clause_hw: float = _f(
        0.0,
        "training only: the tags of each position clause (On the left, …) take "
        "their 3×3 cell's centre on RoPE's h / w axes, times this (1 = a third of "
        "the grid side per cell); the clause's header and every other token stay "
        "at (0, 0). Generation runs without it. 0 = off. "
        "docs/moss/methods/clause_hw.md",
        advanced=True,
    )
    clause_centres: str = _f(
        "",
        "with clause_hw: the position stage's report directory of the cache's "
        "captions (<captions>/_position_report). Each position clause's tokens take "
        "the centroid of its subject's SAM3 mask there instead of the 3×3 cell's "
        "centre; a clause with no record keeps its cell. Empty = cells",
        advanced=True,
    )
    clause_header: bool = _f(
        False,
        "with clause_hw: a clause's header (On the left) moves with its tags. "
        "Off by default: the header stays at (0, 0) and the tags move, as SpaG-DiT "
        "moves the grounded tokens and leaves the position words. On = the form "
        "trained before 2026-11-20",
        advanced=True,
    )
    text_box_hw: float = _f(
        0.0,
        "training only: the tokens inside the quotes of each boxed text line "
        "(\"…\" [y0,x0,y1,x1], text_boxes) take the box's centre on RoPE's h / w "
        "axes, times this (1 = the box centre in latent cells); every other token "
        "stays at (0, 0). Combines with clause_hw. 0 = off. "
        "docs/moss/proposal/cdpe_text_grounding.md",
        advanced=True,
    )
    ref_adapters: str = _f(
        "off",
        "off: one bank on image, text and reference rows. kv: the reference stream runs "
        "on Base at Base modulation, with no backward, and the image and text rows read "
        "it through export adapters on proj.k / proj.v (ref_rank). Needs ref_isolate and "
        "ref_timestep >= 0. all: the reference rows run a full bank of their own "
        "(ref_rank) at Base modulation, in the graph, with the same needs. Stamped in "
        "the LoRA metadata",
        choices=("off", "kv", "all"),
        advanced=True,
        task="i2i",
    )
    ref_rank: int = _f(
        32,
        "rank of the reference adapters at ref_adapters = kv / all",
        advanced=True,
        task="i2i",
    )
    ref_gate: str = _f(
        "off",
        "a random hole per step, gate_rate of the steps: cut = the image queries in the "
        "hole lose the reference keys in the hole and fill from the rest. The hole is a text layout from gate_holes plus random "
        "boxes (library/moss/training/holes.py). Needs a reference. Stamped in the LoRA "
        "metadata",
        choices=("off", "cut"),
        advanced=True,
        task="i2i",
    )
    gate_holes: str = _f(
        "",
        "JSON list of text layouts, each a list of [x0, y0, x1, y1] boxes as fractions "
        "of the page; empty = random boxes only",
        advanced=True,
        task="i2i",
    )
    gate_rate: float = _f(
        1.0,
        "fraction of the steps that get a hole at ref_gate cut",
        advanced=True,
        task="i2i",
    )
    region_weight: float = _f(
        1.0,
        "i2i: per-token loss multiplier on the edit region (the latent tokens "
        "where the target differs from its full-size reference; region_threshold "
        "and friends). The loss is the mean over all tokens of the multiplied "
        "error, not renormalised; region_weight = rest_weight = 1 is the plain MSE",
        advanced=True,
        task="i2i",
    )
    rest_weight: float = _f(
        1.0,
        "i2i: per-token loss multiplier outside the edit region",
        advanced=True,
        task="i2i",
    )
    region_weight_end: float | None = _f(
        None,
        "i2i: region_weight at the last step, reached linearly from region_weight "
        "at step 0. None = region_weight throughout",
        advanced=True,
        task="i2i",
    )
    region_detail_weight: float = _f(
        1.0,
        "i2i: loss multiplier, on the edit region and on top of region_weight, of the "
        "latent's directions 33-128 (fine strokes: which letter is written). With "
        "region_weight 1, 3 keeps swap_text's loss on the region near region_weight 2's",
        advanced=True,
        task="i2i",
    )
    region_threshold: float = _f(
        0.3,
        "per-token RMS of target − reference latent above which a token is "
        "edited. On swap_text the copied tokens sit near 0.06 (WebP noise) and "
        "the pasted lettering near 1",
        advanced=True,
        task="i2i",
    )
    region_min_tokens: int = _f(
        5,
        "edited components (8-connected) smaller than this many tokens are noise "
        "and dropped",
        advanced=True,
        task="i2i",
    )
    region_dilate: int = _f(
        1,
        "tokens the edit region grows by (3x3 steps), so its seam is in it",
        advanced=True,
        task="i2i",
    )
    tone_weight: float = _f(
        0.0,
        "i2i: weight of the tone term on the unedited tokens (outside the edit "
        "region grown by tone_dilate): the x̂₀ error's masked mean per tone_pool "
        "cell, projected on tone_dirs, squared. Needs a full-size reference. "
        "0 = off. docs/moss/methods/tone_loss.md",
        advanced=True,
        task="i2i",
    )
    tone_log: bool = _f(
        False,
        "compute and log the tone term without adding it (to size tone_weight)",
        advanced=True,
        task="i2i",
    )
    tone_pool: int = _f(
        8,
        "tone cell side in latent tokens (8 = 128 px); 0 = one cell over the "
        "whole unedited area",
        advanced=True,
        task="i2i",
    )
    tone_dilate: int = _f(
        2,
        "extra tokens the edit region grows by for the tone term, beyond region_dilate",
        advanced=True,
        task="i2i",
    )
    tone_dirs: str = _f(
        "library/moss/calibration/tone_dirs.safetensors",
        "per-channel latent response to +1 Lab L / a / b "
        "(fit by a private script); the term is then in Lab units "
        "squared. '' = the raw 128 channels",
        advanced=True,
        task="i2i",
    )
    tone_b_weight: float = _f(
        1.0,
        "scale on the b row of the Lab projection (b error weighs its square); "
        "Lab tone_dirs only",
        advanced=True,
        task="i2i",
    )
    tone_start: float = _f(
        0.0,
        "fraction of all steps before which the tone term is only logged, not added",
        advanced=True,
        task="i2i",
    )
    tone_b_start: float = _f(
        0.0,
        "fraction of all steps before which tone_b_weight is 1",
        advanced=True,
        task="i2i",
    )
    outline_loss_weight: float = _f(
        0.3,
        "loss weight of the latent's four largest principal directions (outline and "
        "shading; colour lies outside them), at every sigma, on samples without a "
        "reference latent (t2i); set to 1 when every sample has one. 1 = off. "
        "docs/moss/methods/outline_loss.md",
        advanced=True,
        task="t2i",
    )
    outline_loss_schedule: str = _f(
        "cosine",
        "cosine = outline_loss_weight rises to 1 (the plain loss) over the run on a "
        "half cosine; constant = held",
        choices=("cosine", "constant"),
        advanced=True,
        task="t2i",
    )
    repa_weight: float = _f(
        0.0,
        "relational REPA (Anima's DoG-Gram term): weight of "
        "the Gram MSE between block repa_layer's image tokens and the image's "
        "PE-Spatial patch tokens. 0 = off",
        advanced=True,
    )
    repa_layer: int = _f(
        11,
        "block whose output REPA aligns; the gradient reaches the LoRA in blocks <= it",
        advanced=True,
    )
    repa_pe_root: str = _f(
        "post_image_dataset/lora",
        "root of the Anima PE-Spatial sidecars "
        "(<root>/<source dir>/{stem}_anima_pe_spatial.safetensors; "
        "make preprocess ARGS='--only pe --encoder pe_spatial' writes them)",
        advanced=True,
    )
    int8: str = _f(
        "stream",
        "the frozen DiT's 252 block linears as int8 GEMMs: stream runs dX on a second "
        "int8 copy held in pinned host memory (4.4 GiB) and loaded block by block, "
        "4.2 GB off the peak; full keeps that copy on the card; fwd keeps the bf16 "
        "weight for dX; off is the bf16 base. int8 refuses loha "
        "(configs/moss/lora_bf16.toml is the bf16 plan). Stamped as int8_base. "
        "docs/moss/optimization/int8.md",
        choices=("off", "fwd", "full", "stream"),
        advanced=True,
    )
    int8_file: str = _f(
        "",
        "scripts/moss/dit_gptq.py file with the calibrated forward copies. Empty: on "
        "Base the "
        "catalog's moss_dit_int8, fetched on first use; on SFT round to nearest. "
        "rtn = round to nearest. Stamped as int8_base_id",
        advanced=True,
    )
    stream: str = _f(
        "fp32",
        "residual stream precision (GenerateRequest.stream): fp32 runs the stream, "
        "modulation, norms, embedders and head in fp32 around the block GEMMs; the "
        "late blocks' LoRA gradients land 1.5-3x closer to fp32, and the int8 base's "
        "prediction error drops below bf16's. Stamped in the LoRA",
        choices=("bf16", "fp32"),
        advanced=True,
    )
    block_dtype: str = _f(
        "fp16",
        "what the int8 kernels, FA2's output and the LoRA's GEMMs compute in: fp16 is the "
        "base generation runs, with the calibrated input means off each kernel's input on "
        "Base (GenerateRequest.int8_mean), and gradients arrive in fp32. It needs the int8 "
        "base and stream fp32; without them the run trains in bf16 and says so. bf16 takes "
        "about 0.1 GB less. Stamped in the LoRA. docs/moss/methods/fp32_stream.md",
        choices=("bf16", "fp16"),
        advanced=True,
    )
    lora_dtype: str = _f(
        "bf16",
        "dtype the LoRA is saved in; training keeps fp32 masters and runs the "
        "rank GEMMs in block_dtype",
        choices=("bf16", "fp16", "fp32"),
    )
    targets: str = _f(TARGETS, "fullmatch regex over linear names", advanced=True)
    sigma_mu: float = _f(
        -1.09,
        "noise sampling: Z ~ N(mu, s^2), sigma = 1 - sigmoid(Z) (report App. A.2, "
        "final pretraining interval)",
        advanced=True,
    )
    sigma_s: float = _f(0.95, "noise sampling std of Z", advanced=True)
    sigma_cutoff: float = _f(
        0.95,
        "truncate sigma <= cutoff, then rescale onto the 1/1000 grid (1.0 = off)",
        advanced=True,
    )
    sigma_uniform: float = _f(
        0.01, "mixture weight of discrete-uniform sigma", advanced=True
    )
    sigma_min: float = _f(
        0.0,
        "noise sampling: redraw until sigma >= this, so the LoRA trains on the "
        "high-noise steps alone (render it with lora_sigma_min); 0 = off",
        advanced=True,
    )
    max_grad_norm: float = _f(1.0, "gradient clip", advanced=True)
    ema_window: float = _f(
        0.1,
        "EMA of the adapter weights, its span as a fraction of the run's optimizer "
        "updates: decay 1 - 1/(ema_window x updates), so 0.1 is 0.958 at 240 "
        "updates and 0.983 at 600. Starts at the end of warmup (fp32 shadow, ~0.3 GB at r32; "
        "ema_card places it). Saves write the EMA; the final raw weights go to "
        "<output dir>/<name>/<name>_raw. 0 = off",
        advanced=True,
    )
    ema_extra: str = _f(
        "",
        "more EMA spans tracked beside ema_window, comma-separated fractions "
        "(e.g. 0.05,0.3); each final EMA goes to <output dir>/<name>/<name>_ema<span>. "
        "One more shadow and lerp per update each",
        advanced=True,
    )
    ema_card: bool = _f(
        True,
        "keep the EMA shadows on the card (~0.28 GB each at r32) instead of copying "
        "the adapter to the host every update: 0.065 s/step (4.8%%) faster on the int8 "
        "plan. --no-ema_card for the CPU shadow",
        advanced=True,
    )
    grad_checkpointing: bool = _f(
        False,
        "per-block activation checkpointing. Off by default: the activation budget "
        "below is faster (1.24 vs 1.05 s/step on the int8 plan) for ~3.3 GB of peak. "
        "Turn it on with --no-compile, or for that peak",
    )
    activation_memory_budget: float = _f(
        0.4,
        "cap on the compiled blocks' saved-for-backward set (Inductor's min-cut "
        "partitioner recomputes the rest); applies with --compile and "
        "--no-grad_checkpointing, ignored otherwise. On the int8 plan 0.3 runs 1.05 "
        "s/step at 12.9 GB and 0.1 runs 1.07 at 10.8 GB, both at swap 0, where 0.4 can "
        "OOM on 16 GB; the default 0.4 runs at swap 30. Below 16 GB take 0.1. At 0.05 FA2's output no longer fits and attention is "
        "recomputed (1.16 s/step, 9.98 GB). The bf16 plan runs 0.5 at swap 36",
        advanced=True,
    )
    int8_save: bool = _f(
        True,
        "keep the int8 q|k|v output that carries the LoRA downs for the backward: "
        "activation_memory_budget does not reach it. Off, the budget covers it, for about "
        "1.1 GB less peak. ANIMA_INT8_QKV_SAVE=0 turns it off too",
        advanced=True,
    )
    act_offload_blocks: int = _f(
        0,
        "number of compiled blocks whose saved-for-backward activations are offloaded to "
        "page-locked host RAM and prefetched back one block ahead (0 = off). It frees VRAM for a "
        "higher activation_memory_budget. The best budget depends on the PCIe link: on 4.0 x16, "
        "36 blocks at 0.2 beat 0.4 on i2i pairs. docs/moss/optimization/int8.md",
        advanced=True,
    )
    blocks_to_swap: int = _f(
        30,
        "DiT blocks to swap to CPU (-1 = size from free VRAM). On the int8 plan this "
        "trades VRAM, not speed: swap 20 at budget 0.1 peaks at 8.67 GB against "
        "10.78 GB at about the same s/step, up to 36; from 38 the int8 blocks (0.106 GB) "
        "compute faster than their copies arrive and the swap becomes the bottleneck (swap_text "
        "i2i, 10.4k-token sample: 500-step ETA ~37 min at 41 against ~22 at 38), so "
        "lower activation_memory_budget first. The bf16 plan runs 36, the room budget 0.5 needs at rank 32 on "
        "16 GB; swap 28-38 run at the same speed, past ~40 the PCIe time stops hiding "
        "(--swap_h2d_only narrows that: 8%% faster at 40). scripts/moss/tune_swap.py "
        "measures this machine's bf16 pair",
        advanced=True,
    )
    swap_h2d_only: bool = _f(
        True,
        "block swap copies host-to-device only: the CPU keeps a page-locked copy "
        "of every swapped block (~0.21 GB each, up to the whole DiT, 8.8 GB) and "
        "an evicted block is repointed at it instead of copied back. Same numerics "
        "and VRAM as the classic swap; on gen 4 x16 it ties up to swap 38 and is "
        "8%% faster at 40. --no-swap_h2d_only for the classic swap",
        advanced=True,
    )
    fit_report: bool = _f(
        False,
        "train the largest sample (longer caption) at step 1 and report its peak "
        "against free VRAM; off, epoch 1 is "
        "shuffled like the rest",
        advanced=True,
    )
    compile: bool = _f(
        True,
        "torch.compile each block once: dynamic=False with the joint token axis "
        "marked over the samples' range and FA2 attention, so one graph serves "
        "every caption length with no recompiles. 2.0 vs 3.1 s/step at ~4.5k "
        "joint tokens and 0.7 GB lower peak, for ~30 s of compile. --no-compile "
        "for a quick smoke",
        advanced=True,
    )
    expandable_segments: bool = _f(
        True,
        "set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True before CUDA starts "
        "(an existing setting wins): lengths that vary per step, such as "
        "colorize's OCR layouts, fragment the allocator's pool without it. "
        "--no-expandable_segments to skip",
        advanced=True,
    )
    seed: int = _f(0, "RNG seed", advanced=True)
    dit: str = _f("", _DIT_HELP, advanced=True)
    vae: str = _f("", _VAE_HELP, advanced=True)
    model_dir: str = _f("", _MODEL_DIR_HELP, advanced=True)


@dataclass
class CaptionsRequest(Request):
    """MOSS-format captions for one image set (``library/moss/captions.py``).

    The Anima caption keeps a full shared tag bag; the MOSS format moves every tag
    a subject's crop carries into that subject's position clause, and cuts a tag
    a more specific one already says. Built from the set's Anima captions into a
    tree of its own (images symlinked), which ``CacheRequest.src`` then reads, so
    the Anima captions stay as they are."""

    SCRIPT: ClassVar[str] = "scripts/moss/captions.py"
    DEFAULT_ROOT: ClassVar[str] = "post_image_dataset/moss_captions"

    src: str = _f(
        "",
        "the image set with its Anima captions beside the images, e.g. "
        "post_image_dataset/resized/<set>",
    )
    out: str = _f("", f"output tree (default: {DEFAULT_ROOT}/<src folder name>)")
    max_clause_tags: int = _f(32, "most tags one position clause carries")
    max_novel_tags: int = _f(
        0,
        "tags a clause may add that the Anima caption never had; 0 = the tagger "
        "only places tags, it never invents one",
    )
    mask_dilate: int = _f(
        16,
        "grow each subject mask by this many pixels before the crop tagger sees it, "
        "never into another subject's mask, so an object in hand (a phone, a straw) "
        "lands in its holder's clause; 0 = the bare person mask",
    )
    implied: bool = _f(
        True,
        "cut a tag a more specific one already says (`long hair` beside `very long "
        "hair`, `bow` / `neckerchief` beside a bowtie)",
    )
    variants: int = _f(
        4,
        "caption variants per image ({stem}.variants.txt: v0 = the caption, v1… = "
        "tags shuffled behind the head, each clause shuffled inside and dropped "
        "whole at variant_tag_dropout, text clauses kept); the cache encodes them "
        "with caption_variants on. 0 = none",
    )
    variant_tag_dropout: float = _f(
        0.1, "per-tag dropout behind the head, and per-clause dropout, in v1…"
    )
    overwrite: bool = _f(False, "rebuild an out tree that already exists")

    def out_dir(self) -> Path:
        """``out``, else ``DEFAULT_ROOT/<src folder name>``, under the repo home."""
        if self.out:
            return resolve_under_home(self.out)
        return resolve_under_home(self.DEFAULT_ROOT) / Path(self.src).name


@dataclass
class TuneSwapRequest(Request):
    """Find the --blocks_to_swap / --activation_memory_budget pair to train with on
    this machine: one arm per swap count at the largest budget that fits, timed
    on the largest sample."""

    SCRIPT: ClassVar[str] = "scripts/moss/tune_swap.py"

    cache: str = _f(
        "post_image_dataset/moss",
        "cache folder; its largest sample (image + text tokens) is the one timed",
    )
    sizes: str = _f(
        "",
        "synthetic WxH:text_tokens instead of the cache (e.g. 1024x1024:300)",
    )
    model: str = _f("base", "which DiT to time", choices=VARIANTS)
    rank: int = _f(32, "LoRA rank (the adapters and AdamW state take VRAM too)")
    swap_grid: str = _f(
        "8,12,16,20,24,28,32,36,40",
        "swap counts to try, ascending (at most num_layers - 2)",
    )
    patience: int = _f(
        2, "stop after this many arms in a row slower than the best so far"
    )
    margin_gb: float = _f(
        1.0,
        "free VRAM an arm must leave at its peak to be recommended (real runs "
        "vary in length and grow the allocator)",
    )
    tolerance: float = _f(
        0.02,
        "arms this close to the fastest count as tied; the least swap among "
        "them is recommended (the curve is flat below the PCIe knee)",
    )
    reference: bool = _f(
        True, "also time the checkpointed plan (--grad_checkpointing, swap 0)"
    )
    swap_h2d_only: bool = _f(
        True, "time the host-to-device-only swap (TrainRequest.swap_h2d_only)"
    )
    budget_step: float = _f(0.05, "budget grid", advanced=True)
    warmup: int = _f(2, "untimed steps per arm (compile lands here)", advanced=True)
    steps: int = _f(5, "timed steps per arm", advanced=True)
    output: str = _f(
        "output/ckpt_moss/tune/tune_swap.json", "JSON report path", advanced=True
    )
    seed: int = _f(0, "RNG seed", advanced=True)
    dit: str = _f("", _DIT_HELP, advanced=True)
    model_dir: str = _f("", _MODEL_DIR_HELP, advanced=True)


# i2i tasks with a MOSS recipe in ``configs/moss/i2i/<task>/`` (``cache.toml``,
# ``train.toml``, ``generate.toml``): the cache request per task; training and
# generation are the shared ``TrainRequest`` / ``GenerateRequest``.
I2I_CONFIG_DIR = "configs/moss/i2i"
I2I_CACHE: dict[str, type[Request]] = {
    "colorize": ColorizeCacheRequest,
    "sanitize": CacheRequest,
    "swap_text": CacheRequest,
    "character_ref": CacheRequest,
}


def i2i_config(task: str, kind: str) -> Path:
    """``configs/moss/i2i/<task>/<kind>.toml`` under the repo home."""
    return resolve_under_home(f"{I2I_CONFIG_DIR}/{task}/{kind}.toml")
