"""Minimal ``.env`` loader — no external dependency.

Used by scripts that need user-specific paths and credentials (HF token,
ComfyUI registry token, external corpus directories) without hardcoding
them in the repo.

Format: standard ``KEY=VALUE`` lines, ``#`` for comments, optional surrounding
single or double quotes around the value. No shell interpolation; values are
taken literally. Existing process env wins over file values (so a CLI
``CAPTION_CORPUS_DIR=… make foo`` overrides the file).

Looks for ``.env`` at the project root by default — the directory two levels
up from this file (``anima_lora/``) — after the file ``$ANIMA_DOTENV`` names,
if set (see :func:`load_dotenv`).
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def anima_home() -> Path:
    """Repo home used to anchor every repo-relative path.

    Defaults to :func:`project_root` (the ``anima_lora/`` checkout that holds
    ``configs/``, ``models/``, ``output/`` …). Set ``ANIMA_HOME`` to override —
    this is what lets ``import anima_lora`` and the CLI run from *any* working
    directory instead of requiring a ``cd`` into the repo first.
    """
    override = os.environ.get("ANIMA_HOME")
    if override:
        return Path(override).expanduser().resolve()
    return project_root()


def resolve_under_home(path) -> Path:
    """Resolve a possibly-relative path against :func:`anima_home`.

    Absolute and ``~``-prefixed paths pass through untouched; bare relative
    paths are interpreted relative to the repo home rather than the current
    working directory. Idempotent (absolute in → same path out), so it is safe
    to call at every layer of a call chain without double-anchoring.
    """
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return anima_home() / p


RESEARCH_LINK = "project"


def research_root() -> Path:
    """The optional private research checkout: ``$ANIMA_RESEARCH_ROOT``, else the
    ``project`` link (or folder, on a pod) under :func:`anima_home`.

    Raises ``FileNotFoundError`` when it is not there, so a research script
    never creates ``project/…`` as a real folder that ``.gitignore`` hides.
    """
    override = os.environ.get("ANIMA_RESEARCH_ROOT")
    root = Path(override).expanduser() if override else anima_home() / RESEARCH_LINK
    if not root.is_dir():
        raise FileNotFoundError(
            f"research checkout not found at {root}: set ANIMA_RESEARCH_ROOT or "
            f"link it in as {anima_home() / RESEARCH_LINK}"
        )
    return root


def resolve_under_research(path) -> Path:
    """Resolve a path against :func:`research_root` (``cjk_rl/configs/x.toml``).

    Absolute and ``~`` paths pass through. A leading ``project/`` (the spelling
    from the checkout's root) is dropped, so both spellings resolve alike.
    """
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    if p.parts[:1] == (RESEARCH_LINK,):
        p = Path(*p.parts[1:])
    return research_root() / p


def load_dotenv(path: Optional[Path] = None) -> dict[str, str]:
    """Read a ``.env`` file into ``os.environ`` (without overriding existing keys).

    With no ``path``, the file named by ``$ANIMA_DOTENV`` is read first, then
    ``<anima_home>/.env`` fills the keys it leaves out. The private research
    checkout's Makefile sets ``ANIMA_DOTENV`` to its own ``.env``; the daemon
    carries ``ANIMA_*`` to a queued job, so the job reads the same layering.

    Returns the dict of values that were *added* (useful for logging /
    test introspection). A missing file is a no-op — callers shouldn't
    depend on .env being present.
    """
    if path is None:
        added: dict[str, str] = {}
        extra = os.environ.get("ANIMA_DOTENV")
        if extra:
            added.update(load_dotenv(Path(extra).expanduser()))
        added.update(load_dotenv(anima_home() / ".env"))
        return added
    added = {}
    if not path.exists():
        return added
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip()
        if (val.startswith('"') and val.endswith('"')) or (
            val.startswith("'") and val.endswith("'")
        ):
            val = val[1:-1]
        if key and key not in os.environ:
            os.environ[key] = val
            added[key] = val
    return added


# Resolution order (env → configs/base.toml → literal): see default_checkpoints().
_CKPT_ENV = {
    "dit": "ANIMA_DIT",
    "vae": "ANIMA_VAE",
    "text_encoder": "ANIMA_TEXT_ENCODER",
    "vocab_pack": "ANIMA_VOCAB_PACK",
}
_CKPT_BASE_TOML_KEY = {
    "dit": "pretrained_model_name_or_path",
    "vae": "vae",
    "text_encoder": "qwen3",
    "vocab_pack": "vocab_pack",
}
_CKPT_FALLBACK = {
    "dit": "models/diffusion_models/anima-base-v1.0.safetensors",
    "vae": "models/vae/qwen_image_vae.safetensors",
    "text_encoder": "models/text_encoders/qwen_3_06b_base.safetensors",
    # base.toml turns the CJK pack on; without base.toml it stays off (stock T5).
    "vocab_pack": "",
}


@dataclass(frozen=True)
class DefaultCheckpoints:
    """The repo's default DiT / VAE / text-encoder paths (repo-relative).

    Paths are returned as-is (relative or absolute); the model loaders anchor
    relative paths under :func:`anima_home` via :func:`resolve_under_home`.
    """

    dit: str
    vae: str
    text_encoder: str
    # CJK vocab pack path prefix (``library.anima.vocab_pack``); ``""`` = off.
    vocab_pack: str = ""


def default_checkpoints() -> DefaultCheckpoints:
    """Resolve the default DiT / VAE / text-encoder paths.

    Env (``ANIMA_DIT`` / ``ANIMA_VAE`` / ``ANIMA_TEXT_ENCODER``) wins over
    ``configs/base.toml``, which wins over hardcoded fallbacks (used only when
    base.toml is missing or unreadable). ``.env`` is loaded here (never
    clobbering real env vars), so callers need not load it themselves.
    """
    load_dotenv()

    base: dict[str, str] = {}
    base_path = anima_home() / "configs" / "base.toml"
    if base_path.exists():
        try:
            with base_path.open("rb") as fh:
                data = tomllib.load(fh)
            base = {
                k: data[toml_key]
                for k, toml_key in _CKPT_BASE_TOML_KEY.items()
                if isinstance(data.get(toml_key), str)
            }
        except (OSError, tomllib.TOMLDecodeError):
            base = {}

    def pick(kind: str) -> str:
        return os.environ.get(_CKPT_ENV[kind]) or base.get(kind) or _CKPT_FALLBACK[kind]

    return DefaultCheckpoints(
        dit=pick("dit"),
        vae=pick("vae"),
        text_encoder=pick("text_encoder"),
        vocab_pack=pick("vocab_pack"),
    )
