"""Which weight file a request loads, and its identity: torch-free, for the GUI.

``dit`` / ``te_file`` / ``vae`` on a request (else ``ANIMA_MOSS_DIT`` / ``ANIMA_MOSS_TE``
/ ``ANIMA_MOSS_VAE``, env or ``.env``) name a single safetensors file, such as the ones
ComfyUI loads, in place of that part of the Diffusers folder; ``single_file.py`` reads
them. :func:`file_id` tells such files apart in TE caches, saved latents and LoRA
metadata.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from library import downloads
from library.env import load_dotenv, resolve_under_home

DIT_ENV = "ANIMA_MOSS_DIT"
TE_ENV = "ANIMA_MOSS_TE"
VAE_ENV = "ANIMA_MOSS_VAE"
# ``te_file`` value: the file of ``text_encoder``, whatever ``ANIMA_MOSS_TE`` says
CATALOG = "catalog"
DIT_PREFIXES = ("model.diffusion_model.", "diffusion_model.")

# ``library.int8.linear.base_fingerprint`` of MOSS-Image-Base's first and last block linear
BASE_FINGERPRINT = "371657059336045c0f7f2ad869f1af30bc149e7dd5e7ae3a4fb8a07dd37018aa"


def _resolve(value: str, env: str) -> Path | None:
    if not value:
        load_dotenv()
        value = os.environ.get(env, "")
    return resolve_under_home(value) if value else None


def dit_path(req) -> Path | None:
    """The request's single-file DiT, or None for the variant's folder. The env names a
    Base DiT, so it leaves ``model=sft`` on the SFT folder."""
    if req.dit:
        return resolve_under_home(req.dit)
    return _resolve("", DIT_ENV) if req.model == "base" else None


def vae_path(value: str = "") -> Path | None:
    return _resolve(value, VAE_ENV)


def te_path(value: str = "") -> Path | None:
    return None if value == CATALOG else _resolve(value, TE_ENV)


def require(path: Path | None) -> Path | None:
    if path is not None and not path.is_file():
        raise SystemExit(f"no weight file at {path}")
    return path


def read_header(path: Path) -> tuple[dict, int]:
    """``(the safetensors header, offset of the tensor data)``."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n > 100 << 20:  # safetensors' own limit
            raise SystemExit(f"{path} is not a safetensors file")
        try:
            return json.loads(f.read(n)), 8 + n
        except ValueError:
            raise SystemExit(f"{path} is not a safetensors file") from None


@lru_cache(maxsize=32)
def _file_id(path: str, size: int, _mtime: int) -> str:
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        h.update(f.read(min(n, size)))
        for i in range(32):
            f.seek(8 + n + (size - 8 - n) * i // 32)
            h.update(f.read(1 << 16))
    return h.hexdigest()[:16]


def file_id(path: Path) -> str:
    """16 hex digits over the size, the header and 32 evenly spaced 64 KiB samples of
    the data: the same for a copy under another name, and quick on a 10 GB file."""
    st = path.stat()
    return _file_id(str(path), st.st_size, st.st_mtime_ns)


# ── text encoder ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class TESource:
    """The TE a request encodes with: ``path`` is its single file, None = the catalog's
    (or the bf16 folder) for ``precision``."""

    precision: str
    path: Path | None = None

    @property
    def id(self) -> str:
        return file_id(self.path) if self.path else ""

    @property
    def cache_key(self) -> str:
        """What tells embeddings apart: the precision, and the file when one is set."""
        return f"{self.precision}@{self.id}" if self.path else self.precision


def te_precision(path: Path) -> str:
    """``int8`` / ``fp8`` / ``bf16`` from the dtype of the file's first MLP weight."""
    header, _ = read_header(path)
    probe = "language_model.layers.0.mlp.up_proj.weight"
    entry = header.get(probe) or header.get(f"model.{probe}")
    if entry is None:
        raise SystemExit(f"{path} is not a Qwen3.5-9B text encoder: no {probe}")
    return {"I8": "int8", "F8_E4M3": "fp8"}.get(entry["dtype"], "bf16")


def te_source(text_encoder: str, te_file: str = "") -> TESource:
    """``te_file`` (or ``ANIMA_MOSS_TE``) decides the precision; without one,
    ``text_encoder`` does. The catalog's own file given by path counts as the catalog's."""
    path = require(te_path(te_file))
    if path is None:
        return TESource(text_encoder)
    for precision, folder, name in (
        ("int8", downloads.default_moss_te_int8_dir(), downloads.MOSS_TE_INT8_FILE),
        ("fp8", downloads.default_moss_te_fp8_dir(), downloads.MOSS_TE_FP8_FILE),
    ):
        if path.resolve() == (folder / name).resolve():
            return TESource(precision)
    return TESource(te_precision(path), path)


_STAMP = re.compile(r", (int8|fp8|bf16) weights(?: \((\w+)\))?$")


def stamp_suffix(te: TESource) -> str:
    """What follows the encoder's description in a TE cache's ``encoder`` stamp; empty
    for the bf16 folder."""
    if te.path is not None:
        return f", {te.precision} weights ({te.id})"
    return "" if te.precision == "bf16" else f", {te.precision} weights"


def te_of_stamp(meta: dict) -> tuple[str, str]:
    """``(text_encoder, te_file)`` of the TE a cache file's metadata stamps. A single
    file is looked for where the cache recorded it, then at ``ANIMA_MOSS_TE``."""
    found = _STAMP.search(meta.get("encoder", ""))
    if found is None:
        return "bf16", CATALOG
    precision, wanted = found.groups()
    if not wanted:
        return precision, CATALOG
    for path in (_resolve(meta.get("encoder_file", ""), TE_ENV), te_path()):
        if path is not None and path.is_file() and file_id(path) == wanted:
            return precision, str(path)
    print(
        f"warning: the cache was encoded with {meta.get('encoder_file')} ({wanted}), "
        f"which is not there; using the catalog's {precision} text encoder "
        f"(set {TE_ENV} to the file's new place)",
        flush=True,
    )
    return precision, CATALOG


# ── DiT ──────────────────────────────────────────────────────────────────


@lru_cache(maxsize=8)
def _dit_is_base(path: str, _size: int, _mtime: int) -> bool:
    header, start = read_header(Path(path))
    recorded = (header.get("__metadata__") or {}).get("base_fingerprint")
    if recorded:
        return recorded == BASE_FINGERPRINT
    prefix = next((p for p in DIT_PREFIXES if any(k.startswith(p) for k in header)), "")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for name in ("layers.0.proj.q", "layers.41.proj.ffn_down"):
            entry, share = header.get(f"{prefix}{name}.weight"), 1
            if entry is None and name.endswith(".q"):  # q, k, v rows in one tensor
                entry, share = header.get(f"{prefix}{name}kv.weight"), 3
            if entry is None or entry["dtype"] != "BF16":
                return False
            a, b = entry["data_offsets"]
            f.seek(start + a)
            h.update(name.encode())
            h.update(f.read((b - a) // share))
    return h.hexdigest() == BASE_FINGERPRINT


def dit_is_base(path: Path) -> bool:
    """Whether a single-file DiT is MOSS-Image-Base: its first and last block linears in
    bf16 are Base's, or its metadata says it was quantized from them."""
    st = path.stat()
    return _dit_is_base(str(path), st.st_size, st.st_mtime_ns)


def on_base(req) -> bool:
    """Whether the request's DiT is Base itself, which the catalog's forward copies and
    the calibrated input means were made on."""
    path = dit_path(req)
    if path is None:
        return req.model == "base"
    return path.is_file() and dit_is_base(path)
