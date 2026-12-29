"""Sync inference subsets of anima_lora into custom-node ``_vendor/`` trees.

The Adapter node imports the live ``library.*`` first and falls back to its bundled
vendor copy when the host install is not inside the anima_lora repo; its vendor tree
mirrors the live namespace (``library.*`` / ``networks.*``), so the copied files'
internal imports work unchanged. The Spectrum and pixel-decoder nodes import their
vendor copy relatively (``._vendor.…``) and never the live tree: a top-level
``library`` resolves to whichever node loaded first, so the Spectrum files must not
import ``library`` / ``networks`` themselves (checked at sync).

Four targets:

* ``ComfyUI-Anima_lora-Adapter/_vendor/``: the router kernels behind
  ``library/inference/router_compute.py`` (plus ``library/runtime/fei.py`` and
  ``networks/lora_modules/router_state.py``, which it imports) and
  ``library/anima/ext_vocab.py``, the CJK vocab-pack runtime the
  ``AnimaVocabPackLoader`` node uses. Trained router gates and ext rows are keyed to
  these exact kernels and segmentation, so drift silently corrupts gates or
  mis-routes prompts at inference.
* ``custom_nodes/comfyui-anima-trainer/_vendor/``: the stdlib daemon client the
  trainer node submits jobs through. ``config.py``, ``record.py`` and ``client.py``
  are copied verbatim; ``proc.py`` is trimmed to ``read_pidfile`` so the client
  stays free of psutil (the node never auto-starts the daemon).
* ``ComfyUI-Spectrum-KSampler/_vendor/``: the pure-compute ``*_core`` kernels (FSG /
  SMC / CNS / SPD numerics) shared between the library's sampler plugins and the
  node's ComfyUI wrappers; torch / numpy only.
* ``ComfyUI-Anima-PixelDecoder/_vendor/pixel_head.py``: ``library/anima/pixel_head.py``
  (the head module and its loader), flat — the node imports it as ``._vendor.pixel_head``,
  so no ``library`` package is written.

The Adapter, Spectrum and pixel-decoder nodes are standalone repos checked out beside
anima_lora's parent (override with ``ANIMA_ADAPTER_NODE_REPO`` /
``ANIMA_SPECTRUM_NODE_REPO`` / ``ANIMA_PIXEL_NODE_REPO``);
the vendor tree is written into that repo, and the target is skipped with a warning
when it is not checked out.

Run before bumping a node version / publishing:

    python scripts/release/sync_vendor.py
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAINER_VENDOR = ROOT / "custom_nodes" / "comfyui-anima-trainer" / "_vendor"

# Standalone node repos (see module docstring); override via env.
ADAPTER_NODE_REPO = Path(
    os.environ.get(
        "ANIMA_ADAPTER_NODE_REPO", ROOT.parents[1] / "ComfyUI-Anima_lora-Adapter"
    )
)
HYDRALORA_VENDOR = ADAPTER_NODE_REPO / "_vendor"

SPECTRUM_NODE_REPO = Path(
    os.environ.get(
        "ANIMA_SPECTRUM_NODE_REPO", ROOT.parents[1] / "ComfyUI-Spectrum-KSampler"
    )
)
SPECTRUM_VENDOR = SPECTRUM_NODE_REPO / "_vendor"

PIXEL_NODE_REPO = Path(
    os.environ.get(
        "ANIMA_PIXEL_NODE_REPO", ROOT.parents[1] / "ComfyUI-Anima-PixelDecoder"
    )
)
PIXEL_VENDOR = PIXEL_NODE_REPO / "_vendor"


def _write_pkg_markers(vendor_root: Path, package_dirs: list[str]) -> None:
    for d in package_dirs:
        pkg = vendor_root / d
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "__init__.py").write_text("")


def _copy_verbatim(vendor_root: Path, files: list[tuple[str, str]]) -> None:
    for src_rel, dst_rel in files:
        src = ROOT / src_rel
        dst = vendor_root / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"  copied  {src_rel}")


def _write_trimmed(vendor_root: Path, files: list[tuple[str, str]]) -> None:
    for dst_rel, content in files:
        dst = vendor_root / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content)
        print(f"  trimmed {dst_rel}")


# Hydralora vendor tree (see module docstring: trained gates depend on these kernels).
HYDRALORA_VERBATIM: list[tuple[str, str]] = [
    ("library/inference/router_compute.py", "library/inference/router_compute.py"),
    ("library/runtime/fei.py", "library/runtime/fei.py"),
    ("networks/lora_modules/router_state.py", "networks/lora_modules/router_state.py"),
    # CJK vocab-pack runtime (segment_runs / HybridT5Encoder / load_ext_assets)
    # for the AnimaVocabPackLoader node — pure CPU, torch + safetensors only.
    ("library/anima/ext_vocab.py", "library/anima/ext_vocab.py"),
]

HYDRALORA_PACKAGE_DIRS: list[str] = [
    "library",
    "library/anima",
    "library/inference",
    "library/runtime",
    "networks",
    "networks/lora_modules",
]


def build_hydralora_vendor() -> None:
    if not ADAPTER_NODE_REPO.is_dir():
        print(
            f"\n[hydralora] SKIPPED — standalone node repo not found at "
            f"{ADAPTER_NODE_REPO}\n"
            f"            clone it beside anima_lora, or set "
            f"ANIMA_ADAPTER_NODE_REPO to its path."
        )
        return
    print(f"\n[hydralora] -> {HYDRALORA_VENDOR}")
    if HYDRALORA_VENDOR.exists():
        shutil.rmtree(HYDRALORA_VENDOR)
    HYDRALORA_VENDOR.mkdir(parents=True)
    (HYDRALORA_VENDOR / "__init__.py").write_text(
        '"""Bundled inference subset of anima_lora.\n\n'
        "Synced by scripts/release/sync_vendor.py — do not edit by hand.\n"
        '"""\n'
    )
    _write_pkg_markers(HYDRALORA_VENDOR, HYDRALORA_PACKAGE_DIRS)
    _copy_verbatim(HYDRALORA_VENDOR, HYDRALORA_VERBATIM)


# Trainer vendor tree (see module docstring): proc.py is trimmed to
# read_pidfile so the vendored client stays pure-stdlib.
TRAINER_VERBATIM: list[tuple[str, str]] = [
    ("anima_daemon/config.py", "anima_daemon/config.py"),
    ("anima_daemon/record.py", "anima_daemon/record.py"),
    ("anima_daemon/client.py", "anima_daemon/client.py"),
]

TRAINER_PACKAGE_DIRS: list[str] = [
    "anima_daemon",
]

TRIMMED_DAEMON_PROC = '''"""Trimmed extract of anima_daemon/proc.py for the vendored daemon client.

Contains only ``read_pidfile`` — the single symbol ``client.py`` touches at
runtime (via ``_resolve_port``). The full live module routes spawn / kill /
liveness through psutil; none of that is needed by the trainer node, which
never auto-starts the daemon (it errors if the daemon isn't already up).
Dropping the psutil import keeps the vendored client pure-stdlib.

DO NOT EDIT — regenerated by scripts/release/sync_vendor.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


def read_pidfile(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
'''

TRAINER_TRIMMED: list[tuple[str, str]] = [
    ("anima_daemon/proc.py", TRIMMED_DAEMON_PROC),
]


def build_trainer_vendor() -> None:
    print(f"\n[trainer] -> {TRAINER_VENDOR.relative_to(ROOT)}")
    if TRAINER_VENDOR.exists():
        shutil.rmtree(TRAINER_VENDOR)
    TRAINER_VENDOR.mkdir(parents=True)
    (TRAINER_VENDOR / "__init__.py").write_text(
        '"""Bundled stdlib daemon-client subset of anima_lora.\n\n'
        "Synced by scripts/release/sync_vendor.py — do not edit by hand.\n"
        '"""\n'
    )
    _write_pkg_markers(TRAINER_VENDOR, TRAINER_PACKAGE_DIRS)
    _copy_verbatim(TRAINER_VENDOR, TRAINER_VERBATIM)
    _write_trimmed(TRAINER_VENDOR, TRAINER_TRIMMED)


# Spectrum vendor tree (see module docstring).
SPECTRUM_VERBATIM: list[tuple[str, str]] = [
    (
        "library/inference/corrections/fsg_core.py",
        "library/inference/corrections/fsg_core.py",
    ),
    # SMC-CFG is already torch-only, so the library module is the shared core;
    # the node keeps only its denoised↔v-space seam wrapper.
    (
        "library/inference/corrections/smc_cfg.py",
        "library/inference/corrections/smc_cfg.py",
    ),
    # Mod-guidance projection (σ-flat / σ-FiLM pooled-text head) + per-block
    # schedule. The node imports project_pooled / build_block_schedule from here.
    (
        "library/inference/corrections/mod_guidance_core.py",
        "library/inference/corrections/mod_guidance_core.py",
    ),
    # Spectrum Chebyshev forecasters + the SEA cache-decision metric / auto-δ
    # calibration; the node keeps only its ComfyUI seam (disk δ-cache, wrapper).
    ("networks/spectrum_forecast.py", "networks/spectrum_forecast.py"),
    ("networks/spectrum_sea.py", "networks/spectrum_sea.py"),
    # SPD spectral primitives (DCT helpers + spectral_expand geometry). The node
    # imports these so its SPEED sampler matches the CLI SPD path.
    ("networks/spd_core.py", "networks/spd_core.py"),
    # CNS recolorer numerics (radial binning + γ-driven recolor). Path resolution
    # stays node-side; the node imports CNSRecolorer + radial_bins from here.
    (
        "library/inference/corrections/cns_core.py",
        "library/inference/corrections/cns_core.py",
    ),
    # FEI features (frequency-energy indicator) — shared by the Hydra/FeRA
    # FEI-routing path the node vendors.
    ("library/runtime/fei.py", "library/runtime/fei.py"),
]

SPECTRUM_PACKAGE_DIRS: list[str] = [
    "library",
    "library/inference",
    "library/inference/corrections",
    "library/runtime",
    "networks",
]


def _refuse_top_level_imports(vendor_root: Path, files: list[tuple[str, str]]) -> None:
    """Fail when a copied file imports ``library`` / ``networks`` by its top-level
    name: in a node that imports its vendor relatively, that import would reach
    another node's tree (or none)."""
    pattern = re.compile(r"^\s*(from|import)\s+(library|networks)\b", re.M)
    bad = [
        f"{dst}:{s[: m.start()].count(chr(10)) + 1}"
        for _, dst in files
        for s in [(vendor_root / dst).read_text()]
        for m in pattern.finditer(s)
    ]
    if bad:
        raise SystemExit(
            "top-level library / networks imports in a relatively imported vendor "
            "tree (make them relative or vendor the module flat): " + ", ".join(bad)
        )


def build_spectrum_vendor() -> None:
    if not SPECTRUM_NODE_REPO.is_dir():
        print(
            f"\n[spectrum] SKIPPED — standalone node repo not found at "
            f"{SPECTRUM_NODE_REPO}\n"
            f"           clone it beside anima_lora, or set "
            f"ANIMA_SPECTRUM_NODE_REPO to its path."
        )
        return
    print(f"\n[spectrum] -> {SPECTRUM_VENDOR}")
    if SPECTRUM_VENDOR.exists():
        shutil.rmtree(SPECTRUM_VENDOR)
    SPECTRUM_VENDOR.mkdir(parents=True)
    (SPECTRUM_VENDOR / "__init__.py").write_text(
        '"""Bundled pure-compute kernel subset of anima_lora.\n\n'
        "Synced by scripts/release/sync_vendor.py — do not edit by hand.\n"
        '"""\n'
    )
    _write_pkg_markers(SPECTRUM_VENDOR, SPECTRUM_PACKAGE_DIRS)
    _copy_verbatim(SPECTRUM_VENDOR, SPECTRUM_VERBATIM)
    _refuse_top_level_imports(SPECTRUM_VENDOR, SPECTRUM_VERBATIM)


def build_pixel_vendor() -> None:
    if not PIXEL_NODE_REPO.is_dir():
        print(
            f"\n[pixel] SKIPPED — standalone node repo not found at {PIXEL_NODE_REPO}\n"
            f"        clone it beside anima_lora, or set ANIMA_PIXEL_NODE_REPO to its path."
        )
        return
    print(f"\n[pixel] -> {PIXEL_VENDOR}")
    if PIXEL_VENDOR.exists():
        shutil.rmtree(PIXEL_VENDOR)
    PIXEL_VENDOR.mkdir(parents=True)
    (PIXEL_VENDOR / "__init__.py").write_text(
        '"""Synced by anima_lora\'s scripts/release/sync_vendor.py — do not edit by hand."""\n'
    )
    _copy_verbatim(PIXEL_VENDOR, [("library/anima/pixel_head.py", "pixel_head.py")])


def main() -> None:
    # Takes no options; parsing makes --help or a typo stop before any tree is written.
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()
    build_hydralora_vendor()
    build_trainer_vendor()
    build_spectrum_vendor()
    build_pixel_vendor()
    print("\nvendor trees fresh.")


if __name__ == "__main__":
    main()
