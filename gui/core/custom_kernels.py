"""Which custom kernels the venv holds, read from package metadata (no torch import).

The custom kernels are our FlashAttention build (``flash-attn`` with an ``sm120``
or ``sm80`` local version), installed by the ``fa2-sm120`` (RTX 50, with Linux-only torch
2.15 / 2.16 twins) and ``fa2-sm80`` (RTX 30 / 40) torch stacks (``scripts/update.py``),
and our comfy-kitchen build (``+anima`` local version), which every stack installs on every card.
The expected versions come from the wheel URLs in ``pyproject.toml``: the
card's group's and ``[tool.uv.sources]``'s.
"""

from __future__ import annotations

import importlib.metadata as md
import platform
import re
import sys
import tomllib
from dataclasses import dataclass
from urllib.parse import unquote

from gui.core.paths import ROOT

FA2_GROUPS = {12: "fa2-sm120", 8: "fa2-sm80"}  # by compute-capability major
STOCK_STACK = "2.14"
OWNER = "sorryhyun"  # whose releases our wheels are on


@dataclass(frozen=True)
class Kernel:
    dist: str  # distribution name
    installed: str | None  # installed version, None when absent
    expected: str | None  # our build's pinned version, None where there is none
    custom: bool  # installed version is our build

    @property
    def current(self) -> bool:
        return self.custom and self.installed == self.expected


@dataclass(frozen=True)
class KernelStatus:
    platform_tag: str | None  # wheel platform tag, None when no custom wheel exists
    gpu_major: int | None  # compute-capability major of the card, None when unknown
    saved_stack: str | None  # .anima_torch
    recommended_stack: str | None  # what Install syncs, None when unsupported
    fa2: Kernel
    kitchen: Kernel

    @property
    def fa2_available(self) -> bool:
        return self.fa2.expected is not None

    @property
    def all_current(self) -> bool:
        return self.kitchen.current and (self.fa2.current or not self.fa2_available)


def platform_tag() -> str | None:
    if sys.platform == "win32" and platform.machine().lower() in ("amd64", "x86_64"):
        return "win_amd64"
    if sys.platform == "linux" and platform.machine() == "x86_64":
        return "linux_x86_64"
    if sys.platform == "linux" and platform.machine() == "aarch64":
        return "linux_aarch64"
    return None


def expected_versions(tag: str | None, gpu_major: int | None = None) -> dict[str, str]:
    """``{dist: version}`` of our wheels pinned for ``tag`` and the card."""
    if tag is None:
        return {}
    try:
        data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    sources = data.get("tool", {}).get("uv", {}).get("sources", {})
    group = data.get("dependency-groups", {}).get(FA2_GROUPS.get(gpu_major), [])
    # "linux_x86_64" also names a manylinux_2_28_x86_64 wheel
    system, arch = tag.split("_", 1)
    wheel = re.compile(rf"/([^/\s]+-[^-/\s]*{system}[^-/\s]*{arch})\.whl")
    out: dict[str, str] = {}
    for row in [
        *group,
        *(source["url"] for source in sources.get("comfy-kitchen", [])),
    ]:
        m = wheel.search(row)
        if m and f"/{OWNER}/" in row:
            # wheel file name: {dist}-{version}-{python}-{abi}-{platform}
            dist, version = unquote(m.group(1)).split("-")[:2]
            out[dist.replace("_", "-")] = version
    return out


def _installed(dist: str) -> str | None:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def _saved_stack() -> str | None:
    try:
        return (ROOT / ".anima_torch").read_text(encoding="ascii").strip() or None
    except OSError:
        return None


def recommended_stack(
    tag: str | None, saved: str | None = None, gpu_major: int | None = None
) -> str | None:
    """The stack with our FlashAttention build for the card, else the saved one (or the
    default): every stack carries our comfy-kitchen build."""
    from scripts.update import FA2_STACKS

    if tag is None:
        return None
    if gpu_major not in FA2_STACKS or tag == "linux_aarch64":
        return saved or STOCK_STACK
    # A Linux box on an opt-in torch 2.15 / 2.16 stack keeps its minor.
    if (
        gpu_major == 12
        and tag == "linux_x86_64"
        and saved
        and saved.startswith(("2.15", "2.16"))
    ):
        return f"{saved[:4]}-sm120"
    return FA2_STACKS[gpu_major]


def probe() -> KernelStatus:
    """Read the venv's kernel state. Runs ``nvidia-smi`` once (about 0.1 s)."""
    from scripts.update import _gpu_compute_major

    tag = platform_tag()
    saved = _saved_stack()
    gpu_major = _gpu_compute_major()
    expected = expected_versions(tag, gpu_major)
    fa_v = _installed("flash-attn")
    ck_v = _installed("comfy-kitchen")
    return KernelStatus(
        platform_tag=tag,
        gpu_major=gpu_major,
        saved_stack=saved,
        recommended_stack=recommended_stack(tag, saved, gpu_major),
        fa2=Kernel(
            "flash-attn",
            fa_v,
            expected.get("flash-attn"),
            bool(fa_v and re.search(r"\+sm(80|120)\.", fa_v)),
        ),
        kitchen=Kernel(
            "comfy-kitchen",
            ck_v,
            expected.get("comfy-kitchen"),
            bool(ck_v and "+anima" in ck_v),
        ),
    )
