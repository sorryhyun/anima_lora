"""Which custom kernels the venv holds, read from package metadata (no torch import).

The custom kernels are our FlashAttention build (``flash-attn`` with an ``sm120``
local version) and our comfy-kitchen build (``+anima`` local version), installed
by the ``fa2-sm120`` / ``fa2-sm120-fp32div`` torch stacks and their Linux-only
torch 2.15 / 2.16 twins (``scripts/update.py``).
The expected versions come from the wheel URLs in ``pyproject.toml``'s
``fa2-sm120-fp32div`` group for this platform.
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

STACK_GROUP = "fa2-sm120-fp32div"
STOCK_STACK = "2.14"
FP32DIV_STACK = "2.14-sm120-fp32div"


@dataclass(frozen=True)
class Kernel:
    dist: str  # distribution name
    installed: str | None  # installed version, None when absent
    expected: str | None  # version the custom stack pins on this platform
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
    def gpu_ok(self) -> bool:
        return self.gpu_major == 12


def platform_tag() -> str | None:
    if sys.platform == "win32" and platform.machine().lower() in ("amd64", "x86_64"):
        return "win_amd64"
    if sys.platform == "linux" and platform.machine() == "x86_64":
        return "linux_x86_64"
    return None


def expected_versions(tag: str | None) -> dict[str, str]:
    """``{dist: version}`` of the URL wheels the custom stack pins for ``tag``."""
    if tag is None:
        return {}
    try:
        data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    groups = data.get("dependency-groups", {})
    out: dict[str, str] = {}

    def walk(name: str) -> None:
        for row in groups.get(name, []):
            if isinstance(row, dict):
                walk(row.get("include-group", ""))
                continue
            m = re.search(r"/([^/\s]+-" + tag + r")\.whl", row)
            if m:
                # wheel file name: {dist}-{version}-{python}-{abi}-{platform}
                dist, version = unquote(m.group(1)).split("-")[:2]
                out[dist.replace("_", "-")] = version

    walk(STACK_GROUP)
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


def has_kitchen(stack: str | None) -> bool:
    """The stack installs our comfy-kitchen build."""
    return bool(stack and stack.endswith("-fp32div"))


def recommended_stack(tag: str | None, saved: str | None = None) -> str | None:
    if tag is None:
        return None
    if tag == "linux_x86_64":
        from scripts.update import _libstdcxx_has

        # A box on an opt-in torch 2.15 / 2.16 stack keeps its minor; every minor
        # pins the same Linux FA and comfy-kitchen wheels.
        torch = saved[:4] if saved and saved.startswith(("2.15", "2.16")) else "2.14"
        # The Linux comfy-kitchen wheel needs libstdc++ from GCC 13+.
        if _libstdcxx_has(b"GLIBCXX_3.4.31"):
            return f"{torch}-sm120-fp32div"
        return f"{torch}-sm120"
    return FP32DIV_STACK


def probe() -> KernelStatus:
    """Read the venv's kernel state. Runs ``nvidia-smi`` once (about 0.1 s)."""
    from scripts.update import _gpu_compute_major

    tag = platform_tag()
    saved = _saved_stack()
    expected = expected_versions(tag)
    fa_v = _installed("flash-attn")
    ck_v = _installed("comfy-kitchen")
    return KernelStatus(
        platform_tag=tag,
        gpu_major=_gpu_compute_major(),
        saved_stack=saved,
        recommended_stack=recommended_stack(tag, saved),
        fa2=Kernel(
            "flash-attn",
            fa_v,
            expected.get("flash-attn"),
            bool(fa_v and "sm120" in fa_v),
        ),
        kitchen=Kernel(
            "comfy-kitchen",
            ck_v,
            expected.get("comfy-kitchen"),
            bool(ck_v and "+anima" in ck_v),
        ),
    )
