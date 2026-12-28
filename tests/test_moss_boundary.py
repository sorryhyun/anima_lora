"""``library.moss`` stays a line of its own.

Anima code never imports it, and it reaches into the rest of ``library`` only
through the list below. ``requests`` must stay torch-free: the GUI builds its
forms from it at launch.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from tests._boundary import ROOT, imports_of, python_files

MOSS = ROOT / "library" / "moss"

# Where importing library.moss is allowed.
_MOSS_HOMES = (
    "library/moss/",
    "scripts/moss/",
    "scripts/tasks/training.py",  # the i2i cache job, from torch-free requests
    "gui/moss/",
    "bench/moss_",
    "bench/_moss.py",
    "tests/",
)
# What library.moss may import from the rest of library.
_SHARED = (
    "library.env",
    "library.downloads",
    "library.int8",
    "library.lines",
    "library.runtime.backend",
    "library.runtime.offloading",
    "library.runtime.blockswap",
    "library.runtime.device",
    "library.runtime.dynamo",
    "library.runtime.flash16",
    "library.runtime.fp16_linear",
    "library.inference.sampling",
    "library.inference.corrections.cns_core",
    "library.runtime.progress",
    "library.vision.repa",
    "library.preprocess.position_format",
    "library.vision.buckets",
    "library.datasets.curation_actions",
)


@pytest.mark.core
def test_anima_side_never_imports_moss():
    offenders = []
    for path in python_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith(_MOSS_HOMES):
            continue
        if any(n.startswith("library.moss") for n in imports_of(path)):
            offenders.append(rel)
    assert not offenders, f"Anima code imports library.moss: {offenders}"


def test_moss_uses_only_shared_library_helpers():
    offenders = []
    for path in MOSS.rglob("*.py"):
        for name in imports_of(path):
            if name.startswith("networks"):
                offenders.append(f"{path.name}: {name}")
            if not name.startswith("library.") or name.startswith("library.moss"):
                continue
            if not name.startswith(_SHARED):
                offenders.append(f"{path.name}: {name}")
    assert not offenders, f"library.moss reaches past the shared helpers: {offenders}"


def test_shared_int8_stays_out_of_the_lines():
    offenders = []
    for path in (ROOT / "library" / "int8").rglob("*.py"):
        for name in imports_of(path):
            if name.startswith(("library.moss", "library.anima", "networks")):
                offenders.append(f"{path.name}: {name}")
    assert not offenders, f"library.int8 imports a line: {offenders}"


def test_moss_trainer_does_not_load_the_anima_training_package():
    code = (
        "import sys, library.moss.train, library.moss.repa; "
        "sys.exit(any(m.startswith('library.training') for m in sys.modules))"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT)
    assert result.returncode == 0, "library.moss.train loads library.training"


def test_requests_is_torch_free():
    code = "import sys, library.moss.requests; sys.exit('torch' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT)
    assert result.returncode == 0, "library.moss.requests imports torch"
