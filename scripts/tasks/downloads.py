"""Model download entry-points — thin wrappers over the model catalog.

Every row (repo, files, destination, installed-probe) lives in
``library/downloads.py`` for the Anima weights and in ``anime_tools.downloads``
for the curation ones. Adding a weight means adding an ``Asset`` there, not a
command here; the GUI's Models panels read the same two catalogs.

Every target skips when its destination files exist (GH #21): several rows
move files out of ``hf``'s ``--local-dir`` layout, where the hub would re-pull
the whole repo. ``ARGS=--force`` re-fetches. ``download-models`` continues past
a failed component and reports the failures at the end.

Rows group into **packs** (``DL.PACKS`` — Anima base / PE-Core / CJK vocab pack
on the trainer side, tagger / tags / masking / OCR / grouping from the package);
``make download-model`` takes a pack id, an alias (``DL.GROUP_ALIASES``), a row id,
or the name of an alternate base DiT (``ANIMA_VARIANTS``, not catalog rows).
"""

from __future__ import annotations

import shutil
from pathlib import Path

from library import downloads as DL

from ._common import ROOT, run


def _force(extra) -> bool:
    return "--force" in (extra or [])


def _skip(name: str, paths: list[Path], extra) -> bool:
    """Skip-if-present for the variant picker, which has no catalog row."""
    if _force(extra):
        return False
    if all(p.exists() for p in paths):
        print(f"  ✓ {name} already present (pass --force to re-download)")
        return True
    return False


def _fetch(*names: str, extra=None) -> None:
    """Fetch the rows named by asset ids and/or ``DL.GROUPS`` keys.

    Continue-on-failure, then a single ``SystemExit`` naming what did not land —
    ``run`` already exits on a non-zero child, so callers that aggregate
    (``download-models``) catch ``SystemExit`` per component.
    """
    try:
        assets = DL.resolve(list(names))
    except KeyError as e:
        raise SystemExit(str(e)) from e
    failed = DL.fetch_all(assets, force=_force(extra))
    if failed:
        raise SystemExit(
            "failed to download: "
            + ", ".join(failed)
            + "\n  - not authenticated? run `hf auth login` and re-run"
            + "\n  - a gated repo needs its terms accepted on the model page"
        )


def _print_catalog() -> None:
    """Print every catalog row with its install state, grouped by pack — the
    offline probe, no network."""
    for pack_id, rows in DL.by_pack().items():
        pack = DL.PACK_BY_ID[pack_id]
        print(f"\n{pack.title}  [{pack.id}]")
        for a in rows:
            mark = "✓ installed" if a.installed else "✗ MISSING  "
            print(f"  {mark}  {a.id:<17} {a.repo:<46} → {a.location}")
    print(f"\nPacks: {', '.join(DL.by_pack())}")
    print(f"Aliases: {', '.join(DL.GROUP_ALIASES)}")
    print(f"Other Anima base DiTs: {', '.join(ANIMA_VARIANTS)}")
    print("Fetch by any of these names: make download-model ARGS='ocr sam3 pe_core'")


def cmd_download_model(extra):
    """Download models by name; no name lists every one and whether it is installed.

      make download-model
      make download-model ARGS="sam3 ocr"               packs, aliases or row ids
      make download-model ARGS=anima-turbo-v1.0         another Anima base DiT
      make download-model ARGS="vocab-pack --force"     fetch again

    The GUI's Download buttons run this too.
    """
    names = [a for a in (extra or []) if not a.startswith("-")]
    if not names:
        _print_catalog()
        return
    variants = [n for n in names if n in ANIMA_VARIANTS]
    rows = [n for n in names if n not in ANIMA_VARIANTS]
    if rows:
        _fetch(*rows, extra=extra)
    if variants:
        _fetch_variants(variants, extra)


# Alternate base DiTs, as name -> (repo_id, path within the repo). The
# circlestone-labs variants differ from anima-base-v1.0 only in weights and
# state-dict prefix (stripped by library/anima/weights.py::_DIT_PREFIXES).
# Anima-2.9B is a 40-block depth expansion; the loader reads depth from the
# checkpoint, and its LoRAs do not load on the 28-block base.
ANIMA_VARIANTS = {
    "anima-aesthetic-v1.0": (
        "circlestone-labs/Anima",
        "split_files/diffusion_models/anima-aesthetic-v1.0.safetensors",
    ),
    "anima-aesthetic-v1.0b": (
        "circlestone-labs/Anima",
        "split_files/diffusion_models/anima-aesthetic-v1.0b.safetensors",
    ),
    "anima-aesthetic-v1.1": (
        "circlestone-labs/Anima",
        "split_files/diffusion_models/anima-aesthetic-v1.1.safetensors",
    ),
    "anima-turbo-v1.0": (
        "circlestone-labs/Anima",
        "split_files/diffusion_models/anima-turbo-v1.0.safetensors",
    ),
    "anima-preview3-base": (
        "circlestone-labs/Anima",
        "split_files/diffusion_models/anima-preview3-base.safetensors",
    ),
    "Anima-2.9B-preview-v1": (
        "Gazingstars123/Anima-2.9B",
        "Anima-2.9B-preview-v1.safetensors",
    ),
}


def _fetch_variants(names: list[str], extra) -> None:
    """Download alternate Anima base DiTs (aesthetic / turbo / preview / 2.9B)."""
    models = ROOT / "models"
    dst = models / "diffusion_models"
    finals = [dst / f"{n}.safetensors" for n in names]
    if _skip(f"Anima variant(s) {', '.join(names)}", finals, extra):
        return
    dst.mkdir(parents=True, exist_ok=True)
    # Group by repo so one `hf download` covers every variant from the same repo.
    by_repo: dict[str, list[str]] = {}
    for n in names:
        repo, path = ANIMA_VARIANTS[n]
        by_repo.setdefault(repo, []).append(path)
    for repo, paths in by_repo.items():
        run(["hf", "download", repo, *paths, "--local-dir", "models"])
    # Repos nest the file differently (circlestone under split_files/, others at
    # the root), so normalize by moving whatever landed under models/ into
    # diffusion_models/.
    split = models / "split_files"
    src = split / "diffusion_models"
    if src.exists():
        for f in src.iterdir():
            shutil.move(str(f), str(dst / f.name))
    if split.exists():
        shutil.rmtree(split)
    for n in names:
        stray = models / Path(ANIMA_VARIANTS[n][1]).name
        if stray.exists() and stray.parent != dst:
            shutil.move(str(stray), str(dst / stray.name))
    print(
        "\nTrain against one with:\n"
        f"  make lora ARGS='--pretrained_model_name_or_path "
        f"models/diffusion_models/{names[0]}.safetensors'"
    )


def cmd_download_models(extra):
    """The first-run set: Anima base, PE, the CJK vocab pack, the tagger
    checkpoint, the tag KB.

    Not the whole catalog: SAM3 is gated and masking is opt-in
    (``download-model sam3``), and the OCR reader is fetched by the first
    ``make preprocess``. See ``DEFAULT_SET`` in ``library/downloads.py``.
    """
    failed = DL.fetch_all(DL.resolve(DL.DEFAULT_SET), force=_force(extra))
    if not failed:
        return
    print()
    print("The following downloads did not complete:")
    for title in failed:
        print(f"  - {title}")
    print()
    print("Common causes:")
    print("  - not authenticated: run `hf auth login` and re-run")
    print("  - a gated repo needs its terms accepted on its model page")
    print("Successful components are cached; re-running only retries the failures.")
    raise SystemExit(1)
