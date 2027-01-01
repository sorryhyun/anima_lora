"""A job's conditioning: TE outputs cached by prompt, reference latents."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from library.moss.loader import (
    ENCODE_DTYPE,
    MAX_SEQUENCE_LENGTH,
    empty_cache,
    encode_prompts,
    load_vae,
)
from library.moss.weights import TESource


def cached_embeds(
    model_dir,
    texts,
    cache_dir: Path,
    precision="bf16",
    token_split="off",
    prompt_tail="off",
    te_file: Path | None = None,
) -> dict[str, torch.Tensor]:
    """TE outputs keyed by text (and TE precision and file), read from / written to
    ``cache_dir`` so a rerun of the same prompts skips the text encoder."""
    from safetensors.torch import load_file, save_file

    te_key = TESource(precision, te_file).cache_key

    def path(text):
        key = f"{MAX_SEQUENCE_LENGTH}\0{text}"
        if te_key != "bf16":
            key = f"{te_key}\0{key}"
        if token_split != "off":
            key = f"{token_split}\0{key}"
        if prompt_tail != "off":
            key = f"tail={prompt_tail}\0{key}"
        digest = hashlib.sha1(key.encode()).hexdigest()[:16]
        return cache_dir / f"{digest}.safetensors"

    out, missing = {}, []
    for text in dict.fromkeys(texts):
        if path(text).is_file():
            out[text] = load_file(path(text))["embeds"]
        else:
            missing.append(text)
    if missing:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for text, emb in encode_prompts(
            model_dir,
            missing,
            precision=precision,
            token_split=token_split,
            prompt_tail=prompt_tail,
            te_file=te_file,
        ).items():
            save_file({"embeds": emb.contiguous()}, path(text))
            out[text] = emb
    print(f"[te] {len(out) - len(missing)} cached, {len(missing)} encoded", flush=True)
    return out


def vision_embeds(
    model_dir,
    jobs: list[dict],
    cache_dir: Path,
    precision: str,
    te_file: Path | None = None,
) -> dict[str, torch.Tensor]:
    """Per ``ref_vision`` job key, the TE output of its reference page (fitted to
    the job's size) followed by its prompt, through the vision tower; read from /
    written to ``cache_dir`` like ``cached_embeds``."""
    from safetensors.torch import load_file, save_file

    from library.moss.caching.images import fit, load_rgb

    te_key = TESource(precision, te_file).cache_key

    def path(j):
        key = "\0".join(
            map(
                str,
                (
                    "vision",
                    te_key,
                    j["ref"],
                    j["ref_mtime"],
                    j["width"],
                    j["height"],
                    j["prompt"],
                ),
            )
        )
        return (
            cache_dir / f"v_{hashlib.sha1(key.encode()).hexdigest()[:16]}.safetensors"
        )

    out, missing = {}, []
    for j in jobs:
        if path(j).is_file():
            out[j["key"]] = load_file(path(j))["embeds"]
        else:
            missing.append(j)
    if missing:
        from library.moss.loader import load_tokenizer
        from library.moss.vision_te import encode, load_te

        device = torch.device("cuda")
        tok = load_tokenizer(model_dir)
        te = load_te(tok, device, model_dir, precision=precision, te_file=te_file)
        cache_dir.mkdir(parents=True, exist_ok=True)
        for j in missing:
            w, h = j["width"], j["height"]
            page = fit(load_rgb(Path(j["ref"])), w, h)
            emb, n_img = encode(tok, te, page, j["prompt"], w * h, device)
            emb = emb.to("cpu", torch.bfloat16).contiguous()
            save_file({"embeds": emb}, path(j))
            out[j["key"]] = emb
            print(
                f"[te] {j['key']} page {w}x{h}: {emb.shape[0]} rows ({n_img} image)",
                flush=True,
            )
        del te, tok
        empty_cache()
    print(
        f"[te] vision: {len(out) - len(missing)} cached, {len(missing)} encoded",
        flush=True,
    )
    return out


def ref_latents(
    model_dir, jobs: list[dict], device, vae_file: Path | None = None
) -> dict[str, torch.Tensor]:
    """Per job key, its reference fitted to the job's size and then to
    ``ref_size`` (as ``cache.cache_refs`` builds ``*.moss_ref``), ``(1,128,h,w)``
    fp32 on the CPU."""
    from library.moss.caching.images import fit_ref, load_rgb, to_pixels
    from library.moss.model import encode

    vae = load_vae(model_dir, dtype=ENCODE_DTYPE, device=device, vae_file=vae_file)
    out = {}
    for j in jobs:
        if j["key"] in out:  # the same page under another seed
            continue
        w, h = j["width"], j["height"]
        aspect = j.get("ref_aspect", "target")
        image = fit_ref(load_rgb(Path(j["ref"])), w, h, j["ref_scale"], aspect)
        rw, rh = image.size
        out[j["key"]] = encode(to_pixels(image), vae).float().cpu()
        print(f"[ref] {j['key']}: {w}x{h} -> {rw}x{rh}", flush=True)
    del vae
    empty_cache()
    return out
