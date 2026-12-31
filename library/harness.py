"""Shared DiT + adapter run harness.

Loads the DiT, attaches an optional adapter, and compiles, in the required
order: ``torch.compile`` traces the adapter's monkey-patched forward, so
``compile_blocks`` must run after ``network.apply_to`` + ``load_weights`` or it
silently compiles the unpatched forward.

Usage::

    from library.harness import build_anima

    bundle = build_anima(args, dit_path=..., adapter=..., train_mode=False)
    anima, network = bundle.anima, bundle.network

Knobs come off an ``argparse.Namespace`` (``library.runtime.argparse_groups``).

This module sits on top of ``library`` and ``networks``: entry points import it,
neither package does. A trainer that attaches a fresh network drives its own order
with ``library.runtime.dit_setup``.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Optional

import torch

log = logging.getLogger(__name__)


@dataclass
class AnimaBundle:
    """``build_anima``'s result; ``network`` is ``None`` without an adapter."""

    anima: object  # library.anima Anima (object: avoids the heavy import)
    network: Optional[object]  # networks.lora_anima.network.LoRANetwork or None
    device: torch.device
    dtype: torch.dtype


def build_anima(
    args: argparse.Namespace,
    *,
    dit_path: str | None = None,
    adapter: str | None = None,
    train_mode: bool = False,
    network_requires_grad: bool = True,
    multiplier: float = 1.0,
) -> AnimaBundle:
    """Load the DiT (+ optional adapter) in the required order.

    load DiT → freeze + ``reset_mod_guidance`` → adapter ``apply_to`` →
    ``load_weights`` → requires_grad per ``train_mode`` → gradient checkpointing
    → train()/eval() → ``compile_blocks`` last.

    Arguments:
        args: reads ``device``, ``dtype``, ``attn_mode``,
            ``gradient_checkpointing``, ``compile``, ``compile_mode``.
        dit_path: defaults to ``args.dit`` if the caller's argparse exposed one.
        adapter: optional adapter safetensors path.
        train_mode: required before any ``backward()``: the LoRA training
            forward, T-LoRA mask and gradient checkpointing gate on
            ``self.training``.
        network_requires_grad: under ``train_mode``, whether adapter params train.
        multiplier: adapter scale; ``set_multiplier(0.0)`` recovers the base.
    """
    # keep this module cheap to import on CPU-only runs that never load a DiT
    from library.anima import weights as anima_utils
    from library.runtime.device import str_to_dtype

    device = torch.device(getattr(args, "device", "cuda"))
    dtype = str_to_dtype(getattr(args, "dtype", "bf16"))
    from library.runtime.backend import (
        needs_rocm_attention_fallback,
        resolve_attention_mode,
    )

    requested_attn_mode = getattr(args, "attn_mode", "flash")
    attn_mode = resolve_attention_mode(requested_attn_mode, torch)
    if needs_rocm_attention_fallback(requested_attn_mode, torch):
        log.warning("ROCm detected: using PyTorch SDPA instead of CUDA Flash Attention")

    if dit_path is None:
        dit_path = getattr(args, "dit", None)
    if dit_path is None:
        raise SystemExit(
            "build_anima: no DiT path. Pass dit_path= explicitly or expose "
            "--dit in your argparse."
        )

    log.info(f"loading base DiT: {dit_path}")
    anima = anima_utils.load_anima_model(
        device=device,
        dit_path=dit_path,
        attn_mode=attn_mode,
        loading_device=device,
        dit_weight_dtype=dtype,
    )
    anima.to(device, dtype=dtype).requires_grad_(False)
    anima.reset_mod_guidance()

    network = None
    if adapter is not None:
        log.info(f"loading adapter:  {adapter}")
        from networks.lora_anima.factory import create_network_from_weights

        network, _sd = create_network_from_weights(
            multiplier,
            adapter,
            None,  # ae (unused for harness callers)
            None,  # text_encoders (unused for harness callers)
            anima,
            for_inference=not train_mode,
        )
        network.apply_to([], anima, apply_text_encoder=False, apply_unet=True)
        info = network.load_weights(adapter)
        log.info(f"adapter loaded — {info}")

        network.to(device=device, dtype=dtype)
        if train_mode and network_requires_grad:
            network.requires_grad_(True)
        else:
            network.requires_grad_(False)
        anima.requires_grad_(False)

        trainable = [p for p in network.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in trainable)
        if train_mode and network_requires_grad:
            if n_train == 0:
                raise SystemExit(
                    "build_anima: adapter loaded with train_mode=True but "
                    "no trainable parameters were detected. Check the "
                    "checkpoint."
                )
            log.info(
                f"adapter trainable params: {n_train:,} ({len(trainable)} tensors)"
            )

    # gated on anima.training (models.py); effect requires train_mode below
    if getattr(args, "gradient_checkpointing", False):
        log.info("enabling gradient checkpointing")
        anima.enable_gradient_checkpointing()

    if train_mode:
        anima.train()
        if network is not None:
            network.train()
    else:
        anima.eval()
        if network is not None:
            network.eval()

    # Compile last (module docstring).
    if getattr(args, "compile", False):
        mode = getattr(args, "compile_mode", None)
        log.info(
            f"compiling DiT blocks{' (mode=' + mode + ')' if mode else ''} "
            "— first batch pays ~30-60s compile cost"
        )
        anima.compile_blocks(mode=mode)

    return AnimaBundle(anima=anima, network=network, device=device, dtype=dtype)


@dataclass
class InferenceBundle:
    """Everything a probe needs to drive (and hook) a real ``generate()`` call.

    The DiT sits in ``shared_models["model"]``, so ``generate()`` reuses this
    instance and a forward hook on ``bundle.model`` stays live during sampling.
    ``vae`` is ``None`` with ``with_vae=False`` or no ``--vae`` path.
    """

    model: object  # the loaded DiT (also stashed in shared_models["model"])
    vae: Optional[object]  # AutoencoderKLQwenImage, or None
    text_encoder: object  # on CPU; generate()/prepare_text_inputs moves it
    gen_settings: object  # library.inference.GenerationSettings
    shared_models: dict  # {"model", "text_encoder", "conds_cache"} -> generate()
    args: argparse.Namespace  # the namespace the bundle was built from
    device: torch.device

    def generate(self, args: Optional[argparse.Namespace] = None):
        """``library.inference.generate`` on the loaded models; returns the latent."""
        from library.inference import generate as _generate

        return _generate(args or self.args, self.gen_settings, self.shared_models)


def build_inference_bundle(
    args: argparse.Namespace,
    device: torch.device | str | None = None,
    *,
    with_vae: bool = True,
) -> InferenceBundle:
    """Assemble the text-encoder + DiT (+ optional VAE) set for a generation.

    The sequence ``inference.main()`` open-codes, for bench/probe callers.

    Args:
        args: a fully-defaulted namespace (``GenerationRequest.to_args()`` /
            ``build_default_args``).
        device: written back to ``args.device`` so every loader agrees.
            ``None`` resolves cuda-else-cpu.
        with_vae: ``False`` skips the VAE for latent-space probes.
    """
    from library.inference import (
        get_generation_settings,
        load_dit_model,
        load_shared_models,
    )

    if device is not None:
        args.device = str(device) if not isinstance(device, str) else device

    gen_settings = get_generation_settings(args)
    resolved_device = gen_settings.device

    shared_models = load_shared_models(args)  # text encoder on CPU
    shared_models["conds_cache"] = {}

    anima = load_dit_model(args, resolved_device, torch.bfloat16)
    # generate() reuses this instance: the seam for hooking the DiT.
    shared_models["model"] = anima

    vae = None
    vae_path = getattr(args, "vae", None)
    if with_vae and vae_path:
        from library.models.qwen_vae import VAE_DTYPE, load_vae

        vae = load_vae(
            vae_path,
            device="cpu",
            disable_mmap=True,
            spatial_chunk_size=getattr(args, "vae_chunk_size", None),
            disable_cache=getattr(args, "vae_disable_cache", False),
            dtype=VAE_DTYPE,
            eval=True,
        )
    elif with_vae:
        log.warning(
            "build_inference_bundle(with_vae=True) but args.vae is unset; "
            "bundle.vae is None (latent decode will be unavailable)."
        )

    return InferenceBundle(
        model=anima,
        vae=vae,
        text_encoder=shared_models["text_encoder"],
        gen_settings=gen_settings,
        shared_models=shared_models,
        args=args,
        device=resolved_device,
    )
