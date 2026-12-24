"""T5("") unconditional cross-attention sidecar — Anima-domain helpers.

The unconditional text input every training / distill / inference path shares is
a single model-scoped file — ``library/anima/assets/_anima_uncond_te.safetensors``
— so the LoRA's CFG-uncond branch matches Anima's own inference path
(``library/inference/text.py::prepare_text_inputs``, negative-prompt branch),
as in Starodubcev et al., ICLR 2026, arXiv:2602.09268v1 §5 — not
``torch.zeros_like(crossattn_emb)``.

This module owns the *Anima-domain* half: path/constants, encoding ``T5("")``
through Qwen3 + the LLM adapter, and loading/broadcasting the cached tensor.
The *produce-to-disk* half (writing the sidecar, staging, on-demand ensure)
lives in :mod:`library.preprocess.uncond`, which builds on these primitives.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as _load_safetensors

logger = logging.getLogger(__name__)

UNCOND_TE_FILENAME = "_anima_uncond_te.safetensors"
# Matches ``library.inference.text.MAX_CROSSATTN_TOKENS``; defined locally so the
# anima/ domain layer never imports up into inference/.
DEFAULT_SEQ_LEN = 512

# The sidecar is a pure function of the base Qwen3 encoder + base-DiT LLM adapter
# + 512-pad, so it ships as a package asset (~1 MB). Regeneration (e.g. after a
# base-model swap) overwrites this file in place.
DEFAULT_UNCOND_DIR = Path(__file__).resolve().parent / "assets"


def default_uncond_path() -> Path:
    """The shipped sidecar asset; call sites may expose a CLI override."""
    return DEFAULT_UNCOND_DIR / UNCOND_TE_FILENAME


def encode_uncond_with_models(
    text_encoder,
    tokenize_strategy,
    encoding_strategy,
    llm_adapter,
    *,
    seq_len: int = DEFAULT_SEQ_LEN,
    device: torch.device,
    prompt: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode ``T5(prompt)`` (the empty prompt by default) using already-loaded models.
    Returns ``(crossattn_emb (seq_len, 1024), pooled (1024,))`` as fp16 CPU tensors.
    A non-empty ``prompt`` gives a negative prompt as the CFG unconditional input.
    """
    with torch.no_grad():
        tokens_and_masks = tokenize_strategy.tokenize([prompt])
        prompt_embeds, attn_mask, t5_input_ids, t5_attn_mask = (
            encoding_strategy.encode_tokens(
                tokenize_strategy, [text_encoder], tokens_and_masks
            )
        )
        crossattn_emb = llm_adapter(
            source_hidden_states=prompt_embeds,
            target_input_ids=t5_input_ids.to(device, dtype=torch.long),
            target_attention_mask=t5_attn_mask.to(device),
            source_attention_mask=attn_mask,
        )
        # Zero padding positions — attention sinks in cross-attention softmax.
        crossattn_emb[~t5_attn_mask.to(device).bool()] = 0

    cur_seq = crossattn_emb.shape[1]
    if cur_seq < seq_len:
        crossattn_emb = F.pad(crossattn_emb, (0, 0, 0, seq_len - cur_seq))
    elif cur_seq > seq_len:
        crossattn_emb = crossattn_emb[:, :seq_len, :]

    from library.anima.stream import CROSSATTN_CACHE_DTYPE

    crossattn_emb = crossattn_emb.squeeze(0).to(dtype=CROSSATTN_CACHE_DTYPE).cpu()
    pooled = crossattn_emb.amax(dim=0)  # matches load_cached_text_features fallback
    return crossattn_emb, pooled


def encode_uncond_crossattn(
    qwen3_path: str,
    dit_path: str,
    *,
    t5_tokenizer_path: str | None = None,
    seq_len: int = DEFAULT_SEQ_LEN,
    device: torch.device | None = None,
    prompt: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``T5(prompt)`` (``T5("")`` by default) through Qwen3 + LLM adapter, zero padding positions,
    pad/truncate to ``seq_len``. Returns ``(crossattn_emb, pooled)``, both fp16
    on CPU. Shape: ``(seq_len, 1024)`` and ``(1024,)``.

    Mirrors the negative-prompt path in
    ``library/inference/text.py::prepare_text_inputs``
    and the encode path in ``library/preprocess/text.py::_encode_batch``.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from library.anima import weights as anima_utils
    from library.anima.strategy import AnimaTextEncodingStrategy, AnimaTokenizeStrategy
    from library.anima.stream import llm_adapter_fp32_

    logger.info(f"Loading Qwen3 text encoder from {qwen3_path} ...")
    text_encoder, qwen3_tokenizer = anima_utils.load_qwen3_text_encoder(
        qwen3_path, dtype=torch.bfloat16, device=str(device)
    )
    t5_tokenizer = anima_utils.load_t5_tokenizer(t5_tokenizer_path)

    logger.info(f"Loading LLM adapter from {dit_path} ...")
    llm_adapter = anima_utils.load_llm_adapter(
        dit_path, dtype=torch.bfloat16, device=str(device)
    )
    llm_adapter_fp32_(llm_adapter)

    tokenize_strategy = AnimaTokenizeStrategy(
        qwen3_tokenizer=qwen3_tokenizer, t5_tokenizer=t5_tokenizer
    )
    encoding_strategy = AnimaTextEncodingStrategy()

    crossattn_emb, pooled = encode_uncond_with_models(
        text_encoder,
        tokenize_strategy,
        encoding_strategy,
        llm_adapter,
        seq_len=seq_len,
        device=device,
        prompt=prompt,
    )

    text_encoder.to("cpu")
    del text_encoder, llm_adapter
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return crossattn_emb, pooled


def load_uncond_crossattn(path: str, device, dtype) -> torch.Tensor:
    """Load the ``T5("")`` sidecar staged by ``make preprocess-te`` as a
    ``(1, seq, 1024)`` tensor on ``device`` in ``dtype``.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Unconditional TE sidecar not found at {path!r}. "
            f"Run `make preprocess-te` (or `python tasks.py preprocess-te`) first."
        )
    sd = _load_safetensors(path)
    uncond = sd.get("crossattn_emb")
    if uncond is None:
        raise KeyError(
            f"Expected key 'crossattn_emb' in {path!r}; got {list(sd.keys())}"
        )
    if uncond.dim() != 2:
        raise ValueError(
            f"Expected (seq, dim) tensor in {path!r}; got shape {tuple(uncond.shape)}"
        )
    return uncond.to(device=device, dtype=dtype).unsqueeze(0).contiguous()


def cfg_uncond_crossattn(
    negative: str, *, dit_path: str, device, dtype, qwen3_path: str | None = None
) -> torch.Tensor:
    """The CFG unconditional input as a ``(1, seq, 1024)`` tensor: the shipped
    ``T5("")`` sidecar when ``negative`` is empty, else ``negative`` encoded through
    Qwen3 and ``dit_path``'s LLM adapter (the text encoder is loaded and freed here,
    so call it before the DiT loads)."""
    if not negative:
        return load_uncond_crossattn(str(default_uncond_path()), device, dtype)
    from library.env import resolve_under_home

    if qwen3_path is None:
        from library.downloads import default_anima_path

        qwen3_path = str(default_anima_path("te"))
    crossattn_emb, _ = encode_uncond_crossattn(
        str(resolve_under_home(qwen3_path)),
        str(resolve_under_home(dit_path)),
        device=torch.device(device),
        prompt=negative,
    )
    return crossattn_emb.to(device=device, dtype=dtype).unsqueeze(0).contiguous()


def uncond_for_batch(uncond_1: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Broadcast ``uncond_1`` (1, S_u, D) to ``(B, S_ref, D)`` matching ``ref``.
    Pads with zeros (attention sinks) if ``S_u < S_ref``; truncates if larger.
    """
    B, S_ref, _D = ref.shape
    S_u = uncond_1.shape[1]
    if S_u < S_ref:
        uncond_1 = F.pad(uncond_1, (0, 0, 0, S_ref - S_u))
    elif S_u > S_ref:
        uncond_1 = uncond_1[:, :S_ref, :]
    return uncond_1.expand(B, -1, -1)
