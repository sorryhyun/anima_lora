"""Build the conditioning (positional cond + kwargs) for the DiT forward.

``build_forward_conditioning`` collapses the in-model vs cached-crossattn
text-conditioning split into ONE uniform ``(cond, kw)`` bundle so the trainer
keeps a single forward call site.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch

from library.training.forward.text_conds import PreparedTextConds


@dataclass(slots=True)
class ForwardConditioning:
    """ONE uniform conditioning bundle for the DiT forward.

    ``cond`` is the positional conditioning passed to ``anima(...)``;
    ``crossattn_emb`` is the cached T5-space embedding — None on the in-model
    text path; ``kw`` is the dict of extra kwargs for the DiT call, also
    threaded to the aux-loss producers and the method-adapter dispatch.
    """

    cond: torch.Tensor
    crossattn_emb: Optional[torch.Tensor]
    kw: dict[str, Any]


def build_forward_conditioning(*, tc: PreparedTextConds) -> ForwardConditioning:
    """Normalize ``PreparedTextConds`` into one ``(cond, kw)`` pair for both
    text-conditioning modes."""
    if tc.crossattn_emb is None:
        # In-model text path (no cached LLM-adapter outputs, e.g.
        # EasyControl): the DiT encodes text itself from the Qwen3 embeds.
        return ForwardConditioning(
            cond=tc.prompt_embeds,
            crossattn_emb=None,
            kw=dict(
                target_input_ids=tc.t5_input_ids,
                target_attention_mask=tc.t5_attn_mask,
                source_attention_mask=tc.attn_mask,
            ),
        )
    # crossattn_emb is already in target (T5-compatible) space.
    return ForwardConditioning(
        cond=tc.crossattn_emb, crossattn_emb=tc.crossattn_emb, kw={}
    )
