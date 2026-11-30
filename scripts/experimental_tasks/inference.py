"""Experimental inference entry-points (exp-test-* commands): soft tokens."""

from __future__ import annotations

from scripts.tasks._common import INFERENCE_BASE, latest_output, run


def cmd_test_soft(extra):
    """Inference with latest soft_tokens weight (SoftREPA-style per-layer × per-t bank).

    Resolves the newest ``anima_soft_tokens*.safetensors`` under ``output/ckpt/``
    and passes it via ``--soft_tokens_weight``. Composes with ``--spectrum``;
    cached spectrum steps skip blocks, so soft_tokens no-ops on those steps.
    """
    run(
        [
            *INFERENCE_BASE,
            "--soft_tokens_weight",
            str(latest_output("anima_soft_tokens")),
            *extra,
        ]
    )
