"""``CheckpointPolicy.MUST_SAVE`` on a block's q|k|v int8 base op, for every line, and on
Anima on every int8 base op that carries a LoRA down.

A line tags the call that runs its fused q|k|v base linear with
``torch.fx.traceback.annotate({QKV_TAG: True})`` (MOSS: ``model._Block._qkv``; Anima:
``models.Attention.compute_qkv``), and Anima's LoRA modules tag each fused read
(``networks/lora_modules/base.py::_proj_read``): on turbo, with q|k|v alone marked, the
partitioner recomputed two of a block's three square linears in every grad forward.
Dynamo runs the annotation as an eager context manager
and AOT autograd copies ``meta["custom"]`` onto the joint graph's nodes, where
:class:`QKVSave` finds the int8 op. Training installs the pass before the blocks compile
while :func:`qkv_save_on`.
"""

from __future__ import annotations

import os

import torch
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files
from torch.utils.checkpoint import CheckpointPolicy

from library.int8 import QKV_TAG
from library.int8.linear import proj_available
from library.runtime.dynamo import pin_inductor_flag

__all__ = [
    "QKV_TAG",
    "QKVSave",
    "install_qkv_save",
    "prepare_training_compile",
    "qkv_save_on",
]


class QKVSave(CustomGraphPass):
    """Joint-graph pass (``torch._inductor.config.joint_custom_pre_pass``, run before the
    partition): ``CheckpointPolicy.MUST_SAVE`` on the tagged int8 forward ops
    (:data:`QKV_TAG`), so the partitioner never recomputes those GEMMs in the backward.

    At ``activation_memory_budget`` 0.4 the knapsack sits on an edge that the token count
    of the sample a block graph is compiled on decides. With the LoRA down read by the
    quantizer (:func:`proj_available`), ffn_down's op becomes an item and q|k|v is the one
    left out, or o once q|k|v fits (measured on MOSS). A marked op leaves the knapsack and
    its bytes are not charged to the budget. Under gradient checkpointing the budget is
    not applied and the mark changes nothing."""

    def __init__(self):
        self.marked = 0  # nodes marked, over every graph this pass ran on

    def __call__(self, graph: torch.fx.Graph) -> None:
        forward_ops = {
            getattr(torch.ops.int8_train, name).default
            for name in ("proj", "proj16", "linear_stream", "linear_full", "linear_fwd", "mm16")
        }
        for node in graph.nodes:
            if node.target in forward_ops and node.meta.get("custom", {}).get(QKV_TAG):
                node.meta["recompute"] = CheckpointPolicy.MUST_SAVE
                self.marked += 1

    def uuid(self) -> bytes:
        return get_hash_for_files((__file__,))


def qkv_save_on() -> bool:
    """Whether training marks the q|k|v base op ``MUST_SAVE`` (:class:`QKVSave`):
    ``ANIMA_INT8_QKV_SAVE`` ``1`` always, ``0`` never, unset when the LoRA down is read by
    the quantizer (:func:`proj_available`)."""
    env = os.environ.get("ANIMA_INT8_QKV_SAVE", "")
    return env == "1" if env in ("0", "1") else proj_available()


def install_qkv_save() -> QKVSave:
    """:class:`QKVSave` as the inductor joint pre-pass, in every compile context; before
    the blocks compile."""
    save = QKVSave()
    pin_inductor_flag("joint_custom_pre_pass", save)
    return save


def prepare_training_compile(save_ops: bool = True) -> tuple[bool, bool]:
    """Before a line's training compiles its blocks: :func:`proj_available` read here,
    outside the block trace (set inside it, the flag's first read is a guard that fails
    on the next call and recompiles the block), and :class:`QKVSave` installed when
    :func:`qkv_save_on`. ``save_ops`` False leaves the ops to ``activation_memory_budget``,
    which does not reach a marked one; ``ANIMA_INT8_QKV_SAVE=1`` still marks them. Returns
    ``(fused read on, q|k|v saved on)``."""
    fused = proj_available()
    save = qkv_save_on() and (
        save_ops or os.environ.get("ANIMA_INT8_QKV_SAVE", "") == "1"
    )
    if save:
        install_qkv_save()
    return fused, save
