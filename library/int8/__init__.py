"""A frozen DiT's large linears on int8 ConvRot GEMMs, for LoRA training and generation.
Shared by the MOSS and Anima lines, which each hold their own targets and file keys.

- ``convrot.py``: the Hadamard rotation and row scales, also used by MOSS's int8 TE.
- ``linear.py``: the custom ops, ``Int8TrainLinear``, ``convert_``, the int8 file reader.
- ``stream.py``: ``WqtStream``, the backward copy on the host, two blocks on the card.
- ``gptq.py``: offline GPTQ of the forward copies and the int8 file writer
  (``scripts/toolkits/dit_gptq.py``, ``scripts/moss/dit_gptq.py``).
- ``qkv_save.py``: the joint-graph pass that keeps a block's q|k|v GEMM out of the
  backward, and the flag reads a line's training runs before its blocks compile.

The lines' sides: ``library/moss/dit_int8/base.py``, ``library/anima/int8.py``.
"""

# node.meta["custom"] key on the nodes of an int8 base call that training keeps out of the
# backward: a line's fused q|k|v GEMM, and on Anima every call that carries a LoRA down
# (here, not in qkv_save.py, so a model file reads it without importing the kernels)
SAVE_TAG = "int8_save"
QKV_TAG = SAVE_TAG
