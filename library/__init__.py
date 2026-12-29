import os

# Triton 3.9 warns in every process that compiles while this is unset. 1 is its current
# default (FP fusion on); 3.10 turns it off when unset, which this also keeps from changing.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
