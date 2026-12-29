"""Release coordinates of our FlashAttention build.

The build (sorryhyun/flash-attention-fp16: fp16-accumulate backward with an fp16
dQ accumulator, PV forward, ``flash_attn_f16in_func`` with QKᵀ in two fp16 accumulators
by its ``s_acc`` argument, which Anima's dispatch and MOSS's blocks set; from release
261205 on, named by date, the backward scales dO per 64 query rows; 261212 loads the next query
block's LSE, dP sum and dO scale ahead of dQ, which shortens the ``s_acc=1`` backward and lengthens
the ``s_acc=0`` one by up to 1.4%; 261222 can write O in fp16, ``out_dtype``, which the fp16 blocks
ask for, and 261229's backward reads that O in fp16, ``library.runtime.flash16``) ships one wheel per card generation, so it is an
opt-in dependency group, not the default pin: ``fa2-sm120`` for the RTX 50-series, ``fa2-sm80``
for the 30 and 40-series (the same patches). Wheels are
``cp310-abi3`` on torch's stable ABI (torch 2.12+, CUDA 13), for Linux and
Windows alike, and hold head dims 64, 96, 128 and 256 (96: PaddleOCR-VL's tower at 72; 256:
OvisOCR3's LM full attention). The wheel URLs in ``pyproject.toml`` must come from ``TAG``
(``tests/test_rocm_backend.py`` checks).
"""

TAG = "261229"
# A release named by date leaves the torch floor out of the wheel's file name: the stable-ABI
# build loads on every torch from this minor up.
TORCH_FLOOR = "2.12"
REPO = "sorryhyun/flash-attention-fp16"
