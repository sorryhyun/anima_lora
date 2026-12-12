"""Release coordinates of the sm_120 FlashAttention build.

The build (sorryhyun/flash-attention-fp16: fp16-accumulate backward with an fp16
dQ accumulator, PV forward, ``flash_attn_f16in_func`` with QKᵀ in two fp16 accumulators
by its ``s_acc`` argument, which Anima's dispatch and MOSS's blocks set; from release
261205 on, named by date, the backward scales dO per 64 query rows; 261212 loads the next query
block's LSE, dP sum and dO scale ahead of dQ, which shortens the ``s_acc=1`` backward and lengthens
the ``s_acc=0`` one by up to 1.4%) ships sm_120 kernels only, so it is the
opt-in ``fa2-sm120`` dependency group, not the default pin. Wheels are
``cp310-abi3`` on torch's stable ABI (torch 2.12+, cu132). The Linux wheel holds
head dims 64, 96, 128 and 256 (96: PaddleOCR-VL's tower at 72; 256: OvisOCR3's LM full
attention); the Windows wheel (``s_acc`` too, one dO scale a head) holds head dims 64 and
128 only. The wheel URLs in ``pyproject.toml`` must come from ``TAG`` / ``WIN_TAG``
(``tests/test_rocm_backend.py`` checks).
"""

TAG = "261212"
# A release named by date leaves the torch floor out of the wheel's file name: the stable-ABI
# build loads on every torch from this minor up.
TORCH_FLOOR = "2.12"
WIN_TAG = "v2.8.3-sm120-hdim64-128-fp16acc-fwdpv-f16in-dq16-qkh-cu132-torch2.12plus"
REPO = "sorryhyun/flash-attention-fp16"
