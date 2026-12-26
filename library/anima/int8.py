"""Anima's side of the int8 base (``library/int8/``): its convert targets, its checkpoint
keys, and the conversions the trainer and ``inference.py`` run.

Training (``--int8 fwd|full|stream``) converts after ``create_network``, so
``weight_svd`` / ``grad_svd`` init still read bf16, and before ``apply_to``, so the LoRA
modules capture the int8 forward as ``org_forward``, and ``compile_blocks``. ``stream``
is ``full`` with ``wq_t`` moved to pinned host memory (``library/int8/stream.py``). The
bespoke turbo loop converts at the same point through ``TurboDMDNetwork``'s
``before_apply``. Both then read ``proj_available()`` and install the q|k|v pass
(``library/int8/qkv_save.py``) ahead of the compile: a LoRA module on a converted linear
takes its down from the int8 quantizer's read of ``x`` when that is on
(``networks/lora_modules/base.py``). Generation (``--int8``)
converts in mode ``infer`` with the model on the GPU, before the adapters attach. LoRAs
then ride the P-GRAFT hook path, since a static merge would fold them into the bf16
weight the conversion drops: the base runs ``int8(x, W_q) + B·A·x``, the function the
trainer trained. On the fp32 stream and FA2 the converted linears then take and give fp16,
with a calibrated mean taken off their input (:func:`infer_blocks_fp16_`, ``--int8_mean``).

The forward copies are ``--int8_file``, else the DiT itself when it is an int8 checkpoint,
else ``<dit>_int8_gptq.safetensors`` beside the DiT, else round to nearest
(``--int8_file rtn`` forces that). An int8 checkpoint takes its float weights from
``dit_nonquant_path``, else the loader rebuilds them from the int8 copies; only ``wq_t`` and
``weight_svd`` / ``grad_svd`` init read them. User doc: ``docs/anima/optimizations/int8.md``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file

from library.anima.weights import (
    _SELF_ATTN_QKV_ORDER,
    _strip_net_prefix,
    is_int8_checkpoint,
)
from library.env import resolve_under_home
from library.int8 import linear as _linear
from library.int8.convrot import rotate
from library.int8.linear import (
    close_stream,
    convert_,
    infer_fp16_,
    stream_compacted_,
    train_fp16_,
)

logger = logging.getLogger(__name__)

ROUND_TO_NEAREST = "rtn"  # --int8_file, and ss_int8_base_id on a LoRA
# per-linear input means of the 28-block base, by LoRA name
CHANNEL_MEAN = "networks/calibration/channel_mean.safetensors"
# per block: self qkv/out, cross q/out, MLP 1/2. Cross kv (M = context length) and
# adaLN (M = batch) stay bf16: int8 measured slower there.
CONVERT_SUFFIXES = (
    "self_attn.qkv_proj",
    "self_attn.output_proj",
    "cross_attn.q_proj",
    "cross_attn.output_proj",
    "mlp.layer1",
    "mlp.layer2",
)
_DIT_BLOCK = re.compile(r"^blocks\.\d+\.")


def ckpt_keys(name: str) -> list[str]:
    """A converted module's weight keys in the checkpoint (``net.`` prefix, the fused
    ``qkv_proj`` split back into q / k / v)."""
    if name.endswith("self_attn.qkv_proj"):
        base = name.removesuffix("qkv_proj")
        return [f"net.{base}{p}.weight" for p in _SELF_ATTN_QKV_ORDER]
    return [f"net.{name}.weight"]


def load_int8_file(path: str, name_keys=ckpt_keys) -> tuple[dict, dict]:
    """``({module name: (wq, s)}, metadata)`` from a ``scripts/toolkits/dit_gptq.py``
    file (q / k / v rows concatenated into ``qkv_proj``)."""
    return _linear.load_int8_file(path, name_keys)


def dequantize_checkpoint_(sd: dict, path: str) -> None:
    """``sd``, loaded from the int8 checkpoint ``path``, to the float state dict: each
    converted linear's weight back from ``(wq, s)``, its side keys dropped."""
    for k in [k for k in sd if k.endswith((".weight_scale", ".comfy_quant"))]:
        del sd[k]
    for name, (wq, s) in load_int8_file(path)[0].items():
        key = f"{name}.weight"
        ref = sd[key]
        sd[key] = rotate(wq.to(ref.device).float() * s.to(ref.device)).to(ref.dtype)


def skip_target_key(key: str) -> bool:
    """A loader key (prefix stripped, q / k / v fused) an int8 load skips: a converted
    linear's weight or its quant side keys. Its forward copy is read by
    :func:`install_infer_copies_`."""
    if key.endswith((".weight_scale", ".comfy_quant")):
        return True
    name = key.removesuffix(".weight")
    return bool(_DIT_BLOCK.match(name)) and name.endswith(CONVERT_SUFFIXES)


def install_infer_copies_(dit: nn.Module, path: str, device) -> None:
    """Mode ``infer`` on a DiT loaded without its converted linears' weights (still
    meta): each takes its forward copy from the int8 checkpoint ``path``."""
    copies, _meta = load_int8_file(path)
    targets = convert_targets(dit)
    missing = [name for name, _ in targets if name not in copies]
    if missing:
        raise ValueError(f"{path} has no forward copy for {missing[0]}")
    for name, mod in targets:
        wq, s = copies.pop(name)
        _linear.attach_infer_(mod, wq.to(device), s.to(device))
    dit.int8_checkpoint = path
    dit.int8_infer_file = path


def _file_fingerprint(dit_path: str) -> str:
    """``base_fingerprint`` read off a float DiT file: two weights, no model."""
    from library.anima.weights import probe_dit_arch

    last = probe_dit_arch(dit_path)["num_blocks"] - 1
    with safe_open(dit_path, framework="pt", device="cpu") as f:
        keys = {_strip_net_prefix(k): k for k in f.keys()}
        qkv = torch.cat(
            [
                f.get_tensor(keys[f"blocks.0.self_attn.{p}.weight"])
                for p in _SELF_ATTN_QKV_ORDER
            ]
        )
        layer2 = f.get_tensor(keys[f"blocks.{last}.mlp.layer2.weight"])
    return _linear.fingerprint(
        [("blocks.0.self_attn.qkv_proj", qkv), (f"blocks.{last}.mlp.layer2", layer2)]
    )


def infer_load_file(int8_file: str | None, dit_path: str) -> str:
    """The int8 checkpoint an inference-only run loads directly (its converted linears
    never in a float dtype), or "" when there is none: the forward copies must come
    from a full int8 checkpoint that is the DiT itself or was made from it."""
    path = forward_file(int8_file, dit_path)
    if not path or not is_int8_checkpoint(path):
        return ""
    dit = str(resolve_under_home(dit_path))
    if Path(path).resolve() == Path(dit).resolve():
        return path
    with safe_open(path, framework="pt") as f:
        want = (f.metadata() or {}).get("base_fingerprint")
    try:
        have = _file_fingerprint(dit)
    except (KeyError, OSError, RuntimeError) as e:
        logger.info(f"int8 infer load: no fingerprint from {dit} ({e}); loading bf16")
        return ""
    if have != want:
        logger.warning(f"{path} was not made from {dit}; loading bf16 and converting")
        return ""
    return path


def convert_targets(dit: nn.Module) -> list[tuple[str, nn.Linear]]:
    """Every DiT block's large linears (not the llm_adapter's)."""
    return [
        (name, mod)
        for name, mod in dit.named_modules()
        if isinstance(mod, nn.Linear)
        and _DIT_BLOCK.match(name)
        and name.endswith(CONVERT_SUFFIXES)
    ]


def base_fingerprint(dit: nn.Module, targets=None) -> str:
    """``linear.base_fingerprint`` over ``targets``, by default the DiT's."""
    return _linear.base_fingerprint(targets or convert_targets(dit))


def convert_dit_(dit: nn.Module, mode: str, int8_file: str | None = None) -> list[str]:
    """Convert the DiT's large linears; returns the converted names. ``int8_file``
    supplies the forward copies, and must cover every target and match the loaded
    checkpoint's ``base_fingerprint``."""
    copies = {}
    if int8_file:
        copies, meta = load_int8_file(int8_file)
        if getattr(dit, "int8_checkpoint", None) != int8_file and meta.get(
            "base_fingerprint"
        ) != base_fingerprint(dit):
            raise ValueError(
                f"{int8_file} was made from {meta.get('source')}, not the loaded DiT"
            )
    names = []
    for name, mod in convert_targets(dit):
        if int8_file and name not in copies:
            raise ValueError(f"{int8_file} has no forward copy for {name}")
        convert_(mod, mode, copies.get(name))
        names.append(name)
    return names


def stream_blocks_(dit: nn.Module) -> None:
    """``full`` linears to ``stream``, block by block, in :data:`CONVERT_SUFFIXES` order."""
    stream_compacted_(
        [[b.get_submodule(s) for s in CONVERT_SUFFIXES] for b in dit.blocks]
    )


def forward_file(int8_file: str | None, dit_path: str) -> str:
    """The file of the forward copies: ``int8_file``, else the one beside the DiT, which
    on the catalog's DiT is fetched on first use; empty = round to nearest."""
    if int8_file == ROUND_TO_NEAREST:
        return ""
    if int8_file:
        return str(resolve_under_home(int8_file))
    if is_int8_checkpoint(dit_path):
        return str(resolve_under_home(dit_path))
    dit = Path(resolve_under_home(dit_path))
    beside = dit.with_name(f"{dit.stem}_int8_gptq.safetensors")
    if beside.is_file():
        return str(beside)
    from library import downloads

    asset = downloads.by_id()["anima_dit_int8"]
    if beside.resolve() != (asset.dest / downloads.ANIMA_DIT_INT8_FILE).resolve():
        return ""
    logger.info(f"int8 base: fetching {asset.repo} -> {asset.dest}")
    downloads.fetch(asset)
    return str(beside)


def _convert(dit: nn.Module, mode: str, int8_file: str | None, dit_path: str) -> str:
    """Convert and log; returns the id LoRAs are stamped with."""
    path = forward_file(int8_file, dit_path)
    if mode == "infer" and path and getattr(dit, "int8_infer_file", None) == path:
        names = [name for name, _ in convert_targets(dit)]  # loaded as int8
    else:
        names = convert_dit_(dit, "full" if mode == "stream" else mode, path or None)
    if not names:
        raise SystemExit("int8 base: no DiT linear was converted")
    if mode == "stream":
        stream_blocks_(dit)
    torch.cuda.empty_cache()
    base_id = ROUND_TO_NEAREST
    if path:
        with safe_open(path, framework="pt") as f:
            base_id = (f.metadata() or {})["int8_id"]
    logger.info(
        f"int8 {mode}: converted {len(names)} linears, forward copies "
        f"{path or 'round to nearest'}"
    )
    return base_id


def check_plan(args) -> None:
    """The training plans an int8 base cannot run; before anything loads."""
    if args.base_weights and forward_file(
        args.int8_file, args.pretrained_model_name_or_path
    ):
        raise SystemExit(
            "int8 base: --base_weights change the weights the forward copies were "
            f"calibrated on; pass --int8_file {ROUND_TO_NEAREST}"
        )


def convert_for_training(unet: nn.Module, network, args) -> None:
    """Convert in mode ``args.int8`` and set ``args.int8_base_id``, the LoRA's stamp."""
    from networks.lora_anima.network import LoRANetwork

    if not isinstance(network, LoRANetwork):
        raise SystemExit(
            f"int8 base: {type(network).__name__} is not a LoRANetwork; run --int8 off"
        )
    if args.int8 == "stream":  # block swap and grad_svd's sketch leave it on the host
        unet.to(torch.device("cuda"))
    args.int8_base_id = _convert(
        unet, args.int8, args.int8_file, args.pretrained_model_name_or_path
    )
    _prepare_compile()


def convert_for_turbo(
    model: nn.Module, mode: str, int8_file, dit_path: str, save_ops: bool = True
) -> str:
    """Convert the placed DiT; returns the id the student LoRA is stamped with. Under
    block swap the tail converts on the host; the next ``prepare`` settles its devices.
    ``save_ops``: ``qkv_save.prepare_training_compile``'s."""
    base_id = _convert(model, mode, int8_file, dit_path)
    _prepare_compile(save_ops)
    return base_id


def load_input_means(names: list[str]) -> dict[str, torch.Tensor]:
    """``{module name: mean input (K)}`` for the converted linears, or empty when the file
    lacks one of them (the 40-block DiT)."""
    means = load_file(str(resolve_under_home(CHANNEL_MEAN)))
    out = {}
    for name in names:  # q, k and v read one input
        key = name.replace("qkv_proj", "q_proj").replace(".", "_")
        if f"lora_unet_{key}" not in means:
            logger.warning(f"--int8_mean is off: no input mean for {name}")
            return {}
        out[name] = means[f"lora_unet_{key}"].float()
    return out


def _linears_fp16_(dit: nn.Module, centred: bool, swap_) -> bool:
    """``swap_(linear, μ, W μ)`` over the converted linears; returns whether they run
    centred. ``W`` is the int8 copy itself, so no float weight is read: the copies were
    fitted on ``x``, and an exact ``W μ`` gives the same error."""
    targets = convert_targets(dit)
    means = load_input_means([name for name, _ in targets]) if centred else {}
    for name, mod in targets:
        mean = mean_out = None
        if means:
            mean = means[name].to(mod.wq.device)
            mean_out = (mod.wq.float() * mod.s) @ rotate(mean[None])[0]
        swap_(mod, mean, mean_out)
    return bool(means)


def infer_blocks_fp16_(dit: nn.Module, centred: bool) -> None:
    """The blocks of a DiT converted in mode ``infer`` to fp16 in and out, FA2 following.
    ``centred``: each int8 kernel rounds ``x − μ`` and adds ``W μ``, for the calibrated
    input means."""
    from library.anima.stream import block_fp16_

    on = _linears_fp16_(dit, centred, infer_fp16_)
    block_fp16_(dit)
    logger.info(f"int8 infer: fp16 in and out, input means {'on' if on else 'off'}")


def train_blocks_fp16_(dit: nn.Module, centred: bool = True) -> None:
    """:func:`infer_blocks_fp16_` for the training modes: the base a LoRA trains on is the
    one generation runs. After ``stream_fp32_``, before the adapters attach."""
    from library.anima.stream import block_fp16_train_

    on = _linears_fp16_(dit, centred, train_fp16_)
    block_fp16_train_(dit)
    logger.info(f"int8 base: fp16 in and out, input means {'on' if on else 'off'}")


def _prepare_compile(save_ops: bool = True) -> None:
    """Training's flag reads and q|k|v pass, before ``compile_blocks``
    (``library.int8.qkv_save.prepare_training_compile``)."""
    from library.int8.qkv_save import prepare_training_compile

    fused, save = prepare_training_compile(save_ops)
    logger.info(
        f"int8 base: LoRA down read by the quantizer {'on' if fused else 'off'}, "
        f"q|k|v saved {'on' if save else 'off'}"
    )


def finish_training() -> None:
    """Peak VRAM, then the stream's counters and host buffers."""
    logger.info(
        f"int8 base: peak {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB "
        f"allocated, {torch.cuda.max_memory_reserved() / 1024**3:.2f} GB reserved"
    )
    close_stream()


def convert_for_inference(model: nn.Module, args) -> None:
    """Mode ``infer``, then each LoRA's stamps against this base, so a LoRA trained on
    another base is visible."""
    if getattr(args, "lora_cutoff_step", None) is not None:
        raise SystemExit("int8 base: --lora_cutoff_step is not supported")
    if getattr(args, "lora_sigma_range", None) is not None:
        raise SystemExit("int8 base: --lora_sigma_range is not supported")
    if getattr(args, "lora_timestep_mask", False):
        raise SystemExit("int8 base: --lora_timestep_mask is not supported")
    base_id = _convert(model, "infer", getattr(args, "int8_file", None), args.dit)
    for path in args.lora_weight or []:
        with safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
        mode = meta.get("ss_int8_base", "none (bf16 base)")
        lora_id = meta.get("ss_int8_base_id", "")
        match = "matches" if lora_id == base_id else "differs from"
        logger.info(
            f"int8 infer: {path} trained on int8 base {mode} {lora_id[:16] or '-'}, "
            f"{match} this base"
        )
