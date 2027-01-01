"""MOSS-Image's side of the int8 base: its 252 target linears, the GPTQ file's forward
copies, and the conversions ``library.moss.train`` and ``library.moss.generate`` run
(``TrainRequest.int8``, ``GenerateRequest.int8``).

``train`` converts after the network's ``__init__``, so ``down_init weight_svd*`` still
reads bf16, and before ``apply_to``, whose patched forward captures
``module.__class__.forward``, and ``compile_blocks``. ``generate`` converts after the
network's ``__init__`` too (LoKr reads the bf16 weight's shape) and before ``apply_to``;
with no LoRA, right after the DiT loads.

Each block's ``proj.q`` / ``k`` / ``v`` become one GEMM, ``block.qkv``, with their rows
concatenated. They read the same ``y``, so the kernel rotates and quantizes it once. The
forward gives the same result as three calls. ``wq_t`` shares one scale per column of the
weight, and dY one per token, across the three. The three linears stay as
:class:`QKVPart`, which the adapters patch.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file

from library.env import resolve_under_home
from library.int8.linear import (
    base_fingerprint,
    close_stream,
    convert_,
    infer_fp16_,
    load_int8_file,
    proj_available,
    stream_compacted_,
    train_fp16_,
)

# QKVSave, install_qkv_save and qkv_save_on moved to library.int8.qkv_save; named here too
from library.int8.qkv_save import (  # noqa: F401
    QKVSave,
    install_qkv_save,
    prepare_training_compile,
    qkv_save_on,
)
from library.int8.stream import WqtStream
from library.moss.requests import CHANNEL_MEAN, GenerateRequest, TrainRequest
from library.moss.single_file import dit_int8_copies
from library.moss.weights import dit_path, file_id, on_base, require

ROUND_TO_NEAREST = "rtn"  # the requests' int8_file, and int8_base_id on a LoRA
QKV = ("q", "k", "v")
REST = ("o", "ffn_up_gate", "ffn_down")
_TARGET = re.compile(TrainRequest.TARGETS)
_BF16_PLAN = "--config configs/moss/lora_bf16.toml is the bf16 plan"


def moss_targets(tr) -> list:
    return [(n, m) for n, m in tr.named_modules() if _TARGET.fullmatch(n)]


def moss_keys(name: str) -> list[str]:
    """A converted module's weight key in the Diffusers checkpoint."""
    return [f"{name}.weight"]


def load_copies(int8_file: str) -> tuple[dict, dict]:
    """``({module name: (wq, s)}, metadata)`` from a ``scripts/moss/dit_gptq.py`` file,
    or from a whole int8 DiT as ComfyUI ships it, whose id is ``weights.file_id``."""
    path = resolve_under_home(int8_file)
    with safe_open(str(path), framework="pt") as f:
        made_here = "int8_modules" in (f.metadata() or {})
    if made_here:
        return load_int8_file(str(path), moss_keys)
    copies = dit_int8_copies(path)
    if not copies:
        raise SystemExit(f"int8 base: {path} holds no int8 ConvRot block linears")
    return copies, {"source": path.name, "int8_id": file_id(path)}


def check_base(meta: dict, by_name: dict) -> None:
    """Refuse a file made from another DiT; before any conversion. ``by_name``:
    module name → linear, holding at least the two ``base_fingerprint`` hashes."""
    ends = ("layers.0.proj.q", "layers.41.proj.ffn_down")
    if any(n not in by_name for n in ends):
        raise SystemExit("int8 base: the file's fingerprint linears are not targeted")
    if meta.get("base_fingerprint") != base_fingerprint(
        [(n, by_name[n]) for n in ends]
    ):
        raise SystemExit(f"int8 base: the file was made from {meta.get('source')}")


def _empty_weight(mod, dtype: torch.dtype = torch.bfloat16) -> None:
    mod.register_buffer(
        "weight",
        torch.empty(0, dtype=dtype, device=torch.device("cuda")),
        persistent=False,
    )


def convert_moss_(mod, mode: str, forward_copy=None) -> None:
    """``convert_`` on the card. Modes that drop the weight keep an empty bf16
    ``weight`` buffer: the block forward reads ``proj["q"].weight.dtype``."""
    mod.to(torch.device("cuda"))
    convert_(mod, mode, forward_copy)
    if mode != "fwd":
        _empty_weight(mod)


class QKVPart(nn.Linear):
    """``proj.q`` / ``k`` / ``v`` once ``block.qkv`` runs their rows: ``out`` is this
    linear's share of that output, for the adapters to add to."""

    def forward(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        return out


def fuse_qkv_(block, mode: str, copies: dict, name: str) -> None:
    """Build ``block.qkv`` in mode ``mode`` from the three linears of block ``name``,
    with their forward copies from ``copies`` when it has them."""
    parts = [block.proj[p] for p in QKV]
    forward_copy = None
    if copies:
        wq, s = zip(*(copies[f"{name}.proj.{p}"] for p in QKV))
        forward_copy = torch.cat(wq), torch.cat(s)
    weight = torch.cat([part.weight.detach() for part in parts])
    fused = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
    fused.weight = nn.Parameter(weight, requires_grad=False)
    convert_moss_(fused, mode, forward_copy)
    for part in parts:
        del part.weight
        _empty_weight(part)
        part.__class__ = QKVPart
    block.qkv = fused


def convert_blocks_(transformer, mode: str, copies: dict) -> None:
    """Every block's linears: ``block.qkv`` and the other three."""
    for i, block in enumerate(transformer.layers):
        fuse_qkv_(block, mode, copies, f"layers.{i}")
        for p in REST:
            convert_moss_(block.proj[p], mode, copies.get(f"layers.{i}.proj.{p}"))


def load_input_means(targets) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """``{module name: (mean, W · mean)}`` for :func:`blocks_fp16_`, from the calibrated
    input means. Reads the float weights on the card, so before :func:`convert_blocks_`."""
    means = load_file(str(resolve_under_home(CHANNEL_MEAN)))
    out = {}
    for name, m in targets:
        w = m.weight.detach().to("cuda", torch.float32)
        mean = means[name].to(w.device, torch.float32)
        out[name] = mean, w @ mean
    return out


def blocks_fp16_(transformer, means: dict) -> None:
    """The converted blocks (mode ``infer``) to fp16 in and out, and ``means``
    (:func:`load_input_means`, or empty) taken off the kernels' inputs."""
    # the dtype the block casts its stream to: the mean is taken off in fp32
    _fp16_(transformer, means, infer_fp16_, torch.float32 if means else torch.float16)


def train_blocks_fp16_(transformer, means: dict) -> None:
    """:func:`blocks_fp16_` for the training modes: the base a LoRA trains on is the one it
    is generated on. The blocks hand fp16 values on in fp32, so gradients arrive in fp32
    (``library.runtime.fp16_linear``)."""
    _fp16_(transformer, means, train_fp16_, torch.float32)
    for block in transformer.layers:
        block.train_fp16_()
        for part in QKV:  # for the adapters patched on it
            block.proj[part].fp16_values = True


def _fp16_(transformer, means: dict, convert, dtype: torch.dtype) -> None:
    for i, block in enumerate(transformer.layers):
        name = f"layers.{i}.proj"
        kernels = [(block.qkv, QKV)] + [(block.proj[p], (p,)) for p in REST]
        for mod, parts in kernels:
            mean = mean_out = None
            if means:
                mean = means[f"{name}.{parts[0]}"][0]  # q, k and v read one input
                mean_out = torch.cat([means[f"{name}.{p}"][1] for p in parts])
            convert(mod, mean, mean_out)
        for mod in (block.qkv, *block.proj.values()):
            _empty_weight(mod, dtype)


def stream_targets(transformer) -> WqtStream:
    """``wq_t`` to the host, block by block, in the block's forward order."""
    return stream_compacted_(
        [[b.qkv, *(b.proj[p] for p in REST)] for b in transformer.layers]
    )


def check_plan(req: TrainRequest) -> None:
    """The plans an int8 base cannot run; before anything loads."""
    if req.algo == "loha":
        raise SystemExit(
            f"int8 base: loha builds W + ΔW against the base weight; {_BF16_PLAN}"
        )


def forward_file(req: TrainRequest | GenerateRequest) -> str:
    """The file of the forward copies: ``int8_file``, else the single-file DiT itself
    when it is int8, else on Base the catalog's, fetched on first use; empty = round to
    nearest (SFT and fine-tunes have no file)."""
    if req.int8_file == ROUND_TO_NEAREST:
        return ""
    if req.int8_file:
        return req.int8_file
    dit = require(dit_path(req))
    if dit is not None and dit_int8_copies(dit):
        return str(dit)
    if not on_base(req):
        return ""
    from library import downloads

    asset = downloads.by_id()["moss_dit_int8"]
    target = asset.dest / downloads.MOSS_DIT_INT8_FILE
    if not target.is_file():
        print(f"int8 base: fetching {asset.repo} -> {asset.dest}", flush=True)
        downloads.fetch(asset)
    return str(target)


def _own_copies(req: TrainRequest | GenerateRequest, int8_file: str) -> bool:
    """Whether the copies are the loaded DiT's own, so there is no other DiT to check."""
    dit = dit_path(req)
    return dit is not None and resolve_under_home(int8_file).resolve() == dit.resolve()


@dataclass
class TrainBase:
    """A converted DiT: its LoRA stamps and, in mode ``stream``, the ``wq_t`` mover."""

    mode: str
    base_id: str
    stream: WqtStream | None = None
    block_dtype: str = "bf16"

    def metadata(self) -> dict[str, str]:
        meta = {"int8_base": self.mode, "int8_base_id": self.base_id}
        if self.block_dtype != "bf16":
            meta["block_dtype"] = self.block_dtype
        return meta

    def close(self) -> None:
        """The stream's counters, then its host buffers."""
        if self.stream is not None:
            close_stream()


def convert_for_training(transformer, req: TrainRequest) -> TrainBase:
    """Convert the 252 linears in mode ``req.int8``; ``stream`` is ``full`` with
    ``wq_t`` then moved to the host. Reads :func:`proj_available` and installs
    :class:`QKVSave` when :func:`qkv_save_on` and ``req.int8_save``."""
    copies, meta, base_id = {}, {}, ROUND_TO_NEAREST
    int8_file = forward_file(req)
    if int8_file:
        copies, meta = load_copies(int8_file)
        base_id = meta["int8_id"]
    targets = moss_targets(transformer)
    if copies and not _own_copies(req, int8_file):
        check_base(meta, dict(targets))
    fp16 = req.block_dtype == "fp16"
    # the means are Base's
    means = load_input_means(targets) if fp16 and on_base(req) else {}
    convert_blocks_(transformer, "full" if req.int8 == "stream" else req.int8, copies)
    stream = stream_targets(transformer) if req.int8 == "stream" else None
    if fp16:
        train_blocks_fp16_(transformer, means)
    torch.cuda.empty_cache()
    fused, save = prepare_training_compile(req.int8_save)
    print(
        f"int8 {req.int8}: converted {len(targets)} linears, forward copies "
        f"{base_id[:16] if copies else 'round to nearest'}; LoRA down read by the "
        f"quantizer {'on' if fused else 'off'}, q|k|v saved {'on' if save else 'off'}; "
        f"{req.block_dtype} in and out{', input means on' if means else ''}",
        flush=True,
    )
    return TrainBase(req.int8, base_id, stream, req.block_dtype)


def generate_base(req: GenerateRequest) -> Callable[[torch.nn.Module], None]:
    """The renders an int8 base cannot run, before anything loads; returns the
    conversion to mode ``infer`` (forward copy only, bf16 weight dropped)."""
    if req.blocks_to_swap:
        raise SystemExit(
            "int8 base: --blocks_to_swap 0 is required (generation on this base "
            "has run no swap)"
        )
    copies, meta, base_id = {}, {}, ROUND_TO_NEAREST
    int8_file = forward_file(req)
    if int8_file:
        copies, meta = load_copies(int8_file)
        base_id = meta["int8_id"]
    if req.lora:
        with safe_open(str(resolve_under_home(req.lora)), framework="pt") as f:
            lora_meta = f.metadata() or {}
        if lora_meta.get("algo") == "loha":
            raise SystemExit("int8 base: loha builds W + ΔW against the base weight")
        lora_id = lora_meta.get("int8_base_id", "")
        print(
            f"int8 infer: {req.lora} trained on "
            f"{lora_meta.get('int8_base', 'a bf16 base')} {lora_id[:16] or '-'}, "
            f"{'matches' if lora_id == base_id else 'differs from'} this base",
            flush=True,
        )

    def convert(transformer) -> None:
        targets = moss_targets(transformer)
        if copies and not _own_copies(req, int8_file):
            check_base(meta, dict(targets))
        centred = req.int8_centred
        means = load_input_means(targets) if centred else {}
        convert_blocks_(transformer, "infer", copies)
        if req.stream == "fp32":
            blocks_fp16_(transformer, means)
        proj_available()  # outside the block trace, as in convert_for_training
        torch.cuda.empty_cache()
        print(
            f"int8 infer: converted {len(targets)} linears, base {base_id[:16]}, "
            f"{'fp16' if req.stream == 'fp32' else 'bf16'} in and out"
            f"{', inputs centred on the calibrated means' if centred else ''}",
            flush=True,
        )

    return convert
