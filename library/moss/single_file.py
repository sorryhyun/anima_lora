"""Single-file MOSS-Image weights, as ComfyUI ships them, in the layout this line loads.

What differs from the Diffusers folders:

- DiT: a block's ``proj.q`` / ``k`` / ``v`` rows are one ``proj.qkv``, and a quantized
  file carries a ``comfy_attention.config`` per block.
- Text encoder: keys start with ``model.``, ``lm_head`` and ``mtp`` are extra, and the
  token embedding and vision tower may be quantized as well.
- VAE: ``flux2-vae_small.safetensors`` has the folder's keys; ``flux2-vae.safetensors``
  has the original (LDM) names and FLUX.2's wider decoder.

A quantized linear is ``weight`` + ``weight_scale`` + a ``comfy_quant`` JSON.
:func:`dequantize` turns it back into a float weight; the int8 forward copies of the DiT
are also read as they are (:func:`dit_int8_copies`), so the int8 base runs the file's own
rounding.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from library.int8.convrot import GROUP, QUANT_CONF, rotate
from library.moss.weights import DIT_PREFIXES

CONFIGS = Path(__file__).parent / "reference_configs"
QKV = ("q", "k", "v")
_ROWS = 16384  # per dequantize step: the token embedding has 248k


def reference_config(name: str) -> dict:
    """MOSS-Image-Base's ``config.json`` of ``text_encoder`` or ``vae``."""
    return json.loads((CONFIGS / f"{name}.json").read_text(encoding="utf-8"))


def quant_conf(tensor: torch.Tensor) -> dict:
    return json.loads(tensor.numpy().tobytes())


def dequantize(
    w: torch.Tensor, scale: torch.Tensor, conf: dict, dtype=torch.bfloat16
) -> torch.Tensor:
    """The float weight of one quantized linear, on the CPU; the math runs on the card
    when there is one."""
    fmt = conf.get("format")
    if fmt not in ("int8_tensorwise", "float8_e4m3fn"):
        raise SystemExit(f"weights quantized as {fmt} are not supported")
    group = 0
    if fmt == "int8_tensorwise" and conf.get("convrot"):
        group = conf.get("convrot_groupsize", GROUP)
    device = torch.device("cuda") if torch.cuda.is_available() else w.device
    out = torch.empty(w.shape, dtype=dtype)
    scale = scale.float().reshape(-1, 1)
    for i in range(0, w.shape[0], _ROWS):
        rows = w[i : i + _ROWS].to(device).float()
        rows *= (scale if scale.shape[0] == 1 else scale[i : i + _ROWS]).to(device)
        if group:
            rows = rotate(rows, group)
        out[i : i + _ROWS] = rows.to("cpu", dtype)
    return out


def dequantize_rest_(state: dict[str, torch.Tensor]) -> None:
    """Every quantized weight still in ``state`` to bf16, its side tensors dropped."""
    for key in [k for k in state if k.endswith(".comfy_quant")]:
        prefix = key.removesuffix("comfy_quant")
        conf, scale = quant_conf(state.pop(key)), state.pop(f"{prefix}weight_scale")
        state[f"{prefix}weight"] = dequantize(state[f"{prefix}weight"], scale, conf)


# ── DiT ──────────────────────────────────────────────────────────────────


def _strip(key: str) -> str:
    return next((key[len(p) :] for p in DIT_PREFIXES if key.startswith(p)), key)


def _parts(module: str) -> list[str]:
    """A DiT linear's names in the folder's layout: ``proj.qkv`` is three."""
    if module.endswith(".proj.qkv"):
        return [f"{module.removesuffix('qkv')}{p}" for p in QKV]
    return [module]


def load_dit_state(path: Path, dtype=torch.bfloat16) -> dict[str, torch.Tensor]:
    """The file as the Diffusers folder's state dict in ``dtype``, quantized linears
    dequantized."""
    state = {}
    with safe_open(str(path), framework="pt") as f:
        raw = {_strip(k): k for k in f.keys()}
        for key, name in raw.items():
            if key.endswith(
                (".comfy_quant", ".weight_scale", "comfy_attention.config")
            ):
                continue
            t, module = f.get_tensor(name), key.removesuffix(".weight")
            if conf := raw.get(f"{module}.comfy_quant"):
                scale = f.get_tensor(raw[f"{module}.weight_scale"])
                t = dequantize(t, scale, quant_conf(f.get_tensor(conf)), dtype)
            elif not t.is_floating_point() or t.element_size() < 2:
                raise SystemExit(f"{path}: {name} is {t.dtype} with no comfy_quant")
            elif key != "rope.bands":
                t = t.to(dtype)
            parts = _parts(module)
            if len(parts) == 1:
                state[key] = t
            else:  # cloned: the parts are converted and freed one by one
                for part, rows in zip(parts, t.chunk(3)):
                    state[f"{part}.weight"] = rows.clone()
    return state


def dit_int8_copies(path: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """``{module name: (int8 rows, fp32 (N, 1) scale)}`` of the block linears, when the
    file holds all of them in the int8 base's format (ConvRot, group 256); else empty."""
    copies = {}
    with safe_open(str(path), framework="pt") as f:
        raw = {_strip(k): k for k in f.keys()}
        modules = sorted(
            {
                k.removesuffix(".weight")
                for k in raw
                if re.fullmatch(r"layers\.\d+\.proj\.\w+\.weight", k)
            }
        )
        for module in modules:
            conf = raw.get(f"{module}.comfy_quant")
            if conf is None or quant_conf(f.get_tensor(conf)) != QUANT_CONF:
                return {}
            wq = f.get_tensor(raw[f"{module}.weight"])
            s = f.get_tensor(raw[f"{module}.weight_scale"]).float().reshape(-1, 1)
            s = s.expand(wq.shape[0], 1).contiguous()
            parts = _parts(module)
            for part, q, sq in zip(
                parts, wq.chunk(len(parts)), s.chunk(len(parts)), strict=True
            ):
                copies[part] = q, sq
    return copies


def load_dit(path: Path, dtype=torch.bfloat16, log=print):
    """``MOSSImageTransformer`` from one file, on the CPU."""
    from accelerate import init_empty_weights

    from library.moss.model import MOSSImageTransformer

    state = load_dit_state(path, dtype)
    depth = {int(k.split(".")[1]) for k in state if k.startswith("layers.")}
    if not depth or "shared_block_modulation.weight" not in state:
        raise SystemExit(f"{path} is not a MOSS-Image DiT")
    with init_empty_weights(include_buffers=False):
        tr = MOSSImageTransformer(num_layers=max(depth) + 1)
    missing, extra = tr.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in missing if k != "rope.bands"]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} weights missing, {missing[:3]} …")
    if extra:
        log(f"[dit] {path.name}: {len(extra)} tensors not used: {extra[:5]}")
    return tr.eval()


# ── text encoder ─────────────────────────────────────────────────────────


def load_te_state(path: Path) -> dict[str, torch.Tensor]:
    """The file's tensors under ``Qwen3_5Model``'s names, without the LM head and the
    multi-token-prediction block; quantized linears are left as they are."""
    return {
        k.removeprefix("model."): t
        for k, t in load_file(str(path)).items()
        if not k.startswith(("lm_head.", "mtp."))
    }


# ── VAE ──────────────────────────────────────────────────────────────────

_LDM_VAE = (
    (r"^encoder\.quant_conv\.", "quant_conv."),
    (r"^decoder\.post_quant_conv\.", "post_quant_conv."),
    (r"\.down\.(\d)\.block\.", r".down_blocks.\1.resnets."),
    (r"\.down\.(\d)\.downsample\.", r".down_blocks.\1.downsamplers.0."),
    (r"\.up\.(\d)\.block\.", lambda m: f".up_blocks.{3 - int(m[1])}.resnets."),
    (r"\.up\.(\d)\.upsample\.", lambda m: f".up_blocks.{3 - int(m[1])}.upsamplers.0."),
    (r"\.mid\.block_(\d)\.", lambda m: f".mid_block.resnets.{int(m[1]) - 1}."),
    (r"\.mid\.attn_1\.norm\.", ".mid_block.attentions.0.group_norm."),
    (r"\.mid\.attn_1\.([qkv])\.", r".mid_block.attentions.0.to_\1."),
    (r"\.mid\.attn_1\.proj_out\.", ".mid_block.attentions.0.to_out.0."),
    (r"\.nin_shortcut\.", ".conv_shortcut."),
    (r"coder\.norm_out\.", "coder.conv_norm_out."),
)


def vae_key(key: str) -> str:
    """A FLUX.2 VAE key in the original naming → ``AutoencoderKLFlux2``'s."""
    for pattern, new in _LDM_VAE:
        key = re.sub(pattern, new, key)
    return key


def load_vae_file(path: Path, dtype=torch.float32):
    """``AutoencoderKLFlux2`` from one file in either naming, the decoder's width read
    from its weights."""
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKLFlux2

    state = load_file(str(path))
    if any(k.startswith("encoder.down.") for k in state):
        state = {vae_key(k): t for k, t in state.items()}
        for k, t in state.items():  # attention as 1×1 convs
            if ".attentions.0.to_" in k and t.dim() == 4:
                state[k] = t[:, :, 0, 0]
    if "decoder.conv_in.weight" not in state or "bn.running_mean" not in state:
        raise SystemExit(f"{path} is not a FLUX.2 VAE")
    config = reference_config("vae")
    top = state["decoder.conv_in.weight"].shape[0]
    config["decoder_block_out_channels"] = [top // 4, top // 2, top, top]
    with init_empty_weights():
        vae = AutoencoderKLFlux2.from_config(config)
    state = {k: t.to(dtype) if t.is_floating_point() else t for k, t in state.items()}
    vae.load_state_dict(state, strict=True, assign=True)
    return vae.eval()
