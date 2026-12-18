"""Offline GPTQ of a DiT's int8 ConvRot forward copies, shared by the Anima and MOSS
entry points (``scripts/toolkits/dit_gptq.py``, ``scripts/moss/dit_gptq.py``).

Per linear, the input statistics are gathered in the rotated basis (:class:`Acc`), the
rotated weight is rounded column by column onto its per-row grid (:func:`gptq`), and
the result is scored by its output error with bf16 inputs (:func:`out_err`, the weight
term) and with per-token int8 inputs (:func:`w8a8_err`, what the kernel computes).
:func:`write_file` writes the full DiT in ComfyUI's ``int8_tensorwise`` + ``convrot``
layout, which ``library.int8.linear.load_int8_file`` reads back.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from library.int8.convrot import INT8_MAX, QUANT_CONF, rotate


def act_qdq(x: torch.Tensor) -> torch.Tensor:
    """Per-row int8 round trip, ``comfy_kitchen``'s activation quantizer."""
    s = (x.abs().amax(-1, keepdim=True) / INT8_MAX).clamp(min=1e-30)
    return (x / s).round().clamp(-INT8_MAX - 1, INT8_MAX) * s


def w8a8_err(Q, Wr, Hq, G, Hr) -> float:
    """``‖X̃Qᵀ − X_r W_rᵀ‖² / ‖X_r W_rᵀ‖²`` from ``H̃ = X̃ᵀX̃``, ``G = X̃ᵀX_r``,
    ``H_r = X_rᵀX_r``."""
    ref = ((Wr @ Hr) * Wr).sum()
    return (((Q @ Hq) * Q).sum() - 2 * ((Q @ G) * Wr).sum() + ref).item() / ref.item()


def out_err(delta: torch.Tensor, H: torch.Tensor, W: torch.Tensor) -> float:
    """``tr(Δ H Δᵀ) / tr(W H Wᵀ)``: relative output energy of the error."""
    return ((delta @ H) * delta).sum().item() / ((W @ H) * W).sum().item()


def gptq(W: torch.Tensor, H: torch.Tensor, q, block: int, damp: float, act_order: bool):
    """``W`` (out, in) fp32 rounded column by column with ``q`` (a column → its
    dequantised rounding); returns the dequantised weight. Columns no calibration
    input reached keep plain rounding."""
    W, H = W.clone(), H.clone()
    n = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    perm = None
    if act_order:
        perm = torch.argsort(torch.diag(H), descending=True)
        W, H = W[:, perm], H[perm][:, perm]
    H.diagonal().add_(damp * H.diagonal().mean())
    Hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True
    )
    Q = torch.zeros_like(W)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        W1, Hi = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        Q1, E1 = torch.zeros_like(W1), torch.zeros_like(W1)
        for j in range(i2 - i1):
            qj = q(W1[:, j])
            e = (W1[:, j] - qj) / Hi[j, j]
            Q1[:, j], E1[:, j] = qj, e
            W1[:, j:] -= e[:, None] * Hi[j, j:][None, :]
        Q[:, i1:i2] = Q1
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    if perm is not None:
        Q = Q[:, torch.argsort(perm)]
    return Q


class Acc:
    """``H_r``, ``H̃`` and ``G`` of one linear's input, in the rotated basis; ``hook``
    is a forward pre-hook."""

    def __init__(self, k: int, device):
        self.Hr, self.Hq, self.G = (torch.zeros(k, k, device=device) for _ in range(3))
        self.tokens = 0

    def hook(self, _mod, inputs):
        with torch.autocast("cuda", enabled=False):
            xr = rotate(inputs[0].reshape(-1, inputs[0].shape[-1]).float())
            xq = act_qdq(xr)
            self.Hr.addmm_(xr.T, xr)
            self.Hq.addmm_(xq.T, xq)
            self.G.addmm_(xq.T, xr)
        self.tokens += xr.shape[0]


def chol_ridge(H: torch.Tensor, damp: float, tries: int = 6):
    """Cholesky of ``H + λI``, ``λ`` = ``damp`` of the mean diagonal, raised 10x per
    try until positive definite. Returns ``(L, damp used)``."""
    eye = torch.eye(H.shape[0], device=H.device)
    for k in range(tries):
        d = damp * 10**k
        L, info = torch.linalg.cholesky_ex(H + d * H.diagonal().mean() * eye)
        if not info:
            return L, d
    raise ValueError(f"H + λI not positive definite up to λ = {d} of the mean diagonal")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def write_file(
    srcs: list[Path],
    out: Path,
    copies: dict,
    meta: dict,
    name_keys: Callable[[str], list[str]],
) -> str:
    """Every source tensor (``srcs``: the checkpoint's shards), the converted linears
    replaced by their int8 copies; ``name_keys`` maps a module name to its weight keys
    (a fused module's rows are split evenly over them). Returns ``int8_id``."""
    conf = torch.tensor(list(json.dumps(QUANT_CONF).encode()), dtype=torch.uint8)
    replaced, digest = {}, hashlib.sha256()
    for name in sorted(copies):
        wq, s = copies[name]
        keys = name_keys(name)
        rows = wq.shape[0] // len(keys)
        for j, key in enumerate(keys):
            q = wq[j * rows : (j + 1) * rows].contiguous()
            sc = s[j * rows : (j + 1) * rows].contiguous()
            prefix = key.removesuffix("weight")
            replaced[key] = q
            replaced[f"{prefix}weight_scale"] = sc
            replaced[f"{prefix}comfy_quant"] = conf.clone()
            digest.update(key.encode())
            digest.update(q.numpy().tobytes())
            digest.update(sc.numpy().tobytes())
    src_keys, tensors = set(), {}
    for src in srcs:
        with safe_open(str(src), framework="pt") as f:
            keys = set(f.keys())
            src_keys |= keys
            tensors.update({k: f.get_tensor(k) for k in keys if k not in replaced})
    stray = [k for k in replaced if k.endswith(".weight") and k not in src_keys]
    if stray:
        raise ValueError(f"{len(stray)} converted keys not in {srcs}, e.g. {stray[0]}")
    tensors.update(replaced)
    int8_id = digest.hexdigest()
    meta = {
        **meta,
        "int8_id": int8_id,
        "int8_modules": json.dumps(sorted(copies)),
        "quantization": json.dumps(QUANT_CONF),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata=meta)
    return int8_id
