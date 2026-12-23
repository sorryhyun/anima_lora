"""Static-merge path (``load_safetensors_with_lora``) must apply comfy-layout
adaln LoRA keys — the layout every shipped ``train_adaln`` checkpoint carries.

Regression for 2026-09-02: the merge hook sees the DiT's runtime key names
(``adaln_up_{br}``, post ``_dit_rename_hook``) while the file carries
``adaln_modulation_{br}_2``; without the rename the adaln rows were silently
skipped (only a "not all LoRA keys are used" warning) on ``--lora_weight``.
"""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from library.anima import weights as anima_weights
from networks.lora_utils import load_safetensors_with_lora


def _merge(tmp_path, lora_sd):
    base = torch.randn(8, 4)
    save_file(
        {"net.blocks.0.adaln_modulation_mlp.2.weight": base},
        str(tmp_path / "dit.safetensors"),
    )
    hooks = anima_weights.WeightTransformHooks(
        rename_hook=anima_weights._dit_rename_hook,
        concat_hook=anima_weights._dit_concat_hook,
    )
    sd = load_safetensors_with_lora(
        model_files=str(tmp_path / "dit.safetensors"),
        lora_weights_list=[lora_sd],
        lora_multipliers=[1.0],
        calc_device=torch.device("cpu"),
        weight_transform_hooks=hooks,
    )
    return base, sd["blocks.0.adaln_up_mlp.weight"]


def _lora(prefix):
    down, up = torch.randn(2, 4), torch.randn(8, 2)
    return {
        f"{prefix}.lora_down.weight": down,
        f"{prefix}.lora_up.weight": up,
        f"{prefix}.alpha": torch.tensor(2.0),
    }, up @ down


@pytest.mark.core
def test_comfy_layout_adaln_keys_merge(tmp_path):
    lora_sd, delta = _lora("lora_unet_blocks_0_adaln_modulation_mlp_2")
    base, merged = _merge(tmp_path, lora_sd)
    torch.testing.assert_close(merged, base + delta)


def test_runtime_layout_adaln_keys_still_merge(tmp_path):
    lora_sd, delta = _lora("lora_unet_blocks_0_adaln_up_mlp")
    base, merged = _merge(tmp_path, lora_sd)
    torch.testing.assert_close(merged, base + delta)


def test_merge_rounds_once(tmp_path):
    """bf16 weight + bf16 factors: the sum is taken in fp32 and cast to the file's dtype."""
    lora_sd, _ = _lora("lora_unet_blocks_0_adaln_up_mlp")
    lora_sd = {k: v.to(torch.bfloat16) for k, v in lora_sd.items()}
    p = "lora_unet_blocks_0_adaln_up_mlp"
    down, up = (lora_sd[f"{p}.lora_{s}.weight"].float() for s in ("down", "up"))
    base = torch.randn(8, 4).to(torch.bfloat16)
    save_file(
        {"net.blocks.0.adaln_up_mlp.weight": base}, str(tmp_path / "dit.safetensors")
    )
    for dtype in (None, torch.float16):
        sd = load_safetensors_with_lora(
            model_files=str(tmp_path / "dit.safetensors"),
            lora_weights_list=[dict(lora_sd)],
            lora_multipliers=[1.0],
            calc_device=torch.device("cpu"),
            dit_weight_dtype=dtype,
            weight_transform_hooks=anima_weights.WeightTransformHooks(
                rename_hook=anima_weights._dit_rename_hook,
                concat_hook=anima_weights._dit_concat_hook,
            ),
        )
        merged = sd["blocks.0.adaln_up_mlp.weight"]
        assert merged.dtype == (dtype or torch.bfloat16)
        assert torch.equal(merged, (base.float() + up @ down).to(merged.dtype))


_BRANCHES = ("self_attn", "cross_attn", "mlp")


def _down_loras():
    """One LoRA per branch on ``adaln_modulation_{br}.1`` at unequal ranks."""
    sd, deltas = {}, []
    for i, br in enumerate(_BRANCHES):
        r = 2 + i
        down, up = torch.randn(r, 4), torch.randn(3, r)
        p = f"lora_unet_blocks_0_adaln_modulation_{br}_1"
        sd[f"{p}.lora_down.weight"], sd[f"{p}.lora_up.weight"] = down, up
        sd[f"{p}.alpha"] = torch.tensor(1.0)
        deltas.append(up @ down / r)
    return sd, torch.cat(deltas, dim=0)


def test_adaln_down_and_final_keys_merge(tmp_path):
    """A delta extract's ``adaln_modulation_{br}_1`` and ``final_layer_linear``
    LoRAs reach the fused ``adaln_fused_down.1`` and the final layer."""
    lora_sd, down_delta = _down_loras()
    final_sd, final_delta = _lora("lora_unet_final_layer_linear")
    lora_sd.update(final_sd)
    base = {
        f"net.blocks.0.adaln_modulation_{br}.1.weight": torch.randn(3, 4)
        for br in _BRANCHES
    }
    base["net.final_layer.linear.weight"] = torch.randn(8, 4)
    save_file(base, str(tmp_path / "dit.safetensors"))
    hooks = anima_weights.WeightTransformHooks(
        rename_hook=anima_weights._dit_rename_hook,
        concat_hook=anima_weights._dit_concat_hook,
    )
    sd = load_safetensors_with_lora(
        model_files=str(tmp_path / "dit.safetensors"),
        lora_weights_list=[lora_sd],
        lora_multipliers=[1.0],
        calc_device=torch.device("cpu"),
        weight_transform_hooks=hooks,
    )
    fused_base = torch.cat([base[k] for k in list(base)[:3]], dim=0)
    torch.testing.assert_close(
        sd["blocks.0.adaln_fused_down.1.weight"], fused_base + down_delta
    )
    torch.testing.assert_close(
        sd["final_layer.linear.weight"],
        base["net.final_layer.linear.weight"] + final_delta,
    )


def test_adaln_down_keys_refuse_for_network_load():
    """The network load path gets one ``adaln_fused_down_1`` LoRA with the same delta."""
    from networks.lora_anima.loading import _refuse_adaln_down_lora_keys

    lora_sd, down_delta = _down_loras()
    out = _refuse_adaln_down_lora_keys(lora_sd)
    p = "lora_unet_blocks_0_adaln_fused_down_1"
    assert {k.split(".")[0] for k in out} == {p}
    down, up = out[f"{p}.lora_down.weight"], out[f"{p}.lora_up.weight"]
    scale = float(out[f"{p}.alpha"]) / down.shape[0]
    torch.testing.assert_close(up @ down * scale, down_delta)


def test_fused_adaln_down_save_load_roundtrip():
    """A LoRA trained on ``adaln_fused_down_1`` ships per branch and loads back
    at its own rank, with the same delta."""
    from networks.lora_anima.loading import _refuse_adaln_down_lora_keys
    from networks.lora_utils import relayout_adaln_runtime_to_comfy

    p = "lora_unet_blocks_0_adaln_fused_down_1"
    down, up = torch.randn(4, 6), torch.randn(9, 4)
    sd = {
        f"{p}.lora_down.weight": down,
        f"{p}.lora_up.weight": up,
        f"{p}.alpha": torch.tensor(2.0),
    }
    shipped = relayout_adaln_runtime_to_comfy(sd)
    assert {k.split(".")[0] for k in shipped} == {
        f"lora_unet_blocks_0_adaln_modulation_{br}_1" for br in _BRANCHES
    }
    back = _refuse_adaln_down_lora_keys(dict(shipped))
    assert set(back) == set(sd)
    for k, v in sd.items():
        torch.testing.assert_close(back[k], v)
