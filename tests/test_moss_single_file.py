"""ComfyUI's single-file MOSS weights: the DiT's merged ``qkv`` and int8 layout, the text
encoder's extra and quantized tensors, the VAE's LDM names, and the identity that keeps
caches, latents and LoRAs of different files apart. CPU only, on tiny models."""

from __future__ import annotations

import functools
import json
import re

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from library.int8.convrot import QUANT_CONF
from library.moss import int8, requests, single_file, weights
from library.moss.requests import (
    CacheRequest,
    GenerateRequest,
    TrainRequest,
    missing_weights,
)

CONF = torch.tensor(list(json.dumps(QUANT_CONF).encode()), dtype=torch.uint8)


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.setattr(weights, "load_dotenv", lambda: {})
    for name in (weights.DIT_ENV, weights.TE_ENV, weights.VAE_ENV):
        monkeypatch.delenv(name, raising=False)


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def quantized(key: str, w: torch.Tensor) -> dict[str, torch.Tensor]:
    """``w`` as ComfyUI stores an int8 ConvRot linear."""
    q, scale = int8.quantize_weight(w)
    prefix = key.removesuffix("weight")
    return {
        key: q,
        f"{prefix}weight_scale": scale,
        f"{prefix}comfy_quant": CONF.clone(),
    }


# ── DiT ──────────────────────────────────────────────────────────────────


@pytest.fixture
def tiny_dit(monkeypatch):
    from library.moss import model

    tiny = functools.partial(
        model.MOSSImageTransformer, dim=256, ffn_dim=512, num_heads=4, text_dim=64
    )
    monkeypatch.setattr(model, "MOSSImageTransformer", tiny)
    torch.manual_seed(0)
    return tiny(num_layers=2).to(torch.bfloat16)


def comfy_dit(tr, path, quant=False, prefix=""):
    """``tr`` saved the way ComfyUI's MOSS-Image files are laid out."""
    state = {k: v.contiguous() for k, v in tr.state_dict().items()}
    for i in range(len(tr.layers)):
        name = f"layers.{i}.proj"
        parts = [state.pop(f"{name}.{p}.weight") for p in "qkv"]
        state[f"{name}.qkv.weight"] = torch.cat(parts)
        if quant:
            for p in ("qkv", "o", "ffn_up_gate", "ffn_down"):
                key = f"{name}.{p}.weight"
                state |= quantized(key, state[key])
            state[f"layers.{i}.comfy_attention.config"] = CONF.clone()
    save_file({f"{prefix}{k}": v for k, v in state.items()}, str(path))
    return path


@pytest.mark.core
@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_bf16_dit_is_the_folders_state(tiny_dit, tmp_path, prefix):
    path = comfy_dit(tiny_dit, tmp_path / "dit.safetensors", prefix=prefix)
    got = single_file.load_dit(path).state_dict()
    want = tiny_dit.state_dict()
    assert got.keys() == want.keys()
    for k, v in want.items():
        assert torch.equal(got[k], v), k
        assert got[k].dtype == v.dtype, k
    assert single_file.dit_int8_copies(path) == {}


@pytest.mark.core
def test_int8_dit_loads_dequantized_and_keeps_its_own_copies(tiny_dit, tmp_path):
    path = comfy_dit(tiny_dit, tmp_path / "dit.safetensors", quant=True)
    got, want = single_file.load_dit(path).state_dict(), tiny_dit.state_dict()
    copies = single_file.dit_int8_copies(path)
    linears = {
        f"layers.{i}.proj.{p}"
        for i in (0, 1)
        for p in (*"qkvo", "ffn_up_gate", "ffn_down")
    }
    assert set(copies) == linears
    for k, v in want.items():
        name = k.removesuffix(".weight")
        if name not in linears:
            assert torch.equal(got[k], v), k
            continue
        assert got[k].dtype == torch.bfloat16 and rel(got[k], v) < 0.01, k
        # a part's rows are what quantizing it alone gives: the scale is per row
        q, scale = int8.quantize_weight(v)
        assert torch.equal(copies[name][0], q) and torch.equal(copies[name][1], scale)


def test_dit_reports_what_it_does_not_read(tiny_dit, tmp_path):
    path = comfy_dit(tiny_dit, tmp_path / "a.safetensors")
    with safe_open(str(path), "pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys()}
    logs = []
    save_file({**state, "moss_engrams.weight": torch.ones(2, 2)}, str(path))
    single_file.load_dit(path, log=logs.append)
    assert "moss_engrams.weight" in logs[0]
    del state["layers.1.proj.o.weight"]
    save_file(state, str(path))
    with pytest.raises(SystemExit, match="layers.1.proj.o.weight"):
        single_file.load_dit(path)


@pytest.mark.core
def test_forward_copies_of_a_single_file_dit(tiny_dit, tmp_path, monkeypatch):
    """An int8 file is its own forward file, a fine-tune rounds to nearest, and a bf16
    copy of Base takes the catalog's."""
    from library import downloads
    from library.int8.linear import base_fingerprint
    from library.moss.dit_int8 import base

    target = tmp_path / downloads.MOSS_DIT_INT8_FILE
    target.touch()
    monkeypatch.setattr(downloads, "default_moss_dir", lambda: tmp_path)
    quant = str(comfy_dit(tiny_dit, tmp_path / "int8.safetensors", quant=True))
    plain = str(comfy_dit(tiny_dit, tmp_path / "bf16.safetensors"))

    req = TrainRequest(dit=quant)
    assert base.forward_file(req) == quant and base._own_copies(req, quant)
    copies, meta = base.load_copies(quant)
    assert len(copies) == 12 and meta["int8_id"] == weights.file_id(
        tmp_path / "int8.safetensors"
    )
    assert base.forward_file(TrainRequest(dit=quant, int8_file="rtn")) == ""
    assert base.forward_file(TrainRequest(dit=plain)) == ""
    assert not GenerateRequest(dit=plain).int8_centred

    ends = [("layers.0.proj.q", tiny_dit.layers[0].proj["q"])]
    ends += [("layers.41.proj.ffn_down", tiny_dit.layers[1].proj["ffn_down"])]
    monkeypatch.setattr(weights, "BASE_FINGERPRINT", base_fingerprint(ends))
    with safe_open(plain, "pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys()}
    state["layers.41.proj.ffn_down.weight"] = state[
        "layers.1.proj.ffn_down.weight"
    ].clone()
    of_base = tmp_path / "base.safetensors"
    save_file(state, str(of_base))
    req = TrainRequest(dit=str(of_base))
    assert weights.on_base(req) and base.forward_file(req) == str(target)
    assert not base._own_copies(req, str(target))
    assert GenerateRequest(dit=str(of_base)).int8_centred


def test_base_fingerprint_is_the_shipped_files():
    from library import downloads

    path = downloads.default_moss_dir() / downloads.MOSS_DIT_INT8_FILE
    if not path.is_file():
        pytest.skip("no catalog int8 DiT here")
    header, _ = weights.read_header(path)
    assert header["__metadata__"]["base_fingerprint"] == weights.BASE_FINGERPRINT


# ── text encoder ─────────────────────────────────────────────────────────


@pytest.fixture
def tiny_te(monkeypatch):
    from transformers import AutoConfig, AutoModel

    config = single_file.reference_config("text_encoder")
    text, vision = config["text_config"], config["vision_config"]
    text |= {
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 4,
        "layer_types": text["layer_types"][:4],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 300,
    }
    vision |= {
        "depth": 1,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_heads": 4,
        "out_hidden_size": 256,
    }
    monkeypatch.setattr(
        single_file, "reference_config", lambda _n: json.loads(json.dumps(config))
    )
    torch.manual_seed(0)
    te = AutoModel.from_config(AutoConfig.for_model(**config), dtype=torch.bfloat16)
    return te.eval()


def comfy_te(te, path, quant=True):
    """ComfyUI's Qwen3.5 layout: ``model.`` keys, the LM head and MTP block, int8 on the
    embedding, the vision tower and the decoder but ``in_proj_a`` / ``in_proj_b``."""
    state = {}
    for k, v in te.state_dict().items():
        name = f"model.{k}"
        linear = re.search(
            r"(mlp\.\w+|self_attn\.\w_proj|_qkv|_z|out_proj|embed_tokens)\.weight$", k
        )
        in_vision = re.search(r"visual\.blocks\.\d+\.(attn|mlp)\.\w+\.weight$", k)
        if quant and v.dim() == 2 and (linear or in_vision):
            state |= quantized(name, v)
        else:
            state[name] = v.contiguous()
    state |= {"lm_head.weight": torch.ones(2, 2), "mtp.fc.weight": torch.ones(2, 2)}
    save_file(state, str(path))
    return path


@pytest.mark.core
@pytest.mark.parametrize("quant", [True, False])
def test_comfy_text_encoder_encodes_like_its_source(tiny_te, tmp_path, quant):
    from library.moss.fp8 import load_fp8_text_encoder

    path = comfy_te(tiny_te, tmp_path / "te.safetensors", quant)
    te = load_fp8_text_encoder(path, log=None, int8_act=False)
    kinds = {
        n.rsplit(".", 1)[1]: type(m).__name__
        for n, m in te.language_model.named_modules()
        if n.startswith("layers.0.")
    }
    assert kinds["up_proj"] == ("Int8ConvRotLinear" if quant else "Linear")
    assert kinds["in_proj_a"] == "Linear"
    assert te.language_model.embed_tokens.weight.dtype == torch.bfloat16
    got, want = te.visual.state_dict(), tiny_te.visual.state_dict()
    for k, v in want.items():  # biases start at zero: no relative error there
        assert (got[k].float() - v.float()).norm() <= 0.02 * v.float().norm(), k
    ids = torch.arange(1, 40)[None]
    with torch.no_grad():
        out = te(input_ids=ids, use_cache=False).last_hidden_state
        ref = tiny_te(input_ids=ids, use_cache=False).last_hidden_state
    assert rel(out, ref) < (0.1 if quant else 1e-6)


@pytest.mark.core
def test_te_file_decides_the_precision_and_is_found_again(
    tmp_path, monkeypatch, capsys
):
    from library.moss.cache import encoder_id

    def te(name, dtype, seed=0):
        torch.manual_seed(seed)
        key = "model.language_model.layers.0.mlp.up_proj.weight"
        save_file({key: (torch.randn(64, 64) * 50).to(dtype)}, str(tmp_path / name))
        return tmp_path / name

    a, b = te("a.safetensors", torch.int8), te("b.safetensors", torch.int8, seed=1)
    assert weights.te_source("bf16", str(a)).precision == "int8"
    bf16 = te("c.safetensors", torch.bfloat16)
    assert weights.te_source("int8", str(bf16)).precision == "bf16"
    assert weights.te_source("fp8").cache_key == "fp8"

    # same layout, other weights: another stamp; a renamed copy: the same one
    stamps = [encoder_id("int8"), encoder_id("int8", a), encoder_id("int8", b)]
    assert len({*stamps, encoder_id("bf16"), encoder_id("bf16", bf16)}) == 5
    meta = {"encoder": stamps[1], "encoder_file": str(a)}
    assert weights.te_of_stamp(meta) == ("int8", str(a))
    moved = a.rename(tmp_path / "moved.safetensors")
    monkeypatch.setenv(weights.TE_ENV, str(moved))
    assert weights.te_of_stamp(meta) == ("int8", str(moved))
    monkeypatch.setenv(weights.TE_ENV, str(b))
    assert weights.te_of_stamp(meta) == ("int8", weights.CATALOG)
    assert "warning" in capsys.readouterr().out

    # the env does not move a cache made with the catalog's files
    for precision in ("int8", "fp8", "bf16"):
        found = weights.te_of_stamp({"encoder": encoder_id(precision)})
        assert weights.te_source(*found) == weights.TESource(precision)
    assert weights.te_source("int8").path == b


# ── VAE ──────────────────────────────────────────────────────────────────


def ldm_key(key: str) -> str:
    """``AutoencoderKLFlux2``'s key in the original naming."""
    key = re.sub(r"^(post_quant_conv)", r"decoder.\1", key)
    key = re.sub(r"^(quant_conv)", r"encoder.\1", key)
    key = re.sub(r"down_blocks\.(\d)\.resnets", r"down.\1.block", key)
    key = re.sub(r"down_blocks\.(\d)\.downsamplers\.0", r"down.\1.downsample", key)
    key = re.sub(
        r"up_blocks\.(\d)\.resnets", lambda m: f"up.{3 - int(m[1])}.block", key
    )
    key = re.sub(
        r"up_blocks\.(\d)\.upsamplers\.0", lambda m: f"up.{3 - int(m[1])}.upsample", key
    )
    key = re.sub(
        r"mid_block\.resnets\.(\d)", lambda m: f"mid.block_{int(m[1]) + 1}", key
    )
    key = key.replace("mid_block.attentions.0.", "mid.attn_1.").replace(
        "conv_shortcut", "nin_shortcut"
    )
    key = key.replace("group_norm", "norm").replace("to_out.0", "proj_out")
    return re.sub(r"to_([qkv])", r"\1", key).replace("conv_norm_out", "norm_out")


@pytest.mark.core
@pytest.mark.parametrize("ldm", [False, True])
def test_vae_in_either_naming_with_a_wider_decoder(tmp_path, monkeypatch, ldm):
    from diffusers import AutoencoderKLFlux2

    config = single_file.reference_config("vae")
    config["block_out_channels"] = [32, 32, 32, 32]
    config["decoder_block_out_channels"] = [32, 64, 128, 128]
    monkeypatch.setattr(single_file, "reference_config", lambda _n: dict(config))
    torch.manual_seed(0)
    vae = AutoencoderKLFlux2.from_config(config).eval()
    state = {k: v.contiguous() for k, v in vae.state_dict().items()}
    if ldm:
        state = {
            ldm_key(k): v[:, :, None, None]
            if "attentions.0.to_" in k and v.dim() == 2
            else v
            for k, v in state.items()
        }
        assert "decoder.up.0.block.0.norm1.weight" in state
        assert "decoder.mid.attn_1.proj_out.weight" in state
    config["decoder_block_out_channels"] = [
        32,
        32,
        32,
        32,
    ]  # read from the file instead
    path = tmp_path / "vae.safetensors"
    save_file(state, str(path))
    got = single_file.load_vae_file(path)
    x = torch.randn(1, 32, 4, 4)
    with torch.no_grad():
        assert torch.equal(got.decode(x).sample, vae.decode(x).sample)
    assert single_file.load_vae_file(path, torch.float16).dtype == torch.float16


# ── requests ─────────────────────────────────────────────────────────────


@pytest.mark.core
def test_what_a_request_loads(tmp_path, monkeypatch):
    for name in ("dit", "te", "vae"):
        (tmp_path / name).touch()
    monkeypatch.setenv(weights.DIT_ENV, str(tmp_path / "dit"))
    monkeypatch.setenv(weights.VAE_ENV, str(tmp_path / "vae"))
    empty = str(tmp_path / "models")
    assert weights.dit_path(TrainRequest()) == tmp_path / "dit"
    # the env names a Base DiT; the flag wins on either variant
    assert weights.dit_path(TrainRequest(model="sft")) is None
    assert weights.dit_path(TrainRequest(model="sft", dit="/x")).name == "x"
    assert missing_weights(GenerateRequest(model_dir=empty)) is None
    sft = missing_weights(GenerateRequest(model_dir=empty, model="sft"))
    assert sft == requests.variant_dir(empty, "sft") / "transformer" / "config.json"
    assert missing_weights(CacheRequest(te_file="/nope")).name == "nope"
    monkeypatch.delenv(weights.VAE_ENV)
    assert missing_weights(CacheRequest(model_dir=empty)).parent.name == "vae"
    assert missing_weights(CacheRequest(model_dir=empty, skip_latents=True)) is None
    # a training run decodes its samples only
    assert missing_weights(TrainRequest(model_dir=empty)) is None
    sampled = TrainRequest(model_dir=empty, sample_every_epochs=1)
    assert missing_weights(sampled).parent.name == "vae"


def test_every_help_formats(capsys):
    """argparse expands ``%`` in a help string, so a bare one breaks ``--help``."""
    for cls in (CacheRequest, GenerateRequest, TrainRequest):
        with pytest.raises(SystemExit) as done:
            cls.from_argv(["--help"])
        assert done.value.code == 0 and "--vae " in capsys.readouterr().out


def test_a_saved_latent_is_redone_for_another_file(tiny_dit, tmp_path):
    from library.moss.generation.jobs import build_jobs, fingerprint

    def of(req):
        return fingerprint(req, build_jobs(req)[0])

    a = comfy_dit(tiny_dit, tmp_path / "a.safetensors")
    plain, with_a = (
        of(GenerateRequest(prompt="x", prompt_format="text")),
        of(GenerateRequest(prompt="x", prompt_format="text", dit=str(a))),
    )
    assert "dit_file" not in plain and "te_file" not in plain
    assert with_a["dit_file"] == weights.file_id(a)
