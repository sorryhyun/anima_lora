"""The parts of ``examples/`` that go wrong without an error: a job chain that runs on
past a failure, a network that is not the one ``make lora`` trains, a loss term that never
reaches the loss, dataset flags a TOML blueprint overrides."""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from library.anima.models import Anima
from library.env import anima_home


def _example(stem: str):
    path = anima_home() / "examples" / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"example_{stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_dit() -> Anima:
    torch.manual_seed(0)
    model = Anima(
        max_img_h=256,
        max_img_w=256,
        max_frames=4,
        in_channels=16,
        out_channels=16,
        patch_spatial=2,
        patch_temporal=1,
        concat_padding_mask=False,
        model_channels=64,
        num_blocks=2,
        num_heads=4,
        mlp_ratio=2.0,
        crossattn_emb_channels=64,
        use_adaln_lora=True,
        adaln_lora_dim=16,
        use_llm_adapter=False,
        attn_mode="torch",
    )
    for block in model.blocks:
        block.reset_parameters()
    for p in model.parameters():
        nn.init.normal_(p, std=0.05)
    return model.to(torch.bfloat16)


class _FakeClient:
    """Records submits; the job at ``fail_at`` ends in ``error``."""

    def __init__(self, fail_at: int | None = None):
        self.labels: list[str] = []
        self.fail_at = fail_at

    def submit_command(self, *, label, **_):
        self.labels.append(label)
        return {"job_id": str(len(self.labels) - 1)}

    def wait(self, job_id, **_):
        failed = int(job_id) == self.fail_at
        return {"id": job_id, "state": "error" if failed else "done", "error": "boom"}


def test_moss_chain_stops_at_a_failed_job():
    example = _example("12_moss_lora")
    reqs = [
        SimpleNamespace(SCRIPT=f"scripts/moss/{n}.py", to_argv=list)
        for n in ("cache", "train", "generate")
    ]
    failing = _FakeClient(fail_at=0)
    with pytest.raises(SystemExit, match="not submitted"):
        example.submit(reqs, failing)
    assert failing.labels == ["moss cache"]

    ok = _FakeClient()
    example.submit(reqs, ok)
    assert ok.labels == ["moss cache", "moss train", "moss generate"]


def test_built_network_gets_every_network_key_of_the_config(monkeypatch):
    import anima_lora.models
    import networks.lora_anima
    from networks import all_network_kwargs

    example = _example("02_config_and_train")
    merged = example.show_config("lora", "default")
    seen: dict = {}

    def create_network(*_args, **kwargs):
        seen.update(kwargs)
        return nn.Linear(1, 1)

    monkeypatch.setattr(networks.lora_anima, "create_network", create_network)
    monkeypatch.setattr(
        anima_lora.models, "load_anima_model", lambda **_: None, raising=False
    )
    example.build_network(merged)
    expected = {
        k: str(merged[k]) for k in all_network_kwargs() if merged.get(k) is not None
    }
    assert expected  # the shipped config sets some
    assert expected.items() <= seen.items()


def test_minimal_loop_trains_the_adapter_and_only_the_adapter():
    example = _example("14_minimal_train_loop")
    dit = _tiny_dit()
    network = example.attach_lora(dit, dim=4, alpha=4.0)
    network.to(dtype=torch.float32)
    dit.enable_gradient_checkpointing()
    dit.train()
    adapter = {id(p) for p in network.parameters()}
    base = {n: p.clone() for n, p in dit.named_parameters() if id(p) not in adapter}
    before = [p.clone() for p in network.parameters()]
    torch.manual_seed(1)
    batch = {
        "latents": torch.randn(1, 16, 8, 8),
        "crossattn_emb": torch.randn(1, 8, 64),
    }
    losses = example.train(
        dit, network, [batch], steps=3, lr=1e-2, device=torch.device("cpu")
    )
    assert len(losses) == 3
    assert all(torch.isfinite(torch.tensor(losses)))
    # Step 1 moves only lora_up (lora_down's gradient starts at zero); by step 3 all move.
    assert all(
        not torch.equal(a, b) for a, b in zip(before, network.parameters(), strict=True)
    )
    params = dict(dit.named_parameters())
    assert all(torch.equal(p, params[n]) for n, p in base.items())


def test_custom_loss_adapter_reaches_the_total_loss():
    from library.anima.trainer.cli import resolve_network_kwargs, setup_parser
    from library.training.losses import LOSS_REGISTRY, build_loss_composer
    from library.training.method_adapter import (
        ForwardArtifacts,
        SetupCtx,
        resolve_adapters,
    )
    from networks.lora_anima.factory import create_network

    example = _example("15_custom_loss_adapter")
    import sys

    sys.modules[example.__name__] = example  # its spec names the module by __name__
    try:
        argv = example.training_argv(
            argparse.Namespace(
                method="lora",
                preset="default",
                methods_subdir="methods",
                network_module=None,
                weight=0.5,
                network_args=["rank_dropout=0"],
            ),
            ["--max_train_epochs", "1"],
        )
        args = setup_parser().parse_args(argv)
        kwargs = resolve_network_kwargs(args)
        assert kwargs["rank_dropout"] == "0"  # the caller's own args survive
        network = create_network(1.0, 4, 4.0, None, [], _tiny_dit(), **kwargs)
        (adapter,) = resolve_adapters(args, network)
        adapter.on_network_built(SetupCtx(args, None, network, None, [], torch.float32))
        assert "adapter_terms" in build_loss_composer(args, network).active_losses

        latents, noise = torch.randn(2, 1, 16, 8, 8)
        pred = torch.zeros(1, 16, 1, 8, 8, requires_grad=True)

        def artifacts(is_train):
            return ForwardArtifacts(
                anima_call=None,
                noisy_model_input=None,
                timesteps=None,
                crossattn_emb=None,
                padding_mask=None,
                forward_kwargs={},
                model_pred=pred,
                noise=noise,
                latents=latents,
                is_train=is_train,
            )

        assert adapter.extra_forwards(None, artifacts(False)) is None
        aux = adapter.extra_forwards(None, artifacts(True))
        total = LOSS_REGISTRY["adapter_terms"](
            SimpleNamespace(is_train=True, model_pred=pred, aux=aux)
        )
        unweighted = example.spatial_gradient_loss(pred.squeeze(2), noise - latents)
        assert float(total.detach()) == pytest.approx(0.5 * float(unweighted.detach()))
        total.backward()
        assert pred.grad.abs().sum() > 0
    finally:
        del sys.modules[example.__name__]


def test_custom_loss_example_refuses_a_network_that_ignores_it():
    example = _example("15_custom_loss_adapter")
    opts = argparse.Namespace(
        method="easycontrol",
        preset="default",
        methods_subdir="easycontrol",
        network_module=None,
        weight=0.5,
        network_args=[],
    )
    with pytest.raises(SystemExit, match="networks.methods.easycontrol"):
        example.training_argv(opts, [])


def test_custom_loss_example_keeps_the_configs_network_args(monkeypatch):
    example = _example("15_custom_loss_adapter")
    merged = {"network_module": "networks.lora_anima", "network_args": ["a=1"]}
    monkeypatch.setattr(example, "load_method_preset", lambda *_, **__: merged)
    opts = argparse.Namespace(
        method="m",
        preset="default",
        methods_subdir="methods",
        network_module=None,
        weight=0.5,
        network_args=["b=2"],
    )
    argv = example.training_argv(opts, [])
    assert argv[argv.index("--network_args") + 1 :][:2] == ["a=1", "b=2"]


def test_daemon_example_renders_with_the_runs_own_checkpoint(monkeypatch, tmp_path):
    example = _example("13_daemon_jobs")
    monkeypatch.setattr(example, "job_dir", lambda _: tmp_path)
    paths = ["x/x-000008", "x", "x/x-raw", "x/x-ema0.05"]
    (tmp_path / "progress.jsonl").write_text(
        "\n".join(
            json.dumps({"ev": "ckpt", "path": f"out/{p}.safetensors"}) for p in paths
        )
    )
    assert example.final_checkpoint("1", "x") == "out/x.safetensors"
    with pytest.raises(SystemExit, match="without saving y"):
        example.final_checkpoint("1", "y")


@pytest.mark.parametrize("flag", ["train_data_dir", "reg_data_dir", "in_json"])
def test_overridden_dataset_flags_are_named_in_a_warning(flag, caplog):
    from library.anima.trainer.data import _warn_ignored_dataset_flags

    unset = dict(train_data_dir=None, reg_data_dir=None, in_json=None)
    with caplog.at_level(logging.WARNING, logger="library.anima.trainer.data"):
        _warn_ignored_dataset_flags(argparse.Namespace(**unset), "configs/base.toml")
        assert not caplog.records
        args = argparse.Namespace(**{**unset, flag: "/data"})
        _warn_ignored_dataset_flags(args, "configs/base.toml")
    assert [f"--{flag} ignored" in r.getMessage() for r in caplog.records] == [True]
