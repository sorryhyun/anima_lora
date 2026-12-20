"""``--config`` TOML layering on the non-Anima lines' requests."""

import pytest

from library.moss.requests import CacheRequest, CaptionsRequest, TrainRequest


@pytest.mark.core
def test_shipped_moss_cache_config_is_the_defaults():
    assert CacheRequest.from_argv(["--config", "configs/moss/cache.toml"]) == (
        CacheRequest()
    )


def test_shipped_moss_captions_config_is_the_defaults():
    assert (
        CaptionsRequest.from_argv(["--config", "configs/moss/captions.toml"])
        == CaptionsRequest()
    )


@pytest.mark.core
def test_cli_wins_over_config(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text("epochs = 3\nlr = 1\ncompile = false\n")
    req = TrainRequest.from_argv(["--config", str(cfg), "--epochs", "5"])
    assert (req.epochs, req.lr, req.compile) == (5, 1.0, False)
    assert TrainRequest.from_argv(["--config", str(cfg), "--compile"]).compile


def test_configs_layer_in_order(tmp_path):
    a, b = tmp_path / "a.toml", tmp_path / "b.toml"
    a.write_text("epochs = 3\nlr = 1\n")
    b.write_text("epochs = 4\nrank = 8\n")
    req = TrainRequest.from_argv(["--config", str(a), "--config", str(b), "--lr", "2"])
    assert (req.epochs, req.lr, req.rank) == (4, 2.0, 8)


def test_selective_layers_over_selfdistill():
    req = TrainRequest.from_argv(
        [
            "--config",
            "configs/moss/selfdistill.toml",
            "--config",
            "configs/moss/lora_selective.toml",
        ]
    )
    assert (req.distill, req.up_init, req.sigma_mu, req.lr) == (
        "base",
        "grad",
        -2.0,
        1e-4,
    )


@pytest.mark.parametrize("body", ["rnak = 3\n", 'epochs = "3"\n', 'algo = "lorx"\n'])
def test_bad_config_raises(tmp_path, body):
    cfg = tmp_path / "c.toml"
    cfg.write_text(body)
    with pytest.raises(ValueError):
        TrainRequest.from_argv(["--config", str(cfg)])
