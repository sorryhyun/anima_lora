"""``library.env.research_root`` / ``resolve_under_research``: the optional private
checkout, found through ``$ANIMA_RESEARCH_ROOT`` or the ``project`` link."""

from __future__ import annotations

import pytest

from library.env import research_root, resolve_under_research


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMA_HOME", str(tmp_path / "anima_lora"))
    monkeypatch.delenv("ANIMA_RESEARCH_ROOT", raising=False)
    (tmp_path / "anima_lora").mkdir()
    (tmp_path / "anima_research").mkdir()
    return tmp_path


def test_missing_checkout_raises(home):
    with pytest.raises(FileNotFoundError):
        research_root()
    with pytest.raises(FileNotFoundError):
        resolve_under_research("cjk_rl/x.toml")
    # a dangling link is missing too
    (home / "anima_lora" / "project").symlink_to(home / "nowhere")
    with pytest.raises(FileNotFoundError):
        research_root()


def test_link_and_env(home, monkeypatch):
    link = home / "anima_lora" / "project"
    link.symlink_to(home / "anima_research")
    assert research_root() == link
    # both spellings resolve alike; absolute passes through
    assert resolve_under_research("cjk_rl/x.toml") == link / "cjk_rl/x.toml"
    assert resolve_under_research("project/cjk_rl/x.toml") == link / "cjk_rl/x.toml"
    assert resolve_under_research(home / "abs") == home / "abs"
    monkeypatch.setenv("ANIMA_RESEARCH_ROOT", str(home / "anima_research"))
    assert resolve_under_research("cjk_rl") == home / "anima_research" / "cjk_rl"
