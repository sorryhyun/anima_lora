"""gui.core.custom_kernels: the pinned versions come from pyproject's wheel URLs."""

from gui.core import custom_kernels as CK


def test_expected_versions_cover_both_kernels_on_each_platform():
    for tag in ("win_amd64", "linux_x86_64"):
        v = CK.expected_versions(tag)
        assert "sm120" in v["flash-attn"], v
        assert "+anima" in v["comfy-kitchen"], v
    assert CK.expected_versions(None) == {}


def test_kernel_current_needs_the_pinned_build():
    pinned = "0.2.43+anima.3"
    assert CK.Kernel("comfy-kitchen", pinned, pinned, True).current
    assert not CK.Kernel("comfy-kitchen", "0.2.43+anima.2", pinned, True).current
    assert not CK.Kernel("comfy-kitchen", "0.2.40", pinned, False).current


def test_recommended_stack_keeps_the_torch_minor(monkeypatch):
    import scripts.update as U

    monkeypatch.setattr(U, "_libstdcxx_has", lambda _: True)
    assert CK.recommended_stack("linux_x86_64") == "2.14-sm120-fp32div"
    assert CK.recommended_stack("linux_x86_64", "2.15-sm120") == "2.15-sm120-fp32div"
    assert CK.recommended_stack("linux_x86_64", "2.16-sm120") == "2.16-sm120-fp32div"
    monkeypatch.setattr(U, "_libstdcxx_has", lambda _: False)
    assert CK.recommended_stack("linux_x86_64", "2.15-sm120-fp32div") == "2.15-sm120"
    assert CK.recommended_stack("win_amd64", "2.15-sm120") == "2.14-sm120-fp32div"
    assert CK.has_kitchen("2.15-sm120-fp32div") and not CK.has_kitchen("2.14-sm120")
