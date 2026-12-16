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
