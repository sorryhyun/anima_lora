"""gui.core.custom_kernels: the pinned versions come from pyproject's wheel URLs."""

from gui.core import custom_kernels as CK


def test_expected_versions_cover_our_wheels_on_each_platform():
    for tag in ("win_amd64", "linux_x86_64", "linux_aarch64"):
        for gpu, arch in ((12, "+sm120."), (8, "+sm80."), (7, None), (None, None)):
            v = CK.expected_versions(tag, gpu)
            assert "+anima" in v["comfy-kitchen"], v
            if arch is None or tag == "linux_aarch64":
                assert "flash-attn" not in v, v
            else:
                assert arch in v["flash-attn"], v
    assert CK.expected_versions(None) == {}


def test_kernel_current_needs_the_pinned_build():
    pinned = "0.2.43+anima.4"
    assert CK.Kernel("comfy-kitchen", pinned, pinned, True).current
    assert not CK.Kernel("comfy-kitchen", "0.2.43+anima.3", pinned, True).current
    assert not CK.Kernel("comfy-kitchen", "0.2.40", pinned, False).current


def test_recommended_stack_keeps_the_torch_minor():
    linux, win = "linux_x86_64", "win_amd64"
    assert CK.recommended_stack(linux, None, 12) == "2.14-sm120"
    assert CK.recommended_stack(linux, "2.15-sm120", 12) == "2.15-sm120"
    assert CK.recommended_stack(linux, "2.16-sm120-fp32div", 12) == "2.16-sm120"
    assert CK.recommended_stack(win, "2.15-sm120", 12) == "2.14-sm120"
    assert CK.recommended_stack(linux, None, 8) == "2.14-sm80"
    assert CK.recommended_stack(win, "2.14", 8) == "2.14-sm80"
    # other cards keep their stack, which carries our comfy-kitchen build too
    assert CK.recommended_stack(linux, None, 7) == "2.14"
    assert CK.recommended_stack(win, "2.13", None) == "2.13"
    assert CK.recommended_stack("linux_aarch64", None, 12) == "2.14"
    assert CK.recommended_stack(None, None, 12) is None
