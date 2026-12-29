import subprocess
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import pytest

from library.runtime import fa2
from library.runtime.backend import resolve_attention_mode
from scripts import update

ROOT = Path(__file__).resolve().parents[1]


def _torch(hip):
    return SimpleNamespace(version=SimpleNamespace(hip=hip))


def test_rocm_flash_falls_back_to_torch_sdpa():
    assert resolve_attention_mode("flash", _torch("7.14.0")) == "torch"


def test_cuda_keeps_flash():
    assert resolve_attention_mode("flash", _torch(None)) == "flash"


def test_moss_sdpa_fp16_values_cast_rocm_only(monkeypatch):
    """MOSS _FP16_VALUES SDPA cast runs on ROCm (AOTriton's fp32 kernel is far slower)
    while leaving NVIDIA untouched."""
    import torch
    from library.moss import model as moss_model

    seen_dtypes = []

    def fake_sdpa(q, k, v, attn_mask=None):
        seen_dtypes.append((q.dtype, k.dtype, v.dtype))
        return v

    monkeypatch.setattr(moss_model, "_sdpa", fake_sdpa)
    monkeypatch.setattr(moss_model, "flash_attn_func", None)
    monkeypatch.setattr(moss_model, "_FP16_VALUES", True)
    monkeypatch.setattr(moss_model, "rotate", lambda x, rope: x)

    class _FakeTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    q = torch.randn(1, 8, 16, dtype=torch.float32).as_subclass(_FakeTensor)
    k = torch.randn(1, 8, 16, dtype=torch.float32).as_subclass(_FakeTensor)
    v = torch.randn(1, 8, 16, dtype=torch.float32).as_subclass(_FakeTensor)

    # ROCm: casts fp32 _FP16_VALUES Q/K/V to bf16 for SDPA and returns fp32
    seen_dtypes.clear()
    monkeypatch.setattr(moss_model, "is_rocm", lambda _: True)
    out_rocm = moss_model._attention(q, k, v, None, heads=2)
    assert seen_dtypes == [(torch.bfloat16, torch.bfloat16, torch.bfloat16)]
    assert out_rocm.dtype == torch.float32

    # NVIDIA: untouched (keeps fp32 when flash is absent)
    seen_dtypes.clear()
    monkeypatch.setattr(moss_model, "is_rocm", lambda _: False)
    out_cuda = moss_model._attention(q, k, v, None, heads=2)
    assert seen_dtypes == [(torch.float32, torch.float32, torch.float32)]
    assert out_cuda.dtype == torch.float32


def test_update_reuses_saved_rocm_backend(monkeypatch, tmp_path):
    (tmp_path / ".anima_backend").write_text("rocm\n", encoding="ascii")
    monkeypatch.setattr(update, "ROOT", tmp_path)
    monkeypatch.setattr(update.sys, "platform", "win32")
    monkeypatch.delenv("ANIMA_BACKEND", raising=False)

    command, chosen = update._uv_sync_command()
    assert command == [
        "uv",
        "sync",
        "--no-group",
        "cuda-windows",
        "--group",
        "rocm-windows",
    ]
    assert chosen == "rocm"


@pytest.mark.core
def test_update_hardware_beats_poisoned_venv(monkeypatch, tmp_path):
    """An NVIDIA box whose venv got the ROCm torch (GH #92) must pick cuda."""
    venv = tmp_path / ".venv" / "Scripts"
    venv.mkdir(parents=True)
    (venv / "python.exe").write_text("", encoding="ascii")
    monkeypatch.setattr(update, "ROOT", tmp_path)
    monkeypatch.setattr(update.sys, "platform", "win32")
    monkeypatch.delenv("ANIMA_BACKEND", raising=False)
    monkeypatch.setattr(update, "_detect_windows_gpu_vendor", lambda: "nvidia")

    def poisoned_probe(*a, **k):
        raise AssertionError("venv probe must not run when hardware is known")

    monkeypatch.setattr(update.subprocess, "run", poisoned_probe)
    assert update._selected_windows_backend() == "cuda"


def test_update_amd_hardware_selects_rocm(monkeypatch, tmp_path):
    monkeypatch.setattr(update, "ROOT", tmp_path)
    monkeypatch.setattr(update.sys, "platform", "win32")
    monkeypatch.delenv("ANIMA_BACKEND", raising=False)
    monkeypatch.setattr(update, "_detect_windows_gpu_vendor", lambda: "amd")

    assert update._selected_windows_backend() == "rocm"


def test_update_sync_persists_backend_marker(monkeypatch, tmp_path):
    monkeypatch.setattr(update, "ROOT", tmp_path)
    monkeypatch.setattr(update.sys, "platform", "win32")
    monkeypatch.delenv("ANIMA_BACKEND", raising=False)
    monkeypatch.delenv("ANIMA_TORCH", raising=False)
    monkeypatch.setattr(update, "_detect_windows_gpu_vendor", lambda: "nvidia")

    command, chosen = update._uv_sync_command()
    assert command == ["uv", "sync"]
    assert chosen == "cuda"
    assert (tmp_path / ".anima_backend").read_text(encoding="ascii").strip() == "cuda"


def test_update_torch_choice_is_saved_and_reused(monkeypatch, tmp_path):
    monkeypatch.setattr(update, "ROOT", tmp_path)
    monkeypatch.setattr(update.sys, "platform", "linux")
    monkeypatch.setenv("ANIMA_TORCH", "2.13")

    opt_in = ["uv", "sync", "--no-default-groups", "--group", "torch-213"]
    assert update._uv_sync_command() == (opt_in, None)
    assert (tmp_path / ".anima_torch").read_text(encoding="ascii").strip() == "2.13"

    monkeypatch.delenv("ANIMA_TORCH")
    monkeypatch.setattr(update.sys, "platform", "win32")
    monkeypatch.setenv("ANIMA_BACKEND", "cuda")
    assert update._uv_sync_command() == (opt_in, "cuda")


def test_update_torch_choice_ignored_on_rocm(monkeypatch, tmp_path):
    (tmp_path / ".anima_torch").write_text("2.12\n", encoding="ascii")
    monkeypatch.setattr(update, "ROOT", tmp_path)
    monkeypatch.setattr(update.sys, "platform", "win32")
    monkeypatch.setenv("ANIMA_BACKEND", "rocm")
    monkeypatch.delenv("ANIMA_TORCH", raising=False)

    command, _ = update._uv_sync_command()
    assert command == [
        "uv",
        "sync",
        "--no-group",
        "cuda-windows",
        "--group",
        "rocm-windows",
    ]


# The rows `uv export` writes for platforms outside required-environments
# (macOS, Linux on other machines), which take PyPI's torch.
_OFF_LOCK = (
    "== 'darwin'",
    "platform_machine != 'aarch64' and platform_machine != 'x86_64'",
)


def _pins(lines, package):
    """Versions of ``package`` on the locked platforms, from ``pkg==X`` rows and
    ``pkg @ <wheel URL>`` rows alike."""
    pins = []
    for line in lines:
        head, _, marker = line.partition(" ; ")
        if any(m in marker for m in _OFF_LOCK):
            continue
        if head.startswith(f"{package}=="):
            pins.append(head.split("==", 1)[1].strip())
        elif head.startswith(f"{package} @ "):
            wheel = unquote(head.rsplit("/", 1)[1])
            pins.append(wheel.split("-", 2)[1])
    return pins


@pytest.mark.core
def test_flagless_sync_resolves_cuda_torch_on_windows():
    """GH #92 lock-level guard: the default (no-flag) resolution must give every
    platform except macOS the +cu132 torch — v1.16.1's lock resolved flagless
    win32 syncs to the ROCm torch, silently demoting NVIDIA users to CPU."""
    result = subprocess.run(
        ["uv", "export", "--frozen", "--no-hashes", "--no-emit-project"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    lines = result.stdout.splitlines()
    torch_pins = _pins(lines, "torch")
    assert torch_pins and set(torch_pins) == {"2.14.1+cu132"}, torch_pins
    vision_pins = _pins(lines, "torchvision")
    assert vision_pins and set(vision_pins) == {"0.29.1+cu132"}, vision_pins
    assert "+rocm" not in result.stdout
    assert "rocm-sdk" not in result.stdout
    flash_win = [
        line
        for line in result.stdout.splitlines()
        if line.startswith("flash-attn") and "win_amd64" in line
    ]
    assert flash_win, "the default export must ship the Windows flash-attn wheel"


def _export(*args):
    return subprocess.run(
        ["uv", "export", "--frozen", "--no-hashes", "--no-emit-project", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()


def _flash_wheels(lines):
    """Map each flash-attn wheel's platform tag to its torch minor."""
    wheels = {}
    for line in lines:
        if line.startswith("flash-attn"):
            name = line.split(" ; ")[0].rsplit("/", 1)[1]
            if "torch" in name:
                torch_minor = name.split("torch", 1)[1].split("-", 1)[0]
            else:  # the sm_120 build's releases named by date
                assert f"/{fa2.REPO}/releases/download/{fa2.TAG}/" in line, line
                torch_minor = f"{fa2.TORCH_FLOOR}plus"
            wheels[name.rsplit("-", 1)[1].removesuffix(".whl")] = torch_minor
    return wheels


ALL_PLATFORMS = {"linux_x86_64", "linux_aarch64", "win_amd64"}


@pytest.mark.parametrize(
    "args, torch_pin, vision_pin, minor, triton, platforms",
    [
        ((), "2.14.1+cu132", "0.29.1+cu132", "2.14", "3.8.", ALL_PLATFORMS),
        (
            ("--no-default-groups", "--group", "torch-213"),
            "2.13.0+cu132",
            "0.28.0+cu132",
            "2.13",
            "3.7.",
            ALL_PLATFORMS,
        ),
        (
            ("--no-default-groups", "--group", "torch-212"),
            "2.12.0+cu132",
            "0.27.0+cu132",
            "2.12",
            "3.7.",
            ALL_PLATFORMS,
        ),
        (
            ("--no-default-groups", "--group", "fa2-sm120"),
            "2.14.1+cu132",
            "0.29.1+cu132",
            "2.14",
            "3.8.",
            ALL_PLATFORMS,
        ),
        (
            ("--no-default-groups", "--group", "fa2-sm80"),
            "2.14.1+cu132",
            "0.29.1+cu132",
            "2.14",
            "3.8.",
            ALL_PLATFORMS,
        ),
        (
            ("--no-default-groups", "--group", "fa2-sm120-215"),
            "2.15.0+cu134",
            "0.29.2+cu134",
            "2.15",
            "3.9.",
            {"linux_x86_64"},
        ),
    ],
)
def test_torch_stacks_pair_flash_attn_and_triton(
    args, torch_pin, vision_pin, minor, triton, platforms
):
    """Every selectable stack ships torch, flash-attn and triton of one minor on
    all three locked platforms; triton comes from PyPI (the AMD index carries
    local `+rocm` builds that also match torch's `triton==X` pin)."""
    lines = _export(*args)
    if "win_amd64" not in platforms:
        # A Linux-only stack (torch 2.15): update.py never syncs it on Windows, and the
        # rows for neither Linux nor Windows are PyPI's.
        other = ("== 'win32'", "sys_platform != 'linux' and sys_platform != 'win32'")
        lines = [line for line in lines if not any(m in line for m in other)]
    torch_pins = _pins(lines, "torch")
    assert torch_pins and set(torch_pins) == {torch_pin}, torch_pins
    vision_pins = _pins(lines, "torchvision")
    assert vision_pins and set(vision_pins) == {vision_pin}, vision_pins
    wheels = _flash_wheels(lines)
    assert set(wheels) == platforms, wheels
    # A stable-ABI wheel ("2.12plus") loads on every torch from that minor up.
    assert all(
        v == minor
        or (
            v.endswith("plus")
            and tuple(map(int, v[:-4].split("."))) <= tuple(map(int, minor.split(".")))
        )
        for v in wheels.values()
    ), wheels
    tritons = [line for line in lines if line.startswith("triton==")]
    assert tritons and all(
        line.startswith(f"triton=={triton}") and "+" not in line.split(" ; ")[0]
        for line in tritons
    ), tritons
    if "win_amd64" in platforms:
        assert any(line.startswith(f"triton-windows=={triton}") for line in lines)


@pytest.mark.parametrize("arch", ["sm120", "sm80"])
def test_fa2_groups_install_the_release_build(arch):
    """The group's Linux x86_64 and Windows wheels are the release library/runtime/fa2.py
    names (TAG); aarch64 has no such build and keeps the stock wheel. The default stack
    stays stock."""
    rows = [
        line
        for line in _export("--no-default-groups", "--group", f"fa2-{arch}")
        if line.startswith("flash-attn")
    ]
    ours = [r for r in rows if f"/{fa2.REPO}/releases/download/{fa2.TAG}/" in r]
    assert len(rows) == 3, rows
    assert len(ours) == 2 and all(f"+{arch}." in r for r in ours), rows
    assert all(
        sum(tag in r for r in ours) == 1 for tag in ("linux_x86_64", "win_amd64")
    )
    assert all(fa2.REPO not in line for line in rows if "linux_aarch64" in line), rows
    assert not any(fa2.REPO in line for line in _export()), "default stack is stock"


def test_update_keeps_the_fa2_sm120_stack(monkeypatch, tmp_path):
    monkeypatch.setattr(update, "ROOT", tmp_path)
    monkeypatch.setattr(update.sys, "platform", "linux")
    monkeypatch.setenv("ANIMA_TORCH", "2.14-sm120")
    opt_in = ["uv", "sync", "--no-default-groups", "--group", "fa2-sm120"]
    assert update._uv_sync_command() == (opt_in, None)
    monkeypatch.delenv("ANIMA_TORCH")
    assert update._uv_sync_command() == (opt_in, None)


def test_rocm_group_resolves_pytorch_214_rocm102():
    """Select stable ROCm 10.2 with PyTorch 2.14, Windows SDK and no CUDA Flash wheel."""
    result = subprocess.run(
        [
            "uv",
            "export",
            "--frozen",
            "--no-hashes",
            "--no-emit-project",
            "--no-group",
            "cuda-windows",
            "--group",
            "rocm-windows",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    lines = result.stdout.splitlines()
    torch_lines = [line for line in lines if line.startswith("torch==")]
    torchvision_lines = [line for line in lines if line.startswith("torchvision==")]

    assert any("torch==2.14.0+rocm10.2.0" in line for line in torch_lines), torch_lines
    assert any(
        "torchvision==0.29.0+rocm10.2.0" in line for line in torchvision_lines
    ), torchvision_lines
    assert not any("+rocm10.1.0" in line for line in torch_lines), torch_lines
    assert not any("+rocm7.14.0" in line for line in torch_lines), torch_lines
    assert any("amd-torch-device-gfx1200" in line for line in lines)
    assert any("amd-torch-device-gfx1201" in line for line in lines)
    assert any(line.startswith("rocm-sdk-devel==10.2.0") for line in lines)
    assert any(line.startswith("triton-windows==3.8.") for line in lines)
    assert not any(
        line.startswith("flash-attn") and "win_amd64" in line for line in lines
    )


def _fake_linux_host(monkeypatch, tmp_path, *, major):
    monkeypatch.setattr(update, "ROOT", tmp_path)
    monkeypatch.setattr(update.sys, "platform", "linux")
    monkeypatch.setattr(update.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(update, "_gpu_compute_major", lambda: major)
    monkeypatch.delenv("ANIMA_TORCH", raising=False)


@pytest.mark.parametrize(
    ("major", "stack", "group"),
    [
        (12, "2.14-sm120", "fa2-sm120"),
        (8, "2.14-sm80", "fa2-sm80"),
        (7, "2.14", None),
        (None, "2.14", None),
    ],
)
def test_sync_detects_the_torch_stack(monkeypatch, tmp_path, major, stack, group):
    _fake_linux_host(monkeypatch, tmp_path, major=major)
    command, _ = update._uv_sync_command(detect=True)
    expected = ["uv", "sync"] + (
        ["--no-default-groups", "--group", group] if group else []
    )
    assert command == expected
    assert (tmp_path / ".anima_torch").read_text(encoding="ascii").strip() == stack


@pytest.mark.parametrize(
    ("major", "stack", "group"),
    [
        (12, "2.14-sm120", "fa2-sm120"),
        (8, "2.14-sm80", "fa2-sm80"),
        (None, "2.14", None),
    ],
)
def test_sync_detects_the_torch_stack_on_windows(
    monkeypatch, tmp_path, major, stack, group
):
    _fake_linux_host(monkeypatch, tmp_path, major=major)
    monkeypatch.setattr(update.sys, "platform", "win32")
    monkeypatch.setattr(update.platform, "machine", lambda: "AMD64")
    monkeypatch.setenv("ANIMA_BACKEND", "cuda")
    command, backend = update._uv_sync_command(detect=True)
    assert command == ["uv", "sync"] + (
        ["--no-default-groups", "--group", group] if group else []
    )
    assert backend == "cuda"
    assert (tmp_path / ".anima_torch").read_text(encoding="ascii").strip() == stack


def test_sync_detection_never_overrides_a_saved_stack(monkeypatch, tmp_path):
    _fake_linux_host(monkeypatch, tmp_path, major=12)
    (tmp_path / ".anima_torch").write_text("2.14\n", encoding="ascii")
    assert update._uv_sync_command(detect=True) == (["uv", "sync"], None)
    (tmp_path / ".anima_torch").unlink()
    # update's own path without detect keeps the old no-marker behaviour
    assert update._uv_sync_command() == (["uv", "sync"], None)
    assert not (tmp_path / ".anima_torch").exists()


@pytest.mark.parametrize(
    "args",
    [
        (),
        ("--no-default-groups", "--group", "fa2-sm120"),
        ("--no-default-groups", "--group", "torch-212"),
        ("--no-group", "cuda-windows", "--group", "rocm-windows"),
    ],
)
def test_every_stack_takes_our_kitchen_wheel(args):
    kitchen = [r for r in _export(*args) if r.startswith("comfy-kitchen")]
    ours = [r for r in kitchen if "/sorryhyun/comfy-kitchen/" in r]
    for wheel in ("2_28_x86_64.whl", "2_28_aarch64.whl", "win_amd64.whl"):
        assert sum(wheel in r for r in ours) == 1, kitchen


def test_a_saved_fp32div_stack_syncs_the_plain_one(monkeypatch, tmp_path):
    """The older name of the stack, in ``.anima_torch`` and as a group older updaters sync."""
    _fake_linux_host(monkeypatch, tmp_path, major=12)
    (tmp_path / ".anima_torch").write_text("2.16-sm120-fp32div\n", encoding="ascii")
    command, _ = update._uv_sync_command()
    assert command[-1] == "fa2-sm120-216"
    old, new = (
        [r for r in _export("--no-default-groups", "--group", g) if r[0] != "#"]
        for g in ("fa2-sm120-fp32div", "fa2-sm120")
    )
    assert old == new
