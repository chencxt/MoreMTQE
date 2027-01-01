from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from moremtqe import setup as bootstrap
from moremtqe import setup as runtime_module
from moremtqe.setup import (
    BackendProfile,
    GPUDevice,
    HardwareReport,
    InstallResult,
    build_backend_options,
    build_install_commands,
    get_profile,
)


def make_report(
    *,
    os_name: str = "windows",
    arch: str = "amd64",
    python: tuple[int, int] = (3, 12),
    devices: list[GPUDevice] | None = None,
    cpu_name: str = "",
    mac_version: str = "",
    os_version: str = "10.0.22000",
    amd_version: str = "",
    kfd: bool = False,
) -> HardwareReport:
    return HardwareReport(
        os_name=os_name,
        arch=arch,
        python_version=python,
        mac_version=mac_version,
        os_version=os_version,
        cpu_name=cpu_name,
        devices=devices or [],
        amd_software_version=amd_version,
        rocm_kfd_present=kfd,
    )


def option_ids(report: HardwareReport) -> list[str]:
    options, _ = build_backend_options(report)
    return [option.profile.id for option in options]


def test_nvidia_profile_selection_respects_driver_and_compute_capability():
    report = make_report(
        devices=[
            GPUDevice(
                vendor="nvidia",
                name="RTX 3080 Ti",
                driver="561.19",
                compute_cap=(8, 6),
                memory_mb=16384,
            ),
            GPUDevice(vendor="intel", name="Intel(R) UHD Graphics", driver="31.0"),
        ],
        cpu_name="Intel(R) Core(TM) i9-12900HX",
    )
    options, notes = build_backend_options(report)
    assert options[0].profile.id == "cuda126"
    assert options[0].recommended is True
    assert [item.profile.id for item in options] == ["cuda126", "cuda118", "cpu"]
    assert all("UHD" not in item.profile.id for item in options)
    assert any("XPU" in note for note in notes)

    newer_driver = make_report(
        devices=[
            GPUDevice(
                vendor="nvidia",
                name="RTX 5080",
                driver="570.90",
                compute_cap=(12, 0),
            )
        ]
    )
    assert option_ids(newer_driver)[0] == "cuda128"

    old_driver = make_report(
        devices=[
            GPUDevice(
                vendor="nvidia",
                name="GTX 960",
                driver="500.10",
                compute_cap=(5, 2),
            )
        ]
    )
    options, notes = build_backend_options(old_driver)
    assert options[0].profile.id == "cpu"
    assert options[0].recommended is True
    assert any("CUDA" in note for note in notes)


def test_apple_mps_xpu_and_rocm_options():
    apple = make_report(
        os_name="darwin",
        arch="arm64",
        mac_version="14.5",
    )
    assert option_ids(apple)[:2] == ["mps", "cpu"]

    intel = make_report(
        devices=[GPUDevice(vendor="intel", name="Intel(R) Arc(TM) B580 Graphics")],
    )
    assert option_ids(intel)[0] == "xpu"

    intel_ultra = make_report(
        devices=[GPUDevice(vendor="intel", name="Intel(R) Graphics")],
        cpu_name="Intel(R) Core(TM) Ultra 7 155H",
    )
    assert option_ids(intel_ultra)[0] == "xpu"

    amd_linux = make_report(
        os_name="linux",
        arch="x86_64",
        devices=[GPUDevice(vendor="amd", name="Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [Radeon RX 7900 XTX]")],
        kfd=True,
    )
    assert option_ids(amd_linux)[0] == "rocm7.2"
    assert "rocm6.3" in option_ids(amd_linux)

    amd_linux_no_kfd = make_report(
        os_name="linux",
        arch="x86_64",
        devices=[GPUDevice(vendor="amd", name="Radeon RX 7900 XTX")],
        kfd=False,
    )
    assert option_ids(amd_linux_no_kfd) == ["cpu"]


def test_amd_windows_rocm_requires_official_hardware_driver_and_python():
    device = GPUDevice(vendor="amd", name="AMD Radeon(TM) RX 7900 XTX")
    supported = make_report(
        devices=[device],
        amd_version="26.2.2",
        os_version="10.0.26100",
    )
    assert option_ids(supported)[0] == "rocm-windows"

    old_driver = make_report(
        devices=[device],
        amd_version="26.1.9",
        os_version="10.0.26100",
    )
    assert option_ids(old_driver) == ["cpu"]

    old_python = make_report(
        python=(3, 11),
        devices=[device],
        amd_version="26.2.2",
        os_version="10.0.26100",
    )
    assert option_ids(old_python) == ["cpu"]

    unsupported_gpu = make_report(
        devices=[GPUDevice(vendor="amd", name="AMD Radeon RX 580")],
        amd_version="26.2.2",
        os_version="10.0.26100",
    )
    assert option_ids(unsupported_gpu) == ["cpu"]


def test_install_commands_use_official_then_mirrors_without_pinned_version(tmp_path):
    profile = get_profile("cuda126", "windows")
    commands = build_install_commands(
        profile,
        uv_exe="uv.exe",
        python_exe=sys.executable,
        staging=tmp_path / "stage",
        mirror_version="2.16.0+cu126",
    )
    assert commands[0].name == "PyTorch 官方源（cu126）"
    assert "https://download.pytorch.org/whl/cu126" in commands[0].steps[0]
    assert "--torch-backend" not in commands[0].steps[0]
    assert commands[0].steps[0][-1] == "torch"
    assert any("mirrors.aliyun.com/pytorch-wheels/cu126/" in " ".join(cmd.steps[0]) for cmd in commands[1:])
    assert any("torch==2.16.0+cu126" in cmd.steps[0] for cmd in commands[1:])
    assert any("pypi.tuna.tsinghua.edu.cn" in " ".join(cmd.steps[0]) for cmd in commands[1:])
    assert any("mirrors.aliyun.com/pypi" in " ".join(cmd.steps[0]) for cmd in commands[1:])

    pip_commands = build_install_commands(
        profile,
        uv_exe=None,
        python_exe=sys.executable,
        staging=tmp_path / "stage",
        mirror_version="2.16.0+cu126",
    )
    assert "https://download.pytorch.org/whl/cu126" in pip_commands[0].steps[0]
    assert "--index-url" in pip_commands[0].steps[0]

    mps_profile = get_profile("mps", "darwin")
    mps_commands = build_install_commands(
        mps_profile,
        uv_exe="uv.exe",
        python_exe=sys.executable,
        staging=tmp_path / "stage",
    )
    assert "--torch-backend" not in mps_commands[0].steps[0]
    assert mps_commands[0].steps[0][-1] == "torch"
    assert len(mps_commands) == 3

    requested_commands = build_install_commands(
        profile,
        uv_exe="uv.exe",
        python_exe=sys.executable,
        staging=tmp_path / "stage",
        torch_version="2.14.1",
    )
    assert requested_commands[0].steps[0][-1] == "torch==2.14.1"


def test_cpu_profile_and_amd_windows_direct_commands(tmp_path):
    cpu = get_profile("cpu", "windows")
    commands = build_install_commands(
        cpu,
        uv_exe="uv.exe",
        python_exe=sys.executable,
        staging=tmp_path / "stage",
        mirror_version="2.16.0+cpu",
    )
    assert "https://download.pytorch.org/whl/cpu" in commands[0].steps[0]
    assert commands[0].steps[0][-1] == "torch"
    assert "torch==2.16.0+cpu" in commands[1].steps[0]

    amd = get_profile("rocm-windows", "windows")
    amd_commands = build_install_commands(
        amd,
        uv_exe="uv.exe",
        python_exe=sys.executable,
        staging=tmp_path / "stage",
    )
    assert len(amd_commands) == 3
    assert len(amd_commands[0].steps) == 2
    assert any("rocm_sdk_core" in item for item in amd_commands[0].steps[0])
    assert any("torch-2.9.1%2Brocm7.2.1" in item for item in amd_commands[0].steps[1])


def test_runtime_state_activation_and_cleanup(tmp_path, monkeypatch):
    state = {
        "schema": 1,
        "active": {
            "id": "target",
            "profile": "cpu",
            "torch_version": "2.7.1+cpu",
            "path": "backends/target",
        },
    }
    target = tmp_path / "backends" / "target"
    (target / "torch").mkdir(parents=True)
    (target / "torch" / "__init__.py").write_text("", encoding="utf-8")
    other = tmp_path / "backends" / "old"
    (other / "torch").mkdir(parents=True)
    staging = tmp_path / "staging" / "partial"
    staging.mkdir(parents=True)
    runtime_module.save_state(state, tmp_path)

    entry = runtime_module.active_torch_entry(tmp_path)
    assert entry is not None
    assert entry["path"] == "backends/target"
    assert runtime_module.active_torch_entry(tmp_path, {"active": {"path": "backends/missing"}}) is None

    added = runtime_module.activate_active_runtime(tmp_path)
    assert added == target.resolve()
    assert str(target.resolve()) in sys.path
    runtime_module.remove_active_runtime_from_sys_path(tmp_path)

    bootstrap.prune_runtime(tmp_path, target)
    assert target.exists()
    assert not other.exists()
    assert not staging.exists()


def test_verify_target_rejects_version_mismatch(tmp_path, monkeypatch):
    profile = get_profile("cpu", "windows")
    payload = {
        "torch_version": "2.7.1+cu126",
        "backend": "cpu",
        "device": "cpu",
        "device_name": "CPU",
        "torch_path": str(tmp_path / "torch" / "__init__.py"),
    }
    captured: dict[str, object] = {}

    def fake_run(args, **kwargs):
        captured["args"] = args
        captured["env"] = kwargs.get("env")
        return SimpleNamespace(
            returncode=0,
            stdout="MOREMTQE_SELF_TEST=" + json.dumps(payload) + "\n",
            stderr="",
        )

    monkeypatch.setattr(bootstrap.subprocess, "run", fake_run)
    result = bootstrap.verify_target(tmp_path, profile, sys.executable)
    assert isinstance(result, dict)
    assert result["ok"] is False
    assert "版本不匹配" in result["error"]
    assert str(tmp_path.resolve()) in str(captured["env"]["PYTHONPATH"])


def test_verify_target_accepts_matching_version(tmp_path, monkeypatch):
    profile = get_profile("cpu", "windows")
    payload = {
        "torch_version": "2.7.1+cpu",
        "backend": "cpu",
        "device": "cpu",
        "device_name": "CPU",
        "torch_path": str(tmp_path / "torch" / "__init__.py"),
    }
    monkeypatch.setattr(
        bootstrap.subprocess,
        "run",
        lambda args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="MOREMTQE_SELF_TEST=" + json.dumps(payload) + "\n",
            stderr="",
        ),
    )
    result = bootstrap.verify_target(tmp_path, profile, sys.executable)
    assert isinstance(result, InstallResult)
    assert result.torch_version == "2.7.1+cpu"


def test_install_profile_falls_back_to_mirror_and_cleans_old_versions(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    old_target = root / "backends" / "old-target"
    (old_target / "torch").mkdir(parents=True)
    (old_target / "torch" / "__init__.py").write_text("", encoding="utf-8")
    runtime_module.save_state(
        {
            "schema": 1,
            "active": {
                "id": "old-target",
                "profile": "cpu",
                "path": "backends/old-target",
            },
        },
        root,
    )

    profile = get_profile("cpu", "windows")
    report = make_report()
    seen: list[list[str]] = []
    calls = {"count": 0}

    def fake_run(args, stream):
        seen.append(list(args))
        calls["count"] += 1
        if calls["count"] == 1:
            return 1  # official source fails
        target = Path(args[args.index("--target") + 1])
        (target / "torch").mkdir(parents=True, exist_ok=True)
        (target / "torch" / "__init__.py").write_text("", encoding="utf-8")
        # Create a file large enough to ensure cleanup handles nested trees.
        (target / "torch" / "_C.cp312-win_amd64.pyd").write_bytes(b"x" * 1024)
        return 0

    monkeypatch.setattr(bootstrap, "run_process", fake_run)
    monkeypatch.setattr(
        bootstrap,
        "resolve_mirror_torch_version",
        lambda *args, **kwargs: "2.16.0+cpu",
    )
    monkeypatch.setattr(
        bootstrap,
        "verify_target",
        lambda staging, prof, python: InstallResult(
            torch_version="2.16.0+cpu",
            backend="cpu",
            device="cpu",
            device_name="CPU",
            torch_path=str(Path(staging) / "torch" / "__init__.py"),
        ),
    )
    monkeypatch.setattr(bootstrap, "uninstall_main_torch", lambda *args, **kwargs: False)

    state = bootstrap._install_profile(
        profile=profile,
        report=report,
        notes=[],
        root=root,
        uv_exe=None,
        python_exe=sys.executable,
        stream=io.StringIO(),
    )
    assert len(seen) == 2
    assert seen[0][-1] == "torch"
    assert any("pypi.tuna.tsinghua.edu.cn" in item for item in seen[1])
    assert "torch==2.16.0+cpu" in seen[1]
    active_path = Path(state["active"]["path"])
    assert (root / active_path / "torch" / "__init__.py").is_file()
    assert not old_target.exists()
    assert list((root / "backends").iterdir()) == [root / active_path]
    staging_dir = root / "staging"
    if staging_dir.exists():
        assert list(staging_dir.iterdir()) == []


def test_install_profile_rolls_back_if_old_torch_cleanup_fails(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    old_target = root / "backends" / "old"
    (old_target / "torch").mkdir(parents=True)
    (old_target / "torch" / "__init__.py").write_text("", encoding="utf-8")
    old_state = {
        "schema": 1,
        "active": {
            "id": "old",
            "profile": "cpu",
            "path": "backends/old",
        },
    }
    runtime_module.save_state(old_state, root)

    def fake_run(args, stream):
        target = Path(args[args.index("--target") + 1])
        (target / "torch").mkdir(parents=True, exist_ok=True)
        (target / "torch" / "__init__.py").write_text("", encoding="utf-8")
        return 0

    monkeypatch.setattr(bootstrap, "run_process", fake_run)
    monkeypatch.setattr(
        bootstrap,
        "verify_target",
        lambda staging, prof, python: InstallResult(
            torch_version="2.7.1+cpu",
            backend="cpu",
            device="cpu",
            device_name="CPU",
            torch_path=str(Path(staging) / "torch" / "__init__.py"),
        ),
    )
    monkeypatch.setattr(
        bootstrap,
        "uninstall_main_torch",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("cleanup failed")),
    )
    with pytest.raises(bootstrap.InstallError, match="提交新 PyTorch 环境失败"):
        bootstrap._install_profile(
            profile=get_profile("cpu", "windows"),
            report=make_report(),
            notes=[],
            root=root,
            uv_exe=None,
            python_exe=sys.executable,
            stream=io.StringIO(),
        )
    assert runtime_module.load_state(root)["active"]["id"] == "old"
    assert (old_target / "torch" / "__init__.py").is_file()
    assert list((root / "backends").iterdir()) == [old_target]


def test_install_profile_cancel_preserves_old_environment_and_cleans_staging(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    old_target = root / "backends" / "old"
    (old_target / "torch").mkdir(parents=True)
    (old_target / "torch" / "__init__.py").write_text("", encoding="utf-8")
    state = {
        "schema": 1,
        "active": {
            "id": "old",
            "profile": "cpu",
            "torch_version": "2.7.1+cpu",
            "path": "backends/old",
        },
    }
    runtime_module.save_state(state, root)
    profile = get_profile("cpu", "windows")

    def cancelled(args, stream):
        raise KeyboardInterrupt

    monkeypatch.setattr(bootstrap, "run_process", cancelled)
    with pytest.raises(KeyboardInterrupt):
        bootstrap._install_profile(
            profile=profile,
            report=make_report(),
            notes=[],
            root=root,
            uv_exe=None,
            python_exe=sys.executable,
            stream=io.StringIO(),
        )
    assert (old_target / "torch" / "__init__.py").is_file()
    assert runtime_module.load_state(root)["active"]["id"] == "old"
    assert list((root / "backends").iterdir()) == [old_target]
    staging_dir = root / "staging"
    if staging_dir.exists():
        assert list(staging_dir.iterdir()) == []


def test_interactive_cancel_reasks_for_version_and_keeps_previous_selection(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    old_target = root / "backends" / "old"
    (old_target / "torch").mkdir(parents=True)
    (old_target / "torch" / "__init__.py").write_text("", encoding="utf-8")
    runtime_module.save_state(
        {
            "schema": 1,
            "active": {
                "id": "old",
                "profile": "cuda126",
                "torch_version": "2.7.1+cu126",
                "path": "backends/old",
            },
        },
        root,
    )
    report = make_report(
        devices=[
            GPUDevice(
                vendor="nvidia",
                name="RTX 3080 Ti",
                driver="561.19",
                compute_cap=(8, 6),
            )
        ]
    )
    monkeypatch.setattr(bootstrap, "detect_hardware", lambda: report)
    monkeypatch.setattr(bootstrap, "uninstall_main_torch", lambda *args, **kwargs: False)

    prompts: list[str] = []
    answers = iter(["", "1"])

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return next(answers)

    calls = {"count": 0}

    def fake_install(**kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise KeyboardInterrupt
        return {
            "active": {
                "path": "backends/new",
                "profile": kwargs["profile"].id,
            }
        }

    monkeypatch.setattr(bootstrap, "_install_profile", fake_install)
    stream = io.StringIO()
    state = bootstrap.install_or_activate_runtime(
        interactive=True,
        stream=stream,
        force=True,
        input_fn=fake_input,
        root=root,
        uv_exe=None,
        python_exe=sys.executable,
    )
    output = stream.getvalue()
    assert calls["count"] == 2
    assert state["active"]["profile"] == "cuda126"
    assert "已取消" in output
    assert "请继续选择要安装的版本" in output
    # First selection, then a fresh selection prompt after cancellation.
    assert len(prompts) == 2
    assert (old_target / "torch" / "__init__.py").is_file()


def test_interactive_skip_uses_existing_environment(tmp_path, monkeypatch, capsys):
    root = tmp_path / "runtime"
    old_target = root / "backends" / "old"
    (old_target / "torch").mkdir(parents=True)
    (old_target / "torch" / "__init__.py").write_text("", encoding="utf-8")
    state = {
        "schema": 1,
        "active": {
            "id": "old",
            "profile": "cpu",
            "torch_version": "2.7.1+cpu",
            "path": "backends/old",
        },
    }
    runtime_module.save_state(state, root)
    monkeypatch.setattr(bootstrap, "detect_hardware", lambda: make_report())
    monkeypatch.setattr(bootstrap, "uninstall_main_torch", lambda *args, **kwargs: False)
    result = bootstrap.install_or_activate_runtime(
        interactive=True,
        stream=io.StringIO(),
        force=True,
        input_fn=lambda prompt: "s",
        root=root,
        uv_exe=None,
        python_exe=sys.executable,
    )
    assert result == state
    assert (old_target / "torch" / "__init__.py").is_file()


def test_noninteractive_install_falls_back_to_cpu_profile(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    report = make_report(
        devices=[
            GPUDevice(
                vendor="nvidia",
                name="RTX 3080 Ti",
                driver="561.19",
                compute_cap=(8, 6),
            )
        ]
    )
    monkeypatch.setattr(bootstrap, "detect_hardware", lambda: report)
    monkeypatch.setattr(bootstrap, "find_main_torch_artifacts", lambda: [])
    monkeypatch.setattr(bootstrap, "uninstall_main_torch", lambda *args, **kwargs: False)
    attempted: list[str] = []

    def fake_install(**kwargs):
        profile_id = kwargs["profile"].id
        attempted.append(profile_id)
        if profile_id != "cpu":
            raise bootstrap.InstallError("gpu install failed")
        return {"active": {"profile": "cpu", "path": "backends/cpu"}}

    monkeypatch.setattr(bootstrap, "_install_profile", fake_install)
    state = bootstrap.install_or_activate_runtime(
        interactive=False,
        stream=io.StringIO(),
        root=root,
        uv_exe=None,
        python_exe=sys.executable,
    )
    assert attempted == ["cuda126", "cpu"]
    assert state["active"]["profile"] == "cpu"


def test_interactive_failure_offers_retry_cpu_or_old_environment(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    old_target = root / "backends" / "old"
    (old_target / "torch").mkdir(parents=True)
    (old_target / "torch" / "__init__.py").write_text("", encoding="utf-8")
    runtime_module.save_state(
        {
            "schema": 1,
            "active": {
                "id": "old",
                "profile": "cuda126",
                "torch_version": "2.7.1+cu126",
                "path": "backends/old",
            },
        },
        root,
    )
    report = make_report(
        devices=[
            GPUDevice(
                vendor="nvidia",
                name="RTX 3080 Ti",
                driver="561.19",
                compute_cap=(8, 6),
            )
        ]
    )
    monkeypatch.setattr(bootstrap, "detect_hardware", lambda: report)
    monkeypatch.setattr(bootstrap, "uninstall_main_torch", lambda *args, **kwargs: False)
    answers = iter(["", "c"])
    prompts: list[str] = []

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return next(answers)

    attempted: list[str] = []

    def fake_install(**kwargs):
        profile_id = kwargs["profile"].id
        attempted.append(profile_id)
        if profile_id != "cpu":
            raise bootstrap.InstallError("network down")
        return {"active": {"profile": "cpu", "path": "backends/cpu"}}

    monkeypatch.setattr(bootstrap, "_install_profile", fake_install)
    state = bootstrap.install_or_activate_runtime(
        interactive=True,
        stream=io.StringIO(),
        force=True,
        input_fn=fake_input,
        root=root,
        uv_exe=None,
        python_exe=sys.executable,
    )
    assert attempted == ["cuda126", "cpu"]
    assert state["active"]["profile"] == "cpu"
    assert any("操作 [重试]" in prompt for prompt in prompts)
    assert (old_target / "torch" / "__init__.py").is_file()


def test_ensure_runtime_for_scoring_cleans_reinstalled_venv_torch(monkeypatch):
    monkeypatch.setattr(
        runtime_module,
        "activate_active_runtime",
        lambda: Path("F:/fake/active"),
    )
    monkeypatch.setattr(bootstrap, "find_main_torch_artifacts", lambda: [Path("torch")])
    recorded: list[tuple] = []
    monkeypatch.setattr(
        bootstrap,
        "uninstall_main_torch",
        lambda uv, python, stream: recorded.append((uv, python, stream)),
    )
    result = runtime_module.ensure_runtime_for_scoring(stream=io.StringIO())
    assert str(result).endswith("active")
    assert len(recorded) == 1


def test_select_device_priority_and_rocm_detection():
    class Cuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return 1

        @staticmethod
        def get_device_name(index):
            return "Fake GPU"

    class Xpu:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return 1

    class Mps:
        @staticmethod
        def is_available():
            return True

    fake = SimpleNamespace(
        cuda=Cuda(),
        xpu=Xpu(),
        backends=SimpleNamespace(mps=Mps()),
        version=SimpleNamespace(hip="7.2", cuda=None),
    )
    selection = runtime_module.select_device(fake)
    assert selection.device == "cuda"
    assert selection.backend == "rocm"
    assert selection.name == "Fake GPU"

    fake_nvidia = SimpleNamespace(
        cuda=Cuda(),
        xpu=Xpu(),
        backends=SimpleNamespace(mps=Mps()),
        version=SimpleNamespace(hip=None, cuda="12.6"),
    )
    selection = runtime_module.select_device(fake_nvidia)
    assert selection.device == "cuda"
    assert selection.backend == "cuda"

    class Unavailable:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def device_count():
            return 0

    fake_xpu = SimpleNamespace(
        cuda=Unavailable(),
        xpu=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=lambda index: "Intel Arc",
        ),
        backends=SimpleNamespace(mps=Unavailable()),
        version=SimpleNamespace(hip=None, cuda=None),
    )
    assert runtime_module.select_device(fake_xpu).device == "xpu"

    fake_mps = SimpleNamespace(
        cuda=Unavailable(),
        xpu=Unavailable(),
        backends=SimpleNamespace(mps=Unavailable()),
        version=SimpleNamespace(hip=None, cuda=None),
    )
    assert runtime_module.select_device(fake_mps).device == "cpu"


def test_partial_windows_video_report_parsing():
    report = bootstrap._parse_windows_report(
        {
            "video": [
                {"Name": "NVIDIA GeForce RTX 3080 Ti Laptop GPU", "DriverVersion": "32.0.15.6119"},
                {"Name": "Intel(R) UHD Graphics", "DriverVersion": "31.0.101.4146"},
                {"Name": "OrayIddDriver Device", "DriverVersion": "17.50.19.949"},
            ],
            "cpu": "Intel Core Ultra 7 155H",
            "amdVersion": None,
            "osVersion": "10.0.26100",
        }
    )
    cpu_name, devices, amd_version, os_version = report
    assert cpu_name == "Intel Core Ultra 7 155H"
    assert [device.vendor for device in devices] == ["nvidia", "intel"]
    assert amd_version == ""
    assert os_version == "10.0.26100"


def test_launcher_scripts_call_unified_setup_and_old_bat_is_removed():
    root = Path(__file__).resolve().parents[1]
    assert not (root / "START_Windows.bat").exists()
    ps1 = (root / "scripts" / "windows" / "start.ps1").read_text(encoding="utf-8-sig")
    sh = (root / "scripts" / "unix" / "start.sh").read_text(encoding="utf-8")
    assert "moremtqe.setup" in ps1
    assert "moremtqe.setup" in sh
    assert "moremtqe.torch_bootstrap" not in ps1
    assert "moremtqe.torch_bootstrap" not in sh


def test_mirror_index_parser_finds_latest_matching_wheel():
    profile = get_profile("cuda126", "windows")
    index_html = """
    <a href="torch-2.14.1&#43;cu126-cp312-cp312-win_amd64.whl">torch</a>
    <a href="torch-2.16.0&#43;cu126-cp312-cp312-win_amd64.whl">torch</a>
    <a href="torch-2.17.0&#43;cu126-cp313-cp313-win_amd64.whl">torch</a>
    <a href="torch-2.18.0&#43;cu134-cp312-cp312-win_amd64.whl">torch</a>
    <a href="torch-2.19.0&#43;cpu-cp312-cp312-win_amd64.whl">torch</a>
    <a href="torch-2.20.0&#43;cu126-cp312-cp312-manylinux_2_28_x86_64.whl">torch</a>
    """
    version = bootstrap._parse_latest_mirror_torch_version(
        index_html,
        profile,
        python_version=(3, 12),
        os_name="windows",
        arch="amd64",
    )
    assert version == "2.16.0+cu126"

    linux_profile = get_profile("rocm7.2", "linux")
    linux_html = """
    <a href="torch-2.14.1&#43;rocm7.2-cp312-cp312-manylinux_2_28_x86_64.whl">torch</a>
    <a href="torch-2.16.0&#43;rocm7.2-cp312-cp312-manylinux_2_28_aarch64.whl">torch</a>
    """
    assert (
        bootstrap._parse_latest_mirror_torch_version(
            linux_html,
            linux_profile,
            python_version=(3, 12),
            os_name="linux",
            arch="x86_64",
        )
        == "2.14.1+rocm7.2"
    )


def test_resolve_mirror_torch_version_uses_dynamic_latest_and_request(monkeypatch):
    bootstrap._MIRROR_VERSION_CACHE.clear()
    html_text = (
        '<a href="torch-2.14.1&#43;cu126-cp312-cp312-win_amd64.whl">x</a>'
        '<a href="torch-2.16.0&#43;cu126-cp312-cp312-win_amd64.whl">x</a>'
    )
    monkeypatch.setattr(bootstrap, "_fetch_text", lambda url, timeout=20: html_text)
    profile = get_profile("cuda126", "windows")
    assert (
        bootstrap.resolve_mirror_torch_version(
            profile,
            os_name="windows",
            arch="amd64",
        )
        == "2.16.0+cu126"
    )
    assert (
        bootstrap.resolve_mirror_torch_version(
            profile,
            requested_version="2.14.1",
            os_name="windows",
            arch="amd64",
        )
        == "2.14.1+cu126"
    )
    assert (
        bootstrap.resolve_mirror_torch_version(
            profile,
            requested_version="9.9.9",
            os_name="windows",
            arch="amd64",
        )
        is None
    )


def test_setup_environment_orchestrates_torch_models_and_future_steps(monkeypatch):
    calls: list[tuple] = []

    def fake_install(**kwargs):
        calls.append(("torch", kwargs))
        return {"active": {"profile": "cpu"}}

    def fake_models(models, **kwargs):
        calls.append(("models", models, kwargs))
        return {"models": {"comet": {"status": "already_present"}}}

    monkeypatch.setattr(bootstrap, "install_or_activate_runtime", fake_install)
    monkeypatch.setattr(bootstrap, "download_models", fake_models)
    stream = io.StringIO()
    result = bootstrap.setup_environment(
        interactive=False,
        stream=stream,
        profile_id="cpu",
        skip_torch=False,
        skip_models=False,
        models="comet",
        uv_exe="uv.exe",
        extra_steps=[lambda: "future-step"],
    )
    assert calls[0][0] == "torch"
    assert calls[0][1]["profile_id"] == "cpu"
    assert calls[1][0] == "models"
    assert calls[1][1] == "comet"
    assert result["extra"] == ["future-step"]


def test_setup_environment_model_failure_warns_unless_strict(monkeypatch):
    monkeypatch.setattr(
        bootstrap,
        "install_or_activate_runtime",
        lambda **kwargs: {"active": {"profile": "cpu"}},
    )

    def failing_models(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(bootstrap, "download_models", failing_models)
    stream = io.StringIO()
    result = bootstrap.setup_environment(stream=stream, models="comet")
    assert "network down" in result["models_error"]
    assert "模型自动配置暂未完成" in stream.getvalue()
    with pytest.raises(RuntimeError, match="network down"):
        bootstrap.setup_environment(
            stream=io.StringIO(),
            models="comet",
            strict_models=True,
        )


def test_profile_version_matching_without_pinned_torch_version():
    cuda = BackendProfile(
        id="cuda126",
        label="CUDA",
        runtime_backend="cuda",
        expected_local="+cu126",
        install_mode="pytorch_index",
        backend_key="cuda126",
        mirror_dir="cuda126",
    )
    assert cuda.version_matches("2.7.1+cu126")
    assert cuda.version_matches("2.14.1+cu126")
    assert cuda.version_matches("2.16.0+cu126")
    assert not cuda.version_matches("2.14.1+cpu")
    assert not cuda.version_matches("2.14.1+cu128")
