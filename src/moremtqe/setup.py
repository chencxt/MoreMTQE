"""Central environment setup: PyTorch backends, model files, and runtime device selection.

This module is the single place for environment preparation in MoreMTQE:
- runtime state, isolated PyTorch target activation, and device selection;
- hardware detection, backend installation, verification, and cleanup;
- model weight/tokenizer download and readiness checks;
- the central ``python -m moremtqe.setup`` entry point used by launcher scripts.

Future environment configuration steps should be added here rather than in
separate modules.  The module only uses the standard library and never imports
``torch`` itself, so it can run before PyTorch is installed.
"""

from __future__ import annotations

import argparse
import contextlib
import html
import importlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from moremtqe.config import (
    DEFAULT_COMET_MODEL,
    DEFAULT_METRICX_MODEL,
    DEFAULT_METRICX_TOKENIZER,
    get_settings,
    project_root,
    resolve_path,
)

RUNTIME_DIR_NAME = ".moremtqe"
TORCH_RUNTIME_DIR_NAME = "torch"
STATE_FILE_NAME = "state.json"


def torch_runtime_root() -> Path:
    """Return the directory holding installed PyTorch backend builds."""
    override = os.environ.get("MOREMTQE_TORCH_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return project_root() / RUNTIME_DIR_NAME / TORCH_RUNTIME_DIR_NAME


def torch_state_path(root: str | os.PathLike[str] | None = None) -> Path:
    """Return the path of the persisted runtime state file."""
    base = Path(root).expanduser().resolve() if root is not None else torch_runtime_root()
    return base / STATE_FILE_NAME


def load_state(root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load persisted runtime state, returning an empty dict when unavailable."""
    path = torch_state_path(root)
    try:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def save_state(state: dict[str, Any], root: str | os.PathLike[str] | None = None) -> Path:
    """Atomically persist runtime state."""
    path = torch_state_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with open(temp, "w", encoding="utf-8") as file:
        json.dump(state, file, ensure_ascii=False, indent=2)
        file.write("\n")
    os.replace(temp, path)
    return path


def _resolve_state_path(raw_path: str, root: Path) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def active_torch_entry(
    root: str | os.PathLike[str] | None = None,
    state: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return the active backend entry when its directory looks usable."""
    base = Path(root).expanduser().resolve() if root is not None else torch_runtime_root()
    data = state if state is not None else load_state(base)
    active = data.get("active")
    if not isinstance(active, dict):
        return None
    raw_path = active.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        return None
    target = _resolve_state_path(raw_path, base)
    if not (target / "torch" / "__init__.py").is_file():
        return None
    return {**active, "resolved_path": str(target)}


def activate_active_runtime(
    root: str | os.PathLike[str] | None = None,
) -> Path | None:
    """Append the active PyTorch target directory to ``sys.path``.

    The path is appended rather than prepended so packages already installed
    in the project virtual environment keep priority over helper dependencies
    bundled inside the isolated target.  The project virtual environment's own
    ``torch`` copy is removed by the bootstrap before activation.
    """
    entry = active_torch_entry(root)
    if entry is None:
        return None
    path = Path(entry["resolved_path"])
    value = str(path)
    if value not in sys.path:
        sys.path.append(value)
    return path


# Importing setup (from scoring modules or entry points) immediately exposes the
# active isolated backend to ``import torch``.
_ACTIVE_RUNTIME_PATH = activate_active_runtime()


def remove_active_runtime_from_sys_path(root: str | os.PathLike[str] | None = None) -> None:
    """Remove known runtime paths from ``sys.path`` (mainly for tests)."""
    base = Path(root).expanduser().resolve() if root is not None else torch_runtime_root()
    prefix = str(base / "backends")
    sys.path[:] = [item for item in sys.path if not item.startswith(prefix)]


def main_site_packages_dirs() -> list[Path]:
    """Return site-packages directories of the currently running interpreter."""
    result: list[Path] = []
    paths = sysconfig.get_paths()
    for key in ("purelib", "platlib"):
        value = paths.get(key)
        if value:
            path = Path(value).resolve()
            if path not in result:
                result.append(path)
    return result


@dataclass(frozen=True)
class DeviceSelection:
    """Selected PyTorch execution device."""

    device: str
    backend: str
    name: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _torch_backend_available(torch_module: Any, backend: str) -> bool:
    try:
        if backend == "cuda":
            return bool(torch_module.cuda.is_available() and torch_module.cuda.device_count() > 0)
        if backend == "xpu":
            return bool(
                hasattr(torch_module, "xpu")
                and torch_module.xpu.is_available()
                and torch_module.xpu.device_count() > 0
            )
        if backend == "mps":
            mps = getattr(torch_module.backends, "mps", None)
            return bool(mps is not None and mps.is_available())
    except Exception:  # noqa: BLE001
        return False
    return False


def select_device(torch_module: Any | None = None) -> DeviceSelection:
    """Choose the best available device: CUDA/ROCm -> XPU -> MPS -> CPU."""
    if torch_module is None:
        torch_module = importlib.import_module("torch")

    if _torch_backend_available(torch_module, "cuda"):
        try:
            name = str(torch_module.cuda.get_device_name(0))
        except Exception:  # noqa: BLE001
            name = "CUDA device"
        if getattr(getattr(torch_module, "version", None), "hip", None):
            return DeviceSelection(
                device="cuda",
                backend="rocm",
                name=name,
                reason="AMD ROCm/HIP build exposes the CUDA device API",
            )
        return DeviceSelection(
            device="cuda",
            backend="cuda",
            name=name,
            reason="NVIDIA CUDA is available",
        )

    if _torch_backend_available(torch_module, "xpu"):
        try:
            name = str(torch_module.xpu.get_device_name(0))
        except Exception:  # noqa: BLE001
            name = "Intel XPU device"
        return DeviceSelection(
            device="xpu",
            backend="xpu",
            name=name,
            reason="Intel XPU is available",
        )

    if _torch_backend_available(torch_module, "mps"):
        return DeviceSelection(
            device="mps",
            backend="mps",
            name="Apple GPU (MPS)",
            reason="Apple Metal Performance Shaders is available",
        )

    return DeviceSelection(
        device="cpu",
        backend="cpu",
        name="CPU",
        reason="No supported accelerator is available",
    )


def ensure_runtime_for_scoring(stream: TextIO | None = None) -> Path | None:
    """Make sure model inference can import PyTorch before it is loaded.

    The Windows/Linux/macOS launcher scripts perform interactive setup through
    this module.  This fallback covers direct CLI/WebUI/MCP/Python usage.  If a
    legacy ``torch`` is already installed in the project environment, it is left
    usable as is; an isolated backend is installed only when no active runtime
    exists.
    """
    active = activate_active_runtime()

    if active is not None:
        # Defensively remove a torch copy reinstalled into the project venv
        # (for example by a plain `uv sync`), because site-packages precedes
        # the isolated target on sys.path.
        if find_main_torch_artifacts():
            uninstall_main_torch(
                _find_uv(None),
                sys.executable,
                stream if stream is not None else sys.stderr,
            )
        return active

    if find_main_torch_artifacts():
        # Existing project environment already has a torch build; use it as
        # the fallback instead of unexpectedly downloading during API calls.
        return None

    interactive = bool(
        sys.stdin is not None
        and sys.stdout is not None
        and hasattr(sys.stdin, "isatty")
        and sys.stdin.isatty()
        and sys.stdout.isatty()
    )
    install_or_activate_runtime(
        interactive=interactive,
        stream=stream if stream is not None else sys.stderr,
    )
    return activate_active_runtime()


COMET_REPO_ID = "Unbabel/wmt22-cometkiwi-da"
METRICX_REPO_ID = "google/metricx-24-hybrid-large-v2p6-bfloat16"
METRICX_TOKENIZER_REPO_ID = "google/mt5-xl"

HF_MIRROR_ENDPOINT = "https://hf-mirror.com"
HF_OFFICIAL_ENDPOINT = "https://huggingface.co"

# google/mt5-xl also hosts ~45GB of model weights; only fetch tokenizer files.
TOKENIZER_ALLOW_PATTERNS = (
    "spiece.model",
    "tokenizer.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "config.json",
    "generation_config.json",
)

DOWNLOADABLE_MODELS = ("comet", "metricx", "tokenizer")


def models_root() -> Path:
    """Directory holding all project-local model weights and tokenizer files."""
    return project_root() / "models"


def default_comet_dir() -> Path:
    """Default project-local directory for COMET weights."""
    return models_root() / DEFAULT_COMET_MODEL


def default_metricx_dir() -> Path:
    """Default project-local directory for MetricX weights."""
    return models_root() / DEFAULT_METRICX_MODEL


def default_metricx_tokenizer_dir() -> Path:
    """Default project-local directory for the MetricX tokenizer files."""
    return models_root() / DEFAULT_METRICX_TOKENIZER


def find_comet_checkpoint(directory: str | Path) -> Path | None:
    """Return a COMET checkpoint path when it exists in ``directory``."""
    root = Path(directory)
    for candidate in (root / "checkpoints" / "model.ckpt", root / "model.ckpt"):
        if candidate.is_file():
            return candidate
    for candidate in root.rglob("*.ckpt"):
        if candidate.is_file():
            return candidate
    return None


def has_metricx_weights(directory: str | Path) -> bool:
    """Return True when ``directory`` contains MetricX config and weights."""
    path = Path(directory)
    if not (path / "config.json").is_file():
        return False
    weight_files = (
        "pytorch_model.bin",
        "model.safetensors",
        "pytorch_model.bin.index.json",
        "model.safetensors.index.json",
        "pytorch_model.safetensors.index.json",
    )
    return any((path / name).is_file() for name in weight_files)


def has_tokenizer_files(directory: str | Path) -> bool:
    """Return True when ``directory`` contains a usable tokenizer file."""
    path = Path(directory)
    return any(
        (path / name).is_file()
        for name in ("spiece.model", "tokenizer.model", "tokenizer.json")
    )


def is_local_path_like(raw: str) -> bool:
    """Return True when ``raw`` looks like a local path rather than a repo ID."""
    if raw.startswith((".", "~")) or "\\" in raw or re.match(r"^[A-Za-z]:", raw):
        return True
    if "/" not in raw:
        return True
    path = Path(raw)
    if path.exists() or resolve_path(raw).exists():
        return True
    parent = path.parent
    return str(parent) not in ("", ".") and parent.exists()


def _is_default_name(raw: str, default_name: str) -> bool:
    normalized = raw.replace("\\", "/").strip()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized.rstrip("/") == default_name


def endpoint_candidates(endpoint: str | None = None, use_mirror: bool = True) -> list[str]:
    """Return endpoints to try in order (domestic mirror first by default).

    Precedence: explicit ``endpoint`` argument, ``MOREMTQE_DOWNLOAD_ENDPOINT``,
    then ``HF_ENDPOINT`` (when mirror mode is enabled), then the built-in
    mirror/official endpoints.
    """
    explicit = endpoint or os.environ.get("MOREMTQE_DOWNLOAD_ENDPOINT")
    if explicit:
        primary = explicit.rstrip("/") or explicit
    elif use_mirror:
        primary = (os.environ.get("HF_ENDPOINT") or HF_MIRROR_ENDPOINT).rstrip("/")
    else:
        primary = HF_OFFICIAL_ENDPOINT

    candidates = [primary]
    fallbacks = (
        [HF_MIRROR_ENDPOINT, HF_OFFICIAL_ENDPOINT]
        if use_mirror
        else [HF_OFFICIAL_ENDPOINT]
    )
    for item in fallbacks:
        if item not in candidates:
            candidates.append(item)
    return candidates


def _snapshot_download_to(
    repo_id: str,
    target_dir: Path,
    *,
    description: str,
    ready_check: Callable[[Path], bool],
    allow_patterns: Sequence[str] | None = None,
    endpoint: str | None = None,
    use_mirror: bool = True,
    force_download: bool = False,
) -> Path:
    from huggingface_hub import snapshot_download

    target_dir = target_dir.expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    endpoints = endpoint_candidates(endpoint, use_mirror)
    errors: list[str] = []
    for base in endpoints:
        print(
            f"[moremtqe] 下载 {description}：{repo_id} -> {target_dir}（端点 {base}）",
            file=sys.stderr,
        )
        try:
            with contextlib.redirect_stdout(sys.stderr):
                snapshot_download(
                    repo_id=repo_id,
                    local_dir=str(target_dir),
                    allow_patterns=list(allow_patterns) if allow_patterns else None,
                    force_download=force_download,
                    endpoint=base,
                )
            if not ready_check(target_dir):
                raise RuntimeError(f"下载完成但目标目录缺少必要文件：{target_dir}")
            return target_dir
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{base}: {exc}")
            print(f"[moremtqe] 从 {base} 下载失败：{exc}", file=sys.stderr)
    raise RuntimeError(
        f"下载 {description} 失败（已尝试 {', '.join(endpoints)}）：" + " | ".join(errors)
    )


def _resolve_target_dir(target_dir: str | Path | None, default_dir: Path) -> Path:
    if target_dir is None:
        return default_dir
    return resolve_path(target_dir)


def _resolve_model_source(
    value: str | Path,
    *,
    default_name: str,
    default_dir_fn: Callable[[], Path],
    default_repo_id: str,
) -> tuple[str, Path]:
    """Return ``(repo_id, local_target_dir)`` for a path or HF repo ID."""
    raw = str(value)
    if is_local_path_like(raw):
        if _is_default_name(raw, default_name):
            directory = default_dir_fn()
        else:
            directory = resolve_path(raw)
        return default_repo_id, directory
    repo_name = raw.rstrip("/").split("/")[-1]
    return raw, models_root() / repo_name


def download_comet_model(
    target_dir: str | Path | None = None,
    *,
    repo_id: str = COMET_REPO_ID,
    endpoint: str | None = None,
    use_mirror: bool = True,
    force_download: bool = False,
) -> Path:
    """Download COMET weights into ``target_dir`` (project root by default)."""
    directory = _resolve_target_dir(target_dir, default_comet_dir())
    if not force_download and find_comet_checkpoint(directory) is not None:
        return directory
    return _snapshot_download_to(
        repo_id,
        directory,
        description="COMET 模型",
        ready_check=lambda path: find_comet_checkpoint(path) is not None,
        endpoint=endpoint,
        use_mirror=use_mirror,
        force_download=force_download,
    )


def download_metricx_model(
    target_dir: str | Path | None = None,
    *,
    repo_id: str = METRICX_REPO_ID,
    endpoint: str | None = None,
    use_mirror: bool = True,
    force_download: bool = False,
) -> Path:
    """Download MetricX weights into ``target_dir`` (project root by default)."""
    directory = _resolve_target_dir(target_dir, default_metricx_dir())
    if not force_download and has_metricx_weights(directory):
        return directory
    return _snapshot_download_to(
        repo_id,
        directory,
        description="MetricX 模型",
        ready_check=has_metricx_weights,
        endpoint=endpoint,
        use_mirror=use_mirror,
        force_download=force_download,
    )


def download_metricx_tokenizer(
    target_dir: str | Path | None = None,
    *,
    repo_id: str = METRICX_TOKENIZER_REPO_ID,
    endpoint: str | None = None,
    use_mirror: bool = True,
    force_download: bool = False,
) -> Path:
    """Download only the tokenizer files of ``google/mt5-xl``.

    The target defaults to the project-local ``models/mt5-xl`` directory.
    """
    directory = _resolve_target_dir(target_dir, default_metricx_tokenizer_dir())
    if not force_download and has_tokenizer_files(directory):
        return directory
    return _snapshot_download_to(
        repo_id,
        directory,
        description="MetricX 分词器",
        ready_check=has_tokenizer_files,
        allow_patterns=TOKENIZER_ALLOW_PATTERNS,
        endpoint=endpoint,
        use_mirror=use_mirror,
        force_download=force_download,
    )


def ensure_comet_model(model_directory: str | Path | None = None) -> Path:
    """Return a usable local COMET directory, downloading into the project if needed."""
    raw = model_directory if model_directory is not None else get_settings().comet_model
    repo_id, directory = _resolve_model_source(
        raw,
        default_name=DEFAULT_COMET_MODEL,
        default_dir_fn=default_comet_dir,
        default_repo_id=COMET_REPO_ID,
    )
    if find_comet_checkpoint(directory) is not None:
        return directory
    return download_comet_model(directory, repo_id=repo_id)


def ensure_metricx_model(model_directory: str | Path | None = None) -> Path:
    """Return a usable local MetricX directory, downloading into the project if needed."""
    raw = model_directory if model_directory is not None else get_settings().metricx_model
    repo_id, directory = _resolve_model_source(
        raw,
        default_name=DEFAULT_METRICX_MODEL,
        default_dir_fn=default_metricx_dir,
        default_repo_id=METRICX_REPO_ID,
    )
    if has_metricx_weights(directory):
        return directory
    return download_metricx_model(directory, repo_id=repo_id)


def ensure_metricx_tokenizer(tokenizer_name: str | Path | None = None) -> Path:
    """Return a local tokenizer directory, downloading tokenizer files if needed."""
    raw = tokenizer_name if tokenizer_name is not None else get_settings().metricx_tokenizer
    repo_id, directory = _resolve_model_source(
        raw,
        default_name=DEFAULT_METRICX_TOKENIZER,
        default_dir_fn=default_metricx_tokenizer_dir,
        default_repo_id=METRICX_TOKENIZER_REPO_ID,
    )
    if has_tokenizer_files(directory):
        return directory
    return download_metricx_tokenizer(directory, repo_id=repo_id)


def parse_model_selection(models: str | Sequence[str] | None = None) -> list[str]:
    """Parse ``all`` / comma-separated model names into a validated list."""
    if models is None:
        return list(DOWNLOADABLE_MODELS)
    if isinstance(models, str):
        parts = [part.strip().lower() for part in models.split(",")]
    else:
        parts = [str(part).strip().lower() for part in models]
    parts = [part for part in parts if part]
    if not parts or "all" in parts:
        return list(DOWNLOADABLE_MODELS)
    selected: list[str] = []
    for part in parts:
        if part not in DOWNLOADABLE_MODELS:
            raise ValueError(
                f"未知模型类型：{part}（可选：all, {', '.join(DOWNLOADABLE_MODELS)}）"
            )
        if part not in selected:
            selected.append(part)
    return selected


def get_model_targets() -> dict[str, dict[str, Any]]:
    """Return configured repo IDs, project-local paths, and readiness flags."""
    settings = get_settings()
    comet_repo, comet_dir = _resolve_model_source(
        settings.comet_model,
        default_name=DEFAULT_COMET_MODEL,
        default_dir_fn=default_comet_dir,
        default_repo_id=COMET_REPO_ID,
    )
    metricx_repo, metricx_dir = _resolve_model_source(
        settings.metricx_model,
        default_name=DEFAULT_METRICX_MODEL,
        default_dir_fn=default_metricx_dir,
        default_repo_id=METRICX_REPO_ID,
    )
    tokenizer_repo, tokenizer_dir = _resolve_model_source(
        settings.metricx_tokenizer,
        default_name=DEFAULT_METRICX_TOKENIZER,
        default_dir_fn=default_metricx_tokenizer_dir,
        default_repo_id=METRICX_TOKENIZER_REPO_ID,
    )
    return {
        "comet": {
            "repo_id": comet_repo,
            "path": str(comet_dir),
            "ready": find_comet_checkpoint(comet_dir) is not None,
        },
        "metricx": {
            "repo_id": metricx_repo,
            "path": str(metricx_dir),
            "ready": has_metricx_weights(metricx_dir),
        },
        "tokenizer": {
            "repo_id": tokenizer_repo,
            "path": str(tokenizer_dir),
            "ready": has_tokenizer_files(tokenizer_dir),
        },
    }


def download_models(
    models: str | Sequence[str] | None = None,
    *,
    comet_dir: str | Path | None = None,
    metricx_dir: str | Path | None = None,
    tokenizer_dir: str | Path | None = None,
    endpoint: str | None = None,
    use_mirror: bool = True,
    force_download: bool = False,
) -> dict[str, Any]:
    """Download selected model files into the project directory.

    ``models`` accepts ``all``, ``comet``, ``metricx``, ``tokenizer``, or a
    comma-separated combination.  Returns a JSON-serializable summary.
    """
    selected = parse_model_selection(models)
    settings = get_settings()
    results: dict[str, dict[str, Any]] = {}

    if "comet" in selected:
        if comet_dir is not None:
            repo_id = COMET_REPO_ID
            target = _resolve_target_dir(comet_dir, default_comet_dir())
        else:
            repo_id, target = _resolve_model_source(
                settings.comet_model,
                default_name=DEFAULT_COMET_MODEL,
                default_dir_fn=default_comet_dir,
                default_repo_id=COMET_REPO_ID,
            )
        ready_before = find_comet_checkpoint(target) is not None
        if force_download or not ready_before:
            download_comet_model(
                target,
                repo_id=repo_id,
                endpoint=endpoint,
                use_mirror=use_mirror,
                force_download=force_download,
            )
        results["comet"] = {
            "status": (
                "redownloaded"
                if ready_before and force_download
                else "already_present"
                if ready_before
                else "downloaded"
            ),
            "repo_id": repo_id,
            "path": str(target),
        }

    if "metricx" in selected:
        if metricx_dir is not None:
            repo_id = METRICX_REPO_ID
            target = _resolve_target_dir(metricx_dir, default_metricx_dir())
        else:
            repo_id, target = _resolve_model_source(
                settings.metricx_model,
                default_name=DEFAULT_METRICX_MODEL,
                default_dir_fn=default_metricx_dir,
                default_repo_id=METRICX_REPO_ID,
            )
        ready_before = has_metricx_weights(target)
        if force_download or not ready_before:
            download_metricx_model(
                target,
                repo_id=repo_id,
                endpoint=endpoint,
                use_mirror=use_mirror,
                force_download=force_download,
            )
        results["metricx"] = {
            "status": (
                "redownloaded"
                if ready_before and force_download
                else "already_present"
                if ready_before
                else "downloaded"
            ),
            "repo_id": repo_id,
            "path": str(target),
        }

    if "tokenizer" in selected:
        if tokenizer_dir is not None:
            repo_id = METRICX_TOKENIZER_REPO_ID
            target = _resolve_target_dir(tokenizer_dir, default_metricx_tokenizer_dir())
        else:
            repo_id, target = _resolve_model_source(
                settings.metricx_tokenizer,
                default_name=DEFAULT_METRICX_TOKENIZER,
                default_dir_fn=default_metricx_tokenizer_dir,
                default_repo_id=METRICX_TOKENIZER_REPO_ID,
            )
        ready_before = has_tokenizer_files(target)
        if force_download or not ready_before:
            download_metricx_tokenizer(
                target,
                repo_id=repo_id,
                endpoint=endpoint,
                use_mirror=use_mirror,
                force_download=force_download,
            )
        results["tokenizer"] = {
            "status": (
                "redownloaded"
                if ready_before and force_download
                else "already_present"
                if ready_before
                else "downloaded"
            ),
            "repo_id": repo_id,
            "path": str(target),
        }

    return {
        "models": results,
        "endpoints": endpoint_candidates(endpoint, use_mirror),
        "use_mirror": use_mirror,
    }


PYPI_OFFICIAL = "https://pypi.org/simple"
PYPI_MIRRORS = (
    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "https://mirrors.aliyun.com/pypi/simple/",
)
PYTORCH_OFFICIAL_INDEX = "https://download.pytorch.org/whl"
PYTORCH_MIRROR = "https://mirrors.aliyun.com/pytorch-wheels"

AMD_WINDOWS_TORCH_VERSION = "2.9.1"
AMD_WINDOWS_ROCM_VERSION = "7.2.1"
AMD_WINDOWS_BASE = (
    f"https://repo.radeon.com/rocm/windows/rocm-rel-{AMD_WINDOWS_ROCM_VERSION}"
)
AMD_WINDOWS_URLS = (
    f"{AMD_WINDOWS_BASE}/rocm_sdk_core-{AMD_WINDOWS_ROCM_VERSION}-py3-none-win_amd64.whl",
    f"{AMD_WINDOWS_BASE}/rocm_sdk_devel-{AMD_WINDOWS_ROCM_VERSION}-py3-none-win_amd64.whl",
    f"{AMD_WINDOWS_BASE}/rocm_sdk_libraries_custom-{AMD_WINDOWS_ROCM_VERSION}-py3-none-win_amd64.whl",
    f"{AMD_WINDOWS_BASE}/rocm-{AMD_WINDOWS_ROCM_VERSION}.tar.gz",
    (
        f"{AMD_WINDOWS_BASE}/torch-{AMD_WINDOWS_TORCH_VERSION}%2Brocm{AMD_WINDOWS_ROCM_VERSION}"
        "-cp312-cp312-win_amd64.whl"
    ),
)

# Minimum NVIDIA driver and compute capability for each official PyTorch CUDA index.
# Torch versions are resolved dynamically from the selected index (latest available).
CUDA_REQUIREMENTS: dict[str, dict[str, Any]] = {
    "cuda118": {
        "min_driver": {"windows": (522, 6), "linux": (520, 61)},
        "min_compute": (3, 7),
    },
    "cuda126": {
        "min_driver": {"windows": (560, 76), "linux": (560, 35)},
        "min_compute": (5, 0),
    },
    "cuda128": {
        "min_driver": {"windows": (570, 65), "linux": (570, 26)},
        "min_compute": (7, 5),
    },
    "cuda130": {
        "min_driver": {"windows": (580, 0), "linux": (580, 65)},
        "min_compute": (7, 5),
    },
    "cuda132": {
        "min_driver": {"windows": (595, 0), "linux": (595, 0)},
        "min_compute": (7, 5),
    },
    "cuda134": {
        "min_driver": {"windows": (615, 0), "linux": (615, 0)},
        "min_compute": (7, 5),
    },
    "cuda135": {
        "min_driver": {"windows": (620, 0), "linux": (620, 0)},
        "min_compute": (7, 5),
    },
}

CUDA_PROFILE_ORDER = (
    "cuda135",
    "cuda134",
    "cuda132",
    "cuda130",
    "cuda128",
    "cuda126",
    "cuda118",
)

ROCM_PROFILE_ORDER = ("rocm7.2", "rocm7.1", "rocm7.0", "rocm6.4", "rocm6.3")

_MIRROR_VERSION_CACHE: dict[str, str | None] = {}

_SELF_TEST_SCRIPT = r"""
import json
import pathlib
import sys

target = pathlib.Path(sys.argv[1]).resolve()
backend = sys.argv[2]
sys.path.insert(0, str(target))
import torch

torch_path = pathlib.Path(torch.__file__).resolve()
if not torch_path.is_relative_to(target):
    raise RuntimeError(f"torch imported from unexpected location: {torch_path}")

if backend in ("cuda", "rocm"):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA/ROCm device is not available")
    if backend == "rocm" and not getattr(torch.version, "hip", None):
        raise RuntimeError("expected a ROCm/HIP build, but torch.version.hip is empty")
    if backend == "cuda" and getattr(torch.version, "hip", None):
        raise RuntimeError("expected a CUDA build, but torch is a ROCm/HIP build")
    device = "cuda"
    device_name = torch.cuda.get_device_name(0)
elif backend == "xpu":
    if not hasattr(torch, "xpu") or not torch.xpu.is_available() or torch.xpu.device_count() < 1:
        raise RuntimeError("Intel XPU device is not available")
    device = "xpu"
    device_name = torch.xpu.get_device_name(0)
elif backend == "mps":
    mps = getattr(torch.backends, "mps", None)
    if mps is None or not mps.is_available():
        raise RuntimeError("Apple MPS device is not available")
    device = "mps"
    device_name = "Apple GPU (MPS)"
elif backend == "cpu":
    device = "cpu"
    device_name = "CPU"
else:
    raise RuntimeError(f"unknown backend: {backend}")

x = torch.ones((32, 32), device=device, dtype=torch.float32)
y = x @ x
linear = torch.nn.Linear(8, 4).to(device=device)
out = linear(torch.ones((2, 8), device=device, dtype=torch.float32))
if device == "cuda":
    torch.cuda.synchronize()
elif device == "xpu":
    torch.xpu.synchronize()
elif device == "mps" and hasattr(torch, "mps"):
    torch.mps.synchronize()
value = float(y.sum().cpu()) + float(out.sum().cpu())
if not (value > 0):
    raise RuntimeError("device self-test produced an invalid result")

print("MOREMTQE_SELF_TEST=" + json.dumps({
    "torch_version": torch.__version__,
    "backend": backend,
    "device": device,
    "device_name": str(device_name),
    "torch_path": str(torch_path),
}))
"""


class BootstrapError(RuntimeError):
    """Raised when no usable PyTorch runtime can be prepared."""


class BootstrapCancelled(BootstrapError):
    """Raised when the user cancels an interactive operation."""


class InstallError(RuntimeError):
    """Raised when all sources for a backend profile failed."""


@dataclass(frozen=True)
class GPUDevice:
    vendor: str
    name: str
    driver: str = ""
    compute_cap: tuple[int, int] | None = None
    memory_mb: int | None = None
    arch: str = ""
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.compute_cap is not None:
            data["compute_cap"] = list(self.compute_cap)
        return data


@dataclass
class HardwareReport:
    os_name: str
    arch: str
    python_version: tuple[int, int]
    mac_version: str = ""
    os_version: str = ""
    cpu_name: str = ""
    devices: list[GPUDevice] = field(default_factory=list)
    amd_software_version: str = ""
    rocm_kfd_present: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["python_version"] = list(self.python_version)
        return data


@dataclass(frozen=True)
class BackendProfile:
    id: str
    label: str
    runtime_backend: str
    expected_local: str
    install_mode: str
    backend_key: str | None = None
    mirror_dir: str | None = None
    fixed_version: str | None = None

    def version_matches(self, version: str) -> bool:
        if self.fixed_version:
            return version == self.fixed_version
        if self.expected_local and self.expected_local not in version:
            return False
        return bool(version)


@dataclass
class BackendOption:
    profile: BackendProfile
    recommended: bool
    reason: str


@dataclass
class InstallCommand:
    name: str
    steps: list[list[str]]


@dataclass
class InstallResult:
    torch_version: str
    backend: str
    device: str
    device_name: str
    torch_path: str


def _parse_version(value: str | None) -> tuple[int, ...]:
    if not value:
        return ()
    numbers = re.findall(r"\d+", value)
    return tuple(int(item) for item in numbers[:4])


def _version_at_least(value: str | None, minimum: tuple[int, ...]) -> bool:
    parsed = _parse_version(value)
    if not parsed:
        return False
    while len(parsed) < len(minimum):
        parsed += (0,)
    return parsed[: len(minimum)] >= minimum


def _emit(stream: TextIO, message: str = "") -> None:
    print(message, file=stream, flush=True)


def _run_capture(args: list[str], timeout: float = 15) -> str | None:
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def _vendor_for_name(name: str) -> str:
    upper = name.upper()
    if any(token in upper for token in ("NVIDIA", "GEFORCE", "QUADRO", "TESLA")):
        return "nvidia"
    if any(token in upper for token in ("AMD", "RADEON", "ATI ")):
        return "amd"
    if "INTEL" in upper:
        return "intel"
    return "unknown"


def _find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    candidates: list[Path] = []
    if os.name == "nt":
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        candidates.extend(
            [
                Path(system_root) / "System32" / "nvidia-smi.exe",
                Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
            ]
        )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _parse_nvidia_smi(output: str) -> list[GPUDevice]:
    devices: list[GPUDevice] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        name = parts[0]
        driver = parts[1]
        compute_cap: tuple[int, int] | None = None
        memory_mb: int | None = None
        if len(parts) >= 3:
            match = re.match(r"^(\d+)\.(\d+)$", parts[2])
            if match:
                compute_cap = (int(match.group(1)), int(match.group(2)))
        if len(parts) >= 4:
            match = re.match(r"^(\d+)", parts[3])
            if match:
                memory_mb = int(match.group(1))
        devices.append(
            GPUDevice(
                vendor="nvidia",
                name=name,
                driver=driver,
                compute_cap=compute_cap,
                memory_mb=memory_mb,
                raw=line,
            )
        )
    return devices


def _detect_nvidia_devices() -> list[GPUDevice]:
    smi = _find_nvidia_smi()
    if not smi:
        return []
    output = _run_capture(
        [
            smi,
            "--query-gpu=name,driver_version,compute_cap,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if output:
        devices = _parse_nvidia_smi(output)
        if devices:
            return devices
    output = _run_capture(
        [smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"]
    )
    return _parse_nvidia_smi(output or "")


def _parse_windows_report(data: dict[str, Any]) -> tuple[
    str, list[GPUDevice], str, str
]:
    video_raw = data.get("video") or []
    if isinstance(video_raw, dict):
        video_raw = [video_raw]
    devices: list[GPUDevice] = []
    for item in video_raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or item.get("name") or "").strip()
        driver = str(item.get("DriverVersion") or item.get("driverVersion") or "").strip()
        if not name:
            continue
        vendor = _vendor_for_name(name)
        if vendor == "unknown":
            continue
        devices.append(GPUDevice(vendor=vendor, name=name, driver=driver))
    cpu_name = str(data.get("cpu") or "").strip()
    amd_version = str(data.get("amdVersion") or "").strip()
    os_version = str(data.get("osVersion") or platform.version()).strip()
    return cpu_name, devices, amd_version, os_version


def _detect_windows_report() -> tuple[str, list[GPUDevice], str, str]:
    shell = shutil.which("powershell") or shutil.which("pwsh")
    if not shell:
        return "", [], "", platform.version()
    script = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "$ErrorActionPreference='SilentlyContinue'; "
        "$v = @(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion); "
        "$c = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name; "
        "$amd = $null; "
        "foreach ($p in @('HKLM:\\SOFTWARE\\AMD\\CN','HKLM:\\SOFTWARE\\WOW6432Node\\AMD\\CN')) { "
        "  try { $x = Get-ItemProperty -Path $p -ErrorAction Stop; "
        "    foreach ($n in @('RadeonSoftwareVersion','RadeonSoftwareVersionString')) { "
        "      if ($x.$n) { $amd = [string]$x.$n; break } }; if ($amd) { break } "
        "  } catch {} }; "
        "$os = Get-CimInstance Win32_OperatingSystem | Select-Object -First 1 -ExpandProperty Version; "
        "[pscustomobject]@{video=$v;cpu=$c;amdVersion=$amd;osVersion=$os} | "
        "ConvertTo-Json -Depth 5 -Compress"
    )
    output = _run_capture(
        [shell, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script], timeout=20
    )
    if not output:
        return "", [], "", platform.version()
    try:
        data = json.loads(output)
    except ValueError:
        return "", [], "", platform.version()
    if not isinstance(data, dict):
        return "", [], "", platform.version()
    return _parse_windows_report(data)


def _detect_linux_report() -> tuple[str, list[GPUDevice], bool]:
    cpu_name = ""
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        for line in cpuinfo.splitlines():
            if line.lower().startswith("model name"):
                cpu_name = line.split(":", 1)[-1].strip()
                break
    except OSError:
        pass

    devices: list[GPUDevice] = []
    lspci = shutil.which("lspci")
    if lspci:
        output = _run_capture([lspci, "-nn"])
        for line in (output or "").splitlines():
            upper = line.upper()
            if not any(token in upper for token in (" VGA", " 3D", " DISPLAY")):
                continue
            vendor = _vendor_for_name(line)
            if vendor == "unknown":
                continue
            devices.append(GPUDevice(vendor=vendor, name=line.strip(), raw=line.strip()))

    # Fall back to sysfs vendor detection when lspci is unavailable.
    if not devices:
        for vendor_file in Path("/sys/class/drm").glob("card*/device/vendor"):
            try:
                vendor_id = vendor_file.read_text(encoding="ascii").strip().lower()
            except OSError:
                continue
            vendor = {"0x1002": "amd", "0x10de": "nvidia", "0x8086": "intel"}.get(vendor_id)
            if vendor:
                devices.append(GPUDevice(vendor=vendor, name=f"{vendor} GPU (sysfs)"))

    kfd_present = Path("/dev/kfd").exists() and Path("/dev/dri").exists()
    return cpu_name, devices, kfd_present


def _detect_cpu_name() -> str:
    if sys.platform == "darwin":
        return (_run_capture(["sysctl", "-n", "machdep.cpu.brand_string"]) or "").strip()
    if os.name == "nt":
        return os.environ.get("PROCESSOR_IDENTIFIER", "").strip()
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return platform.processor()
    for line in cpuinfo.splitlines():
        if line.lower().startswith("model name"):
            return line.split(":", 1)[-1].strip()
    return platform.processor()


def detect_hardware() -> HardwareReport:
    """Detect OS, Python, CPU and supported/unrecognized GPUs."""
    system = platform.system().lower()
    os_name = {"windows": "windows", "linux": "linux", "darwin": "darwin"}.get(
        system, system
    )
    report = HardwareReport(
        os_name=os_name,
        arch=platform.machine().lower(),
        python_version=(sys.version_info.major, sys.version_info.minor),
        mac_version=platform.mac_ver()[0] if os_name == "darwin" else "",
        os_version=platform.version(),
        cpu_name=_detect_cpu_name(),
    )

    nvidia_smi_devices = _detect_nvidia_devices() if os_name in ("windows", "linux") else []
    video_devices: list[GPUDevice] = []
    if os_name == "windows":
        cpu_name, video_devices, amd_version, os_version = _detect_windows_report()
        if cpu_name:
            report.cpu_name = cpu_name
        report.amd_software_version = amd_version
        report.os_version = os_version
    elif os_name == "linux":
        cpu_name, video_devices, kfd_present = _detect_linux_report()
        if cpu_name:
            report.cpu_name = cpu_name
        report.rocm_kfd_present = kfd_present

    # Prefer the detailed nvidia-smi record; keep Windows video records for
    # non-NVIDIA vendors and as a fallback when nvidia-smi is unavailable.
    devices: list[GPUDevice] = list(nvidia_smi_devices)
    if nvidia_smi_devices:
        video_devices = [device for device in video_devices if device.vendor != "nvidia"]
    devices.extend(video_devices)
    report.devices = devices

    if os_name == "windows" and any(d.vendor == "nvidia" for d in devices):
        if not nvidia_smi_devices:
            report.notes.append(
                "检测到 NVIDIA 显卡，但 nvidia-smi 不可用，无法判断驱动与 CUDA 兼容性；将使用 CPU。"
            )
    if os_name == "darwin" and report.arch not in ("arm64", "aarch64"):
        report.notes.append("当前为 Intel Mac，不支持 MPS 加速；将使用 CPU。")
    return report


def _profile_catalog(os_name: str) -> dict[str, BackendProfile]:
    cpu = BackendProfile(
        id="cpu",
        label=(
            "CPU（PyPI 最新 PyTorch）"
            if os_name == "darwin"
            else "CPU（最新 PyTorch CPU 版）"
        ),
        runtime_backend="cpu",
        expected_local="" if os_name == "darwin" else "+cpu",
        install_mode="pypi" if os_name == "darwin" else "pytorch_index",
        backend_key=None if os_name == "darwin" else "cpu",
        mirror_dir=None if os_name == "darwin" else "cpu",
    )
    profiles: dict[str, BackendProfile] = {"cpu": cpu}
    if os_name == "darwin":
        profiles["mps"] = BackendProfile(
            id="mps",
            label="Apple MPS（PyPI 最新 PyTorch）",
            runtime_backend="mps",
            expected_local="",
            install_mode="pypi",
        )
    if os_name in ("windows", "linux"):
        profiles["xpu"] = BackendProfile(
            id="xpu",
            label="Intel XPU（最新 PyTorch XPU 版）",
            runtime_backend="xpu",
            expected_local="+xpu",
            install_mode="pytorch_index",
            backend_key="xpu",
            mirror_dir="xpu",
        )
        cuda_display = {
            "cuda118": "11.8",
            "cuda126": "12.6",
            "cuda128": "12.8",
            "cuda130": "13.0",
            "cuda132": "13.2",
            "cuda134": "13.4",
            "cuda135": "13.5",
        }
        for profile_id in CUDA_PROFILE_ORDER:
            suffix = profile_id[4:]
            profiles[profile_id] = BackendProfile(
                id=profile_id,
                label=f"NVIDIA CUDA {cuda_display[profile_id]}（最新 PyTorch cu{suffix}）",
                runtime_backend="cuda",
                expected_local=f"+cu{suffix}",
                install_mode="pytorch_index",
                backend_key=f"cu{suffix}",
                mirror_dir=f"cu{suffix}",
            )
    if os_name == "linux":
        for profile_id in ROCM_PROFILE_ORDER:
            version = profile_id[4:]
            profiles[profile_id] = BackendProfile(
                id=profile_id,
                label=f"AMD ROCm {version} / Linux（最新 PyTorch {profile_id} 版）",
                runtime_backend="rocm",
                expected_local=f"+{profile_id}",
                install_mode="pytorch_index",
                backend_key=profile_id,
                mirror_dir=profile_id,
            )
    if os_name == "windows":
        profiles["rocm-windows"] = BackendProfile(
            id="rocm-windows",
            label=(
                f"AMD ROCm {AMD_WINDOWS_ROCM_VERSION} / Windows"
                f"（AMD 官方 torch {AMD_WINDOWS_TORCH_VERSION}+rocm{AMD_WINDOWS_ROCM_VERSION}）"
            ),
            runtime_backend="rocm",
            expected_local=f"+rocm{AMD_WINDOWS_ROCM_VERSION}",
            install_mode="direct_amd_windows",
            backend_key=None,
            mirror_dir=None,
            fixed_version=(
                f"{AMD_WINDOWS_TORCH_VERSION}+rocm{AMD_WINDOWS_ROCM_VERSION}"
            ),
        )
    return profiles


def get_profile(profile_id: str, os_name: str | None = None) -> BackendProfile:
    """Return a profile by id for the specified/future-running platform."""
    catalog = _profile_catalog(os_name or ("windows" if os.name == "nt" else "linux"))
    try:
        return catalog[profile_id]
    except KeyError as exc:
        raise BootstrapError(f"未知 PyTorch 后端配置：{profile_id}") from exc


def _intel_xpu_supported(name: str, cpu_name: str) -> bool:
    upper = name.upper()
    if "ARC" in upper and "INTEL" in upper:
        return True
    if "INTEL" not in upper or "GRAPHICS" not in upper:
        return False
    if any(token in upper for token in ("UHD", " HD GRAPHICS", "IRIS")):
        return False
    cpu_upper = cpu_name.upper()
    return "CORE" in cpu_upper and "ULTRA" in cpu_upper


def _amd_linux_supported(device: GPUDevice) -> bool:
    upper = device.name.upper()
    if any(token in upper for token in ("INSTINCT", "RADEON VII", "RADEON PRO W", "RADEON PRO VII")):
        return True
    if re.search(r"RADEON(?:\s+RX)?\s+(?:6|7|9)\d{3}\b", upper):
        return True
    if re.search(r"RADEON\s+[78]\d{2}M\b", upper):
        return True
    return False


def _amd_windows_supported(device: GPUDevice, cpu_name: str) -> bool:
    combined = f"{device.name} {cpu_name}".upper()
    patterns = (
        r"\bRX\s*9070\b",
        r"\bRX\s*9060\b",
        r"\bRX\s*7900\s*XTX\b",
        r"\bRX\s*7700\b",
        r"\bR9700\b",
        r"\bW7900\b",
        r"\bRYZEN\s*AI\s*MAX",
        r"\bRYZEN\s*AI\s*9\s*HX\s*3\d{2}\b",
    )
    return any(re.search(pattern, combined) for pattern in patterns)


def build_backend_options(report: HardwareReport) -> tuple[list[BackendOption], list[str]]:
    """Return supported backend options (recommended first) and explanatory notes."""
    catalog = _profile_catalog(report.os_name)
    options: list[BackendOption] = []
    notes = list(report.notes)
    added: set[str] = set()

    nvidia_devices = [device for device in report.devices if device.vendor == "nvidia"]
    if nvidia_devices and report.os_name in ("windows", "linux"):
        detailed = [device for device in nvidia_devices if device.compute_cap is not None]
        if not detailed:
            notes.append("NVIDIA 显卡缺少 nvidia-smi 驱动/架构信息，无法安全选择 CUDA。")
        else:
            for profile_id in CUDA_PROFILE_ORDER:
                requirement = CUDA_REQUIREMENTS[profile_id]
                min_driver = requirement["min_driver"][report.os_name]
                supported_devices = [
                    device
                    for device in detailed
                    if _version_at_least(device.driver, min_driver)
                    and tuple(device.compute_cap or (0, 0)) >= requirement["min_compute"]
                ]
                if supported_devices:
                    device = max(
                        supported_devices,
                        key=lambda item: item.compute_cap or (0, 0),
                    )
                    options.append(
                        BackendOption(
                            profile=catalog[profile_id],
                            recommended=False,
                            reason=(
                                f"{device.name}，驱动 {device.driver}，"
                                f"计算能力 {device.compute_cap[0]}.{device.compute_cap[1]}"
                            ),
                        )
                    )
                    added.add(profile_id)
            if not any(profile_id in added for profile_id in CUDA_PROFILE_ORDER):
                notes.append("NVIDIA 显卡驱动或架构过低，没有官方支持的 CUDA wheel；将使用 CPU。")

    if report.os_name in ("windows", "linux") and "xpu" in catalog:
        intel_supported = [
            device
            for device in report.devices
            if device.vendor == "intel"
            and _intel_xpu_supported(device.name, report.cpu_name)
        ]
        if intel_supported:
            device = intel_supported[0]
            options.append(
                BackendOption(
                    profile=catalog["xpu"],
                    recommended=False,
                    reason=f"{device.name}（Intel Arc/Core Ultra XPU）",
                )
            )
            added.add("xpu")
        elif any(device.vendor == "intel" for device in report.devices):
            notes.append(
                "检测到 Intel 显卡，但不属于官方 XPU 支持范围（Arc / Core Ultra）；该显卡不会使用 XPU。"
            )

    if report.os_name == "darwin" and report.arch in ("arm64", "aarch64"):
        if _version_at_least(report.mac_version, (12, 3)):
            options.append(
                BackendOption(
                    profile=catalog["mps"],
                    recommended=False,
                    reason=f"Apple Silicon，macOS {report.mac_version or '12.3+'}",
                )
            )
            added.add("mps")
        else:
            notes.append("macOS 版本低于 12.3，无法使用 MPS；将使用 CPU。")

    amd_devices = [device for device in report.devices if device.vendor == "amd"]
    if report.os_name == "linux":
        supported = [device for device in amd_devices if _amd_linux_supported(device)]
        if supported and report.rocm_kfd_present:
            for profile_id in ROCM_PROFILE_ORDER:
                if profile_id not in catalog:
                    continue
                options.append(
                    BackendOption(
                        profile=catalog[profile_id],
                        recommended=False,
                        reason=f"{supported[0].name}（检测到 /dev/kfd）",
                    )
                )
                added.add(profile_id)
        elif supported and not report.rocm_kfd_present:
            notes.append("检测到 AMD 显卡，但缺少 /dev/kfd 或 amdgpu 内核驱动；ROCm 不可用。")
        elif amd_devices:
            notes.append("检测到 AMD 显卡，但不在当前 ROCm 支持列表；将使用 CPU。")

    if report.os_name == "windows" and "rocm-windows" in catalog:
        supported = [device for device in amd_devices if _amd_windows_supported(device, report.cpu_name)]
        win11 = _version_at_least(report.os_version, (10, 0, 22000))
        driver_ok = _version_at_least(report.amd_software_version, (26, 2, 2))
        python_ok = report.python_version[:2] == (3, 12)
        if supported and win11 and driver_ok and python_ok:
            options.append(
                BackendOption(
                    profile=catalog["rocm-windows"],
                    recommended=False,
                    reason=(
                        f"{supported[0].name}，Adrenalin {report.amd_software_version}，"
                        "Windows 11，Python 3.12"
                    ),
                )
            )
            added.add("rocm-windows")
        elif supported:
            missing: list[str] = []
            if not win11:
                missing.append("Windows 11")
            if not driver_ok:
                missing.append("Adrenalin 26.2.2+")
            if not python_ok:
                missing.append("Python 3.12")
            notes.append(
                "检测到受支持的 AMD 显卡，但缺少 ROCm Windows 条件："
                + "、".join(missing)
                + "；将使用 CPU。"
            )
        elif amd_devices:
            notes.append("检测到 AMD 显卡，但不在 ROCm Windows 官方支持列表；将使用 CPU。")

    if options:
        options[0].recommended = True
    options.append(
        BackendOption(
            profile=catalog["cpu"],
            recommended=not options,
            reason="通用 CPU 回退，兼容所有平台",
        )
    )
    return options, notes


def _installer_prefix(
    uv_exe: str | None,
    python_exe: str,
    staging: str | Path,
) -> tuple[str, list[str]]:
    if uv_exe:
        return "uv", [
            uv_exe,
            "pip",
            "install",
            "--python",
            python_exe,
            "--target",
            str(staging),
        ]
    return "pip", [
        python_exe,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--target",
        str(staging),
    ]


def _torch_spec(torch_version: str | None) -> str:
    value = (torch_version or "").strip()
    return f"torch=={value}" if value else "torch"


def _fetch_text(url: str, timeout: float = 20, retries: int = 2) -> str | None:
    last_error: Exception | None = None
    for _ in range(retries):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "MoreMTQE-setup/2.5"},
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read().decode("utf-8", errors="replace")
        except (OSError, urllib.error.URLError) as exc:
            last_error = exc
    _ = last_error
    return None


def _wheel_platform_matches(platform_tag: str, os_name: str, arch: str) -> bool:
    tag = platform_tag.lower()
    arch_norm = arch.lower()
    if os_name == "windows":
        if arch_norm in ("amd64", "x86_64", "x64"):
            return tag == "win_amd64"
        if arch_norm in ("arm64", "aarch64"):
            return tag == "win_arm64"
        return False
    if os_name == "linux":
        if arch_norm in ("x86_64", "amd64"):
            return "x86_64" in tag and ("manylinux" in tag or "linux_x86_64" in tag)
        if arch_norm in ("aarch64", "arm64"):
            return "aarch64" in tag and "manylinux" in tag
        return False
    return False


def _parse_latest_mirror_torch_version(
    index_html: str,
    profile: BackendProfile,
    *,
    python_version: tuple[int, int],
    os_name: str,
    arch: str,
    requested_version: str | None = None,
) -> str | None:
    python_tag = f"cp{python_version[0]}{python_version[1]}"
    best_key: tuple[int, ...] | None = None
    best_version: str | None = None
    for href in re.findall(r"""href=["']([^"']+)["']""", index_html, flags=re.IGNORECASE):
        raw = html.unescape(href).split("#", 1)[0].split("?", 1)[0]
        raw = urllib.parse.unquote(raw)
        name = Path(raw).name
        if not name.startswith("torch-") or not name.endswith(".whl"):
            continue
        parts = name[:-4].split("-")
        if len(parts) < 5 or parts[0] != "torch":
            continue
        version = parts[1]
        if parts[2] != python_tag or parts[3] != python_tag:
            continue
        platform_tag = "-".join(parts[4:])
        if not _wheel_platform_matches(platform_tag, os_name, arch):
            continue
        if profile.expected_local and not version.endswith(profile.expected_local):
            continue
        if requested_version:
            requested = requested_version.strip()
            if "+" in requested:
                if version != requested:
                    continue
            elif version.split("+", 1)[0] != requested:
                continue
        base_version = version.split("+", 1)[0]
        key = _parse_version(base_version)
        if best_key is None or key > best_key:
            best_key = key
            best_version = version
    return best_version


def resolve_mirror_torch_version(
    profile: BackendProfile,
    *,
    requested_version: str | None = None,
    python_version: tuple[int, int] | None = None,
    os_name: str | None = None,
    arch: str | None = None,
    timeout: float = 20,
) -> str | None:
    """Resolve the newest torch wheel available on the configured mirror."""
    if profile.install_mode != "pytorch_index" or not profile.mirror_dir:
        return None
    py_version = python_version or (sys.version_info.major, sys.version_info.minor)
    system = platform.system().lower()
    platform_name = {"windows": "windows", "linux": "linux", "darwin": "darwin"}.get(
        system, system
    )
    platform_os = os_name or platform_name
    platform_arch = arch or platform.machine().lower()
    cache_key = "|".join(
        [
            profile.mirror_dir,
            f"{py_version[0]}.{py_version[1]}",
            platform_os,
            platform_arch,
            requested_version or "",
        ]
    )
    if cache_key in _MIRROR_VERSION_CACHE:
        return _MIRROR_VERSION_CACHE[cache_key]
    url = f"{PYTORCH_MIRROR}/{profile.mirror_dir}/"
    index_html = _fetch_text(url, timeout=timeout)
    if not index_html:
        _MIRROR_VERSION_CACHE[cache_key] = None
        return None
    version = _parse_latest_mirror_torch_version(
        index_html,
        profile,
        python_version=py_version,
        os_name=platform_os,
        arch=platform_arch,
        requested_version=requested_version,
    )
    _MIRROR_VERSION_CACHE[cache_key] = version
    return version


def build_official_install_command(
    profile: BackendProfile,
    *,
    uv_exe: str | None,
    python_exe: str,
    staging: str | Path,
    torch_version: str | None = None,
) -> InstallCommand:
    kind, prefix = _installer_prefix(uv_exe, python_exe, staging)
    spec = _torch_spec(torch_version)
    if profile.install_mode == "pytorch_index":
        if not profile.backend_key:
            raise BootstrapError(f"后端配置缺少 index 名称：{profile.id}")
        index_url = f"{PYTORCH_OFFICIAL_INDEX}/{profile.backend_key}"
        if kind == "uv":
            args = [*prefix, "--default-index", index_url, spec]
        else:
            args = [
                *prefix,
                "--index-url",
                index_url,
                "--extra-index-url",
                PYPI_OFFICIAL,
                spec,
            ]
        return InstallCommand(
            name=f"PyTorch 官方源（{profile.backend_key}）",
            steps=[args],
        )
    if profile.install_mode == "pypi":
        if kind == "uv":
            args = [*prefix, "--default-index", PYPI_OFFICIAL, spec]
        else:
            args = [*prefix, spec]
        return InstallCommand(name="PyPI 官方源", steps=[args])
    raise BootstrapError(f"不支持的安装模式：{profile.install_mode}")


def build_mirror_install_commands(
    profile: BackendProfile,
    *,
    uv_exe: str | None,
    python_exe: str,
    staging: str | Path,
    torch_version: str | None = None,
    mirror_version: str | None = None,
) -> list[InstallCommand]:
    kind, prefix = _installer_prefix(uv_exe, python_exe, staging)
    if profile.install_mode == "pypi":
        spec = _torch_spec(torch_version)
        commands: list[InstallCommand] = []
        for mirror_index in PYPI_MIRRORS:
            if kind == "uv":
                args = [*prefix, "--default-index", mirror_index, spec]
            else:
                args = [*prefix, "--index-url", mirror_index, spec]
            host = mirror_index.split("/")[2]
            commands.append(InstallCommand(name=f"PyPI 镜像源 {host}", steps=[args]))
        return commands
    if profile.install_mode != "pytorch_index" or not profile.mirror_dir:
        return []
    if not mirror_version:
        return []
    spec = f"torch=={mirror_version}"
    links = f"{PYTORCH_MIRROR}/{profile.mirror_dir}/"
    commands = []
    for mirror_index in PYPI_MIRRORS:
        if kind == "uv":
            args = [
                *prefix,
                "--default-index",
                mirror_index,
                "--find-links",
                links,
                spec,
            ]
        else:
            args = [
                *prefix,
                "--index-url",
                mirror_index,
                "--find-links",
                links,
                spec,
            ]
        host = mirror_index.split("/")[2]
        commands.append(
            InstallCommand(
                name=f"PyTorch 镜像源（{profile.mirror_dir}）+ {host}",
                steps=[args],
            )
        )
    return commands


def build_install_commands(
    profile: BackendProfile,
    *,
    uv_exe: str | None,
    python_exe: str,
    staging: str | Path,
    torch_version: str | None = None,
    mirror_version: str | None = None,
) -> list[InstallCommand]:
    """Plan official-first and mirror-fallback installation commands."""
    kind, prefix = _installer_prefix(uv_exe, python_exe, staging)
    if profile.install_mode == "direct_amd_windows":
        sdk_urls = list(AMD_WINDOWS_URLS[:-1])
        torch_url = AMD_WINDOWS_URLS[-1]
        return [
            InstallCommand(
                name=f"AMD 官方 ROCm {AMD_WINDOWS_ROCM_VERSION} 源",
                steps=[
                    [*prefix, "--no-deps", *sdk_urls],
                    [*prefix, torch_url],
                ],
            ),
            InstallCommand(
                name=f"AMD ROCm {AMD_WINDOWS_ROCM_VERSION} + PyPI 镜像依赖",
                steps=[
                    [*prefix, "--no-deps", *sdk_urls],
                    [*prefix, "--default-index", PYPI_MIRRORS[0], torch_url]
                    if kind == "uv"
                    else [*prefix, "--index-url", PYPI_MIRRORS[0], torch_url],
                ],
            ),
            InstallCommand(
                name=f"AMD ROCm {AMD_WINDOWS_ROCM_VERSION} + PyPI 镜像依赖（备用）",
                steps=[
                    [*prefix, "--no-deps", *sdk_urls],
                    [*prefix, "--default-index", PYPI_MIRRORS[1], torch_url]
                    if kind == "uv"
                    else [*prefix, "--index-url", PYPI_MIRRORS[1], torch_url],
                ],
            ),
        ]
    commands = [
        build_official_install_command(
            profile,
            uv_exe=uv_exe,
            python_exe=python_exe,
            staging=staging,
            torch_version=torch_version,
        )
    ]
    commands.extend(
        build_mirror_install_commands(
            profile,
            uv_exe=uv_exe,
            python_exe=python_exe,
            staging=staging,
            torch_version=torch_version,
            mirror_version=mirror_version,
        )
    )
    return commands


def _stream_supports_fileno(stream: TextIO) -> bool:
    try:
        stream.fileno()
        return True
    except (AttributeError, OSError, ValueError):
        return False


def run_process(args: list[str], stream: TextIO) -> int:
    """Run an installer command, streaming progress, and cancel the child on Ctrl+C."""
    try:
        if _stream_supports_fileno(stream):
            process = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT)
            try:
                return process.wait()
            except KeyboardInterrupt:
                with contextlib.suppress(OSError):
                    process.terminate()
                with contextlib.suppress(Exception):
                    process.wait(timeout=5)
                raise
        process = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        _emit(stream, f"安装命令不存在：{exc}")
        return 127
    except OSError as exc:
        _emit(stream, f"启动安装命令失败：{exc}")
        return 1

    try:
        output, _ = process.communicate()
    except KeyboardInterrupt:
        with contextlib.suppress(OSError):
            process.terminate()
        with contextlib.suppress(Exception):
            process.communicate(timeout=5)
        raise
    if output:
        _emit(stream, output.rstrip())
    return process.returncode


def _extra_pythonpath(target: Path) -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(target) + (os.pathsep + existing if existing else "")
    env.setdefault("PYTHONNOUSERSITE", "1")
    return env


def verify_target(
    target: str | Path,
    profile: BackendProfile,
    python_exe: str,
    timeout: float = 300,
) -> InstallResult | dict[str, Any]:
    """Verify the isolated target in a clean child interpreter."""
    target_path = Path(target).resolve()
    try:
        result = subprocess.run(
            [python_exe, "-c", _SELF_TEST_SCRIPT, str(target_path), profile.runtime_backend],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_extra_pythonpath(target_path),
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": f"自检进程无法运行：{exc}"}

    payload: dict[str, Any] | None = None
    for line in (result.stdout or "").splitlines():
        if line.startswith("MOREMTQE_SELF_TEST="):
            with contextlib.suppress(ValueError):
                payload = json.loads(line.split("=", 1)[1])
            break
    if result.returncode != 0 or not isinstance(payload, dict):
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        message = detail[-1] if detail else f"退出码 {result.returncode}"
        return {"ok": False, "error": f"自检失败：{message}"}

    torch_version = str(payload.get("torch_version") or "")
    if not profile.version_matches(torch_version):
        expected = (
            profile.fixed_version
            or (
                f"版本后缀 {profile.expected_local}"
                if profile.expected_local
                else "任意可用 torch 版本"
            )
        )
        return {
            "ok": False,
            "error": f"自检版本不匹配：期望 {expected}，实际 {torch_version}",
        }
    return InstallResult(
        torch_version=torch_version,
        backend=str(payload.get("backend") or profile.runtime_backend),
        device=str(payload.get("device") or profile.runtime_backend),
        device_name=str(payload.get("device_name") or ""),
        torch_path=str(payload.get("torch_path") or ""),
    )


def find_main_torch_artifacts() -> list[Path]:
    """Find torch files inside the project virtual environment (not target dirs)."""
    artifacts: list[Path] = []
    for site_dir in main_site_packages_dirs():
        if not site_dir.is_dir():
            continue
        for entry in site_dir.iterdir():
            name = entry.name
            is_torch_dir = name in ("torch", "torchgen", "functorch")
            is_torch_dist = name.startswith("torch-") and (
                name.endswith(".dist-info") or name.endswith(".egg-info")
            ) or name.startswith("functorch-") and (
                name.endswith(".dist-info") or name.endswith(".egg-info")
            )
            if is_torch_dir or is_torch_dist:
                artifacts.append(entry)
    return artifacts


def _remove_path(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        with contextlib.suppress(OSError):
            path.unlink()


def uninstall_main_torch(
    uv_exe: str | None,
    python_exe: str,
    stream: TextIO,
) -> bool:
    """Remove a torch copy installed in the project venv once a target is ready."""
    artifacts = find_main_torch_artifacts()
    if not artifacts:
        return False
    _emit(stream, "[MoreMTQE] 检测到项目环境中已有 torch，先卸载以免占用/覆盖安装位...")
    if uv_exe:
        run_process([uv_exe, "pip", "uninstall", "--python", python_exe, "torch"], stream)
    else:
        run_process([python_exe, "-m", "pip", "uninstall", "-y", "torch"], stream)
    for path in find_main_torch_artifacts():
        _remove_path(path)
    leftovers = find_main_torch_artifacts()
    if leftovers:
        raise BootstrapError(
            "无法清理项目环境中的旧 torch：" + "，".join(str(path) for path in leftovers)
        )
    return True


def _remove_tree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def prune_runtime(root: Path, active_path: Path | None) -> None:
    """Delete old/uninstalled torch builds and staging directories."""
    backends_dir = root / "backends"
    if backends_dir.is_dir():
        active_resolved = active_path.resolve() if active_path else None
        for child in backends_dir.iterdir():
            if active_resolved is not None and child.resolve() == active_resolved:
                continue
            _remove_tree(child)
    staging_dir = root / "staging"
    if staging_dir.is_dir():
        for child in staging_dir.iterdir():
            _remove_tree(child)


class _BootstrapLock:
    def __init__(self, root: Path, timeout: float = 120.0) -> None:
        self.path = root / "bootstrap.lock"
        self.timeout = timeout
        self._fd: int | None = None

    def __enter__(self) -> _BootstrapLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                self._fd = os.open(
                    self.path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o600,
                )
                os.write(self._fd, f"{os.getpid()}\n".encode("ascii"))
                return self
            except FileExistsError:
                try:
                    age = time.time() - self.path.stat().st_mtime
                except OSError:
                    age = 0
                if age > 3600:
                    with contextlib.suppress(OSError):
                        self.path.unlink()
                    continue
                if time.monotonic() > deadline:
                    raise BootstrapError(
                        f"另一个 MoreMTQE 安装进程正在运行：{self.path}"
                    ) from None
                time.sleep(0.5)
            except OSError as exc:
                raise BootstrapError(f"无法创建安装锁：{exc}") from exc

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._fd is not None:
            with contextlib.suppress(OSError):
                os.close(self._fd)
            self._fd = None
        with contextlib.suppress(OSError):
            self.path.unlink()


def _commit_target(
    *,
    root: Path,
    target_dir: Path,
    target_id: str,
    profile: BackendProfile,
    result: InstallResult,
    report: HardwareReport,
    notes: list[str],
    uv_exe: str | None,
    python_exe: str,
    stream: TextIO,
) -> dict[str, Any]:
    state = load_state(root)
    active_entry: dict[str, Any] = {
        "id": target_id,
        "profile": profile.id,
        "label": profile.label,
        "runtime_backend": profile.runtime_backend,
        "torch_version": result.torch_version,
        "expected_local": profile.expected_local,
        "torch_backend": profile.backend_key,
        "device": result.device,
        "device_name": result.device_name,
        "path": target_dir.relative_to(root).as_posix(),
        "verified_at": datetime.now(UTC).isoformat(),
        "python": f"{report.python_version[0]}.{report.python_version[1]}",
        "platform": f"{report.os_name}-{report.arch}",
    }
    new_state = {
        **state,
        "schema": 1,
        "active": active_entry,
        "hardware": report.to_dict(),
        "notes": notes,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    try:
        save_state(new_state, root)
    except Exception:
        _remove_tree(target_dir)
        raise

    try:
        # The new build is verified and recorded as active before the old
        # project-venv torch copy is removed.  If removal fails, roll back the
        # state pointer; the next startup also re-runs cleanup for an active
        # target, so a crash between these steps is self-healing.
        uninstall_main_torch(uv_exe, python_exe, stream)
    except Exception:
        with contextlib.suppress(Exception):
            save_state(state, root)
        _remove_tree(target_dir)
        raise

    prune_runtime(root, target_dir)
    return new_state


def _install_profile(
    *,
    profile: BackendProfile,
    report: HardwareReport,
    notes: list[str],
    root: Path,
    uv_exe: str | None,
    python_exe: str,
    stream: TextIO,
    torch_version: str | None = None,
) -> dict[str, Any]:
    target_id = f"{profile.id}-{uuid.uuid4().hex[:8]}"
    target_dir = root / "backends" / target_id
    if profile.install_mode == "direct_amd_windows":
        attempts = build_install_commands(
            profile,
            uv_exe=uv_exe,
            python_exe=python_exe,
            staging=target_dir,
            torch_version=torch_version,
        )
        mirror_ready = True
    else:
        attempts = [
            build_official_install_command(
                profile,
                uv_exe=uv_exe,
                python_exe=python_exe,
                staging=target_dir,
                torch_version=torch_version,
            )
        ]
        if profile.install_mode == "pypi":
            attempts.extend(
                build_mirror_install_commands(
                    profile,
                    uv_exe=uv_exe,
                    python_exe=python_exe,
                    staging=target_dir,
                    torch_version=torch_version,
                )
            )
        mirror_ready = profile.install_mode != "pytorch_index" or not profile.mirror_dir
    last_error = ""
    while attempts:
        planned_command = attempts.pop(0)
        _remove_tree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        label = planned_command.name
        _emit(stream, f"[MoreMTQE] 正在安装 {profile.label} · {label} ...")
        committed = False
        try:
            failed = False
            for step in planned_command.steps:
                code = run_process(step, stream)
                if code != 0:
                    last_error = f"{label} 失败，退出码 {code}"
                    failed = True
                    break
            if not failed:
                verification = verify_target(target_dir, profile, python_exe)
                if isinstance(verification, InstallResult):
                    try:
                        state = _commit_target(
                            root=root,
                            target_dir=target_dir,
                            target_id=target_id,
                            profile=profile,
                            result=verification,
                            report=report,
                            notes=notes,
                            uv_exe=uv_exe,
                            python_exe=python_exe,
                            stream=stream,
                        )
                    except Exception as exc:  # noqa: BLE001
                        raise InstallError(f"提交新 PyTorch 环境失败：{exc}") from exc
                    committed = True
                    _emit(
                        stream,
                        f"[MoreMTQE] 自检通过：{verification.torch_version}，"
                        f"设备 {verification.device_name}",
                    )
                    return state
                last_error = str(verification.get("error") or "自检失败")
                _emit(stream, f"[MoreMTQE] {label} 自检失败：{last_error}")
            else:
                _emit(stream, f"[MoreMTQE] {label} 安装失败。")
        except KeyboardInterrupt:
            _remove_tree(target_dir)
            with contextlib.suppress(Exception):
                prune_runtime(root, active_path_from_state(root))
            raise
        finally:
            if not committed:
                _remove_tree(target_dir)

        if not attempts and not mirror_ready:
            mirror_ready = True
            mirror_version = resolve_mirror_torch_version(
                profile,
                requested_version=torch_version,
            )
            if mirror_version:
                _emit(
                    stream,
                    f"[MoreMTQE] 镜像源可用版本：torch=={mirror_version}",
                )
                attempts.extend(
                    build_mirror_install_commands(
                        profile,
                        uv_exe=uv_exe,
                        python_exe=python_exe,
                        staging=target_dir,
                        torch_version=torch_version,
                        mirror_version=mirror_version,
                    )
                )
            else:
                _emit(stream, f"[MoreMTQE] 镜像源没有找到 {profile.label} 对应的 wheel。")
    raise InstallError(
        f"{profile.label} 的所有官方源与镜像源均失败：{last_error or '未知错误'}"
    )


def active_path_from_state(root: Path) -> Path | None:
    entry = active_torch_entry(root)
    if entry is None:
        return None
    return Path(entry["resolved_path"])


def _hardware_lines(report: HardwareReport) -> list[str]:
    lines = [
        f"系统：{report.os_name} {report.arch}，Python "
        f"{report.python_version[0]}.{report.python_version[1]}"
    ]
    if report.cpu_name:
        lines.append(f"处理器：{report.cpu_name}")
    for device in report.devices:
        extras: list[str] = []
        if device.vendor == "nvidia":
            if device.driver:
                extras.append(f"驱动 {device.driver}")
            if device.compute_cap:
                extras.append(
                    f"计算能力 {device.compute_cap[0]}.{device.compute_cap[1]}"
                )
            if device.memory_mb:
                extras.append(f"显存 {device.memory_mb} MB")
        elif device.vendor == "amd" and report.amd_software_version:
            extras.append(f"Adrenalin {report.amd_software_version}")
        suffix = f"（{'，'.join(extras)}）" if extras else ""
        lines.append(f"显卡：{device.name}{suffix}")
    return lines


def _choose_option_interactive(
    options: list[BackendOption],
    *,
    stream: TextIO,
    existing_usable: bool,
    input_fn: Callable[[str], str],
) -> BackendOption | None:
    while True:
        _emit(stream, "")
        _emit(stream, "[MoreMTQE] 可安装的 PyTorch 版本：")
        for index, option in enumerate(options, start=1):
            stamp = "（推荐）" if option.recommended else ""
            _emit(stream, f"  {index}. {option.profile.label}{stamp} — {option.reason}")
        if existing_usable:
            _emit(stream, "  s. 暂不安装，使用当前已有环境启动")
        prompt = "请选择要安装的版本 [1]："
        try:
            raw = _read_line(stream, input_fn, prompt)
        except EOFError:
            if existing_usable:
                return None
            return options[0]
        except KeyboardInterrupt:
            _emit(stream, "\n[MoreMTQE] 已取消选择，请继续选择要安装的版本。")
            continue
        choice = raw.strip().lower()
        if not choice:
            return options[0]
        if choice in ("s", "skip") and existing_usable:
            return None
        if choice in ("q", "cancel", "取消"):
            _emit(stream, "[MoreMTQE] 已取消，请继续选择要安装的版本。")
            continue
        try:
            index = int(choice)
        except ValueError:
            _emit(stream, f"[MoreMTQE] 无效选择：{raw}，请输入序号。")
            continue
        if 1 <= index <= len(options):
            return options[index - 1]
        _emit(stream, f"[MoreMTQE] 序号超出范围：{index}")


def _choose_failure_action(
    *,
    stream: TextIO,
    existing_usable: bool,
    can_fallback_cpu: bool,
    input_fn: Callable[[str], str],
) -> str:
    while True:
        _emit(stream, "")
        _emit(
            stream,
            "[MoreMTQE] 安装失败。原环境保持不变。按回车继续重试当前版本；"
            + ("输入 c 改用 CPU；" if can_fallback_cpu else "")
            + ("输入 s 使用原环境启动；" if existing_usable else "")
            + "输入 r 重新选择版本。",
        )
        try:
            raw = _read_line(stream, input_fn, "操作 [重试]：").strip().lower()
        except EOFError:
            return "skip" if existing_usable else "retry"
        except KeyboardInterrupt:
            _emit(stream, "\n[MoreMTQE] 已取消，请重新选择要安装的版本。")
            return "reselect"
        if not raw or raw in ("retry", "重试"):
            return "retry"
        if raw in ("c", "cpu") and can_fallback_cpu:
            return "cpu"
        if raw in ("s", "skip") and existing_usable:
            return "skip"
        if raw in ("r", "reselect", "重新选择"):
            return "reselect"
        _emit(stream, f"[MoreMTQE] 无效操作：{raw}")


def _find_uv(uv_exe: str | None) -> str | None:
    candidates: list[str] = []
    for value in (
        uv_exe,
        os.environ.get("MOREMTQE_UV_EXE"),
        shutil.which("uv"),
    ):
        if value:
            candidates.append(value)
    uv_home = os.environ.get("UV_HOME")
    if uv_home:
        candidates.extend(
            [
                str(Path(uv_home) / "bin" / "uv.exe"),
                str(Path(uv_home) / "uv.exe"),
            ]
        )
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.extend(
            [
                str(Path(local_app_data) / "uv" / "bin" / "uv.exe"),
                str(Path(local_app_data) / "Programs" / "uv" / "uv.exe"),
            ]
        )
    for candidate in candidates:
        if Path(candidate).is_file():
            return str(Path(candidate))
    return None


def _read_line(
    stream: TextIO,
    input_fn: Callable[[str], str],
    prompt: str,
) -> str:
    """Read a line without letting the built-in input() write to stdout."""
    if input_fn is input:
        print(prompt, end="", file=stream, flush=True)
        return input_fn("")
    return input_fn(prompt)


def _requested_version_matches(actual: str, requested: str) -> bool:
    actual = str(actual or "").strip()
    requested = str(requested or "").strip()
    if not requested:
        return True
    if "+" in requested:
        return actual == requested
    return actual.split("+", 1)[0] == requested


def install_or_activate_runtime(
    *,
    interactive: bool = False,
    stream: TextIO | None = None,
    force: bool = False,
    profile_id: str | None = None,
    torch_version: str | None = None,
    input_fn: Callable[[str], str] = input,
    uv_exe: str | None = None,
    python_exe: str | None = None,
    root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Ensure a verified PyTorch backend is active; prompt before first install."""
    output = stream if stream is not None else sys.stdout
    runtime_root = Path(root).resolve() if root is not None else torch_runtime_root()
    runtime_root.mkdir(parents=True, exist_ok=True)
    uv_path = _find_uv(uv_exe)
    py_exe = python_exe or sys.executable

    with _BootstrapLock(runtime_root):
        state = load_state(runtime_root)
        active_entry = active_torch_entry(runtime_root, state)
        active_dir = Path(active_entry["resolved_path"]) if active_entry else None
        version_ok = (
            torch_version is None
            or active_entry is None
            or _requested_version_matches(
                str(active_entry.get("torch_version") or ""),
                torch_version,
            )
        )
        if active_entry is not None and not force and version_ok and (
            profile_id is None or active_entry.get("profile") == profile_id
        ):
            uninstall_main_torch(uv_path, py_exe, output)
            prune_runtime(runtime_root, active_dir)
            return state

        if active_entry is None:
            prune_runtime(runtime_root, None)

        report = detect_hardware()
        options, notes = build_backend_options(report)
        catalog = _profile_catalog(report.os_name)
        existing_usable = bool(find_main_torch_artifacts()) or active_entry is not None

        pending_profile: BackendProfile | None = None
        if profile_id is not None:
            profile = catalog.get(profile_id)
            if profile is None:
                raise BootstrapError(f"当前平台不支持后端配置：{profile_id}")
            pending_profile = profile
            options = [
                BackendOption(profile=profile, recommended=True, reason="命令行指定"),
                *[option for option in options if option.profile.id != profile.id],
            ]
        elif torch_version is not None and active_entry is not None:
            active_profile = catalog.get(str(active_entry.get("profile") or ""))
            if active_profile is not None:
                pending_profile = active_profile
                options = [
                    BackendOption(
                        profile=active_profile,
                        recommended=True,
                        reason=f"按当前配置更新到 torch {torch_version}",
                    ),
                    *[option for option in options if option.profile.id != active_profile.id],
                ]

        if interactive and (active_entry is None or force):
            _emit(output, "")
            _emit(output, "[MoreMTQE] 硬件检测结果：")
            for line in _hardware_lines(report):
                _emit(output, f"  - {line}")
            for note in notes:
                _emit(output, f"  提示：{note}")

        while True:
            if pending_profile is not None:
                selected = BackendOption(
                    profile=pending_profile,
                    recommended=True,
                    reason="当前选择",
                )
                pending_profile = None
            elif interactive:
                selected = _choose_option_interactive(
                    options,
                    stream=output,
                    existing_usable=existing_usable,
                    input_fn=input_fn,
                )
            else:
                selected = options[0]

            if selected is None:
                _emit(output, "[MoreMTQE] 保留当前环境并继续启动。")
                return state

            _emit(
                output,
                f"[MoreMTQE] 准备安装：{selected.profile.label}（{selected.reason}）",
            )
            try:
                result_state = _install_profile(
                    profile=selected.profile,
                    report=report,
                    notes=notes,
                    root=runtime_root,
                    uv_exe=uv_path,
                    python_exe=py_exe,
                    stream=output,
                    torch_version=torch_version,
                )
                return result_state
            except KeyboardInterrupt:
                if not interactive:
                    raise
                _emit(
                    output,
                    "\n[MoreMTQE] 安装已取消，原环境保持不变；请继续选择要安装的版本。",
                )
                pending_profile = None
                continue
            except InstallError as exc:
                _emit(output, f"[MoreMTQE] {exc}")
                if existing_usable and active_entry is not None and not interactive:
                    # The previously verified active target is still intact.
                    _emit(output, "[MoreMTQE] 继续使用原有已验证的 PyTorch 环境。")
                    return state
                _emit(output, "[MoreMTQE] 原环境未被修改。")
                if not interactive:
                    if selected.profile.id != "cpu" and "cpu" in catalog:
                        pending_profile = catalog["cpu"]
                        continue
                    if existing_usable:
                        _emit(output, "[MoreMTQE] 使用当前已有环境继续。")
                        return state
                    raise BootstrapError(str(exc)) from exc
                can_cpu = selected.profile.id != "cpu" and "cpu" in catalog
                action = _choose_failure_action(
                    stream=output,
                    existing_usable=existing_usable,
                    can_fallback_cpu=can_cpu,
                    input_fn=input_fn,
                )
                if action == "skip":
                    _emit(output, "[MoreMTQE] 保留当前环境并继续启动。")
                    return state
                if action == "retry":
                    pending_profile = selected.profile
                    continue
                if action == "cpu":
                    pending_profile = catalog["cpu"]
                    continue
                pending_profile = None
                continue


def runtime_status(root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return persisted state plus the currently active directory validity."""
    runtime_root = Path(root).resolve() if root is not None else torch_runtime_root()
    state = load_state(runtime_root)
    entry = active_torch_entry(runtime_root, state)
    return {
        "runtime_root": str(runtime_root),
        "active": entry,
        "state": state,
    }


def environment_status(root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return PyTorch runtime status and model readiness for setup diagnostics."""
    return {
        **runtime_status(root),
        "models": get_model_targets(),
        "download_endpoints": endpoint_candidates(),
    }


def setup_environment(
    *,
    interactive: bool = False,
    stream: TextIO | None = None,
    force_torch: bool = False,
    profile_id: str | None = None,
    torch_version: str | None = None,
    input_fn: Callable[[str], str] = input,
    uv_exe: str | None = None,
    python_exe: str | None = None,
    root: str | os.PathLike[str] | None = None,
    skip_torch: bool = False,
    skip_models: bool = False,
    models: str | Sequence[str] | None = "all",
    force_models: bool = False,
    strict_models: bool = False,
    extra_steps: Sequence[Callable[[], Any]] | None = None,
) -> dict[str, Any]:
    """Run centralized environment setup: PyTorch backend, model files, future steps.

    Launcher scripts handle uv installation and dependency syncing themselves,
    then call ``python -m moremtqe.setup`` which invokes this function.  Additional
    environment configuration steps can be appended through ``extra_steps``.
    """
    output = stream if stream is not None else sys.stdout
    results: dict[str, Any] = {
        "torch": None,
        "models": None,
        "extra": [],
    }

    if not skip_torch:
        results["torch"] = install_or_activate_runtime(
            interactive=interactive,
            stream=output,
            force=force_torch,
            profile_id=profile_id,
            torch_version=torch_version,
            input_fn=input_fn,
            uv_exe=uv_exe,
            python_exe=python_exe,
            root=root,
        )

    if not skip_models:
        try:
            results["models"] = download_models(
                models if models is not None else "all",
                force_download=force_models,
            )
        except Exception as exc:  # noqa: BLE001
            results["models_error"] = str(exc)
            if strict_models:
                raise
            _emit(
                output,
                f"[MoreMTQE] 模型自动配置暂未完成（评分时会再次尝试）：{exc}",
            )

    for step in extra_steps or ():
        results["extra"].append(step())

    return results


def _setup_summary_line(results: dict[str, Any], stream: TextIO) -> None:
    active = active_torch_entry()
    if active is not None:
        _emit(
            stream,
            f"[MoreMTQE] PyTorch 环境就绪：{active.get('torch_version')} "
            f"（{active.get('profile')} / {active.get('device_name') or active.get('device')}）",
        )
    model_result = results.get("models")
    if isinstance(model_result, dict):
        entries = model_result.get("models", {})
        ready = sum(1 for entry in entries.values() if entry.get("status") != "failed")
        if entries:
            _emit(stream, f"[MoreMTQE] 模型文件检查完成：{ready}/{len(entries)} 项可用。")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="MoreMTQE 中央环境配置：PyTorch 后端、模型文件与运行时状态"
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="不询问用户，直接选择推荐 PyTorch 后端；失败时回退 CPU/已有环境",
    )
    parser.add_argument("--force", action="store_true", help="重新检测并安装 PyTorch")
    parser.add_argument("--profile", help="指定后端配置，例如 cuda126、cpu、xpu、mps")
    parser.add_argument("--torch-version", help="指定 PyTorch 版本（默认使用所选源的最新版）")
    parser.add_argument("--uv", dest="uv_exe", help="uv 可执行文件路径")
    parser.add_argument("--skip-torch", action="store_true", help="跳过 PyTorch 配置")
    parser.add_argument("--skip-models", action="store_true", help="跳过模型文件检查/下载")
    parser.add_argument(
        "--models",
        default="all",
        help="要自动配置的模型：all、comet、metricx、tokenizer（可逗号组合）",
    )
    parser.add_argument("--force-models", action="store_true", help="强制重新下载模型")
    parser.add_argument(
        "--strict-models",
        action="store_true",
        help="模型下载失败时返回非零退出码（默认仅警告并继续）",
    )
    parser.add_argument("--status", action="store_true", help="输出环境与模型状态 JSON")
    args = parser.parse_args(argv)

    if args.status:
        print(json.dumps(environment_status(), ensure_ascii=False, indent=2))
        return 0

    interactive = not args.non_interactive and bool(
        sys.stdin and sys.stdout and sys.stdin.isatty() and sys.stdout.isatty()
    )
    try:
        results = setup_environment(
            interactive=interactive,
            stream=sys.stdout,
            force_torch=args.force,
            profile_id=args.profile,
            torch_version=args.torch_version,
            uv_exe=args.uv_exe,
            skip_torch=args.skip_torch,
            skip_models=args.skip_models,
            models=args.models,
            force_models=args.force_models,
            strict_models=args.strict_models,
        )
    except KeyboardInterrupt:
        print("\n[MoreMTQE] 已取消。", file=sys.stderr)
        return 130
    except BootstrapError as exc:
        print(f"\n[MoreMTQE] 错误：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"\n[MoreMTQE] 环境配置失败：{exc}", file=sys.stderr)
        return 1
    _setup_summary_line(results, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
