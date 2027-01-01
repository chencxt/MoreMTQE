"""Download model weights and tokenizer files into the project ``models/`` directory.

All default downloads go under ``models/`` in the repository root instead of the
Hugging Face cache on the C: drive (``~/.cache/huggingface``).  Downloads use the domestic
mirror ``https://hf-mirror.com`` first and automatically fall back to
``https://huggingface.co``.
"""

from __future__ import annotations

import contextlib
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from moremtqe.config import (
    DEFAULT_COMET_MODEL,
    DEFAULT_METRICX_MODEL,
    DEFAULT_METRICX_TOKENIZER,
    get_settings,
    project_root,
    resolve_path,
)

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
