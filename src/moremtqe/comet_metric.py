"""COMET (reference-free) scoring using a local or downloadable checkpoint."""

from __future__ import annotations

import contextlib
import sys
import threading
from pathlib import Path
from typing import Any

from moremtqe.config import get_settings
from moremtqe.download import ensure_comet_model, find_comet_checkpoint

_MODEL_CACHE: dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()


def find_local_comet_checkpoint(model_directory: str | Path) -> Path | None:
    """Locate a checkpoint inside a local COMET model directory."""
    return find_comet_checkpoint(model_directory)


def _get_comet_model(model_directory: Path) -> Any:
    key = str(model_directory)
    with _CACHE_LOCK:
        model = _MODEL_CACHE.get(key)
        if model is None:
            from comet import load_from_checkpoint

            checkpoint = find_comet_checkpoint(model_directory)
            if checkpoint is None:
                raise RuntimeError(
                    f"COMET 模型目录缺少 checkpoint：{model_directory}；"
                    "请先运行 `uv run moremtqe download --models comet`"
                )
            model = load_from_checkpoint(str(checkpoint))
            _MODEL_CACHE[key] = model
        return model


def clear_comet_cache() -> None:
    """Release cached COMET models."""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


def _extract_scores(prediction: Any) -> list[float]:
    scores = getattr(prediction, "scores", None)
    if scores is None and isinstance(prediction, (tuple, list)):
        scores = prediction[0]
    if scores is None:
        raise RuntimeError(f"Unexpected COMET prediction output: {type(prediction)!r}")
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    return [float(value) for value in scores]


def score_comet(
    translations: list[dict[str, Any]],
    model_directory: str | Path | None = None,
    batch_size: int = 8,
) -> list[float]:
    """Return COMET scores (source + translation, no reference) for each item."""
    if not translations:
        return []
    raw_model = model_directory if model_directory is not None else get_settings().comet_model
    directory = ensure_comet_model(raw_model)
    samples = [
        {"src": str(item["original"]), "mt": str(item["translation"])}
        for item in translations
    ]
    # Keep stdout clean for MCP stdio and CLI JSON output.
    with contextlib.redirect_stdout(sys.stderr):
        model = _get_comet_model(directory)
        import torch

        gpus = 1 if torch.cuda.is_available() else 0
        prediction = model.predict(samples, batch_size=batch_size, gpus=gpus, progress_bar=False)
    scores = _extract_scores(prediction)
    if len(scores) != len(translations):
        raise RuntimeError(f"COMET returned {len(scores)} scores for {len(translations)} samples")
    return scores
