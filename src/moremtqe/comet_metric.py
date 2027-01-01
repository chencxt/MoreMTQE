"""COMET (reference-free) scoring using a local or downloadable checkpoint."""

from __future__ import annotations

import contextlib
import sys
import threading
from pathlib import Path
from typing import Any

from moremtqe.config import get_settings
from moremtqe.setup import (
    ensure_comet_model,
    ensure_runtime_for_scoring,
    find_comet_checkpoint,
    select_device,
)

_MODEL_CACHE: dict[str, Any] = {}
_WORKING_DEVICE_CACHE: dict[str, str] = {}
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
        _WORKING_DEVICE_CACHE.clear()


def _extract_scores(prediction: Any) -> list[float]:
    scores = getattr(prediction, "scores", None)
    if scores is None and isinstance(prediction, (tuple, list)):
        scores = prediction[0]
    if scores is None:
        raise RuntimeError(f"Unexpected COMET prediction output: {type(prediction)!r}")
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    return [float(value) for value in scores]


def _score_batch_direct(
    model: Any,
    samples: list[dict[str, str]],
    *,
    batch_size: int,
    device: Any,
) -> list[float]:
    """Run reference-free COMET inference on an explicit device.

    This avoids PyTorch Lightning's accelerator registry, which does not cover
    Intel XPU and has uneven support for MPS.  Samples are sorted by source
    length (matching COMET's default length batching) and restored to input
    order afterwards.
    """
    import torch

    model.eval()
    model.to(device=device)
    sorted_indices = sorted(range(len(samples)), key=lambda index: len(samples[index]["src"]))
    ordered = [samples[index] for index in sorted_indices]
    ordered_scores: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(ordered), batch_size):
            batch = ordered[start : start + batch_size]
            model_inputs = model.prepare_for_inference(batch)
            # COMET's UnifiedMetric returns a one-element tuple containing the
            # input dict, while older regression metrics return the dict.
            if (
                isinstance(model_inputs, (tuple, list))
                and len(model_inputs) == 1
                and isinstance(model_inputs[0], dict)
            ):
                model_inputs = model_inputs[0]
            if not isinstance(model_inputs, dict):
                raise RuntimeError(
                    f"Unexpected COMET batch input type: {type(model_inputs)!r}"
                )
            moved = {
                key: value.to(device=device) if hasattr(value, "to") else value
                for key, value in model_inputs.items()
            }
            output = model(**moved)
            scores = getattr(output, "score", None)
            if scores is None and isinstance(output, dict):
                scores = output.get("score", output.get("scores"))
            if scores is None:
                raise RuntimeError(f"Unexpected COMET output: {type(output)!r}")
            ordered_scores.extend(
                float(value)
                for value in scores.detach().to(torch.float32).cpu().reshape(-1).tolist()
            )

    restored = [0.0] * len(samples)
    for position, original_index in enumerate(sorted_indices):
        restored[original_index] = ordered_scores[position]
    return restored


def score_comet(
    translations: list[dict[str, Any]],
    model_directory: str | Path | None = None,
    batch_size: int = 8,
) -> list[float]:
    """Return COMET scores (source + translation, no reference) for each item."""
    if not translations:
        return []
    ensure_runtime_for_scoring()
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

        primary_device = _WORKING_DEVICE_CACHE.get(str(directory))
        if primary_device is None:
            primary_device = select_device(torch).device
        candidates = [primary_device]
        if primary_device != "cpu":
            candidates.append("cpu")

        last_error: Exception | None = None
        scores: list[float] | None = None
        for candidate in candidates:
            try:
                scores = _score_batch_direct(
                    model,
                    samples,
                    batch_size=batch_size,
                    device=torch.device(candidate),
                )
                _WORKING_DEVICE_CACHE[str(directory)] = candidate
                if candidate != primary_device:
                    print(
                        f"[moremtqe] COMET 在 {primary_device} 上运行失败，已回退到 {candidate}：{last_error}",
                        file=sys.stderr,
                    )
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if candidate == "cpu":
                    raise
                print(
                    f"[moremtqe] COMET 在 {candidate} 上运行失败，尝试回退 CPU：{exc}",
                    file=sys.stderr,
                )
        if scores is None:
            raise RuntimeError(f"COMET scoring failed: {last_error}")
    if len(scores) != len(translations):
        raise RuntimeError(f"COMET returned {len(scores)} scores for {len(translations)} samples")
    return scores
