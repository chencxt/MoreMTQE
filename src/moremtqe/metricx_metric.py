"""Reference-free MetricX-24 (Hybrid Large, bfloat16) inference scoring."""

from __future__ import annotations

import contextlib
import sys
import threading
from pathlib import Path
from typing import Any

from moremtqe.config import METRICX_RAW_MAX_ERROR, get_settings
from moremtqe.setup import (
    ensure_metricx_model,
    ensure_metricx_tokenizer,
    ensure_runtime_for_scoring,
    has_metricx_weights,
    has_tokenizer_files,
    select_device,
)

DEFAULT_MAX_INPUT_LENGTH = 1536

_MODEL_CACHE: dict[str, tuple[Any, Any, Any]] = {}
_WORKING_DEVICE_CACHE: dict[str, tuple[str, str]] = {}
_CACHE_LOCK = threading.Lock()


def format_metricx_prompt(original: str, translation: str) -> str:
    """Format a source/candidate pair for reference-free MetricX-24 QE."""
    return f"source: {original} candidate: {translation}"


def normalize_metricx_score(raw_error_score: float) -> float:
    """Convert a raw MetricX error score M (0~25, lower is better) to S_M = 1 - M/25.

    The normalized score is higher-is-better and lies in [0, 1].
    """
    return 1.0 - float(raw_error_score) / METRICX_RAW_MAX_ERROR


def _has_local_metricx_weights(directory: Path) -> bool:
    return has_metricx_weights(directory)


def find_local_metricx_model(directory: str | Path) -> Path | None:
    """Return the local MetricX directory when config and weights exist."""
    path = Path(directory)
    return path if has_metricx_weights(path) else None


def _resolve_model_source(model_directory: str | Path | None) -> str:
    """Resolve a local model directory, downloading into the project root if needed."""
    return str(ensure_metricx_model(model_directory))


def _resolve_tokenizer_source(model_source: str, tokenizer_name: str | None) -> str:
    directory = Path(model_source)
    if has_tokenizer_files(directory):
        return str(directory)
    tokenizer_value = tokenizer_name if tokenizer_name is not None else get_settings().metricx_tokenizer
    return str(ensure_metricx_tokenizer(tokenizer_value))


def _preferred_metricx_dtype(torch: Any, device_type: str) -> Any:
    """Pick a safe dtype per backend.

    CUDA/ROCm and Intel XPU use bfloat16 when advertised; MPS and CPU use
    float32 because bfloat16 operator coverage is not guaranteed there.
    """
    if device_type == "cuda":
        try:
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        except Exception:  # noqa: BLE001
            pass
    if device_type == "xpu":
        return torch.bfloat16
    return torch.float32


def _device_dtype_candidates(torch: Any, primary_device: str) -> list[tuple[str, Any]]:
    candidates: list[tuple[str, Any]] = []
    if primary_device != "cpu":
        preferred = _preferred_metricx_dtype(torch, primary_device)
        candidates.append((primary_device, preferred))
        if preferred != torch.float32:
            candidates.append((primary_device, torch.float32))
    candidates.append(("cpu", torch.float32))
    deduped: list[tuple[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for device_type, dtype in candidates:
        key = (device_type, str(dtype))
        if key not in seen:
            seen.add(key)
            deduped.append((device_type, dtype))
    return deduped


def _get_metricx_model_and_tokenizer(
    model_directory: str | Path | None = None,
    tokenizer_name: str | None = None,
    *,
    device_type: str | None = None,
    dtype: Any | None = None,
) -> tuple[Any, Any, Any]:
    model_source = _resolve_model_source(model_directory)
    tokenizer_source = _resolve_tokenizer_source(model_source, tokenizer_name)

    import torch

    if device_type is None:
        device_type = select_device(torch).device
    if dtype is None:
        dtype = _preferred_metricx_dtype(torch, device_type)
    device = torch.device(device_type)
    cache_key = f"{model_source}|{tokenizer_source}|{device_type}|{dtype}"
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        import transformers

        from moremtqe.metricx_modeling import MT5ForRegression

        with contextlib.redirect_stdout(sys.stderr):
            tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_source)
            model = MT5ForRegression.from_pretrained(
                model_source,
                torch_dtype=dtype,
            )
            model.to(device=device, dtype=dtype)
            model.eval()
        _MODEL_CACHE[cache_key] = (model, tokenizer, device)
        return _MODEL_CACHE[cache_key]


def clear_metricx_cache() -> None:
    """Release cached MetricX models and tokenizers."""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()
        _WORKING_DEVICE_CACHE.clear()


def _prepare_batch(
    texts: list[str],
    tokenizer: Any,
    max_input_length: int,
    device: Any,
) -> tuple[Any, Any]:
    import torch

    encoded = tokenizer(
        texts,
        max_length=max_input_length,
        truncation=True,
        padding=False,
    )
    ids_batch = encoded["input_ids"]
    masks_batch = encoded["attention_mask"]

    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    processed: list[tuple[list[int], list[int]]] = []
    for ids, mask in zip(ids_batch, masks_batch, strict=True):
        ids = list(ids)
        mask = list(mask)
        if ids and eos_token_id is not None and ids[-1] == eos_token_id:
            ids = ids[:-1]
            mask = mask[:-1]
        processed.append((ids, mask))

    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", None) or 0
    max_len = max((len(ids) for ids, _ in processed), default=1) or 1

    input_ids = torch.full(
        (len(processed), max_len),
        pad_token_id,
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.zeros(
        (len(processed), max_len),
        dtype=torch.long,
        device=device,
    )
    for row, (ids, mask) in enumerate(processed):
        length = len(ids)
        if length:
            input_ids[row, :length] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[row, :length] = torch.tensor(mask, dtype=torch.long, device=device)
    return input_ids, attention_mask


def _predict_batch(model: Any, input_ids: Any, attention_mask: Any) -> list[float]:
    import torch

    with torch.inference_mode():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    predictions = getattr(outputs, "predictions", None)
    if predictions is None:
        predictions = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
    if getattr(predictions, "ndim", 0) > 1:
        predictions = predictions.reshape(-1)
    return [float(value) for value in predictions.detach().to(torch.float32).cpu().tolist()]


def _score_metricx_with_model(
    model: Any,
    tokenizer: Any,
    device: Any,
    texts: list[str],
    *,
    batch_size: int,
    max_input_length: int,
) -> list[float]:
    scores: list[float] = []
    with contextlib.redirect_stdout(sys.stderr):
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            input_ids, attention_mask = _prepare_batch(
                batch_texts,
                tokenizer,
                max_input_length=max_input_length,
                device=device,
            )
            scores.extend(_predict_batch(model, input_ids, attention_mask))
    return scores


def score_metricx(
    translations: list[dict[str, Any]],
    model_directory: str | Path | None = None,
    tokenizer_name: str | None = None,
    batch_size: int = 1,
    max_input_length: int = DEFAULT_MAX_INPUT_LENGTH,
) -> list[float]:
    """Return normalized reference-free MetricX scores S_M = 1 - M/25 (higher is better, 0~1)."""
    if not translations:
        return []
    if batch_size < 1:
        raise ValueError(f"batch_size 必须 >= 1：{batch_size}")
    if max_input_length < 1:
        raise ValueError(f"max_input_length 必须 >= 1：{max_input_length}")

    ensure_runtime_for_scoring()
    texts = [
        format_metricx_prompt(str(item["original"]), str(item["translation"]))
        for item in translations
    ]
    resolve_key = str(
        _resolve_model_source(model_directory)
    ) if model_directory is not None else ""

    import torch

    primary = _WORKING_DEVICE_CACHE.get(resolve_key)
    if primary is None:
        primary = (select_device(torch).device, "")
    primary_device, primary_dtype_name = primary
    candidates = _device_dtype_candidates(torch, primary_device)
    if primary_dtype_name:
        candidates.sort(
            key=lambda item: 0 if f"{item[1]}" == primary_dtype_name else 1
        )

    last_error: Exception | None = None
    scores: list[float] | None = None
    for candidate_device, candidate_dtype in candidates:
        try:
            model, tokenizer, device = _get_metricx_model_and_tokenizer(
                model_directory=model_directory,
                tokenizer_name=tokenizer_name,
                device_type=candidate_device,
                dtype=candidate_dtype,
            )
            scores = _score_metricx_with_model(
                model,
                tokenizer,
                device,
                texts,
                batch_size=batch_size,
                max_input_length=max_input_length,
            )
            _WORKING_DEVICE_CACHE[resolve_key] = (
                candidate_device,
                str(candidate_dtype),
            )
            if candidate_device != primary_device:
                print(
                    f"[moremtqe] MetricX 在 {primary_device} 上运行失败，已回退到 "
                    f"{candidate_device}/{candidate_dtype}：{last_error}",
                    file=sys.stderr,
                )
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if candidate_device == "cpu":
                raise
            print(
                f"[moremtqe] MetricX 在 {candidate_device}/{candidate_dtype} 上运行失败，"
                f"尝试其他配置或回退 CPU：{exc}",
                file=sys.stderr,
            )
    if scores is None:
        raise RuntimeError(f"MetricX scoring failed: {last_error}")
    if len(scores) != len(translations):
        raise RuntimeError(
            f"MetricX returned {len(scores)} scores for {len(translations)} samples"
        )
    return [normalize_metricx_score(value) for value in scores]
