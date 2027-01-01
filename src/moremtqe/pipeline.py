"""End-to-end reference-free dual-metric evaluation pipeline and input helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from moremtqe.config import METRIC_SCORE_KEYS, get_metric_metadata, get_settings, resolve_path
from moremtqe.formatting import format_texts_to_json_dict


def normalize_translations(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize input items to {'num', 'original', 'translation'} dicts.

    Accepts ``src``/``mt`` aliases and assigns sequential ``num`` values when
    missing.
    """
    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(items, start=1):
        if not isinstance(raw, dict):
            raise ValueError("translations 必须是对象列表，每项包含 original 和 translation")
        original = raw.get("original", raw.get("src", raw.get("source")))
        translation = raw.get("translation", raw.get("mt", raw.get("target")))
        if original is None or translation is None:
            raise ValueError(f"第 {index} 项缺少 original 或 translation 字段：{raw}")
        item = dict(raw)
        item["num"] = index if raw.get("num") is None else raw.get("num")
        item["original"] = str(original)
        item["translation"] = str(translation)
        normalized.append(item)
    return normalized


def resolve_translations_input(
    translations: list[dict[str, Any]] | None = None,
    origin_text: str | None = None,
    translation_text: str | None = None,
    input_file: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resolve translations from inline data, raw text, or a JSON file.

    Returns ``(translations, extra_top_level_fields)``.
    """
    if translations:
        return normalize_translations(translations), {}
    if origin_text is not None or translation_text is not None:
        if origin_text is None or translation_text is None:
            raise ValueError("origin_text 和 translation_text 必须同时提供")
        data = format_texts_to_json_dict(origin_text, translation_text)
        return normalize_translations(data["translations"]), {
            key: value for key, value in data.items() if key != "translations"
        }
    if input_file is not None:
        path = resolve_path(input_file)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在：{input_file} (解析为 {path})")
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict) or not isinstance(data.get("translations"), list):
            raise ValueError("JSON文件格式错误，期望包含 translations 列表")
        return normalize_translations(data["translations"]), {
            key: value for key, value in data.items() if key != "translations"
        }
    raise ValueError(
        "未提供翻译数据：请传入 translations、origin_text+translation_text 或 input_file"
    )


def score_translations(
    translations: list[dict[str, Any]],
    comet_model: str | Path | None = None,
    metricx_model: str | Path | None = None,
    metricx_tokenizer: str | None = None,
    batch_size: int | None = None,
    metricx_batch_size: int | None = None,
) -> list[dict[str, Any]]:
    """Return copies of translation items with COMET and MetricX scores attached."""
    from moremtqe.comet_metric import score_comet
    from moremtqe.metricx_metric import score_metricx

    settings = get_settings()
    scored = [dict(item) for item in translations]

    comet_kwargs: dict[str, Any] = {
        "model_directory": comet_model if comet_model is not None else settings.comet_model
    }
    if batch_size:
        comet_kwargs["batch_size"] = batch_size
    comet_values = score_comet(scored, **comet_kwargs)
    for item, value in zip(scored, comet_values, strict=True):
        item[METRIC_SCORE_KEYS["comet"]] = value

    metricx_kwargs: dict[str, Any] = {
        "model_directory": metricx_model if metricx_model is not None else settings.metricx_model,
        "tokenizer_name": metricx_tokenizer if metricx_tokenizer is not None else settings.metricx_tokenizer,
    }
    if metricx_batch_size:
        metricx_kwargs["batch_size"] = metricx_batch_size
    metricx_values = score_metricx(scored, **metricx_kwargs)
    for item, value in zip(scored, metricx_values, strict=True):
        item[METRIC_SCORE_KEYS["metricx"]] = value
    return scored


def write_results(
    output_file: str | Path,
    translations: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write scored translations to JSON."""
    payload: dict[str, Any] = {}
    if extra:
        for key, value in extra.items():
            if key != "translations":
                payload[key] = value
    payload["translations"] = translations
    payload["metrics"] = get_metric_metadata()
    path = Path(output_file)
    if path.parent and str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=4)
    return path


def evaluate_translations(
    translations: list[dict[str, Any]],
    comet_model: str | Path | None = None,
    metricx_model: str | Path | None = None,
    metricx_tokenizer: str | None = None,
    batch_size: int | None = None,
    metricx_batch_size: int | None = None,
    output_file: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run reference-free COMET + MetricX scoring and optionally persist."""
    normalized = normalize_translations(translations)
    scored = score_translations(
        normalized,
        comet_model=comet_model,
        metricx_model=metricx_model,
        metricx_tokenizer=metricx_tokenizer,
        batch_size=batch_size,
        metricx_batch_size=metricx_batch_size,
    )
    written: str | None = None
    if output_file is not None:
        written = str(write_results(output_file, scored, extra=extra))
    return {
        "translations": scored,
        "output_file": written,
        "metrics": get_metric_metadata(),
    }


def process_similarity_and_scores(
    json_file_path: str,
    output_file_path: str,
    model_directory: str,
    metricx_model_directory: str | None = None,
) -> str:
    """Backward-compatible wrapper returning a terminal-style status string."""
    messages: list[str] = []
    try:
        translations, extra = resolve_translations_input(input_file=json_file_path)
        evaluate_translations(
            translations,
            comet_model=model_directory or None,
            metricx_model=metricx_model_directory or None,
            output_file=output_file_path,
            extra=extra,
        )
        messages.append(f"已生成文件：{output_file_path}")
        messages.append("COMET 与 MetricX 评分计算完成")
        return "\n".join(messages)
    except Exception as exc:  # noqa: BLE001
        message = f"发生错误：{exc}"
        print(message)
        return message
