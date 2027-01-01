"""Unified operations shared by the CLI and MCP interfaces.

Both interfaces expose the same operations, accept the same logical inputs, and
return the same JSON-compatible payloads. Keep interface-specific argument
parsing and presentation in ``cli.py`` / ``mcp_server.py``; put shared behavior
and response schemas here.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from moremtqe import __version__, formatting, pipeline, scoring
from moremtqe.config import (
    DEFAULT_EXCELLENT_METRICX_THRESHOLD,
    DEFAULT_EXCELLENT_PASS_THRESHOLD,
    DEFAULT_MCP_HOST,
    DEFAULT_MCP_PATH,
    DEFAULT_MCP_PORT,
    DEFAULT_MCP_TRANSPORT,
    DEFAULT_METRICX_THRESHOLD,
    DEFAULT_PASS_THRESHOLD,
    get_metric_metadata,
    get_settings,
    resolve_path,
)

TOOL_NAMES = [
    "moremtqe_info",
    "download_models",
    "format_translations",
    "evaluate_translations",
    "score_comet",
    "score_metricx",
    "analyze_scores",
    "read_results",
]

CLI_COMMANDS = [
    "info",
    "download",
    "format",
    "evaluate",
    "score-comet",
    "score-metricx",
    "analyze",
    "read-results",
    "ui",
    "mcp",
]


def build_info() -> dict[str, Any]:
    """Return capabilities, default thresholds, model paths, and interface docs."""
    from moremtqe.setup import endpoint_candidates, get_model_targets

    targets = get_model_targets()
    metadata = get_metric_metadata()
    return {
        "name": "MoreMTQE",
        "version": __version__,
        "mode": "reference-free MT quality estimation (QE), dual-metric gating",
        "metrics": metadata,
        "metric_metadata": get_metric_metadata(),
        "default_thresholds": {
            "qualified": {
                "pass_threshold": DEFAULT_PASS_THRESHOLD,
                "metricx_threshold": DEFAULT_METRICX_THRESHOLD,
            },
            "excellent": {
                "pass_threshold": DEFAULT_EXCELLENT_PASS_THRESHOLD,
                "metricx_threshold": DEFAULT_EXCELLENT_METRICX_THRESHOLD,
            },
        },
        "default_pass_threshold": DEFAULT_PASS_THRESHOLD,
        "default_metricx_threshold": DEFAULT_METRICX_THRESHOLD,
        "default_excellent_pass_threshold": DEFAULT_EXCELLENT_PASS_THRESHOLD,
        "default_excellent_metricx_threshold": DEFAULT_EXCELLENT_METRICX_THRESHOLD,
        "model_directories": {
            "comet_model": targets["comet"]["path"],
            "metricx_model": targets["metricx"]["path"],
            "metricx_tokenizer": targets["tokenizer"]["path"],
        },
        # Backward-compatible alias for the CLI info payload.
        "model_paths": {
            "comet": targets["comet"]["path"],
            "metricx": targets["metricx"]["path"],
            "metricx_tokenizer": targets["tokenizer"]["path"],
        },
        "models_ready": {name: entry["ready"] for name, entry in targets.items()},
        "download_endpoints": endpoint_candidates(),
        "env_overrides": [
            "MOREMTQE_COMET_MODEL",
            "MOREMTQE_METRICX_MODEL",
            "MOREMTQE_METRICX_TOKENIZER",
            "MOREMTQE_DOWNLOAD_ENDPOINT",
            "HF_ENDPOINT",
        ],
        "threshold_rule": (
            "Every sentence is judged against both pairs using independent dual-metric "
            "gating. Both metrics are higher-is-better on a 0~1 scale. score-MetricX is "
            "normalized from the raw MetricX error score M via S_M = 1 - M/25 "
            "(range 0~1, higher is better). QUALIFIED: score-COMET >= pass_threshold "
            "(default 0.75) AND score-MetricX >= metricx_threshold (default 0.80; "
            "equivalent to raw error M <= 5.0). EXCELLENT: score-COMET >= "
            "excellent_pass_threshold (default 0.85) AND score-MetricX >= "
            "excellent_metricx_threshold (default 0.90; equivalent to raw error M <= 2.5). "
            "Each pair reports PASS (both pass), WARNING (exactly one fails, failed_metrics "
            "and message identify it), FAIL (both fail). Overall status: EXCELLENT when the "
            "excellent pair passes; QUALIFIED when qualified passes but excellent does not; "
            "otherwise the qualified gate's WARNING/FAIL. Every item includes an English "
            "interpretation: 'Great job!' for EXCELLENT, 'Not bad' for QUALIFIED, and a "
            "low-quality-estimate warning for WARNING/FAIL noting that low scores mean "
            "higher probability of issues, not a confirmed error. No weighted average is "
            "used. Thresholds accept 0~1 or 0~100 percentage values for both metrics. "
            "below_interval is a supplementary COMET flag: score-COMET < mean - population_std."
        ),
        "tools": list(TOOL_NAMES),
        "commands": list(CLI_COMMANDS),
        "mcp_server": {
            "default_transport": DEFAULT_MCP_TRANSPORT,
            "default_host": DEFAULT_MCP_HOST,
            "default_port": DEFAULT_MCP_PORT,
            "streamable_http_path": DEFAULT_MCP_PATH,
            "local_url": f"http://127.0.0.1:{DEFAULT_MCP_PORT}{DEFAULT_MCP_PATH}",
            "lan_url_template": f"http://<LAN-IP>:{DEFAULT_MCP_PORT}{DEFAULT_MCP_PATH}",
            "stdio_compatibility_command": "moremtqe mcp --transport stdio",
        },
    }


def download_models(
    models: str = "all",
    comet_dir: str | Path | None = None,
    metricx_dir: str | Path | None = None,
    tokenizer_dir: str | Path | None = None,
    endpoint: str | None = None,
    use_mirror: bool = True,
    force_download: bool = False,
) -> dict[str, Any]:
    """Download COMET/MetricX weights and tokenizer files into the project models/ directory."""
    from moremtqe.setup import download_models as _download_models

    return _download_models(
        models,
        comet_dir=comet_dir,
        metricx_dir=metricx_dir,
        tokenizer_dir=tokenizer_dir,
        endpoint=endpoint,
        use_mirror=use_mirror,
        force_download=force_download,
    )


def format_translations(
    origin_text: str | None = None,
    translation_text: str | None = None,
    origin_file: str | Path | None = None,
    translation_file: str | Path | None = None,
    output_file: str | Path | None = None,
    detect_languages: bool = True,
) -> dict[str, Any]:
    """Convert parallel source/translation text (inline or files) into MoreMTQE JSON."""
    if origin_text is not None or translation_text is not None:
        if origin_text is None or translation_text is None:
            raise ValueError("origin_text 和 translation_text 必须同时提供")
        data = formatting.format_texts_to_json_dict(
            origin_text, translation_text, detect_languages=detect_languages
        )
        written = None
        if output_file:
            path = Path(output_file)
            if path.parent and str(path.parent) not in ("", "."):
                path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as file:
                json.dump(data, file, ensure_ascii=False, indent=4)
            written = str(path)
    elif origin_file or translation_file:
        origin_file = origin_file or "Origin.txt"
        translation_file = translation_file or "Translation.txt"
        data = formatting.format_to_json(
            origin_file,
            translation_file,
            output_file=output_file,
            detect_languages=detect_languages,
        )
        written = str(Path(output_file)) if output_file else None
    else:
        raise ValueError("请提供 origin_text+translation_text 或 origin_file+translation_file")
    return {
        "count": len(data["translations"]),
        "language_detection": data.get("language_detection"),
        "translations": data["translations"],
        "output_file": written,
    }


def _resolve_items(
    translations: list[dict[str, Any]] | None = None,
    origin_text: str | None = None,
    translation_text: str | None = None,
    origin_file: str | Path | None = None,
    translation_file: str | Path | None = None,
    input_file: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if translations:
        return pipeline.resolve_translations_input(translations=translations)
    if origin_text is not None or translation_text is not None:
        return pipeline.resolve_translations_input(
            origin_text=origin_text,
            translation_text=translation_text,
        )
    if origin_file is not None or translation_file is not None:
        if origin_file is None or translation_file is None:
            raise ValueError("origin_file 和 translation_file 必须同时提供")
        data = formatting.format_to_json(origin_file, translation_file, detect_languages=True)
        items, _ = pipeline.resolve_translations_input(translations=data["translations"])
        extra = {key: value for key, value in data.items() if key != "translations"}
        return items, extra
    if input_file is not None:
        return pipeline.resolve_translations_input(input_file=input_file)
    raise ValueError(
        "未提供翻译数据：请传入 translations、origin_text+translation_text、"
        "origin_file+translation_file 或 input_file"
    )


def evaluate_translations(
    translations: list[dict[str, Any]] | None = None,
    origin_text: str | None = None,
    translation_text: str | None = None,
    origin_file: str | Path | None = None,
    translation_file: str | Path | None = None,
    input_file: str | Path | None = None,
    output_file: str | Path | None = None,
    pass_threshold: float | None = DEFAULT_PASS_THRESHOLD,
    metricx_threshold: float | None = DEFAULT_METRICX_THRESHOLD,
    excellent_pass_threshold: float | None = DEFAULT_EXCELLENT_PASS_THRESHOLD,
    excellent_metricx_threshold: float | None = DEFAULT_EXCELLENT_METRICX_THRESHOLD,
    comet_model: str | None = None,
    metricx_model: str | None = None,
    metricx_tokenizer: str | None = None,
    batch_size: int | None = None,
    metricx_batch_size: int | None = None,
    include_items: bool = True,
) -> dict[str, Any]:
    """Run end-to-end dual-metric evaluation and return the unified payload.

    Both CLI ``evaluate`` and MCP ``evaluate_translations`` call this function.
    """
    resolved, extra = _resolve_items(
        translations=translations,
        origin_text=origin_text,
        translation_text=translation_text,
        origin_file=origin_file,
        translation_file=translation_file,
        input_file=input_file,
    )
    result = pipeline.evaluate_translations(
        resolved,
        comet_model=comet_model,
        metricx_model=metricx_model,
        metricx_tokenizer=metricx_tokenizer,
        batch_size=batch_size,
        metricx_batch_size=metricx_batch_size,
        output_file=output_file,
        extra=extra,
    )
    threshold = scoring.normalize_pass_threshold(pass_threshold)
    excellent_threshold = scoring.normalize_pass_threshold(
        excellent_pass_threshold, DEFAULT_EXCELLENT_PASS_THRESHOLD
    )
    analysis = scoring.analyze_scores(
        result["translations"],
        pass_threshold=threshold,
        metricx_threshold=metricx_threshold,
        excellent_pass_threshold=excellent_threshold,
        excellent_metricx_threshold=excellent_metricx_threshold,
        include_items=include_items,
    )
    payload: dict[str, Any] = {
        "metric": "comet+metricx",
        "mode": "dual_metric_gating_qualified_excellent",
        "count": len(result["translations"]),
        "thresholds": analysis["thresholds"],
        "pass_threshold": threshold,
        "metricx_threshold": analysis["metricx_threshold"],
        "excellent_pass_threshold": excellent_threshold,
        "excellent_metricx_threshold": analysis["excellent_metricx_threshold"],
        "metrics": analysis["metrics"],
        "excellent_count": analysis["excellent_count"],
        "qualified_count": analysis["qualified_count"],
        "passed_count": analysis["passed_count"],
        "warning_count": analysis["warning_count"],
        "failed_count": analysis["failed_count"],
        "output_file": result["output_file"],
        "analysis": analysis,
    }
    if include_items:
        payload["translations"] = result["translations"]
    return payload


def analyze_scores(
    translations: list[dict[str, Any]] | None = None,
    input_file: str | Path | None = None,
    pass_threshold: float | None = DEFAULT_PASS_THRESHOLD,
    metricx_threshold: float | None = DEFAULT_METRICX_THRESHOLD,
    excellent_pass_threshold: float | None = DEFAULT_EXCELLENT_PASS_THRESHOLD,
    excellent_metricx_threshold: float | None = DEFAULT_EXCELLENT_METRICX_THRESHOLD,
    include_items: bool = True,
) -> dict[str, Any]:
    """Analyze existing COMET/MetricX scores using the shared analysis logic."""
    extra: dict[str, Any] = {}
    if translations:
        items = translations
    else:
        path = input_file or "outputINFO.json"
        items, extra = pipeline.resolve_translations_input(input_file=path)
    analysis = scoring.analyze_scores(
        items,
        pass_threshold=pass_threshold,
        metricx_threshold=metricx_threshold,
        excellent_pass_threshold=excellent_pass_threshold,
        excellent_metricx_threshold=excellent_metricx_threshold,
        include_items=include_items,
    )
    if extra:
        analysis["language_detection"] = extra.get("language_detection")
    return analysis


def score_comet(
    translations: list[dict[str, Any]] | None = None,
    origin_text: str | None = None,
    translation_text: str | None = None,
    origin_file: str | Path | None = None,
    translation_file: str | Path | None = None,
    input_file: str | Path | None = None,
    model_directory: str | None = None,
    batch_size: int | None = None,
    *,
    scorer: Callable[..., list[float]] | None = None,
) -> dict[str, Any]:
    """Compute reference-free COMET scores and return the unified payload."""
    items, _ = _resolve_items(
        translations=translations,
        origin_text=origin_text,
        translation_text=translation_text,
        origin_file=origin_file,
        translation_file=translation_file,
        input_file=input_file,
    )
    if scorer is None:
        from moremtqe.comet_metric import score_comet as scorer
    scores = scorer(
        items,
        model_directory=(
            model_directory if model_directory is not None else get_settings().comet_model
        ),
        batch_size=batch_size or 8,
    )
    score_items = [
        {
            "num": item.get("num"),
            "original": item.get("original"),
            "translation": item.get("translation"),
            "score-COMET": score,
        }
        for item, score in zip(items, scores, strict=True)
    ]
    mean = sum(scores) / len(scores) if scores else 0.0
    metadata = get_metric_metadata()
    return {
        "metric": "comet",
        "description": metadata["comet"]["description"],
        "direction": metadata["comet"]["direction"],
        "range": metadata["comet"]["range"],
        "typical_range": metadata["comet"]["typical_range"],
        "metrics": metadata,
        "count": len(score_items),
        "mean": mean,
        "scores": score_items,
    }


def score_metricx(
    translations: list[dict[str, Any]] | None = None,
    origin_text: str | None = None,
    translation_text: str | None = None,
    origin_file: str | Path | None = None,
    translation_file: str | Path | None = None,
    input_file: str | Path | None = None,
    model_directory: str | None = None,
    tokenizer_name: str | None = None,
    batch_size: int | None = None,
    *,
    scorer: Callable[..., list[float]] | None = None,
) -> dict[str, Any]:
    """Compute reference-free normalized MetricX scores (S_M = 1 - M/25)."""
    items, _ = _resolve_items(
        translations=translations,
        origin_text=origin_text,
        translation_text=translation_text,
        origin_file=origin_file,
        translation_file=translation_file,
        input_file=input_file,
    )
    if scorer is None:
        from moremtqe.metricx_metric import score_metricx as scorer
    scores = scorer(
        items,
        model_directory=(
            model_directory if model_directory is not None else get_settings().metricx_model
        ),
        tokenizer_name=tokenizer_name,
        batch_size=batch_size or 1,
    )
    score_items = [
        {
            "num": item.get("num"),
            "original": item.get("original"),
            "translation": item.get("translation"),
            "score-MetricX": score,
        }
        for item, score in zip(items, scores, strict=True)
    ]
    mean = sum(scores) / len(scores) if scores else 0.0
    metadata = get_metric_metadata()
    return {
        "metric": "metricx",
        "description": metadata["metricx"]["description"],
        "direction": metadata["metricx"]["direction"],
        "range": metadata["metricx"]["range"],
        "typical_range": metadata["metricx"]["typical_range"],
        "metrics": metadata,
        "count": len(score_items),
        "mean": mean,
        "scores": score_items,
    }


def read_results(file_path: str | Path = "outputINFO.json") -> dict[str, Any]:
    """Read a MoreMTQE JSON result file (for example outputINFO.json)."""
    path = resolve_path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在：{file_path} (解析为 {path})")
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict) or not isinstance(data.get("translations"), list):
        raise ValueError("JSON文件格式错误，期望包含 translations 列表")
    return {
        "file_path": str(path),
        "count": len(data["translations"]),
        "metrics": get_metric_metadata(),
        "data": data,
    }
