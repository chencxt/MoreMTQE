"""Command line interface for MoreMTQE (reference-free dual-metric QE)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import typer

from moremtqe import __version__
from moremtqe.config import (
    DEFAULT_EXCELLENT_METRICX_THRESHOLD,
    DEFAULT_EXCELLENT_PASS_THRESHOLD,
    DEFAULT_METRICX_THRESHOLD,
    DEFAULT_PASS_THRESHOLD,
    get_metric_metadata,
)

app = typer.Typer(
    name="moremtqe",
    help="MoreMTQE: reference-free MT quality estimation with COMET + MetricX dual-metric gating.",
    no_args_is_help=True,
    add_completion=False,
)


def _print_json(data: Any) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2)
    stream = getattr(sys.stdout, "buffer", None)
    if stream is not None:
        stream.write((text + "\n").encode("utf-8"))
        stream.flush()
    else:
        typer.echo(text)


@app.command()
def info() -> None:
    """Show default thresholds, COMET/MetricX model paths, and usage hints."""
    from moremtqe.setup import endpoint_candidates, get_model_targets

    targets = get_model_targets()
    _print_json(
        {
            "version": __version__,
            "mode": "reference-free QE (dual-metric gating: qualified/excellent)",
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
            "metrics": get_metric_metadata(),
            "model_paths": {
                "comet": targets["comet"]["path"],
                "metricx": targets["metricx"]["path"],
                "metricx_tokenizer": targets["tokenizer"]["path"],
            },
            "models_ready": {name: entry["ready"] for name, entry in targets.items()},
            "download_endpoints": endpoint_candidates(),
            "commands": ["download", "ui", "format", "evaluate", "analyze", "mcp", "info"],
        }
    )


@app.command("download")
def download_cmd(
    models: str = typer.Option(
        "all",
        "--models",
        "-m",
        help="要下载的模型：all、comet、metricx、tokenizer（可逗号组合，如 comet,tokenizer）",
    ),
    comet_dir: Path | None = typer.Option(
        None, "--comet-dir", help="COMET 模型输出目录（默认工程目录 models/wmt22-cometkiwi-da）"
    ),
    metricx_dir: Path | None = typer.Option(
        None,
        "--metricx-dir",
        help="MetricX 模型输出目录（默认工程目录 models/metricx-24-hybrid-large-v2p6-bfloat16）",
    ),
    tokenizer_dir: Path | None = typer.Option(
        None, "--tokenizer-dir", help="MetricX 分词器输出目录（默认工程目录 models/mt5-xl）"
    ),
    endpoint: str | None = typer.Option(None, "--endpoint", help="自定义 Hugging Face 下载端点"),
    use_mirror: bool = typer.Option(
        True,
        "--mirror/--no-mirror",
        help="优先使用国内镜像 https://hf-mirror.com，失败时自动回退官方 huggingface.co",
    ),
    force_download: bool = typer.Option(False, "--force", help="强制重新下载已存在的模型"),
) -> None:
    """Download COMET/MetricX weights and tokenizer into the project models directory."""
    from moremtqe.setup import download_models

    result = download_models(
        models,
        comet_dir=comet_dir,
        metricx_dir=metricx_dir,
        tokenizer_dir=tokenizer_dir,
        endpoint=endpoint,
        use_mirror=use_mirror,
        force_download=force_download,
    )
    _print_json(result)


@app.command("format")
def format_cmd(
    origin_file: Path = typer.Option(Path("Origin.txt"), "--origin", "-o", help="原文文本文件"),
    translation_file: Path = typer.Option(Path("Translation.txt"), "--translation", "-t", help="译文文本文件"),
    output_file: Path = typer.Option(
        Path("formatted_translations.json"), "--output", "-O", help="输出 JSON 文件"
    ),
    no_language_detection: bool = typer.Option(False, "--no-language-detection", help="跳过语言检测"),
) -> None:
    """Convert Origin.txt / Translation.txt into formatted_translations.json."""
    from moremtqe.formatting import format_to_json

    data = format_to_json(
        origin_file,
        translation_file,
        output_file=output_file,
        detect_languages=not no_language_detection,
    )
    typer.echo(f"JSON file has been created successfully: {output_file}")
    typer.echo(f"count={len(data['translations'])}")


@app.command("evaluate")
def evaluate_cmd(
    input_file: Path | None = typer.Option(
        None, "--input", "-i", help="输入 JSON (包含 translations 列表)；未提供时读取 Origin/Translation 文本"
    ),
    origin_file: Path = typer.Option(Path("Origin.txt"), "--origin", "-o", help="原文文件（未指定 --input 时使用）"),
    translation_file: Path = typer.Option(
        Path("Translation.txt"), "--translation", "-t", help="译文文件（未指定 --input 时使用）"
    ),
    output_file: Path = typer.Option(Path("outputINFO.json"), "--output", "-O", help="输出评分 JSON 文件"),
    pass_threshold: float = typer.Option(
        DEFAULT_PASS_THRESHOLD,
        "--pass-threshold",
        "--qualified-pass-threshold",
        help="qualified（合格）COMET 阈值：score-COMET >= 阈值才通过；支持 0~1 或 0~100，默认 0.75（75%）",
    ),
    metricx_threshold: float = typer.Option(
        DEFAULT_METRICX_THRESHOLD,
        "--metricx-threshold",
        "--qualified-metricx-threshold",
        help="qualified（合格）MetricX 阈值：score-MetricX <= 阈值才通过；范围 0~25，默认 5.0",
    ),
    excellent_pass_threshold: float = typer.Option(
        DEFAULT_EXCELLENT_PASS_THRESHOLD,
        "--excellent-pass-threshold",
        help="excellent（优秀）COMET 阈值：score-COMET >= 阈值才通过；支持 0~1 或 0~100，默认 0.85（85%）",
    ),
    excellent_metricx_threshold: float = typer.Option(
        DEFAULT_EXCELLENT_METRICX_THRESHOLD,
        "--excellent-metricx-threshold",
        help="excellent（优秀）MetricX 阈值：score-MetricX <= 阈值才通过；范围 0~25，默认 2.5",
    ),
    comet_model: str | None = typer.Option(None, "--comet-model", help="COMET 模型目录"),
    metricx_model: str | None = typer.Option(
        None, "--metricx-model", help="MetricX 模型目录或 Hugging Face 仓库 ID"
    ),
    metricx_tokenizer: str | None = typer.Option(
        None, "--metricx-tokenizer", help="MetricX 分词器（默认 google/mt5-xl）"
    ),
    batch_size: int | None = typer.Option(None, "--batch-size", help="COMET 批处理大小（可选）"),
    metricx_batch_size: int | None = typer.Option(
        None, "--metricx-batch-size", help="MetricX 批处理大小（可选，默认 1）"
    ),
    no_items: bool = typer.Option(False, "--no-items", help="终端只打印摘要，不打印逐句结果"),
) -> None:
    """Score translations with reference-free COMET + MetricX and write outputINFO.json."""
    from moremtqe.formatting import format_to_json
    from moremtqe.pipeline import evaluate_translations, resolve_translations_input
    from moremtqe.scoring import analyze_scores
    from moremtqe.setup import ensure_runtime_for_scoring

    ensure_runtime_for_scoring(stream=sys.stderr)

    if input_file is not None:
        translations, extra = resolve_translations_input(input_file=input_file)
    else:
        data = format_to_json(origin_file, translation_file)
        translations, extra = resolve_translations_input(translations=data["translations"])
        extra = {key: value for key, value in data.items() if key != "translations"}

    result = evaluate_translations(
        translations,
        comet_model=comet_model,
        metricx_model=metricx_model,
        metricx_tokenizer=metricx_tokenizer,
        batch_size=batch_size,
        metricx_batch_size=metricx_batch_size,
        output_file=output_file,
        extra=extra,
    )
    analysis = analyze_scores(
        result["translations"],
        pass_threshold=pass_threshold,
        metricx_threshold=metricx_threshold,
        excellent_pass_threshold=excellent_pass_threshold,
        excellent_metricx_threshold=excellent_metricx_threshold,
        include_items=not no_items,
    )
    typer.echo(f"已生成文件：{output_file}")
    _print_json(analysis)


@app.command("analyze")
def analyze_cmd(
    input_file: Path = typer.Option(Path("outputINFO.json"), "--input", "-i", help="评分 JSON 文件"),
    pass_threshold: float = typer.Option(
        DEFAULT_PASS_THRESHOLD,
        "--pass-threshold",
        "--qualified-pass-threshold",
        help="qualified（合格）COMET 阈值：score-COMET >= 阈值才通过；支持 0~1 或 0~100，默认 0.75（75%）",
    ),
    metricx_threshold: float = typer.Option(
        DEFAULT_METRICX_THRESHOLD,
        "--metricx-threshold",
        "--qualified-metricx-threshold",
        help="qualified（合格）MetricX 阈值：score-MetricX <= 阈值才通过；范围 0~25，默认 5.0",
    ),
    excellent_pass_threshold: float = typer.Option(
        DEFAULT_EXCELLENT_PASS_THRESHOLD,
        "--excellent-pass-threshold",
        help="excellent（优秀）COMET 阈值：score-COMET >= 阈值才通过；支持 0~1 或 0~100，默认 0.85（85%）",
    ),
    excellent_metricx_threshold: float = typer.Option(
        DEFAULT_EXCELLENT_METRICX_THRESHOLD,
        "--excellent-metricx-threshold",
        help="excellent（优秀）MetricX 阈值：score-MetricX <= 阈值才通过；范围 0~25，默认 2.5",
    ),
    no_items: bool = typer.Option(False, "--no-items", help="只输出摘要与未通过条目"),
) -> None:
    """Analyze existing COMET + MetricX result JSON without loading models."""
    from moremtqe.pipeline import resolve_translations_input
    from moremtqe.scoring import analyze_scores

    translations, extra = resolve_translations_input(input_file=input_file)
    analysis = analyze_scores(
        translations,
        pass_threshold=pass_threshold,
        metricx_threshold=metricx_threshold,
        excellent_pass_threshold=excellent_pass_threshold,
        excellent_metricx_threshold=excellent_metricx_threshold,
        include_items=not no_items,
    )
    if extra:
        analysis["language_detection"] = extra.get("language_detection")
    _print_json(analysis)


@app.command("ui")
def ui_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Gradio 监听地址"),
    port: int = typer.Option(7860, "--port", help="Gradio 监听端口"),
    share: bool = typer.Option(False, "--share", help="创建 Gradio 公网分享链接"),
) -> None:
    """Launch the Gradio WebUI."""
    from moremtqe.setup import ensure_runtime_for_scoring
    from moremtqe.webui import launch_ui

    ensure_runtime_for_scoring(stream=sys.stderr)
    launch_ui(server_name=host, server_port=port, share=share)


@app.command("mcp")
def mcp_cmd(
    transport: str = typer.Option("stdio", "--transport", help="stdio | sse | streamable-http"),
    host: str = typer.Option("127.0.0.1", "--host", help="HTTP 监听地址（sse/streamable-http）"),
    port: int = typer.Option(8000, "--port", help="HTTP 监听端口（sse/streamable-http）"),
) -> None:
    """Start the MCP server for agent integration."""
    from moremtqe.mcp_server import run_server
    from moremtqe.setup import ensure_runtime_for_scoring

    if transport not in ("stdio", "sse", "streamable-http"):
        raise typer.BadParameter("transport 必须是 stdio、sse 或 streamable-http")
    ensure_runtime_for_scoring(stream=sys.stderr)
    run_server(transport=transport, host=host, port=port)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
