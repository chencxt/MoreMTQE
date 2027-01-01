"""Command line interface for MoreMTQE (reference-free dual-metric QE).

Data commands print the same JSON payloads returned by the corresponding MCP
tools. Both interfaces delegate to :mod:`moremtqe.service`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import typer

from moremtqe import service
from moremtqe.config import (
    DEFAULT_EXCELLENT_METRICX_THRESHOLD,
    DEFAULT_EXCELLENT_PASS_THRESHOLD,
    DEFAULT_MCP_HOST,
    DEFAULT_MCP_PORT,
    DEFAULT_MCP_TRANSPORT,
    DEFAULT_METRICX_THRESHOLD,
    DEFAULT_PASS_THRESHOLD,
)

app = typer.Typer(
    name="moremtqe",
    help=(
        "MoreMTQE: reference-free MT quality estimation with COMET + MetricX "
        "dual-metric gating. Data commands emit unified JSON payloads shared with MCP."
    ),
    no_args_is_help=True,
    add_completion=False,
)

_INPUT_HELP = (
    "输入 JSON (包含 translations 列表)；未提供时读取 Origin/Translation 文本"
)


def _print_json(data: Any) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2)
    stream = getattr(sys.stdout, "buffer", None)
    if stream is not None:
        stream.write((text + "\n").encode("utf-8"))
        stream.flush()
    else:
        typer.echo(text)


def _parse_translations_json(value: str | None) -> list[dict[str, Any]] | None:
    if value is None:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise typer.BadParameter(f"translations JSON 解析失败：{exc}") from exc
    if isinstance(parsed, dict) and isinstance(parsed.get("translations"), list):
        parsed = parsed["translations"]
    if not isinstance(parsed, list):
        raise typer.BadParameter("translations JSON 必须是对象列表")
    return parsed


def _input_kwargs(
    *,
    translations_json: str | None,
    input_file: Path | None,
    origin_text: str | None,
    translation_text: str | None,
    origin_file: Path,
    translation_file: Path,
) -> dict[str, Any]:
    translations = _parse_translations_json(translations_json)
    if translations is not None:
        return {"translations": translations}
    if origin_text is not None or translation_text is not None:
        return {"origin_text": origin_text, "translation_text": translation_text}
    if input_file is not None:
        return {"input_file": input_file}
    return {"origin_file": origin_file, "translation_file": translation_file}


@app.command("info")
def info() -> None:
    """Show default thresholds, COMET/MetricX model paths, and usage hints."""
    _print_json(service.build_info())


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
    result = service.download_models(
        models=models,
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
    translation_file: Path = typer.Option(
        Path("Translation.txt"), "--translation", "-t", help="译文文本文件"
    ),
    origin_text: str | None = typer.Option(None, "--origin-text", help="内联原文文本（每行一句）"),
    translation_text: str | None = typer.Option(
        None, "--translation-text", help="内联译文文本（每行一句）"
    ),
    output_file: Path = typer.Option(
        Path("formatted_translations.json"), "--output", "-O", help="输出 JSON 文件"
    ),
    detect_languages: bool = typer.Option(
        True,
        "--detect-languages/--no-language-detection",
        help="是否检测语言（默认检测；--no-language-detection 跳过）",
    ),
) -> None:
    """Convert Origin.txt / Translation.txt into formatted_translations.json and print JSON."""
    if origin_text is not None or translation_text is not None:
        result = service.format_translations(
            origin_text=origin_text,
            translation_text=translation_text,
            output_file=output_file,
            detect_languages=detect_languages,
        )
    else:
        result = service.format_translations(
            origin_file=origin_file,
            translation_file=translation_file,
            output_file=output_file,
            detect_languages=detect_languages,
        )
    _print_json(result)


@app.command("evaluate")
def evaluate_cmd(
    input_file: Path | None = typer.Option(None, "--input", "-i", help=_INPUT_HELP),
    origin_file: Path = typer.Option(
        Path("Origin.txt"), "--origin", "-o", help="原文文件（未指定 --input 时使用）"
    ),
    translation_file: Path = typer.Option(
        Path("Translation.txt"), "--translation", "-t", help="译文文件（未指定 --input 时使用）"
    ),
    origin_text: str | None = typer.Option(None, "--origin-text", help="内联原文文本（每行一句）"),
    translation_text: str | None = typer.Option(
        None, "--translation-text", help="内联译文文本（每行一句）"
    ),
    translations_json: str | None = typer.Option(
        None, "--translations-json", help="内联 translations JSON 数组（与 MCP translations 对应）"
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
        help=(
            "qualified（合格）MetricX 阈值：归一化 score-MetricX >= 阈值才通过"
            "（S_M = 1 - M/25）；支持 0~1 或 0~100，默认 0.80（80%，等价原始误差 M <= 5.0）"
        ),
    ),
    excellent_pass_threshold: float = typer.Option(
        DEFAULT_EXCELLENT_PASS_THRESHOLD,
        "--excellent-pass-threshold",
        help="excellent（优秀）COMET 阈值：score-COMET >= 阈值才通过；支持 0~1 或 0~100，默认 0.85（85%）",
    ),
    excellent_metricx_threshold: float = typer.Option(
        DEFAULT_EXCELLENT_METRICX_THRESHOLD,
        "--excellent-metricx-threshold",
        help=(
            "excellent（优秀）MetricX 阈值：归一化 score-MetricX >= 阈值才通过"
            "（S_M = 1 - M/25）；支持 0~1 或 0~100，默认 0.90（90%，等价原始误差 M <= 2.5）"
        ),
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
    include_items: bool = typer.Option(
        True, "--include-items/--no-items", help="是否在返回结果中包含逐句条目（--no-items 仅保留摘要）"
    ),
) -> None:
    """Score translations with reference-free COMET + MetricX and print unified JSON."""
    source = _input_kwargs(
        translations_json=translations_json,
        input_file=input_file,
        origin_text=origin_text,
        translation_text=translation_text,
        origin_file=origin_file,
        translation_file=translation_file,
    )
    payload = service.evaluate_translations(
        **source,
        output_file=output_file,
        pass_threshold=pass_threshold,
        metricx_threshold=metricx_threshold,
        excellent_pass_threshold=excellent_pass_threshold,
        excellent_metricx_threshold=excellent_metricx_threshold,
        comet_model=comet_model,
        metricx_model=metricx_model,
        metricx_tokenizer=metricx_tokenizer,
        batch_size=batch_size,
        metricx_batch_size=metricx_batch_size,
        include_items=include_items,
    )
    _print_json(payload)


@app.command("analyze")
def analyze_cmd(
    input_file: Path = typer.Option(Path("outputINFO.json"), "--input", "-i", "--file-path", help="评分 JSON 文件"),
    translations_json: str | None = typer.Option(
        None, "--translations-json", help="内联 translations JSON 数组（与 MCP translations 对应）"
    ),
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
        help=(
            "qualified（合格）MetricX 阈值：归一化 score-MetricX >= 阈值才通过"
            "（S_M = 1 - M/25）；支持 0~1 或 0~100，默认 0.80（80%）"
        ),
    ),
    excellent_pass_threshold: float = typer.Option(
        DEFAULT_EXCELLENT_PASS_THRESHOLD,
        "--excellent-pass-threshold",
        help="excellent（优秀）COMET 阈值：score-COMET >= 阈值才通过；支持 0~1 或 0~100，默认 0.85（85%）",
    ),
    excellent_metricx_threshold: float = typer.Option(
        DEFAULT_EXCELLENT_METRICX_THRESHOLD,
        "--excellent-metricx-threshold",
        help=(
            "excellent（优秀）MetricX 阈值：归一化 score-MetricX >= 阈值才通过"
            "（S_M = 1 - M/25）；支持 0~1 或 0~100，默认 0.90（90%）"
        ),
    ),
    include_items: bool = typer.Option(
        True, "--include-items/--no-items", help="是否包含逐句条目（--no-items 仅保留摘要）"
    ),
) -> None:
    """Analyze existing COMET + MetricX result JSON without loading models."""
    translations = _parse_translations_json(translations_json)
    analysis = service.analyze_scores(
        translations=translations,
        input_file=None if translations is not None else input_file,
        pass_threshold=pass_threshold,
        metricx_threshold=metricx_threshold,
        excellent_pass_threshold=excellent_pass_threshold,
        excellent_metricx_threshold=excellent_metricx_threshold,
        include_items=include_items,
    )
    _print_json(analysis)


@app.command("score-comet")
def score_comet_cmd(
    input_file: Path | None = typer.Option(None, "--input", "-i", help=_INPUT_HELP),
    origin_file: Path = typer.Option(
        Path("Origin.txt"), "--origin", "-o", help="原文文件（未指定 --input 时使用）"
    ),
    translation_file: Path = typer.Option(
        Path("Translation.txt"), "--translation", "-t", help="译文文件（未指定 --input 时使用）"
    ),
    origin_text: str | None = typer.Option(None, "--origin-text", help="内联原文文本（每行一句）"),
    translation_text: str | None = typer.Option(
        None, "--translation-text", help="内联译文文本（每行一句）"
    ),
    translations_json: str | None = typer.Option(
        None, "--translations-json", help="内联 translations JSON 数组（与 MCP translations 对应）"
    ),
    comet_model: str | None = typer.Option(None, "--comet-model", help="COMET 模型目录"),
    batch_size: int | None = typer.Option(None, "--batch-size", help="COMET 批处理大小（可选）"),
) -> None:
    """Compute reference-free COMET scores only and print unified JSON."""
    source = _input_kwargs(
        translations_json=translations_json,
        input_file=input_file,
        origin_text=origin_text,
        translation_text=translation_text,
        origin_file=origin_file,
        translation_file=translation_file,
    )
    payload = service.score_comet(
        **source,
        model_directory=comet_model,
        batch_size=batch_size,
    )
    _print_json(payload)


@app.command("score-metricx")
def score_metricx_cmd(
    input_file: Path | None = typer.Option(None, "--input", "-i", help=_INPUT_HELP),
    origin_file: Path = typer.Option(
        Path("Origin.txt"), "--origin", "-o", help="原文文件（未指定 --input 时使用）"
    ),
    translation_file: Path = typer.Option(
        Path("Translation.txt"), "--translation", "-t", help="译文文件（未指定 --input 时使用）"
    ),
    origin_text: str | None = typer.Option(None, "--origin-text", help="内联原文文本（每行一句）"),
    translation_text: str | None = typer.Option(
        None, "--translation-text", help="内联译文文本（每行一句）"
    ),
    translations_json: str | None = typer.Option(
        None, "--translations-json", help="内联 translations JSON 数组（与 MCP translations 对应）"
    ),
    metricx_model: str | None = typer.Option(
        None, "--metricx-model", help="MetricX 模型目录或 Hugging Face 仓库 ID"
    ),
    metricx_tokenizer: str | None = typer.Option(
        None, "--metricx-tokenizer", help="MetricX 分词器（默认 google/mt5-xl）"
    ),
    metricx_batch_size: int | None = typer.Option(
        None, "--metricx-batch-size", help="MetricX 批处理大小（可选，默认 1）"
    ),
) -> None:
    """Compute normalized reference-free MetricX scores (S_M = 1 - M/25) and print JSON."""
    source = _input_kwargs(
        translations_json=translations_json,
        input_file=input_file,
        origin_text=origin_text,
        translation_text=translation_text,
        origin_file=origin_file,
        translation_file=translation_file,
    )
    payload = service.score_metricx(
        **source,
        model_directory=metricx_model,
        tokenizer_name=metricx_tokenizer,
        batch_size=metricx_batch_size,
    )
    _print_json(payload)


@app.command("read-results")
def read_results_cmd(
    input_file: Path = typer.Option(
        Path("outputINFO.json"), "--input", "-i", "--file-path", help="要读取的结果 JSON 文件"
    ),
) -> None:
    """Read a MoreMTQE JSON result file and print unified JSON."""
    _print_json(service.read_results(file_path=input_file))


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
    transport: str = typer.Option(
        DEFAULT_MCP_TRANSPORT,
        "--transport",
        help=(
            "streamable-http（默认，本机与局域网可同时访问） | sse | "
            "stdio（仅旧客户端本地兼容）"
        ),
    ),
    host: str = typer.Option(
        DEFAULT_MCP_HOST,
        "--host",
        help="HTTP 监听地址；默认 0.0.0.0 同时允许 127.0.0.1 与局域网访问，仅本机可设 127.0.0.1",
    ),
    port: int = typer.Option(
        DEFAULT_MCP_PORT,
        "--port",
        help="HTTP 监听端口（默认 13579，端点 /mcp）",
    ),
) -> None:
    """Start the MCP server (Streamable HTTP by default; stdio for legacy clients)."""
    from moremtqe.mcp_server import run_server
    from moremtqe.setup import ensure_runtime_for_scoring

    if transport not in ("stdio", "sse", "streamable-http"):
        raise typer.BadParameter("transport 必须是 streamable-http、sse 或 stdio")
    ensure_runtime_for_scoring(stream=sys.stderr)
    run_server(transport=transport, host=host, port=port)


# Hidden aliases mirroring MCP tool names for release/test ergonomics.
for _alias, _command in (
    ("moremtqe-info", info),
    ("moremtqe_info", info),
    ("download-models", download_cmd),
    ("download_models", download_cmd),
    ("format-translations", format_cmd),
    ("format_translations", format_cmd),
    ("evaluate-translations", evaluate_cmd),
    ("evaluate_translations", evaluate_cmd),
    ("analyze-scores", analyze_cmd),
    ("analyze_scores", analyze_cmd),
    ("score_comet", score_comet_cmd),
    ("score_metricx", score_metricx_cmd),
    ("read_results", read_results_cmd),
):
    app.command(_alias, hidden=True)(_command)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
