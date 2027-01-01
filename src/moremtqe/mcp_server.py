"""MCP server exposing MoreMTQE reference-free dual-metric tools to agents.

Run with stdio (default, for MCP clients):
    moremtqe-mcp
    moremtqe mcp

Run as streamable HTTP:
    moremtqe mcp --transport streamable-http --host 127.0.0.1 --port 8000
The HTTP endpoint is then ``http://<host>:<port>/mcp``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Literal

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.shared.version import LATEST_PROTOCOL_VERSION, SUPPORTED_PROTOCOL_VERSIONS
from pydantic import BaseModel, Field

from moremtqe import __version__
from moremtqe.comet_metric import score_comet as _score_comet
from moremtqe.config import (
    DEFAULT_EXCELLENT_METRICX_THRESHOLD,
    DEFAULT_EXCELLENT_PASS_THRESHOLD,
    DEFAULT_METRICX_THRESHOLD,
    DEFAULT_PASS_THRESHOLD,
    get_metric_metadata,
    get_settings,
    resolve_path,
)
from moremtqe.formatting import format_texts_to_json_dict, format_to_json
from moremtqe.metricx_metric import score_metricx as _score_metricx
from moremtqe.pipeline import evaluate_translations as _evaluate_translations
from moremtqe.pipeline import resolve_translations_input
from moremtqe.scoring import analyze_scores as _analyze_scores
from moremtqe.scoring import normalize_pass_threshold

mcp = FastMCP(
    "MoreMTQE",
    instructions=(
        "Reference-free Machine Translation Quality Estimation toolkit using dual-metric "
        "gating: COMETKiwi (wmt22-cometkiwi-da, higher is better, range 0-1, "
        "typical 0.65-0.95) and MetricX-24 Hybrid Large bfloat16 "
        "(google/metricx-24-hybrid-large-v2p6-bfloat16, lower is better error score, "
        "range 0-25, typical 0-8). Every sentence is judged against two threshold pairs "
        "together: qualified (score-COMET >= 0.75 AND score-MetricX <= 5.0) and "
        "excellent (score-COMET >= 0.85 AND score-MetricX <= 2.5). Each pair uses the "
        "same dual-metric gate: PASS when both metrics pass, WARNING when exactly one "
        "fails, FAIL when both fail. Overall status is EXCELLENT (excellent passes), "
        "QUALIFIED (qualified passes but excellent does not), or the qualified gate's "
        "WARNING/FAIL. Thresholds are configurable for debugging but should normally "
        "stay at defaults. Use evaluate_translations for end-to-end dual-metric "
        "scoring, or the individual scoring/analysis tools. Use download_models to "
        "pre-download COMET/MetricX weights and tokenizer into the project models/ "
        "directory (domestic mirror hf-mirror.com first). "
        "Scores are guidance only; final quality should be checked by a human."
    ),
)


class TranslationPair(BaseModel):
    num: int | None = Field(default=None, description="Optional 1-based sentence number.")
    original: str = Field(description="Source sentence.")
    translation: str = Field(description="Machine translation to evaluate.")


def _pairs_to_dicts(pairs: list[TranslationPair] | None) -> list[dict[str, Any]] | None:
    if pairs is None:
        return None
    return [pair.model_dump() for pair in pairs]


@mcp.tool()
def moremtqe_info() -> dict[str, Any]:
    """Return MoreMTQE capabilities, default dual-metric thresholds, and model paths."""
    from moremtqe.setup import endpoint_candidates, get_model_targets

    targets = get_model_targets()
    return {
        "name": "MoreMTQE",
        "version": __version__,
        "mode": "reference-free MT quality estimation (QE), dual-metric gating",
        "metrics": get_metric_metadata(),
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
            "models_ready": {name: entry["ready"] for name, entry in targets.items()},
            "download_endpoints": endpoint_candidates(),
            "env_overrides": [
                "MOREMTQE_COMET_MODEL",
                "MOREMTQE_METRICX_MODEL",
                "MOREMTQE_METRICX_TOKENIZER",
                "MOREMTQE_DOWNLOAD_ENDPOINT",
                "HF_ENDPOINT",
            ],
        },
        "threshold_rule": (
            "Every sentence is judged against both pairs using independent dual-metric "
            "gating. QUALIFIED: score-COMET >= pass_threshold (default 0.75) AND "
            "score-MetricX <= metricx_threshold (default 5.0). EXCELLENT: "
            "score-COMET >= excellent_pass_threshold (default 0.85) AND "
            "score-MetricX <= excellent_metricx_threshold (default 2.5). Each pair "
            "reports PASS (both pass), WARNING (exactly one fails, failed_metrics and "
            "message identify it), FAIL (both fail). Overall status: EXCELLENT when the "
            "excellent pair passes; QUALIFIED when qualified passes but excellent does "
            "not; otherwise the qualified gate's WARNING/FAIL. Every item includes "
            "an English interpretation: 'Great job!' for EXCELLENT, 'Not bad' for "
            "QUALIFIED, and a low-quality-estimate warning for WARNING/FAIL noting "
            "that low scores mean higher probability of issues, not a confirmed error. "
            "No weighted average and no score normalization. COMET thresholds accept "
            "0~1 or 0~100 percentage values; MetricX thresholds are in 0~25. "
            "below_interval is a supplementary COMET flag: score-COMET < mean - population_std."
        ),
        "tools": [
            "download_models",
            "evaluate_translations",
            "format_translations",
            "score_comet",
            "score_metricx",
            "analyze_scores",
            "read_results",
            "moremtqe_info",
        ],
    }


@mcp.tool()
def download_models(
    models: str = "all",
    endpoint: str | None = None,
    use_mirror: bool = True,
    force_download: bool = False,
) -> dict[str, Any]:
    """Download COMET/MetricX weights and tokenizer files into the project models/ directory.

    Defaults to the domestic mirror ``https://hf-mirror.com`` with automatic
    fallback to ``https://huggingface.co``. ``models`` accepts ``all``,
    ``comet``, ``metricx``, ``tokenizer``, or a comma-separated combination.
    """
    import moremtqe.setup as setup_module

    return setup_module.download_models(
        models=models,
        endpoint=endpoint,
        use_mirror=use_mirror,
        force_download=force_download,
    )


@mcp.tool()
def format_translations(
    origin_text: str | None = None,
    translation_text: str | None = None,
    origin_file: str | None = None,
    translation_file: str | None = None,
    output_file: str | None = None,
    detect_languages: bool = True,
) -> dict[str, Any]:
    """Convert parallel source/translation text (inline or files) into MoreMTQE JSON.

    Provide inline ``origin_text`` + ``translation_text``, or file paths
    ``origin_file`` + ``translation_file``. Lines must correspond 1:1.
    If ``output_file`` is set, the JSON is written there.
    """
    if origin_text is not None or translation_text is not None:
        if origin_text is None or translation_text is None:
            raise ValueError("origin_text 和 translation_text 必须同时提供")
        data = format_texts_to_json_dict(
            origin_text, translation_text, detect_languages=detect_languages
        )
        written = None
        if output_file:
            written = str(Path(output_file))
            path = Path(output_file)
            if path.parent and str(path.parent) not in ("", "."):
                path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as file:
                json.dump(data, file, ensure_ascii=False, indent=4)
    elif origin_file or translation_file:
        origin_file = origin_file or "Origin.txt"
        translation_file = translation_file or "Translation.txt"
        data = format_to_json(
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


@mcp.tool()
def evaluate_translations(
    translations: list[TranslationPair] | None = None,
    origin_text: str | None = None,
    translation_text: str | None = None,
    input_file: str | None = None,
    output_file: str | None = None,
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
    """Evaluate reference-free COMET + MetricX with qualified/excellent dual-metric gating.

    Input sources (in priority order):
      1. ``translations``: list of {original, translation, num?} pairs
      2. ``origin_text`` + ``translation_text``: raw parallel text, one sentence per line
      3. ``input_file``: JSON file with a ``translations`` list

    Each sentence gets raw ``score-COMET`` (higher is better, range 0-1, typical
    0.65-0.95) and raw ``score-MetricX`` (lower is better error score, range
    0-25, typical 0-8). Both threshold pairs are judged together using the same
    independent dual-metric gate:
      * qualified (defaults): score-COMET >= 0.75 AND score-MetricX <= 5.0
      * excellent (defaults): score-COMET >= 0.85 AND score-MetricX <= 2.5
    Each pair returns PASS/WARNING/FAIL. Overall status is EXCELLENT, QUALIFIED,
    WARNING, or FAIL. Every returned item includes an English ``interpretation``
    of its tier result: GREAT JOB for excellent, NOT BAD for qualified, and a
    low-quality-estimate explanation (with a higher-probability-not-confirmed-error
    caveat) for WARNING/FAIL. Thresholds are debug-only overrides and normally
    stay at defaults. Returned payload includes metric range/typical_range metadata.
    ``output_file`` is optional; when set, results are written as JSON.
    """
    items = _pairs_to_dicts(translations)
    resolved, extra = resolve_translations_input(
        translations=items,
        origin_text=origin_text,
        translation_text=translation_text,
        input_file=input_file,
    )
    result = _evaluate_translations(
        resolved,
        comet_model=comet_model,
        metricx_model=metricx_model,
        metricx_tokenizer=metricx_tokenizer,
        batch_size=batch_size,
        metricx_batch_size=metricx_batch_size,
        output_file=output_file,
        extra=extra,
    )
    threshold = normalize_pass_threshold(pass_threshold)
    excellent_threshold = normalize_pass_threshold(
        excellent_pass_threshold, DEFAULT_EXCELLENT_PASS_THRESHOLD
    )
    analysis = _analyze_scores(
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
        "pass_threshold": threshold,
        "metricx_threshold": analysis["metricx_threshold"],
        "excellent_pass_threshold": excellent_threshold,
        "excellent_metricx_threshold": analysis["excellent_metricx_threshold"],
        "thresholds": analysis["thresholds"],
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


@mcp.tool()
def score_comet(
    translations: list[TranslationPair],
    model_directory: str | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Compute reference-free COMET scores only.

    COMET measures translation accuracy/quality (higher is better, range 0-1,
    typical 0.65-0.95). Returned payload includes metric metadata.
    """
    items = resolve_translations_input(translations=_pairs_to_dicts(translations))[0]
    scores = _score_comet(
        items,
        model_directory=model_directory if model_directory is not None else get_settings().comet_model,
        batch_size=batch_size or 8,
    )
    score_items = []
    for item, score in zip(items, scores, strict=True):
        score_items.append(
            {
                "num": item.get("num"),
                "original": item.get("original"),
                "translation": item.get("translation"),
                "score-COMET": score,
            }
        )
    mean = sum(scores) / len(scores) if scores else 0.0
    metadata = get_metric_metadata()
    return {
        "metric": "comet",
        "description": metadata["comet"]["description"],
        "direction": "higher_is_better",
        "range": metadata["comet"]["range"],
        "typical_range": metadata["comet"]["typical_range"],
        "metrics": metadata,
        "count": len(score_items),
        "mean": mean,
        "scores": score_items,
    }


@mcp.tool()
def score_metricx(
    translations: list[TranslationPair],
    model_directory: str | None = None,
    tokenizer_name: str | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Compute reference-free MetricX-24 error scores only.

    MetricX measures translation error (lower is better, range 0-25, typical
    0-8). Returned payload includes metric metadata.
    """
    items = resolve_translations_input(translations=_pairs_to_dicts(translations))[0]
    scores = _score_metricx(
        items,
        model_directory=(
            model_directory if model_directory is not None else get_settings().metricx_model
        ),
        tokenizer_name=tokenizer_name,
        batch_size=batch_size or 1,
    )
    score_items = []
    for item, score in zip(items, scores, strict=True):
        score_items.append(
            {
                "num": item.get("num"),
                "original": item.get("original"),
                "translation": item.get("translation"),
                "score-MetricX": score,
            }
        )
    mean = sum(scores) / len(scores) if scores else 0.0
    metadata = get_metric_metadata()
    return {
        "metric": "metricx",
        "description": metadata["metricx"]["description"],
        "direction": "lower_is_better",
        "range": metadata["metricx"]["range"],
        "typical_range": metadata["metricx"]["typical_range"],
        "metrics": metadata,
        "count": len(score_items),
        "mean": mean,
        "scores": score_items,
    }


@mcp.tool()
def analyze_scores(
    translations: list[dict[str, Any]] | None = None,
    input_file: str | None = None,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    metricx_threshold: float = DEFAULT_METRICX_THRESHOLD,
    excellent_pass_threshold: float = DEFAULT_EXCELLENT_PASS_THRESHOLD,
    excellent_metricx_threshold: float = DEFAULT_EXCELLENT_METRICX_THRESHOLD,
    include_items: bool = True,
) -> dict[str, Any]:
    """Analyze existing COMET/MetricX scores with qualified/excellent gating without models.

    Provide ``translations`` containing score-COMET and score-MetricX, or
    ``input_file`` (defaults to outputINFO.json when neither is provided).
    Both threshold pairs are judged together with the same independent dual gate:
    qualified (default score-COMET >= 0.75 AND score-MetricX <= 5.0) and
    excellent (default score-COMET >= 0.85 AND score-MetricX <= 2.5).
    Overall status is EXCELLENT, QUALIFIED, WARNING, or FAIL. Each item includes
    an English ``interpretation`` field for the tier result. Thresholds are
    debug-only overrides and normally stay at defaults. Result includes
    ``metrics`` metadata with each metric's range and typical_range.
    """
    extra: dict[str, Any] = {}
    if translations:
        items = translations
    else:
        path = input_file or "outputINFO.json"
        resolved, extra = resolve_translations_input(input_file=path)
        items = resolved
    analysis = _analyze_scores(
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


@mcp.tool()
def read_results(file_path: str = "outputINFO.json") -> dict[str, Any]:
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


def _call_tool_sync(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Run a FastMCP tool and convert the result to an MCP CallToolResult payload."""
    try:
        with contextlib.redirect_stdout(sys.stderr):
            content, structured = anyio.run(mcp.call_tool, name, arguments)
            content_items = [
                item.model_dump(exclude_none=True, mode="json")
                for item in content
            ]
        result: dict[str, Any] = {"content": content_items, "isError": False}
        if structured is not None:
            result["structuredContent"] = structured
        return result
    except Exception as exc:  # noqa: BLE001
        return {
            "content": [{"type": "text", "text": f"Error executing tool {name}: {exc}"}],
            "isError": True,
        }


def _run_stdio_sync() -> None:
    """Minimal synchronous MCP stdio loop.

    The official anyio-based stdio transport keeps a worker thread blocked on
    stdin reads, which on Windows can deadlock when a tool subsequently loads
    native libraries (torch/numpy). Reading stdin synchronously in the main
    thread avoids that interaction while keeping the same JSON-RPC protocol.
    """
    protocol_out = sys.stdout.buffer
    tools_schema = [
        tool.model_dump(by_alias=True, exclude_none=True)
        for tool in anyio.run(mcp.list_tools)
    ]
    instructions = mcp.instructions

    def send(payload: dict[str, Any]) -> None:
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        protocol_out.write(data)
        protocol_out.flush()

    for raw_line in sys.stdin.buffer:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
            continue
        if not isinstance(message, dict):
            continue
        method = message.get("method")
        request_id = message.get("id")
        params = message.get("params") or {}
        is_notification = "id" not in message
        if is_notification:
            # notifications/initialized, notifications/cancelled, etc. need no reply.
            continue
        try:
            if method == "initialize":
                requested = params.get("protocolVersion")
                version = (
                    requested
                    if requested in SUPPORTED_PROTOCOL_VERSIONS
                    else LATEST_PROTOCOL_VERSION
                )
                result: Any = {
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "MoreMTQE", "version": __version__},
                    "instructions": instructions,
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": tools_schema}
            elif method == "tools/call":
                result = _call_tool_sync(params.get("name", ""), params.get("arguments") or {})
            elif method == "resources/list":
                result = {"resources": []}
            elif method == "resources/templates/list":
                result = {"resourceTemplates": []}
            elif method == "prompts/list":
                result = {"prompts": []}
            elif method == "logging/setLevel":
                result = {}
            else:
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": -32601, "message": f"Method not found: {method}"},
                    }
                )
                continue
            send({"jsonrpc": "2.0", "id": request_id, "result": result})
        except Exception as exc:  # noqa: BLE001
            send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32603, "message": str(exc)},
                }
            )


def run_server(
    transport: Literal["stdio", "sse", "streamable-http"] = "stdio",
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Start the MCP server with the requested transport."""
    from moremtqe.setup import ensure_runtime_for_scoring

    ensure_runtime_for_scoring(stream=sys.stderr)
    if transport == "stdio":
        _run_stdio_sync()
        return
    mcp.settings.host = host
    mcp.settings.port = port
    mcp.run(transport=transport)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MoreMTQE MCP server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
        help="MCP transport (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP host for sse/streamable-http")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port for sse/streamable-http")
    args = parser.parse_args(argv)
    run_server(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
