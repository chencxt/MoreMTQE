"""MCP server exposing MoreMTQE reference-free dual-metric tools to agents.

Runs Streamable HTTP by default, bound to ``0.0.0.0:13579`` so one server
accepts both local and LAN clients:
    moremtqe-mcp
    moremtqe mcp
Local endpoint:  http://127.0.0.1:13579/mcp
LAN endpoint:    http://<lan-ip>:13579/mcp

Local stdio remains available as a compatibility transport for older clients:
    moremtqe-mcp --transport stdio
    moremtqe mcp --transport stdio

Tool implementations delegate to :mod:`moremtqe.service`, which is shared with
the CLI so both interfaces return the same payloads.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import socket
import sys
from typing import Any, Literal

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.shared.version import LATEST_PROTOCOL_VERSION, SUPPORTED_PROTOCOL_VERSIONS
from pydantic import BaseModel, Field

from moremtqe import __version__, service
from moremtqe.comet_metric import score_comet as _score_comet
from moremtqe.config import (
    DEFAULT_EXCELLENT_METRICX_THRESHOLD,
    DEFAULT_EXCELLENT_PASS_THRESHOLD,
    DEFAULT_MCP_HOST,
    DEFAULT_MCP_PATH,
    DEFAULT_MCP_PORT,
    DEFAULT_MCP_TRANSPORT,
    DEFAULT_METRICX_THRESHOLD,
    DEFAULT_PASS_THRESHOLD,
)
from moremtqe.metricx_metric import score_metricx as _score_metricx

mcp = FastMCP(
    "MoreMTQE",
    instructions=(
        "Reference-free Machine Translation Quality Estimation toolkit using dual-metric "
        "gating: COMETKiwi (wmt22-cometkiwi-da, higher is better, range 0-1, "
        "typical 0.65-0.95) and MetricX-24 Hybrid Large bfloat16 "
        "(google/metricx-24-hybrid-large-v2p6-bfloat16, normalized quality score "
        "S_M = 1 - M/25 where M is the raw error score, higher is better, range 0-1, "
        "typical 0.68-1.0). Every sentence is judged against two threshold pairs "
        "together: qualified (score-COMET >= 0.75 AND score-MetricX >= 0.80; equivalent "
        "to raw MetricX error M <= 5.0) and excellent (score-COMET >= 0.85 AND "
        "score-MetricX >= 0.90; equivalent to raw MetricX error M <= 2.5). Each pair uses "
        "the same dual-metric gate: PASS when both metrics pass, WARNING when exactly one "
        "fails, FAIL when both fail. Overall status is EXCELLENT (excellent passes), "
        "QUALIFIED (qualified passes but excellent does not), or the qualified gate's "
        "WARNING/FAIL. Thresholds are configurable for debugging but should normally "
        "stay at defaults; both metrics accept 0~1 ratios or 0~100 percentages. "
        "No weighted average is used. Use evaluate_translations for end-to-end "
        "dual-metric scoring, or the individual scoring/analysis tools. Use "
        "download_models to pre-download COMET/MetricX weights and tokenizer into the "
        "project models/ directory (domestic mirror hf-mirror.com first). "
        "Scores are guidance only; final quality should be checked by a human."
    ),
    host=DEFAULT_MCP_HOST,
    port=DEFAULT_MCP_PORT,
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
    return service.build_info()


@mcp.tool()
def download_models(
    models: str = "all",
    comet_dir: str | None = None,
    metricx_dir: str | None = None,
    tokenizer_dir: str | None = None,
    endpoint: str | None = None,
    use_mirror: bool = True,
    force_download: bool = False,
) -> dict[str, Any]:
    """Download COMET/MetricX weights and tokenizer files into the project models/ directory.

    Defaults to the domestic mirror ``https://hf-mirror.com`` with automatic
    fallback to ``https://huggingface.co``. ``models`` accepts ``all``,
    ``comet``, ``metricx``, ``tokenizer``, or a comma-separated combination.
    """
    return service.download_models(
        models=models,
        comet_dir=comet_dir,
        metricx_dir=metricx_dir,
        tokenizer_dir=tokenizer_dir,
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
    return service.format_translations(
        origin_text=origin_text,
        translation_text=translation_text,
        origin_file=origin_file,
        translation_file=translation_file,
        output_file=output_file,
        detect_languages=detect_languages,
    )


@mcp.tool()
def evaluate_translations(
    translations: list[TranslationPair] | None = None,
    origin_text: str | None = None,
    translation_text: str | None = None,
    origin_file: str | None = None,
    translation_file: str | None = None,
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
      3. ``origin_file`` + ``translation_file``: parallel text files
      4. ``input_file``: JSON file with a ``translations`` list

    Each sentence gets ``score-COMET`` (higher is better, range 0-1, typical
    0.65-0.95) and normalized ``score-MetricX`` (S_M = 1 - M/25 where M is the raw
    MetricX error score; higher is better, range 0-1, typical 0.68-1.0). Both
    threshold pairs are judged together using the same independent dual-metric gate:
      * qualified (defaults): score-COMET >= 0.75 AND score-MetricX >= 0.80
        (equivalent to raw MetricX error M <= 5.0)
      * excellent (defaults): score-COMET >= 0.85 AND score-MetricX >= 0.90
        (equivalent to raw MetricX error M <= 2.5)
    Each pair returns PASS/WARNING/FAIL. Overall status is EXCELLENT, QUALIFIED,
    WARNING, or FAIL. Every returned item includes an English ``interpretation``
    of its tier result: GREAT JOB for excellent, NOT BAD for qualified, and a
    low-quality-estimate explanation (with a higher-probability-not-confirmed-error
    caveat) for WARNING/FAIL. Thresholds accept 0~1 or 0~100 percentages and are
    debug-only overrides that normally stay at defaults. Returned payload includes
    metric range/typical_range metadata. ``output_file`` is optional; when set,
    results are written as JSON.
    """
    return service.evaluate_translations(
        translations=_pairs_to_dicts(translations),
        origin_text=origin_text,
        translation_text=translation_text,
        origin_file=origin_file,
        translation_file=translation_file,
        input_file=input_file,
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


@mcp.tool()
def score_comet(
    translations: list[TranslationPair] | None = None,
    origin_text: str | None = None,
    translation_text: str | None = None,
    origin_file: str | None = None,
    translation_file: str | None = None,
    input_file: str | None = None,
    model_directory: str | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Compute reference-free COMET scores only.

    COMET measures translation accuracy/quality (higher is better, range 0-1,
    typical 0.65-0.95). Inputs may be inline translations, inline parallel text,
    parallel text files, or a JSON input file. Returned payload includes metric
    metadata.
    """
    return service.score_comet(
        translations=_pairs_to_dicts(translations),
        origin_text=origin_text,
        translation_text=translation_text,
        origin_file=origin_file,
        translation_file=translation_file,
        input_file=input_file,
        model_directory=model_directory,
        batch_size=batch_size,
        scorer=_score_comet,
    )


@mcp.tool()
def score_metricx(
    translations: list[TranslationPair] | None = None,
    origin_text: str | None = None,
    translation_text: str | None = None,
    origin_file: str | None = None,
    translation_file: str | None = None,
    input_file: str | None = None,
    model_directory: str | None = None,
    tokenizer_name: str | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Compute reference-free normalized MetricX-24 scores only.

    MetricX scores are normalized via S_M = 1 - M/25 where M is the raw error
    score (higher is better, range 0-1, typical 0.68-1.0). Inputs may be inline
    translations, inline parallel text, parallel text files, or a JSON input
    file. Returned payload includes metric metadata.
    """
    return service.score_metricx(
        translations=_pairs_to_dicts(translations),
        origin_text=origin_text,
        translation_text=translation_text,
        origin_file=origin_file,
        translation_file=translation_file,
        input_file=input_file,
        model_directory=model_directory,
        tokenizer_name=tokenizer_name,
        batch_size=batch_size,
        scorer=_score_metricx,
    )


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
    Both metrics are higher-is-better 0~1 scores; score-MetricX is normalized
    from raw error M via S_M = 1 - M/25. Both threshold pairs are judged together
    with the same independent dual gate:
    qualified (default score-COMET >= 0.75 AND score-MetricX >= 0.80) and
    excellent (default score-COMET >= 0.85 AND score-MetricX >= 0.90).
    Overall status is EXCELLENT, QUALIFIED, WARNING, or FAIL. Each item includes
    an English ``interpretation`` field for the tier result. Thresholds accept
    0~1 or 0~100 percentages and are debug-only overrides that normally stay at
    defaults. Result includes ``metrics`` metadata with each metric's range and
    typical_range.
    """
    return service.analyze_scores(
        translations=translations,
        input_file=input_file,
        pass_threshold=pass_threshold,
        metricx_threshold=metricx_threshold,
        excellent_pass_threshold=excellent_pass_threshold,
        excellent_metricx_threshold=excellent_metricx_threshold,
        include_items=include_items,
    )


@mcp.tool()
def read_results(file_path: str = "outputINFO.json") -> dict[str, Any]:
    """Read a MoreMTQE JSON result file (for example outputINFO.json)."""
    return service.read_results(file_path)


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


def transport_security_for_host(host: str) -> TransportSecuritySettings:
    """Choose DNS-rebinding protection based on the HTTP bind address.

    Loopback-only binding keeps strict localhost Host/Origin validation. LAN
    binding (``0.0.0.0``, ``::`` or a LAN IP) must accept requests addressed to
    the machine's LAN address as well as ``127.0.0.1``, so host checking is
    disabled for those bindings.
    """
    normalized = host.strip().lower()
    if normalized in {"127.0.0.1", "localhost", "::1"}:
        return TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[
                "127.0.0.1",
                "127.0.0.1:*",
                "localhost",
                "localhost:*",
                "[::1]",
                "[::1]:*",
            ],
            allowed_origins=[
                "http://127.0.0.1",
                "http://127.0.0.1:*",
                "http://localhost",
                "http://localhost:*",
                "http://[::1]",
                "http://[::1]:*",
            ],
        )
    return TransportSecuritySettings(enable_dns_rebinding_protection=False)


def _is_lan_ipv4(address: str) -> bool:
    """Return True for RFC 1918 private LAN IPv4 addresses."""
    try:
        parts = [int(part) for part in address.split(".")]
    except ValueError:
        return False
    if len(parts) != 4 or any(part < 0 or part > 255 for part in parts):
        return False
    return (
        parts[0] == 10
        or (parts[0] == 192 and parts[1] == 168)
        or (parts[0] == 172 and 16 <= parts[1] <= 31)
    )


def _detect_lan_ip() -> str | None:
    """Best-effort detection of a LAN IPv4 address (prefers hostname resolution)."""
    candidates: list[str] = []
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
        candidates.extend(info[4][0] for info in infos)
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            candidates.append(probe.getsockname()[0])
    except OSError:
        pass
    for address in candidates:
        if _is_lan_ipv4(address):
            return address
    return None


def format_http_banner(
    transport: str,
    host: str,
    port: int,
    *,
    lan_ip: str | None = None,
) -> str:
    """Return the stderr startup banner listing local and LAN endpoints."""
    path = "/sse" if transport == "sse" else DEFAULT_MCP_PATH
    normalized = host.strip().lower()
    lines = [f"[moremtqe] MCP 服务启动中：{transport}，监听 {host}:{port}"]
    if normalized in {"0.0.0.0", "::", "*", ""}:
        lines.append(f"  本机访问：http://127.0.0.1:{port}{path}")
        if lan_ip:
            lines.append(f"  局域网访问：http://{lan_ip}:{port}{path}")
        else:
            lines.append(f"  局域网访问：http://<本机局域网IP>:{port}{path}")
    elif normalized in {"127.0.0.1", "localhost", "::1"}:
        lines.append(f"  仅本机访问：http://127.0.0.1:{port}{path}")
    else:
        lines.append(f"  访问地址：http://{host}:{port}{path}")
    lines.append("  旧客户端本地 stdio 兼容模式：moremtqe mcp --transport stdio")
    return "\n".join(lines)


def run_server(
    transport: Literal["stdio", "sse", "streamable-http"] = DEFAULT_MCP_TRANSPORT,
    host: str = DEFAULT_MCP_HOST,
    port: int = DEFAULT_MCP_PORT,
) -> None:
    """Start the MCP server with the requested transport.

    Defaults to Streamable HTTP bound to all interfaces (local + LAN). The
    legacy synchronous stdio loop is kept for compatibility only.
    """
    from moremtqe.setup import ensure_runtime_for_scoring

    ensure_runtime_for_scoring(stream=sys.stderr)
    if transport == "stdio":
        _run_stdio_sync()
        return
    mcp.settings.host = host
    mcp.settings.port = port
    mcp.settings.transport_security = transport_security_for_host(host)
    lan_ip = _detect_lan_ip() if host.strip().lower() in {"0.0.0.0", "::", "*", ""} else None
    print(
        format_http_banner(transport, host, port, lan_ip=lan_ip),
        file=sys.stderr,
        flush=True,
    )
    mcp.run(transport=transport)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MoreMTQE MCP server (Streamable HTTP by default)")
    parser.add_argument(
        "--transport",
        choices=["streamable-http", "sse", "stdio"],
        default=DEFAULT_MCP_TRANSPORT,
        help=(
            "MCP transport (default: streamable-http; stdio is kept for local "
            "client compatibility)"
        ),
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_MCP_HOST,
        help="HTTP bind host (default: 0.0.0.0, allows local and LAN access)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_MCP_PORT,
        help="HTTP port (default: 13579)",
    )
    args = parser.parse_args(argv)
    run_server(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
