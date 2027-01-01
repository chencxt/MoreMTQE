from __future__ import annotations

import json
from pathlib import Path

import pytest

from moremtqe.config import (
    DEFAULT_EXCELLENT_METRICX_THRESHOLD,
    DEFAULT_EXCELLENT_PASS_THRESHOLD,
    DEFAULT_METRICX_THRESHOLD,
    DEFAULT_PASS_THRESHOLD,
    METRIC_SCORE_KEYS,
    get_metric_metadata,
)
from moremtqe.formatting import build_translations, filter_invalid_characters, format_texts_to_json_dict
from moremtqe.metricx_metric import format_metricx_prompt, normalize_metricx_score, score_metricx
from moremtqe.metricx_modeling import MT5ForRegression
from moremtqe.pipeline import evaluate_translations, normalize_translations, resolve_translations_input
from moremtqe.scoring import (
    analyze_scores,
    evaluate_dual_gate,
    evaluate_dual_tiers,
    normalize_metricx_threshold,
    normalize_pass_threshold,
)


def test_default_thresholds_and_score_keys():
    assert DEFAULT_PASS_THRESHOLD == 0.75
    assert DEFAULT_METRICX_THRESHOLD == 0.80
    assert DEFAULT_EXCELLENT_PASS_THRESHOLD == 0.85
    assert DEFAULT_EXCELLENT_METRICX_THRESHOLD == 0.90
    assert METRIC_SCORE_KEYS == {"comet": "score-COMET", "metricx": "score-MetricX"}
    metrics = get_metric_metadata()
    assert metrics["comet"]["direction"] == "higher_is_better"
    assert "accuracy" in metrics["comet"]["description"]
    assert "higher is better" in metrics["comet"]["description"]
    assert "range 0-1" in metrics["comet"]["description"]
    assert "typical 0.65-0.95" in metrics["comet"]["description"]
    assert metrics["comet"]["range"] == [0.0, 1.0]
    assert metrics["comet"]["typical_range"] == [0.65, 0.95]
    assert metrics["metricx"]["direction"] == "higher_is_better"
    assert "normalized" in metrics["metricx"]["description"]
    assert "1 - M/25" in metrics["metricx"]["description"]
    assert "higher is better" in metrics["metricx"]["description"]
    assert "range 0-1" in metrics["metricx"]["description"]
    assert "typical 0.68-1.0" in metrics["metricx"]["description"]
    assert metrics["metricx"]["range"] == [0.0, 1.0]
    assert metrics["metricx"]["typical_range"] == [0.68, 1.0]
    assert metrics["metricx"]["normalization"] == "1 - M/25"


def test_filter_invalid_characters():
    assert filter_invalid_characters("a\u0000b\n") == "a.b."


def test_build_translations_rejects_mismatched_lines():
    with pytest.raises(ValueError):
        build_translations(["a", "b"], ["a"])


def test_format_texts_to_json_dict():
    data = format_texts_to_json_dict("Hello world\n\nHow are you?", "你好世界\n你好吗？", detect_languages=False)
    assert len(data["translations"]) == 2
    assert data["translations"][0] == {"num": 1, "original": "Hello world", "translation": "你好世界"}
    assert "language_detection" not in data


def test_normalize_translations_aliases_and_num():
    items = normalize_translations([{"src": "a", "mt": "b"}, {"num": 7, "original": "c", "translation": "d"}])
    assert items[0]["num"] == 1
    assert items[0]["original"] == "a"
    assert items[0]["translation"] == "b"
    assert items[1]["num"] == 7


def test_resolve_translations_input_from_json(tmp_path):
    path = tmp_path / "in.json"
    path.write_text(json.dumps({"translations": [{"num": 1, "original": "a", "translation": "b"}], "x": 1}), encoding="utf-8")
    items, extra = resolve_translations_input(input_file=path)
    assert items[0]["original"] == "a"
    assert extra == {"x": 1}


def test_evaluate_dual_gate_statuses_and_defaults():
    passed = evaluate_dual_gate(0.90, 0.95)
    assert passed["status"] == "PASS"
    assert passed["comet_passed"] is True
    assert passed["metricx_passed"] is True
    assert passed["failed_metrics"] == []

    comet_low = evaluate_dual_gate(0.70, 0.95)
    assert comet_low["status"] == "WARNING"
    assert comet_low["failed_metrics"] == ["comet"]
    assert "COMET" in comet_low["message"]
    assert "过低" in comet_low["message"]

    metricx_low = evaluate_dual_gate(0.90, 0.70)
    assert metricx_low["status"] == "WARNING"
    assert metricx_low["failed_metrics"] == ["metricx"]
    assert "MetricX" in metricx_low["message"]

    both_fail = evaluate_dual_gate(0.70, 0.70)
    assert both_fail["status"] == "FAIL"
    assert both_fail["failed_metrics"] == ["comet", "metricx"]

    boundary = evaluate_dual_gate(0.75, 0.80)
    assert boundary["status"] == "PASS"
    assert evaluate_dual_gate(0.749, 0.80)["status"] == "WARNING"
    assert evaluate_dual_gate(0.75, 0.799)["status"] == "WARNING"


def test_evaluate_dual_tiers_statuses_and_boundaries():
    excellent = evaluate_dual_tiers(0.90, 0.95)
    assert excellent["status"] == "EXCELLENT"
    assert excellent["qualified_passed"] is True
    assert excellent["excellent_passed"] is True
    assert excellent["qualified"]["status"] == "PASS"
    assert excellent["excellent"]["status"] == "PASS"
    assert excellent["interpretation"] == "Great job! Translation meets the excellent thresholds."

    qualified_only = evaluate_dual_tiers(0.80, 0.95)
    assert qualified_only["status"] == "QUALIFIED"
    assert qualified_only["qualified_passed"] is True
    assert qualified_only["excellent_passed"] is False
    assert qualified_only["qualified"]["status"] == "PASS"
    assert qualified_only["excellent"]["status"] == "WARNING"
    assert qualified_only["excellent"]["failed_metrics"] == ["comet"]
    assert qualified_only["interpretation"] == "Not bad - translation meets the qualified thresholds."

    qualified_excellent_both_fail = evaluate_dual_tiers(0.80, 0.85)
    assert qualified_excellent_both_fail["status"] == "QUALIFIED"
    assert qualified_excellent_both_fail["qualified"]["status"] == "PASS"
    assert qualified_excellent_both_fail["excellent"]["status"] == "FAIL"
    assert qualified_excellent_both_fail["excellent"]["failed_metrics"] == ["comet", "metricx"]

    warning = evaluate_dual_tiers(0.70, 0.95)
    assert warning["status"] == "WARNING"
    assert warning["qualified"]["status"] == "WARNING"
    assert warning["excellent"]["status"] == "WARNING"
    assert warning["failed_metrics"] == ["comet"]
    assert "Low quality estimate" in warning["interpretation"]
    assert "not a confirmed error" in warning["interpretation"]
    assert "proper nouns" in warning["interpretation"]

    both_fail = evaluate_dual_tiers(0.70, 0.70)
    assert both_fail["status"] == "FAIL"
    assert both_fail["qualified"]["status"] == "FAIL"
    assert both_fail["failed_metrics"] == ["comet", "metricx"]
    assert "Low quality estimate" in both_fail["interpretation"]

    boundary = evaluate_dual_tiers(0.85, 0.90)
    assert boundary["status"] == "EXCELLENT"
    just_below = evaluate_dual_tiers(0.849, 0.90)
    assert just_below["status"] == "QUALIFIED"
    assert just_below["excellent"]["status"] == "WARNING"
    just_below_metricx = evaluate_dual_tiers(0.85, 0.899)
    assert just_below_metricx["status"] == "QUALIFIED"
    assert just_below_metricx["excellent"]["failed_metrics"] == ["metricx"]
    qualified_boundary = evaluate_dual_tiers(0.75, 0.80)
    assert qualified_boundary["status"] == "QUALIFIED"
    assert qualified_boundary["qualified"]["status"] == "PASS"


def test_analyze_scores_dual_metric_counts_and_thresholds():
    items = [
        {"num": 1, "original": "a", "translation": "b", "score-COMET": 0.9, "score-MetricX": 0.96},
        {"num": 2, "original": "c", "translation": "d", "score-COMET": 0.7, "score-MetricX": 0.96},
        {"num": 3, "original": "e", "translation": "f", "score-COMET": 0.9, "score-MetricX": 0.78},
        {"num": 4, "original": "g", "translation": "h", "score-COMET": 0.5, "score-MetricX": 0.72},
    ]
    analysis = analyze_scores(items)
    assert analysis["pass_threshold"] == 0.75
    assert analysis["metricx_threshold"] == 0.80
    assert analysis["excellent_pass_threshold"] == 0.85
    assert analysis["excellent_metricx_threshold"] == 0.90
    assert analysis["thresholds"] == {
        "qualified": {"pass_threshold": 0.75, "metricx_threshold": 0.80},
        "excellent": {"pass_threshold": 0.85, "metricx_threshold": 0.90},
    }
    assert analysis["metricx_enabled"] is True
    assert analysis["qualified_count"] == 1
    assert analysis["excellent_count"] == 1
    assert analysis["passed_count"] == 1
    assert analysis["warning_count"] == 2
    assert analysis["failed_count"] == 1
    assert analysis["not_passed_count"] == 3
    assert analysis["qualified_rate"] == pytest.approx(0.25)
    assert analysis["excellent_rate"] == pytest.approx(0.25)
    assert analysis["pass_rate"] == pytest.approx(0.25)
    assert analysis["warning_rate"] == pytest.approx(0.5)
    assert analysis["fail_rate"] == pytest.approx(0.25)
    assert analysis["qualified"]["passed_count"] == 1
    assert analysis["qualified"]["warning_count"] == 2
    assert analysis["qualified"]["failed_count"] == 1
    assert analysis["excellent"]["passed_count"] == 1
    assert analysis["excellent"]["warning_count"] == 2
    assert analysis["excellent"]["failed_count"] == 1
    assert analysis["metrics"]["comet"]["range"] == [0.0, 1.0]
    assert analysis["metrics"]["comet"]["typical_range"] == [0.65, 0.95]
    assert analysis["metrics"]["metricx"]["range"] == [0.0, 1.0]
    assert analysis["metrics"]["metricx"]["typical_range"] == [0.68, 1.0]
    assert [entry["num"] for entry in analysis["warnings"]] == [2, 3]
    assert analysis["warnings"][0]["failed_metrics"] == ["comet"]
    assert analysis["warnings"][1]["failed_metrics"] == ["metricx"]
    assert [entry["num"] for entry in analysis["failed"]] == [4]
    assert analysis["failed"][0]["status"] == "FAIL"
    assert analysis["failed"][0]["passed"] is False
    assert analysis["metricx_mean_score"] == pytest.approx((0.96 + 0.96 + 0.78 + 0.72) / 4)
    assert analysis["below_interval_count"] == 1
    assert analysis["below_interval"][0]["num"] == 4
    assert "weighted_mean" not in analysis
    assert len(analysis["items"]) == 4
    assert analysis["items"][0]["status"] == "EXCELLENT"
    assert analysis["items"][0]["interpretation"] == (
        "Great job! Translation meets the excellent thresholds."
    )
    assert analysis["items"][0]["qualified"]["status"] == "PASS"
    assert analysis["items"][0]["excellent"]["status"] == "PASS"
    assert analysis["items"][0]["score-MetricX"] == pytest.approx(0.96)
    assert analysis["items"][1]["status"] == "WARNING"
    assert "not a confirmed error" in analysis["items"][1]["interpretation"]
    assert analysis["items"][2]["status"] == "WARNING"
    assert analysis["items"][3]["status"] == "FAIL"

    custom = analyze_scores(items, metricx_threshold=0.6)
    assert custom["metricx_threshold"] == 0.6
    assert custom["passed_count"] == 2
    assert custom["qualified_count"] == 2
    assert custom["excellent_count"] == 1
    assert custom["warning_count"] == 2
    assert custom["failed_count"] == 0
    assert custom["items"][2]["status"] == "QUALIFIED"

    percent = analyze_scores(items, pass_threshold=90)
    assert percent["pass_threshold"] == 0.9
    excellent_percent = analyze_scores(items, excellent_pass_threshold=90)
    assert excellent_percent["excellent_pass_threshold"] == 0.9
    metricx_percent = analyze_scores(items, metricx_threshold=60)
    assert metricx_percent["metricx_threshold"] == pytest.approx(0.6)
    none_override = analyze_scores(
        items,
        pass_threshold=None,
        metricx_threshold=None,
        excellent_pass_threshold=None,
        excellent_metricx_threshold=None,
    )
    assert none_override["thresholds"] == {
        "qualified": {"pass_threshold": 0.75, "metricx_threshold": 0.80},
        "excellent": {"pass_threshold": 0.85, "metricx_threshold": 0.90},
    }

    with pytest.raises(ValueError):
        normalize_pass_threshold(150)
    with pytest.raises(ValueError):
        normalize_pass_threshold(-0.1)
    with pytest.raises(ValueError):
        normalize_metricx_threshold(-0.1)
    with pytest.raises(ValueError):
        normalize_metricx_threshold(101)
    assert normalize_metricx_threshold(80) == pytest.approx(0.80)


def test_analyze_scores_qualified_and_excellent_tier_counts():
    items = [
        {"num": 1, "original": "a", "translation": "b", "score-COMET": 0.9, "score-MetricX": 0.96},
        {"num": 2, "original": "c", "translation": "d", "score-COMET": 0.8, "score-MetricX": 0.96},
        {"num": 3, "original": "e", "translation": "f", "score-COMET": 0.8, "score-MetricX": 0.84},
        {"num": 4, "original": "g", "translation": "h", "score-COMET": 0.7, "score-MetricX": 0.96},
        {"num": 5, "original": "i", "translation": "j", "score-COMET": 0.7, "score-MetricX": 0.76},
    ]
    analysis = analyze_scores(items)
    assert [item["status"] for item in analysis["items"]] == [
        "EXCELLENT",
        "QUALIFIED",
        "QUALIFIED",
        "WARNING",
        "FAIL",
    ]
    assert analysis["excellent_count"] == 1
    assert analysis["qualified_count"] == 3
    assert analysis["passed_count"] == 3
    assert analysis["warning_count"] == 1
    assert analysis["failed_count"] == 1
    assert analysis["excellent"]["passed_count"] == 1
    assert analysis["excellent"]["warning_count"] == 2
    assert analysis["excellent"]["failed_count"] == 2
    assert analysis["qualified"]["passed_count"] == 3
    assert analysis["qualified"]["warning_count"] == 1
    assert analysis["qualified"]["failed_count"] == 1
    # QUALIFIED item where excellent fails both metrics.
    assert analysis["items"][2]["qualified"]["status"] == "PASS"
    assert analysis["items"][2]["excellent"]["status"] == "FAIL"
    assert analysis["items"][2]["excellent"]["failed_metrics"] == ["comet", "metricx"]
    assert analysis["items"][2]["interpretation"] == (
        "Not bad - translation meets the qualified thresholds."
    )
    # QUALIFIED item where exactly one excellent metric fails.
    assert analysis["items"][1]["excellent"]["status"] == "WARNING"
    assert analysis["items"][1]["interpretation"] == (
        "Not bad - translation meets the qualified thresholds."
    )
    assert analysis["items"][3]["interpretation"].startswith("Low quality estimate")
    assert analysis["items"][4]["interpretation"].startswith("Low quality estimate")


def test_analyze_scores_legacy_comet_only():
    items = [
        {"num": 1, "original": "a", "translation": "b", "score-COMET": 0.9},
        {"num": 2, "original": "c", "translation": "d", "score-COMET": 0.5},
    ]
    analysis = analyze_scores(items)
    assert analysis["metricx_enabled"] is False
    assert analysis["qualified_count"] == 1
    assert analysis["excellent_count"] == 1
    assert analysis["passed_count"] == 1
    assert analysis["warning_count"] == 0
    assert analysis["failed_count"] == 1
    assert analysis["items"][0]["status"] == "EXCELLENT"
    assert analysis["items"][0]["interpretation"] == (
        "Great job! Translation meets the excellent thresholds."
    )
    assert analysis["items"][1]["status"] == "FAIL"
    assert analysis["items"][1]["interpretation"].startswith("Low quality estimate")
    assert analysis["items"][1]["metricx_passed"] is None
    assert analysis["items"][0]["qualified"]["status"] == "PASS"
    assert analysis["items"][0]["excellent"]["status"] == "PASS"
    assert "score-MetricX" not in analysis["items"][0]
    assert "note" in analysis
    assert analysis["metrics"]["comet"]["description"]


def test_analyze_scores_missing_or_partial_scores():
    with pytest.raises(ValueError):
        analyze_scores([{"num": 1, "original": "a", "translation": "b"}])
    with pytest.raises(ValueError):
        analyze_scores(
            [
                {"num": 1, "original": "a", "translation": "b", "score-COMET": 0.9, "score-MetricX": 1.0},
                {"num": 2, "original": "c", "translation": "d", "score-COMET": 0.9},
            ]
        )


def test_analyze_scores_empty():
    analysis = analyze_scores([])
    assert analysis["count"] == 0
    assert analysis["failed"] == []
    assert analysis["warnings"] == []
    assert analysis["below_interval"] == []
    assert analysis["mean_score"] == 0.0
    assert analysis["qualified_count"] == 0
    assert analysis["excellent_count"] == 0
    assert analysis["passed_count"] == 0
    assert analysis["metricx_enabled"] is True
    assert analysis["thresholds"]["excellent"] == {
        "pass_threshold": 0.85,
        "metricx_threshold": 0.90,
    }
    assert analysis["metrics"]["comet"]["range"] == [0.0, 1.0]


def test_metricx_prompt_and_empty_scoring():
    assert format_metricx_prompt("Hello", "你好") == "source: Hello candidate: 你好"
    assert score_metricx([]) == []
    assert normalize_metricx_score(0.0) == 1.0
    assert normalize_metricx_score(5.0) == pytest.approx(0.80)
    assert normalize_metricx_score(12.5) == pytest.approx(0.50)
    assert normalize_metricx_score(25.0) == pytest.approx(0.0)


def test_pipeline_scores_both_metrics(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "moremtqe.comet_metric.score_comet",
        lambda items, **kwargs: [0.9 for _ in items],
    )
    monkeypatch.setattr(
        "moremtqe.metricx_metric.score_metricx",
        lambda items, **kwargs: [0.95 for _ in items],
    )
    output = tmp_path / "out.json"
    result = evaluate_translations(
        [{"num": 1, "original": "Hello", "translation": "你好"}],
        output_file=output,
    )
    scored = result["translations"][0]
    assert scored["score-COMET"] == 0.9
    assert scored["score-MetricX"] == 0.95
    assert result["metrics"]["metricx"]["typical_range"] == [0.68, 1.0]
    assert "description" in result["metrics"]["comet"]
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["translations"][0]["score-MetricX"] == 0.95
    assert written["metrics"]["comet"]["range"] == [0.0, 1.0]
    assert written["metrics"]["metricx"]["typical_range"] == [0.68, 1.0]
    assert "higher is better" in written["metrics"]["metricx"]["description"]
    assert "1 - M/25" in written["metrics"]["metricx"]["description"]


def test_metricx_regression_head_forward_bf16():
    import torch
    from transformers import MT5Config

    config = MT5Config(
        vocab_size=250090,
        d_model=8,
        d_kv=4,
        d_ff=16,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=2,
        dropout_rate=0.0,
    )
    model = MT5ForRegression(config).to(dtype=torch.bfloat16)
    model.eval()
    input_ids = torch.tensor([[5, 6, 7, 1], [8, 9, 1, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])
    with torch.inference_mode():
        output = model(input_ids=input_ids, attention_mask=attention_mask)
    assert output.predictions.shape == (2,)
    assert output.predictions.dtype == torch.bfloat16
    assert torch.all(output.predictions >= 0)
    assert torch.all(output.predictions <= 25)


def test_mcp_server_tools_registered():
    from moremtqe import service
    from moremtqe.mcp_server import mcp

    tool_names = {tool.name for tool in mcp._tool_manager.list_tools()}
    for expected in service.TOOL_NAMES:
        assert expected in tool_names
    assert "score_bertscore" not in tool_names
    assert "score_similarity" not in tool_names


def test_mcp_defaults_to_streamable_http_for_local_and_lan(monkeypatch):
    from moremtqe import mcp_server

    captured = []

    def fake_run_server(**kwargs):
        captured.append(kwargs)

    monkeypatch.setattr(mcp_server, "run_server", fake_run_server)
    mcp_server.main([])
    mcp_server.main(["--transport", "stdio"])
    assert captured == [
        {"transport": "streamable-http", "host": "0.0.0.0", "port": 13579},
        {"transport": "stdio", "host": "0.0.0.0", "port": 13579},
    ]


def test_cli_mcp_defaults_to_streamable_http(monkeypatch):
    from typer.testing import CliRunner

    from moremtqe import mcp_server, setup
    from moremtqe.cli import app

    captured = []
    monkeypatch.setattr(setup, "ensure_runtime_for_scoring", lambda **kwargs: None)
    monkeypatch.setattr(mcp_server, "run_server", lambda **kwargs: captured.append(kwargs))
    runner = CliRunner()
    result = runner.invoke(app, ["mcp"])
    assert result.exit_code == 0, result.output
    assert captured[-1] == {
        "transport": "streamable-http",
        "host": "0.0.0.0",
        "port": 13579,
    }
    result = runner.invoke(app, ["mcp", "--transport", "stdio"])
    assert result.exit_code == 0, result.output
    assert captured[-1]["transport"] == "stdio"


def test_mcp_http_defaults_allow_lan_and_local(monkeypatch, capsys):
    from moremtqe import mcp_server, setup

    assert mcp_server.mcp.settings.host == "0.0.0.0"
    assert mcp_server.mcp.settings.port == 13579
    lan_security = mcp_server.transport_security_for_host("0.0.0.0")
    assert lan_security.enable_dns_rebinding_protection is False
    loopback_security = mcp_server.transport_security_for_host("127.0.0.1")
    assert loopback_security.enable_dns_rebinding_protection is True
    assert "localhost:*" in loopback_security.allowed_hosts

    monkeypatch.setattr(setup, "ensure_runtime_for_scoring", lambda **kwargs: None)
    monkeypatch.setattr(mcp_server, "_detect_lan_ip", lambda: "192.168.1.23")
    run_calls = []
    monkeypatch.setattr(mcp_server.mcp, "run", lambda **kwargs: run_calls.append(kwargs))
    original_security = mcp_server.mcp.settings.transport_security
    try:
        mcp_server.run_server(port=8123)
        assert run_calls[-1] == {"transport": "streamable-http"}
        settings = mcp_server.mcp.settings
        assert settings.host == "0.0.0.0"
        assert settings.port == 8123
        assert settings.transport_security is not None
        assert settings.transport_security.enable_dns_rebinding_protection is False
        banner = capsys.readouterr().err
        assert "http://127.0.0.1:8123/mcp" in banner
        assert "http://192.168.1.23:8123/mcp" in banner

        mcp_server.run_server(transport="streamable-http", host="127.0.0.1", port=8124)
        assert mcp_server.mcp.settings.transport_security.enable_dns_rebinding_protection is True
        assert "仅本机访问" in capsys.readouterr().err
    finally:
        mcp_server.mcp.settings.host = "0.0.0.0"
        mcp_server.mcp.settings.port = 13579
        mcp_server.mcp.settings.transport_security = original_security


def test_info_exposes_default_mcp_server_settings():
    from moremtqe import service

    info = service.build_info()
    mcp_info = info["mcp_server"]
    assert mcp_info["default_transport"] == "streamable-http"
    assert mcp_info["default_host"] == "0.0.0.0"
    assert mcp_info["default_port"] == 13579
    assert mcp_info["local_url"] == "http://127.0.0.1:13579/mcp"
    assert mcp_info["lan_url_template"] == "http://<LAN-IP>:13579/mcp"
    assert mcp_info["stdio_compatibility_command"] == "moremtqe mcp --transport stdio"


def test_mcp_info_and_analyze_expose_thresholds_and_metric_metadata():
    from moremtqe.mcp_server import analyze_scores as mcp_analyze_scores
    from moremtqe.mcp_server import moremtqe_info

    info = moremtqe_info()
    assert info["default_thresholds"]["qualified"] == {
        "pass_threshold": 0.75,
        "metricx_threshold": 0.80,
    }
    assert info["default_thresholds"]["excellent"] == {
        "pass_threshold": 0.85,
        "metricx_threshold": 0.90,
    }
    metadata = info["metric_metadata"]
    assert info["metrics"]["comet"]["description"] == metadata["comet"]["description"]
    assert metadata["comet"]["range"] == [0.0, 1.0]
    assert metadata["comet"]["typical_range"] == [0.65, 0.95]
    assert metadata["metricx"]["range"] == [0.0, 1.0]
    assert metadata["metricx"]["typical_range"] == [0.68, 1.0]
    assert "higher is better" in metadata["comet"]["description"]
    assert "normalized" in metadata["metricx"]["description"]
    assert "1 - M/25" in metadata["metricx"]["description"]
    assert "higher is better" in metadata["metricx"]["description"]

    result = mcp_analyze_scores(
        translations=[
            {
                "num": 1,
                "original": "a",
                "translation": "b",
                "score-COMET": 0.88,
                "score-MetricX": 0.95,
            }
        ]
    )
    assert result["items"][0]["status"] == "EXCELLENT"
    assert result["items"][0]["interpretation"].startswith("Great job!")
    assert result["metrics"]["comet"]["description"]
    assert result["metrics"]["metricx"]["range"] == [0.0, 1.0]
    assert result["thresholds"]["excellent"]["pass_threshold"] == 0.85
    assert result["excellent_count"] == 1
    assert result["qualified_count"] == 1


def test_mcp_score_tools_include_metric_metadata(monkeypatch):
    from moremtqe import mcp_server
    from moremtqe.mcp_server import TranslationPair

    monkeypatch.setattr(
        mcp_server,
        "_score_comet",
        lambda items, **kwargs: [0.8 for _ in items],
    )
    monkeypatch.setattr(
        mcp_server,
        "_score_metricx",
        lambda items, **kwargs: [0.95 for _ in items],
    )
    pairs = [TranslationPair(original="a", translation="b")]
    comet_result = mcp_server.score_comet(translations=pairs)
    assert comet_result["direction"] == "higher_is_better"
    assert comet_result["range"] == [0.0, 1.0]
    assert comet_result["typical_range"] == [0.65, 0.95]
    assert "accuracy" in comet_result["description"]
    assert comet_result["metrics"]["comet"]["description"] == comet_result["description"]
    metricx_result = mcp_server.score_metricx(translations=pairs)
    assert metricx_result["direction"] == "higher_is_better"
    assert metricx_result["range"] == [0.0, 1.0]
    assert metricx_result["typical_range"] == [0.68, 1.0]
    assert "normalized" in metricx_result["description"]
    assert "1 - M/25" in metricx_result["description"]
    assert metricx_result["metrics"]["metricx"]["description"] == metricx_result["description"]


def test_cli_and_mcp_info_and_analyze_payloads_match(tmp_path):
    from typer.testing import CliRunner

    from moremtqe import mcp_server
    from moremtqe.cli import app

    runner = CliRunner()
    info_result = runner.invoke(app, ["info"])
    assert info_result.exit_code == 0, info_result.output
    assert json.loads(info_result.stdout) == mcp_server.moremtqe_info()

    score_file = tmp_path / "scores.json"
    score_data = {
        "translations": [
            {
                "num": 1,
                "original": "a",
                "translation": "b",
                "score-COMET": 0.88,
                "score-MetricX": 0.95,
            }
        ]
    }
    score_file.write_text(json.dumps(score_data, ensure_ascii=False), encoding="utf-8")
    cli_result = runner.invoke(app, ["analyze", "--input", str(score_file)])
    assert cli_result.exit_code == 0, cli_result.output
    assert json.loads(cli_result.stdout) == mcp_server.analyze_scores(input_file=str(score_file))

    cli_read = runner.invoke(app, ["read-results", "--input", str(score_file)])
    assert cli_read.exit_code == 0, cli_read.output
    assert json.loads(cli_read.stdout) == mcp_server.read_results(str(score_file))


def test_cli_and_mcp_format_payloads_match(tmp_path):
    from typer.testing import CliRunner

    from moremtqe import mcp_server
    from moremtqe.cli import app

    runner = CliRunner()
    output_file = tmp_path / "formatted.json"
    cli_result = runner.invoke(
        app,
        [
            "format",
            "--origin-text",
            "Hello\nBye",
            "--translation-text",
            "你好\n再见",
            "--no-language-detection",
            "--output",
            str(output_file),
        ],
    )
    assert cli_result.exit_code == 0, cli_result.output
    cli_payload = json.loads(cli_result.stdout)
    mcp_payload = mcp_server.format_translations(
        origin_text="Hello\nBye",
        translation_text="你好\n再见",
        detect_languages=False,
    )
    assert cli_payload["translations"] == mcp_payload["translations"]
    assert cli_payload["count"] == mcp_payload["count"] == 2
    assert cli_payload["language_detection"] is None
    assert cli_payload["output_file"] == str(output_file)
    assert output_file.exists()


def test_cli_and_mcp_evaluate_payloads_match(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from moremtqe import mcp_server, pipeline
    from moremtqe.cli import app

    def fake_score_translations(translations, **kwargs):
        scored = [dict(item) for item in translations]
        for item in scored:
            item["score-COMET"] = 0.9
            item["score-MetricX"] = 0.95
        return scored

    monkeypatch.setattr(pipeline, "score_translations", fake_score_translations)
    input_file = tmp_path / "input.json"
    input_file.write_text(
        json.dumps(
            {
                "translations": [
                    {"num": 1, "original": "Hello", "translation": "你好"}
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    cli_output = tmp_path / "cli-output.json"
    mcp_output = tmp_path / "mcp-output.json"
    runner = CliRunner()
    cli_result = runner.invoke(
        app,
        ["evaluate", "--input", str(input_file), "--output", str(cli_output)],
    )
    assert cli_result.exit_code == 0, cli_result.output
    cli_payload = json.loads(cli_result.stdout)
    mcp_payload = mcp_server.evaluate_translations(
        translations=[mcp_server.TranslationPair(original="Hello", translation="你好")],
        output_file=str(mcp_output),
    )
    assert cli_payload["analysis"] == mcp_payload["analysis"]
    assert cli_payload["translations"] == mcp_payload["translations"]
    assert cli_payload["count"] == mcp_payload["count"] == 1
    assert cli_payload["excellent_count"] == mcp_payload["excellent_count"] == 1
    assert cli_payload["metrics"] == mcp_payload["metrics"]
    assert cli_output.exists() and mcp_output.exists()


def test_cli_and_mcp_score_metricx_payloads_match(monkeypatch):
    from typer.testing import CliRunner

    from moremtqe import mcp_server, metricx_metric
    from moremtqe.cli import app

    monkeypatch.setattr(
        metricx_metric,
        "score_metricx",
        lambda items, **kwargs: [0.96 for _ in items],
    )
    monkeypatch.setattr(
        mcp_server,
        "_score_metricx",
        lambda items, **kwargs: [0.96 for _ in items],
    )
    runner = CliRunner()
    cli_result = runner.invoke(
        app,
        [
            "score-metricx",
            "--origin-text",
            "朝の挨拶のようなものだ",
            "--translation-text",
            "就当成早晨的问候吧",
        ],
    )
    assert cli_result.exit_code == 0, cli_result.output
    cli_payload = json.loads(cli_result.stdout)
    mcp_payload = mcp_server.score_metricx(
        translations=[
            mcp_server.TranslationPair(
                original="朝の挨拶のようなものだ",
                translation="就当成早晨的问候吧",
            )
        ]
    )
    assert cli_payload == mcp_payload
    assert cli_payload["direction"] == "higher_is_better"
    assert cli_payload["range"] == [0.0, 1.0]
    assert cli_payload["scores"][0]["score-MetricX"] == 0.96


def test_cli_and_mcp_download_payloads_match(monkeypatch):
    from typer.testing import CliRunner

    from moremtqe import mcp_server, setup
    from moremtqe.cli import app

    def fake_download_models(models, **kwargs):
        return {"models": models, "use_mirror": kwargs["use_mirror"]}

    monkeypatch.setattr(setup, "download_models", fake_download_models)
    runner = CliRunner()
    cli_result = runner.invoke(app, ["download", "--models", "comet"])
    assert cli_result.exit_code == 0, cli_result.output
    assert json.loads(cli_result.stdout) == mcp_server.download_models(models="comet")


def test_cli_score_commands_and_hidden_mcp_aliases_are_registered():
    from moremtqe import service
    from moremtqe.cli import app

    registered = {command.name for command in app.registered_commands}
    for expected in {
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
    }:
        assert expected in registered
    for name in service.TOOL_NAMES:
        assert name in registered
        assert name.replace("_", "-") in registered


def test_download_defaults_use_project_directory_and_mirror(monkeypatch):
    from moremtqe import setup as download

    root = download.project_root() / "models"
    assert download.default_comet_dir() == root / "wmt22-cometkiwi-da"
    assert download.default_metricx_dir() == root / "metricx-24-hybrid-large-v2p6-bfloat16"
    assert download.default_metricx_tokenizer_dir() == root / "mt5-xl"

    monkeypatch.delenv("MOREMTQE_DOWNLOAD_ENDPOINT", raising=False)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    assert download.endpoint_candidates() == [
        "https://hf-mirror.com",
        "https://huggingface.co",
    ]
    assert download.endpoint_candidates(use_mirror=False) == ["https://huggingface.co"]
    assert download.endpoint_candidates("https://example.com/") == [
        "https://example.com",
        "https://hf-mirror.com",
        "https://huggingface.co",
    ]


def test_parse_model_selection():
    from moremtqe.setup import parse_model_selection

    assert parse_model_selection("all") == ["comet", "metricx", "tokenizer"]
    assert parse_model_selection("comet,tokenizer,comet") == ["comet", "tokenizer"]
    with pytest.raises(ValueError):
        parse_model_selection("bertscore")


def test_download_metricx_tokenizer_filters_weights_and_skips_when_ready(monkeypatch, tmp_path):
    import huggingface_hub

    from moremtqe import setup as download

    calls = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        target = Path(kwargs["local_dir"])
        (target / "spiece.model").write_bytes(b"ok")
        (target / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        return str(target)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    target = download.download_metricx_tokenizer(target_dir=tmp_path / "mt5-xl")
    assert target == tmp_path / "mt5-xl"
    assert len(calls) == 1
    assert calls[0]["endpoint"] == "https://hf-mirror.com"
    assert "spiece.model" in calls[0]["allow_patterns"]
    assert "pytorch_model.bin" not in calls[0]["allow_patterns"]
    assert download.has_tokenizer_files(target)

    assert download.download_metricx_tokenizer(target_dir=tmp_path / "mt5-xl") == target
    assert len(calls) == 1


def test_download_falls_back_to_official_endpoint(monkeypatch, tmp_path):
    import huggingface_hub

    from moremtqe import setup as download

    endpoints = []

    def fake_snapshot_download(**kwargs):
        endpoints.append(kwargs["endpoint"])
        if len(endpoints) == 1:
            raise RuntimeError("mirror unavailable")
        target = Path(kwargs["local_dir"])
        (target / "config.json").write_text("{}", encoding="utf-8")
        (target / "pytorch_model.bin").write_bytes(b"weights")
        return str(target)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    target = download.download_metricx_model(target_dir=tmp_path / "metricx")
    assert endpoints == ["https://hf-mirror.com", "https://huggingface.co"]
    assert download.has_metricx_weights(target)


def test_ensure_models_download_into_project_dir(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import huggingface_hub

    from moremtqe import setup as download

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(download, "project_root", lambda: project)

    def fake_snapshot_download(**kwargs):
        target = Path(kwargs["local_dir"])
        if kwargs["repo_id"] == download.COMET_REPO_ID:
            (target / "checkpoints").mkdir(parents=True, exist_ok=True)
            (target / "checkpoints" / "model.ckpt").write_bytes(b"ckpt")
            (target / "hparams.yaml").write_text("x", encoding="utf-8")
        elif kwargs["repo_id"] == download.METRICX_TOKENIZER_REPO_ID:
            (target / "spiece.model").write_bytes(b"spiece")
        else:
            (target / "config.json").write_text("{}", encoding="utf-8")
            (target / "pytorch_model.bin").write_bytes(b"weights")
        return str(target)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    monkeypatch.setattr(
        download,
        "get_settings",
        lambda: SimpleNamespace(
            comet_model=download.DEFAULT_COMET_MODEL,
            metricx_model=download.DEFAULT_METRICX_MODEL,
            metricx_tokenizer=download.DEFAULT_METRICX_TOKENIZER,
        ),
    )
    assert download.ensure_comet_model() == project / "models" / "wmt22-cometkiwi-da"
    assert download.ensure_metricx_model() == project / "models" / "metricx-24-hybrid-large-v2p6-bfloat16"
    assert download.ensure_metricx_tokenizer() == project / "models" / "mt5-xl"
    assert download.find_comet_checkpoint(project / "models" / "wmt22-cometkiwi-da") is not None
    assert download.has_metricx_weights(project / "models" / "metricx-24-hybrid-large-v2p6-bfloat16")
    assert download.has_tokenizer_files(project / "models" / "mt5-xl")
