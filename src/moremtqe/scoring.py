"""Dual-metric qualified/excellent gating and statistics.

Both metrics are higher-is-better on a 0~1 scale:
COMET passes when ``score-COMET >= pass_threshold``.
MetricX passes when ``score-MetricX >= metricx_threshold``; the stored
``score-MetricX`` is normalized from the raw MetricX error score M via
``S_M = 1 - M/25``.

Every item is judged against two threshold pairs together: the current
``qualified`` pair (default 0.75 / 0.80) and a stricter ``excellent`` pair
(default 0.85 / 0.90). Both pairs use the same independent dual-metric gate.
"""

from __future__ import annotations

from typing import Any

from moremtqe.config import (
    DEFAULT_EXCELLENT_METRICX_THRESHOLD,
    DEFAULT_EXCELLENT_PASS_THRESHOLD,
    DEFAULT_METRICX_THRESHOLD,
    DEFAULT_PASS_THRESHOLD,
    METRIC_SCORE_KEYS,
    get_metric_metadata,
)

SCORE_KEYS = {
    "comet": METRIC_SCORE_KEYS["comet"],
    "metricx": METRIC_SCORE_KEYS["metricx"],
}

STATUS_EXCELLENT = "EXCELLENT"
STATUS_QUALIFIED = "QUALIFIED"
STATUS_WARNING = "WARNING"
STATUS_FAIL = "FAIL"

INTERPRETATION_EXCELLENT = (
    "Great job! Translation meets the excellent thresholds."
)
INTERPRETATION_QUALIFIED = (
    "Not bad - translation meets the qualified thresholds."
)
INTERPRETATION_LOW = (
    "Low quality estimate - investigate and correct the cause if needed. "
    "Low scores only indicate a higher probability of issues, not a confirmed "
    "error (e.g. proper nouns or terminology may not be covered well by the models)."
)


def interpret_quality_status(status: str) -> str:
    """Return a short English interpretation for an overall quality status."""
    if status == STATUS_EXCELLENT:
        return INTERPRETATION_EXCELLENT
    if status == STATUS_QUALIFIED:
        return INTERPRETATION_QUALIFIED
    return INTERPRETATION_LOW


def normalize_pass_threshold(
    pass_threshold: float | None,
    default: float = DEFAULT_PASS_THRESHOLD,
) -> float:
    """Normalize a COMET threshold to the [0, 1] range.

    Accepts ratios such as ``0.75`` or percentages such as ``75``. Defaults to
    the qualified default ``0.75`` (75%); pass ``default`` for other tiers.
    """
    if pass_threshold is None:
        return default
    value = float(pass_threshold)
    if 1.0 < value <= 100.0:
        value = value / 100.0
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"pass_threshold 必须在 0~1（或 0~100 百分比）之间：{pass_threshold}")
    return value


def normalize_metricx_threshold(
    metricx_threshold: float | None,
    default: float = DEFAULT_METRICX_THRESHOLD,
) -> float:
    """Normalize a MetricX normalized-score threshold to the [0, 1] range.

    MetricX scores are normalized via ``S_M = 1 - M/25`` and are
    higher-is-better. Accepts ratios such as ``0.80`` or percentages such as
    ``80``. Defaults to qualified ``0.80``; pass ``default`` for other tiers
    such as excellent (``0.90``).
    """
    if metricx_threshold is None:
        return default
    value = float(metricx_threshold)
    if 1.0 < value <= 100.0:
        value = value / 100.0
    if not 0.0 <= value <= 1.0:
        raise ValueError(
            f"metricx_threshold 必须在 0~1（或 0~100 百分比）之间：{metricx_threshold}"
        )
    return value


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: list[float]) -> float:
    if not values:
        return 0.0
    mean = _mean(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return variance**0.5


def evaluate_dual_gate(
    comet_score: float,
    metricx_score: float,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    metricx_threshold: float = DEFAULT_METRICX_THRESHOLD,
) -> dict[str, Any]:
    """Apply independent dual-metric gating to one threshold pair.

    Returns ``PASS`` when both metrics pass, ``WARNING`` when exactly one fails,
    and ``FAIL`` when both fail. Messages identify the failed metric(s).
    """
    comet_threshold = normalize_pass_threshold(pass_threshold)
    metricx_limit = normalize_metricx_threshold(metricx_threshold)
    comet_value = float(comet_score)
    metricx_value = float(metricx_score)

    comet_passed = comet_value + 1e-9 >= comet_threshold
    metricx_passed = metricx_value + 1e-9 >= metricx_limit
    failed_metrics: list[str] = []
    if not comet_passed:
        failed_metrics.append("comet")
    if not metricx_passed:
        failed_metrics.append("metricx")

    if not failed_metrics:
        status = "PASS"
        message = "COMET 与 MetricX 均通过"
    elif len(failed_metrics) == 2:
        status = "FAIL"
        message = (
            f"COMET 过低（{comet_value:.4f} < {comet_threshold:.2f}）且 "
            f"MetricX 过低（{metricx_value:.4f} < {metricx_limit:.2f}）"
        )
    elif failed_metrics[0] == "comet":
        status = "WARNING"
        message = (
            f"仅 COMET 过低（{comet_value:.4f} < {comet_threshold:.2f}）；"
            f"MetricX 通过（{metricx_value:.4f} >= {metricx_limit:.2f}）"
        )
    else:
        status = "WARNING"
        message = (
            f"仅 MetricX 未通过（{metricx_value:.4f} < {metricx_limit:.2f}，归一化分数过低）；"
            f"COMET 通过（{comet_value:.4f} >= {comet_threshold:.2f}）"
        )

    return {
        "status": status,
        "comet_passed": comet_passed,
        "metricx_passed": metricx_passed,
        "failed_metrics": failed_metrics,
        "message": message,
        "comet_threshold": comet_threshold,
        "metricx_threshold": metricx_limit,
    }


def evaluate_dual_tiers(
    comet_score: float,
    metricx_score: float,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    metricx_threshold: float = DEFAULT_METRICX_THRESHOLD,
    excellent_pass_threshold: float = DEFAULT_EXCELLENT_PASS_THRESHOLD,
    excellent_metricx_threshold: float = DEFAULT_EXCELLENT_METRICX_THRESHOLD,
) -> dict[str, Any]:
    """Judge one sentence against both qualified and excellent threshold pairs.

    Both pairs use the same independent dual-metric gate. The overall ``status``
    is ``EXCELLENT`` when the excellent pair passes, otherwise ``QUALIFIED``
    when the qualified pair passes, otherwise the qualified gate's
    ``WARNING`` / ``FAIL`` outcome.
    """
    qualified_gate = evaluate_dual_gate(
        comet_score,
        metricx_score,
        pass_threshold=pass_threshold,
        metricx_threshold=metricx_threshold,
    )
    excellent_gate = evaluate_dual_gate(
        comet_score,
        metricx_score,
        pass_threshold=excellent_pass_threshold,
        metricx_threshold=excellent_metricx_threshold,
    )

    if excellent_gate["status"] == "PASS":
        status = STATUS_EXCELLENT
        message = (
            f"达到 excellent 阈值：COMET >= {excellent_gate['comet_threshold']:.2f} 且 "
            f"MetricX >= {excellent_gate['metricx_threshold']:.2f}"
        )
    elif qualified_gate["status"] == "PASS":
        status = STATUS_QUALIFIED
        message = (
            f"达到 qualified 阈值：COMET >= {qualified_gate['comet_threshold']:.2f} 且 "
            f"MetricX >= {qualified_gate['metricx_threshold']:.2f}；"
            f"未达到 excellent（{excellent_gate['message']}）"
        )
    elif qualified_gate["status"] == "WARNING":
        status = STATUS_WARNING
        message = f"仅部分满足 qualified 条件：{qualified_gate['message']}"
    else:
        status = STATUS_FAIL
        message = f"未达到 qualified 条件：{qualified_gate['message']}"

    return {
        "status": status,
        "interpretation": interpret_quality_status(status),
        "qualified_passed": qualified_gate["status"] == "PASS",
        "excellent_passed": excellent_gate["status"] == "PASS",
        "qualified": qualified_gate,
        "excellent": excellent_gate,
        # Backward-compatible top-level aliases: these describe the qualified gate.
        "comet_passed": qualified_gate["comet_passed"],
        "metricx_passed": qualified_gate["metricx_passed"],
        "failed_metrics": qualified_gate["failed_metrics"],
        "message": message,
    }


def _comet_only_gate(comet_score: float, pass_threshold: float) -> dict[str, Any]:
    """Legacy COMET-only gate for result files that lack score-MetricX."""
    comet_threshold = normalize_pass_threshold(pass_threshold)
    comet_value = float(comet_score)
    comet_passed = comet_value + 1e-9 >= comet_threshold
    return {
        "status": "PASS" if comet_passed else "FAIL",
        "comet_passed": comet_passed,
        "metricx_passed": None,
        "failed_metrics": [] if comet_passed else ["comet"],
        "message": (
            "COMET 通过"
            if comet_passed
            else f"COMET 过低（{comet_value:.4f} < {comet_threshold:.2f}）"
        ),
        "comet_threshold": comet_threshold,
        "metricx_threshold": None,
    }


def _tier_summary(
    pass_threshold: float,
    metricx_threshold: float,
    counts: dict[str, int],
    total: int,
) -> dict[str, Any]:
    return {
        "pass_threshold": pass_threshold,
        "metricx_threshold": metricx_threshold,
        "passed_count": counts["PASS"],
        "warning_count": counts["WARNING"],
        "failed_count": counts["FAIL"],
        "pass_rate": (counts["PASS"] / total) if total else 0.0,
        "warning_rate": (counts["WARNING"] / total) if total else 0.0,
        "fail_rate": (counts["FAIL"] / total) if total else 0.0,
    }


def analyze_scores(
    translations: list[dict[str, Any]],
    pass_threshold: float | None = DEFAULT_PASS_THRESHOLD,
    metricx_threshold: float | None = DEFAULT_METRICX_THRESHOLD,
    excellent_pass_threshold: float | None = DEFAULT_EXCELLENT_PASS_THRESHOLD,
    excellent_metricx_threshold: float | None = DEFAULT_EXCELLENT_METRICX_THRESHOLD,
    include_items: bool = True,
) -> dict[str, Any]:
    """Analyze COMET and MetricX scores against qualified and excellent gates.

    Both metrics are normalized higher-is-better scores in 0~1; MetricX is
    normalized from raw error M via S_M = 1 - M/25.
    Qualified defaults: COMET >= 0.75 and MetricX >= 0.80.
    Excellent defaults: COMET >= 0.85 and MetricX >= 0.90.
    Both pairs use the same dual-metric gating logic and are evaluated for every
    sentence. Overall status is EXCELLENT (excellent pair passes), QUALIFIED
    (qualified pair passes but excellent does not), WARNING (qualified gate has
    exactly one failed metric), or FAIL (qualified gate has both failed).

    Files scored before MetricX was added (containing only ``score-COMET``) are
    analyzed in an explicit legacy COMET-only mode.
    """
    comet_threshold = normalize_pass_threshold(pass_threshold)
    metricx_limit = normalize_metricx_threshold(metricx_threshold)
    excellent_comet_threshold = normalize_pass_threshold(
        excellent_pass_threshold, DEFAULT_EXCELLENT_PASS_THRESHOLD
    )
    excellent_metricx_limit = normalize_metricx_threshold(
        excellent_metricx_threshold, DEFAULT_EXCELLENT_METRICX_THRESHOLD
    )

    comet_scores: list[float] = []
    metricx_scores: list[float] = []
    for item in translations:
        comet_value = item.get(SCORE_KEYS["comet"])
        if comet_value is None:
            raise ValueError(
                f"条目缺少评分字段：{SCORE_KEYS['comet']} (num={item.get('num')})"
            )
        comet_scores.append(float(comet_value))

    if translations:
        metricx_present = [item.get(SCORE_KEYS["metricx"]) is not None for item in translations]
        if all(metricx_present):
            metricx_enabled = True
        elif not any(metricx_present):
            metricx_enabled = False
        else:
            raise ValueError(
                f"部分条目缺少评分字段：{SCORE_KEYS['metricx']}，请重新运行双模型评估"
            )
    else:
        metricx_enabled = True

    if metricx_enabled:
        metricx_scores = [float(item[SCORE_KEYS["metricx"]]) for item in translations]

    comet_mean = _mean(comet_scores)
    comet_std = _std(comet_scores)
    lower_bound = comet_mean - comet_std
    upper_bound = comet_mean + comet_std

    enriched: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    below_interval: list[dict[str, Any]] = []
    qualified_counts = {"PASS": 0, "WARNING": 0, "FAIL": 0}
    excellent_counts = {"PASS": 0, "WARNING": 0, "FAIL": 0}
    warning_count = 0
    failed_count = 0

    for index, (item, comet_score) in enumerate(zip(translations, comet_scores, strict=True)):
        if comet_score < lower_bound:
            flag = "below_interval"
        elif comet_score > upper_bound:
            flag = "above_interval"
        else:
            flag = "within_interval"

        if metricx_enabled:
            metricx_score = metricx_scores[index]
            tiers = evaluate_dual_tiers(
                comet_score,
                metricx_score,
                pass_threshold=comet_threshold,
                metricx_threshold=metricx_limit,
                excellent_pass_threshold=excellent_comet_threshold,
                excellent_metricx_threshold=excellent_metricx_limit,
            )
            status = tiers["status"]
            qualified_gate = tiers["qualified"]
            excellent_gate = tiers["excellent"]
            qualified_passed = tiers["qualified_passed"]
            excellent_passed = tiers["excellent_passed"]
            interpretation = tiers["interpretation"]
            comet_passed = qualified_gate["comet_passed"]
            metricx_passed = qualified_gate["metricx_passed"]
            failed_metrics = qualified_gate["failed_metrics"]
            message = tiers["message"]
        else:
            qualified_gate = _comet_only_gate(comet_score, comet_threshold)
            excellent_gate = _comet_only_gate(comet_score, excellent_comet_threshold)
            qualified_passed = qualified_gate["status"] == "PASS"
            excellent_passed = excellent_gate["status"] == "PASS"
            if excellent_passed:
                status = STATUS_EXCELLENT
            elif qualified_passed:
                status = STATUS_QUALIFIED
            else:
                status = STATUS_FAIL
            comet_passed = qualified_gate["comet_passed"]
            metricx_passed = None
            failed_metrics = qualified_gate["failed_metrics"]
            if status == STATUS_EXCELLENT:
                message = "COMET 达到 excellent 阈值；旧结果缺少 score-MetricX"
            elif status == STATUS_QUALIFIED:
                message = "COMET 达到 qualified 阈值；旧结果缺少 score-MetricX"
            else:
                message = (
                    f"COMET 过低（{comet_score:.4f} < {comet_threshold:.2f}）；"
                    "旧结果缺少 score-MetricX"
                )
            interpretation = interpret_quality_status(status)

        qualified_counts[qualified_gate["status"]] += 1
        excellent_counts[excellent_gate["status"]] += 1
        if status == STATUS_WARNING:
            warning_count += 1
        elif status == STATUS_FAIL:
            failed_count += 1

        entry: dict[str, Any] = {
            "num": item.get("num"),
            "original": item.get("original"),
            "translation": item.get("translation"),
            SCORE_KEYS["comet"]: comet_score,
            # passed/qualified_passed refer to the qualified (or better) tier.
            "passed": qualified_passed,
            "status": status,
            "interpretation": interpretation,
            "qualified_passed": qualified_passed,
            "excellent_passed": excellent_passed,
            "qualified": qualified_gate,
            "excellent": excellent_gate,
            # Backward-compatible top-level aliases for the qualified gate.
            "comet_passed": comet_passed,
            "metricx_passed": metricx_passed,
            "failed_metrics": failed_metrics,
            "message": message,
            "flag": flag,
        }
        if metricx_enabled:
            entry[SCORE_KEYS["metricx"]] = metricx_scores[index]

        enriched.append(entry)
        if status == STATUS_WARNING:
            warnings.append(entry)
        elif status == STATUS_FAIL:
            failed.append(entry)
        if flag == "below_interval":
            below_interval.append(entry)

    warnings_sorted = sorted(warnings, key=lambda entry: entry[SCORE_KEYS["comet"]])
    failed_sorted = sorted(failed, key=lambda entry: entry[SCORE_KEYS["comet"]])
    below_sorted = sorted(below_interval, key=lambda entry: entry[SCORE_KEYS["comet"]])

    count = len(translations)
    passed_count = qualified_counts["PASS"]
    excellent_count = excellent_counts["PASS"]
    qualified_section = _tier_summary(
        comet_threshold, metricx_limit, qualified_counts, count
    )
    excellent_section = _tier_summary(
        excellent_comet_threshold,
        excellent_metricx_limit,
        excellent_counts,
        count,
    )

    summary: dict[str, Any] = {
        "count": count,
        "thresholds": {
            "qualified": {
                "pass_threshold": comet_threshold,
                "metricx_threshold": metricx_limit,
            },
            "excellent": {
                "pass_threshold": excellent_comet_threshold,
                "metricx_threshold": excellent_metricx_limit,
            },
        },
        # Backward-compatible top-level aliases for the qualified thresholds.
        "pass_threshold": comet_threshold,
        "metricx_threshold": metricx_limit,
        "excellent_pass_threshold": excellent_comet_threshold,
        "excellent_metricx_threshold": excellent_metricx_limit,
        "qualified": qualified_section,
        "excellent": excellent_section,
        "metrics": get_metric_metadata(),
        "metricx_enabled": metricx_enabled,
        # qualified_count includes items that also reach EXCELLENT.
        "qualified_count": passed_count,
        "excellent_count": excellent_count,
        "passed_count": passed_count,
        "warning_count": warning_count,
        "failed_count": failed_count,
        "not_passed_count": warning_count + failed_count,
        "qualified_rate": (passed_count / count) if count else 0.0,
        "excellent_rate": (excellent_count / count) if count else 0.0,
        "pass_rate": (passed_count / count) if count else 0.0,
        "warning_rate": (warning_count / count) if count else 0.0,
        "fail_rate": (failed_count / count) if count else 0.0,
        "warnings": warnings_sorted,
        "failed": failed_sorted,
        "mean_score": comet_mean,
        "std_dev": comet_std,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "below_interval_count": len(below_sorted),
        "below_interval": below_sorted,
    }
    if metricx_enabled:
        summary["metricx_mean_score"] = _mean(metricx_scores)
        summary["metricx_std_dev"] = _std(metricx_scores)
    else:
        summary["note"] = "旧结果仅包含 score-COMET，缺少 score-MetricX；请重新评估以获得双模型判定"
    if include_items:
        summary["items"] = enriched
    return summary
