"""Configuration and path resolution for MoreMTQE."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_COMET_MODEL = "wmt22-cometkiwi-da"
DEFAULT_METRICX_MODEL = "metricx-24-hybrid-large-v2p6-bfloat16"
DEFAULT_METRICX_TOKENIZER = "mt5-xl"

# Qualified tier (pass) thresholds: current default judgement.
DEFAULT_QUALIFIED_PASS_THRESHOLD = 0.75
DEFAULT_QUALIFIED_METRICX_THRESHOLD = 5.0
# Excellent tier thresholds: stricter pair judged together with qualified.
DEFAULT_EXCELLENT_PASS_THRESHOLD = 0.85
DEFAULT_EXCELLENT_METRICX_THRESHOLD = 2.5

# Backward-compatible aliases for the qualified tier defaults.
DEFAULT_PASS_THRESHOLD = DEFAULT_QUALIFIED_PASS_THRESHOLD
DEFAULT_METRICX_THRESHOLD = DEFAULT_QUALIFIED_METRICX_THRESHOLD

METRIC_SCORE_KEYS = {
    "comet": "score-COMET",
    "metricx": "score-MetricX",
}

SCORE_KEY_TO_METRIC = {v: k for k, v in METRIC_SCORE_KEYS.items()}

METRIC_INFO = {
    "comet": {
        "score_key": "score-COMET",
        "description": (
            "COMET: translation accuracy/quality score; higher is better; "
            "range 0-1, typical 0.65-0.95."
        ),
        "direction": "higher_is_better",
        "range": [0.0, 1.0],
        "typical_range": [0.65, 0.95],
    },
    "metricx": {
        "score_key": "score-MetricX",
        "description": (
            "MetricX: translation error score; lower is better; "
            "range 0-25, typical 0-8."
        ),
        "direction": "lower_is_better",
        "range": [0.0, 25.0],
        "typical_range": [0.0, 8.0],
    },
}


def get_metric_metadata() -> dict[str, dict[str, object]]:
    """Return fresh metric metadata including description, range and typical range."""
    return {
        name: {
            **info,
            "range": list(info["range"]),
            "typical_range": list(info["typical_range"]),
        }
        for name, info in METRIC_INFO.items()
    }


def project_root() -> Path:
    """Return the repository root when running from the source tree."""
    return Path(__file__).resolve().parents[2]


def resolve_path(value: str | os.PathLike[str]) -> Path:
    """Resolve a user supplied path.

    Absolute paths are returned unchanged. Relative paths are resolved against
    the current working directory first, then against the project root (useful
    for default model folders when the MCP server is launched elsewhere).
    """
    path = Path(os.path.expandvars(str(value))).expanduser()
    if path.is_absolute():
        return path
    cwd_path = Path.cwd() / path
    if cwd_path.exists():
        return cwd_path
    root_path = project_root() / path
    if root_path.exists():
        return root_path
    return cwd_path


def resolve_model_dir(value: str | os.PathLike[str]) -> Path:
    """Resolve a model directory and validate it is a non-empty directory."""
    path = resolve_path(value)
    if not path.exists() or not path.is_dir() or not any(path.iterdir()):
        raise ValueError(f"模型路径无效或为空：{value} (解析为 {path})")
    return path


@dataclass(frozen=True)
class Settings:
    comet_model: str
    metricx_model: str
    metricx_tokenizer: str
    data_dir: Path

    def resolved_comet_model(self) -> Path:
        return resolve_model_dir(self.comet_model)


def get_settings() -> Settings:
    """Read settings from environment variables with repo-local defaults."""
    return Settings(
        comet_model=os.environ.get("MOREMTQE_COMET_MODEL", DEFAULT_COMET_MODEL),
        metricx_model=os.environ.get("MOREMTQE_METRICX_MODEL", DEFAULT_METRICX_MODEL),
        metricx_tokenizer=os.environ.get("MOREMTQE_METRICX_TOKENIZER", DEFAULT_METRICX_TOKENIZER),
        data_dir=resolve_path(os.environ.get("MOREMTQE_DATA_DIR", ".")),
    )
