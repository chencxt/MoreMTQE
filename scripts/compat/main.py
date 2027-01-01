"""Backward-compatible entry point. Use `uv run moremtqe evaluate` instead."""

from __future__ import annotations

from moremtqe.pipeline import evaluate_translations, process_similarity_and_scores

__all__ = ["evaluate_translations", "process_similarity_and_scores"]
