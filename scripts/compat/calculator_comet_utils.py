"""Backward-compatible wrapper for COMET scoring."""

from __future__ import annotations

import json

from moremtqe.comet_metric import score_comet


def calculate_comet_scores(output_file_path, model_directory):
    """Compute COMET scores and update the JSON file in place."""
    with open(output_file_path, encoding="utf-8") as file:
        data = json.load(file)
    translations = data["translations"]
    scores = score_comet(translations, model_directory=model_directory)
    for translation, score in zip(translations, scores, strict=True):
        translation["score-COMET"] = score
    with open(output_file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)
    print("已更新文件：添加COMET评分")
