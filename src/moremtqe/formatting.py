"""Convert parallel Origin/Translation text into the MoreMTQE JSON schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langdetect import detect

from moremtqe.config import resolve_path


def read_and_clean_file(file_path: str | Path) -> list[str]:
    """Read a UTF-8 text file and drop empty lines."""
    path = resolve_path(file_path)
    with open(path, encoding="utf-8") as file:
        lines = file.readlines()
    return [line.strip() for line in lines if line.strip()]


def clean_lines(text: str) -> list[str]:
    """Split raw text into non-empty stripped lines."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def filter_invalid_characters(text: str) -> str:
    """Replace non-printable characters with '.'."""
    return "".join(char if char.isprintable() else "." for char in text)


def detect_language(text: str) -> str:
    """Detect language, returning 'unknown' if detection fails."""
    text = text.strip()
    if not text:
        return "unknown"
    try:
        return detect(text)
    except Exception:
        return "unknown"


def build_translations(
    original_lines: list[str],
    translation_lines: list[str],
    detect_languages: bool = True,
) -> dict[str, Any]:
    """Build the standard JSON structure from parallel line lists."""
    if len(original_lines) != len(translation_lines):
        raise ValueError(
            "The number of lines in the original and translation files do not match. "
            f"(origin={len(original_lines)}, translation={len(translation_lines)})"
        )
    translations = [
        {
            "num": num,
            "original": filter_invalid_characters(original.strip()),
            "translation": filter_invalid_characters(translation.strip()),
        }
        for num, (original, translation) in enumerate(zip(original_lines, translation_lines, strict=True), start=1)
    ]
    result: dict[str, Any] = {"translations": translations}
    if detect_languages:
        result["language_detection"] = {
            "original_language": detect_language(" ".join(original_lines[:5])),
            "translation_language": detect_language(" ".join(translation_lines[:5])),
        }
    return result


def format_texts_to_json_dict(
    origin_text: str,
    translation_text: str,
    detect_languages: bool = True,
) -> dict[str, Any]:
    """Convert raw Origin/Translation texts into the JSON structure."""
    return build_translations(
        clean_lines(origin_text),
        clean_lines(translation_text),
        detect_languages=detect_languages,
    )


def format_to_json(
    original_file: str | Path,
    translation_file: str | Path,
    output_file: str | Path | None = None,
    detect_languages: bool = True,
) -> dict[str, Any]:
    """Format two parallel text files into JSON and optionally write it."""
    result = build_translations(
        read_and_clean_file(original_file),
        read_and_clean_file(translation_file),
        detect_languages=detect_languages,
    )
    if output_file is not None:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as json_file:
            json.dump(result, json_file, ensure_ascii=False, indent=4)
    return result
