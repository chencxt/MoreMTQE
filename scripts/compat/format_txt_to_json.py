"""Backward-compatible wrapper. Use `uv run moremtqe format` instead."""

from __future__ import annotations

from moremtqe.formatting import (
    build_translations,
    detect_language,
    filter_invalid_characters,
    format_texts_to_json_dict,
    format_to_json,
    read_and_clean_file,
)

__all__ = [
    "build_translations",
    "detect_language",
    "filter_invalid_characters",
    "format_texts_to_json_dict",
    "format_to_json",
    "read_and_clean_file",
]

if __name__ == "__main__":
    format_to_json("Origin.txt", "Translation.txt", output_file="formatted_translations.json")
    print("JSON file has been created successfully: formatted_translations.json")
