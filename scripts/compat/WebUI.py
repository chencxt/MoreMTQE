"""Backward-compatible WebUI entry point. Use `uv run moremtqe ui` instead."""

from __future__ import annotations

from moremtqe.webui import build_demo, launch_ui, main

__all__ = ["build_demo", "launch_ui", "main"]

if __name__ == "__main__":
    main()
