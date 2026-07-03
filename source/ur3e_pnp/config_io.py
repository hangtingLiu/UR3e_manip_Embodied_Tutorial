from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .paths import resolve_repo_path


def load_yaml(path: str | Path) -> dict[str, Any]:
    resolved = resolve_repo_path(path)
    if resolved is None:
        raise ValueError("YAML path cannot be None.")
    with resolved.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {resolved}, got {type(data).__name__}.")
    return data


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    resolved = resolve_repo_path(path)
    if resolved is None:
        raise ValueError("YAML path cannot be None.")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
