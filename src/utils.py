"""Small utility helpers for file IO and safe normalization."""
import json
from pathlib import Path
from typing import Any


def read_json(path: Path, default: Any):
    try:
        if not Path(path).exists():
            return default
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def clean_text(text: str | None) -> str:
    return " ".join((text or "").strip().split())


def ensure_range(score: int) -> int:
    return max(0, min(100, int(score)))
