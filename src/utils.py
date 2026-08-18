"""
utils.py
--------
Small, boring helper functions shared across the project:

- safe JSON read/write
- making sure the final output always has the required keys
- a couple of very light text-cleaning helpers

Keeping these here means tools.py and agent.py stay focused on
lead-qualification logic instead of file-handling boilerplate.
"""

import json
from pathlib import Path
from typing import Any, Dict, List


# The keys every final agent output must contain, no matter what went
# wrong upstream (empty input, LLM failure, tool failure, etc).
REQUIRED_OUTPUT_KEYS = [
    "lead_name",
    "company",
    "industry",
    "service_needed",
    "urgency",
    "budget_available",
    "missing_information",
    "lead_score",
    "lead_quality",
    "recommended_next_action",
    "crm_note",
]


def read_json(path: Path, default: Any = None) -> Any:
    """Read a JSON file, returning `default` if it doesn't exist or is invalid."""
    path = Path(path)
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return default


def write_json(path: Path, data: Any) -> None:
    """Write `data` to `path` as pretty-printed JSON, creating parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def append_json_list(path: Path, item: Dict) -> List[Dict]:
    """Append `item` to a JSON list stored at `path` and save it back."""
    items = read_json(path, default=[])
    if not isinstance(items, list):
        items = []
    items.append(item)
    write_json(path, items)
    return items


def ensure_required_keys(data: Dict, required_keys: List[str] = None) -> Dict:
    """
    Guarantee that `data` contains every key in `required_keys`.

    Any missing key is filled in with a safe default so downstream code
    (and the person reading the JSON) never has to guard against a
    KeyError. This is the "final output always contains the required
    keys" requirement from Day 4.
    """
    required_keys = required_keys or REQUIRED_OUTPUT_KEYS
    safe = dict(data) if isinstance(data, dict) else {}

    defaults = {
        "lead_name": None,
        "company": None,
        "industry": None,
        "service_needed": None,
        "urgency": None,
        "budget_available": None,
        "missing_information": [],
        "lead_score": 0,
        "lead_quality": "Low Fit",
        "recommended_next_action": "Ask for missing details",
        "crm_note": "Not enough information to generate a CRM note.",
    }

    for key in required_keys:
        if key not in safe or safe[key] is None and key not in ("lead_name", "company", "budget_available"):
            # For the "nullable" fields above, None is a legitimate value,
            # so we only fill them in if the key is missing entirely.
            if key not in safe:
                safe[key] = defaults.get(key)
    return safe


def clean_text(text: str) -> str:
    """Collapse whitespace and strip a piece of text; never raises."""
    if not isinstance(text, str):
        return ""
    return " ".join(text.split()).strip()


def null_if_empty(value: Any) -> Any:
    """Turn '', [], {} or None into None; leave everything else untouched."""
    if value in ("", [], {}, None):
        return None
    return value
