"""The user's own answers, as a short "About this user" section of the prompt.

Which answers are sent, and under what label, is set in `core/prompt_user_fields.yaml`, not
here. They are read from the raw user profile, so they include answers the dietary-group model
does not use (age, gender, country, motivations...): they shape how advice is framed, never
which group the user is in.
"""
import os
from typing import Any, Dict, List, Optional, Tuple

import yaml

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                            "core", "prompt_user_fields.yaml")
OPTION_SEP = "_OPTION_"
MAX_VALUE_CHARS = 600   # long enough for every option of a multiple-choice question


def _norm(value: Any) -> str:
    return " ".join(str(value).strip().lower().split()) if value is not None else ""


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return ", ".join(t for t in (_as_text(v) for v in value) if t)
    if isinstance(value, dict):
        return ""
    if isinstance(value, float) and value != value:          # NaN
        return ""
    return str(value).strip()


def _truthy(value: Any) -> bool:
    try:
        return float(value) > 0
    except (TypeError, ValueError):
        return _norm(value) in ("true", "yes")


class UserFields:
    def __init__(self, path: str = DEFAULT_PATH, spec: Optional[Dict[str, Any]] = None):
        """Read the fields from `path`, or from `spec` (same structure) when given."""
        self.path = path
        if spec is None:
            with open(path, encoding="utf-8") as f:
                spec = yaml.safe_load(f) or {}
        self.fields: List[Tuple[str, List[str]]] = [
            (f["label"], [_norm(k) for k in f.get("keys", [])]) for f in spec.get("fields") or []
        ]
        self.instruction: str = (spec.get("instruction") or "").strip()

    def extract(self, user_profile: Dict[str, Any]) -> List[Tuple[str, str]]:
        """(label, answer) for every configured field the user answered, in config order."""
        flat: Dict[str, Any] = {}
        onehot: List[Tuple[str, str, Any]] = []                  # (column, answer, value)
        for key, value in (user_profile or {}).items():
            items = value.items() if isinstance(value, dict) else [(key, value)]   # e.g. servings_per_week
            for k, v in items:
                flat.setdefault(_norm(k), v)
                if OPTION_SEP in str(k):
                    column, answer = str(k).split(OPTION_SEP, 1)
                    onehot.append((_norm(column), answer.strip(), v))

        out = []
        for label, keys in self.fields:
            text = ""
            for k in keys:
                text = _as_text(flat.get(k))
                if not text:   # one-hot multiple choice: "<column>_OPTION_<answer>": 1
                    text = ", ".join(a for col, a, v in onehot if col == k and _truthy(v))
                if text:
                    break
            if text:
                out.append((label, text[:MAX_VALUE_CHARS]))
        return out

    def render(self, user_profile: Dict[str, Any]) -> str:
        """The prompt section, or "" when none of the configured answers was given."""
        answers = self.extract(user_profile)
        if not answers:
            return ""
        lines = ["About this user (their own answers):"] + [f"- {label}: {text}" for label, text in answers]
        if self.instruction:
            lines.append(self.instruction)
        return "\n".join(lines)


_default: Optional[UserFields] = None


def default_user_fields() -> UserFields:
    global _default
    if _default is None:
        _default = UserFields()
    return _default
