"""The reference diet section of the prompt: the SWITCH diet (D3.3), plus the adaptations of
D3.4 that match the user's age and gender.

Everything shown -- targets, adaptations, the rules that select them -- is in
`core/reference_diets.yaml`. This module only reads that file and applies the rules.
"""
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import yaml

from rag.personalization.user_fields import UserFields, _norm

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                            "core", "reference_diets.yaml")
MAX_AGE = 120


def age_range(answer: str) -> Optional[Tuple[float, float]]:
    """A number ("34") or a survey band ("25-34", "<18", "65+") as (low, high) years."""
    t = str(answer).strip().replace("–", "-").replace(" ", "")
    patterns = [
        (r"^(\d+(?:\.\d+)?)$", lambda m: (float(m[1]), float(m[1]))),
        (r"^(\d+)-(\d+)$", lambda m: (float(m[1]), float(m[2]))),
        (r"^<(\d+)$", lambda m: (0.0, float(m[1]) - 1)),
        (r"^(\d+)\+$", lambda m: (float(m[1]), float(MAX_AGE))),
    ]
    for pattern, make in patterns:
        m = re.match(pattern, t)
        if m:
            return make(m)
    return None


def _rule_matches(rule: str, wanted: Any, answer: Optional[str]) -> bool:
    if answer is None:
        return False
    if rule == "age":
        rng = age_range(answer)
        if rng is None:
            return False
        lo, hi = float(wanted.get("min", 0)), float(wanted.get("max", MAX_AGE))
        return rng[0] <= hi and rng[1] >= lo                      # the band overlaps the range
    accepted = {_norm(v) for v in (wanted if isinstance(wanted, list) else [wanted])}
    return any(_norm(part) in accepted for part in str(answer).split(","))


class ReferenceDiet:
    def __init__(self, path: str = DEFAULT_PATH):
        self.path = path
        with open(path, encoding="utf-8") as f:
            self.spec: Dict[str, Any] = yaml.safe_load(f) or {}
        self._answers = UserFields(spec={"fields": self.spec.get("fields") or []})

    def matching_adaptations(self, user_profile: Dict[str, Any]) -> List[Dict[str, Any]]:
        answers = {label: text for label, text in self._answers.extract(user_profile)}
        out = []
        for a in self.spec.get("adaptations") or []:
            rules = a.get("when") or {}
            if rules and all(_rule_matches(r, w, answers.get(r)) for r, w in rules.items()):
                out.append(a)
        return out

    def render(self, user_profile: Dict[str, Any]) -> str:
        s = self.spec
        lines = [s.get("title") or "Reference diet:"]
        lines += [f"- {t}" for t in s.get("targets") or []]
        for a in self.matching_adaptations(user_profile):
            lines.append(f"Adapted for this user -- {a['name']}:")
            lines += [f"- {t}" for t in a.get("advice") or []]
        others = s.get("other_references") or []
        if others:
            lines.append("Other reference:")
            lines += [f"- {t}" for t in others]
        if s.get("instruction"):
            lines.append(str(s["instruction"]).strip())
        return "\n".join(lines)


_default: Optional[ReferenceDiet] = None


def default_reference_diet() -> ReferenceDiet:
    global _default
    if _default is None:
        _default = ReferenceDiet()
    return _default
