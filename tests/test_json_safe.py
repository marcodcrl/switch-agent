"""API responses must never fail on NaN or infinity (they become null)."""
import json
import math

import numpy as np

from app.json_safe import SafeJSONResponse, json_safe


def test_nan_and_inf_become_none_at_any_depth():
    data = {"a": float("nan"), "b": [1.5, float("inf"), {"c": -math.inf}], "d": (np.float64("nan"), np.int64(3)),
            "e": "text", "f": None, "g": 2}
    assert json_safe(data) == {"a": None, "b": [1.5, None, {"c": None}], "d": [None, 3], "e": "text", "f": None, "g": 2}


def test_response_renders_instead_of_raising():
    body = SafeJSONResponse({"score": float("-inf"), "answer": "ok"}).body
    assert json.loads(body) == {"score": None, "answer": "ok"}
