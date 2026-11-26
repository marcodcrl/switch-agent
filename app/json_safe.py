"""JSON responses that never fail on NaN or infinity."""
import math
from typing import Any

from fastapi.responses import JSONResponse


def json_safe(value: Any) -> Any:
    """Replace NaN and +-inf with None, recursively.

    JSON has no NaN or Infinity, and Starlette refuses to send them ("Out of range
    float values are not JSON compliant"), which turned an otherwise good answer
    into a 500. They can reach a response from a pandas result, a retrieval score
    or a profile value; null is the honest JSON for "no number here".
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    try:                                   # numpy scalars
        import numpy as np
        if isinstance(value, np.floating):
            return json_safe(float(value))
        if isinstance(value, np.integer):
            return int(value)
    except ImportError:
        pass
    return value


class SafeJSONResponse(JSONResponse):
    """The default response for every endpoint: JSON with NaN/inf sent as null."""

    def render(self, content: Any) -> bytes:
        return super().render(json_safe(content))
