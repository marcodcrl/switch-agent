"""Survey response preprocessing for the ML personalization feature.

`preprocess_record` and its helpers used to be imported from the
`switch-survey-translations` git submodule via a `sys.path` hack. That was
the only code actually used from the submodule at runtime, so it's vendored
here directly and the submodule dependency has been dropped.
"""
import ast
import json
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def parse_list(val):
    """Parse a string representation of a list, or return the value as-is."""
    if isinstance(val, str) and val.startswith('[') and val.endswith(']'):
        try:
            return ast.literal_eval(val)
        except (ValueError, SyntaxError):
            return [val]
    elif isinstance(val, list):
        return val
    return [val] if pd.notna(val) else []


def normalize_val(val):
    """Normalize string values (dash variants, whitespace)."""
    if not isinstance(val, str):
        return val
    return val.replace('–', '-').replace('—', '-').strip()


def preprocess_record(record: Dict[str, Any], spec: Dict[str, Any], feature_names: List[str]) -> pd.DataFrame:
    """Preprocess a single raw survey response into the feature row the model expects.

    Args:
        record: raw survey responses (API/user profile shape)
        spec: column -> action mapping (e.g. loaded from preprocessing_spec.json)
        feature_names: ordered column names expected by the model

    Returns:
        A single-row DataFrame matching `feature_names`.
    """
    processed = {}

    normalized_spec = {}
    for col, action in spec.items():
        if isinstance(action, dict):
            normalized_spec[col] = {normalize_val(k): v for k, v in action.items()}
        else:
            normalized_spec[col] = action

    for col, action in normalized_spec.items():
        if action == "drop":
            continue

        items = [normalize_val(i) for i in parse_list(record.get(col))]

        if isinstance(action, dict):
            # Explicit (ordinal) mapping — take the first mapped value.
            mapped_vals = [action.get(i, i) for i in items]
            processed[col] = mapped_vals[0] if mapped_vals else np.nan
        # "tokenize" without a global vocabulary isn't supported for a single
        # record; such columns must already be one-hot (_OPTION_) features.

    df_row = {}
    for feat in feature_names:
        if feat in processed:
            df_row[feat] = processed[feat]
        elif "_OPTION_" in feat:
            col_name, option_val = feat.split("_OPTION_")
            if col_name in record:
                items = [normalize_val(i) for i in parse_list(record[col_name])]
                df_row[feat] = 1.0 if option_val in items else 0.0
            else:
                df_row[feat] = 0.0
        else:
            df_row[feat] = processed.get(feat, np.nan)

    return pd.DataFrame([df_row])


class SurveyPreprocessor:
    """Maps raw survey/API responses into the feature row the ML models expect."""

    def __init__(self, spec_path: str):
        with open(spec_path, 'r', encoding="utf-8") as f:
            self.spec = json.load(f)

    def preprocess(self, raw_data: Dict[str, Any], feature_names: List[str]) -> pd.DataFrame:
        return preprocess_record(raw_data, self.spec, feature_names)
