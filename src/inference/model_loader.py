"""Model artifact loading utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib


@dataclass(frozen=True)
class ModelBundle:
    model: Any
    feature_columns: list[str]


def load_model_bundle(
    model_path: Path,
) -> ModelBundle:
    """Load and validate a persisted model artifact."""

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}"
        )

    payload = joblib.load(model_path)

    if not isinstance(payload, dict):
        raise TypeError(
            "Model artifact must contain a dictionary"
        )

    model = payload.get("model")
    feature_columns = payload.get("feature_columns")

    if model is None:
        raise ValueError(
            "Model artifact is missing model"
        )

    if not isinstance(feature_columns, list):
        raise TypeError(
            "Model artifact is missing feature_columns"
        )

    return ModelBundle(
        model=model,
        feature_columns=[
            str(column)
            for column in feature_columns
        ],
    )
