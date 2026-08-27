"""Inference pipeline for cloud incident classification."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.features.temporal_features import build_incident_features
from src.inference.model_loader import load_model_bundle


class IncidentPredictor:
    """Production inference wrapper."""

    def __init__(
        self,
        model_path: Path,
    ) -> None:
        self.bundle = load_model_bundle(
            model_path
        )

    def predict(
        self,
        telemetry: pd.DataFrame,
    ) -> pd.DataFrame:
        features, _ = build_incident_features(
            telemetry
        )

        missing = (
            set(self.bundle.feature_columns)
            - set(features.columns)
        )

        if missing:
            raise ValueError(
                "Inference features are missing "
                f"columns: {sorted(missing)}"
            )

        ordered = features[
            self.bundle.feature_columns
        ]

        predictions = self.bundle.model.predict(
            ordered
        )

        probabilities = (
            self.bundle.model.predict_proba(
                ordered
            )
        )

        classes = list(
            self.bundle.model.classes_
        )

        output = pd.DataFrame(
            {
                "incident_id": ordered.index,
                "predicted_root_cause": predictions,
                "confidence": probabilities.max(
                    axis=1
                ),
            }
        )

        for index, class_name in enumerate(
            classes
        ):
            output[
                f"probability__{class_name}"
            ] = probabilities[:, index]

        return output
