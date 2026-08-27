"""Temporal feature engineering for cloud incident telemetry.

The module converts long-form multivariate service telemetry into one
incident-level feature vector suitable for classical machine learning models.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from src.data.generate import METRICS, SERVICES

STATISTICS = (
    "mean",
    "std",
    "min",
    "max",
    "p95",
    "last",
    "slope",
    "late_minus_early",
)

REQUIRED_COLUMNS = {
    "incident_id",
    "timestep",
    "service",
    "root_cause",
    *METRICS,
}


def _validate_input(frame: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(frame.columns)

    if missing:
        raise ValueError(
            f"Telemetry frame is missing required columns: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError("Telemetry frame must not be empty")


def _temporal_slope(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0

    time = np.arange(values.size, dtype=np.float64)
    centered_time = time - time.mean()

    denominator = float(
        np.dot(centered_time, centered_time)
    )

    if denominator == 0.0:
        return 0.0

    centered_values = values - values.mean()

    return float(
        np.dot(
            centered_time,
            centered_values,
        )
        / denominator
    )


def _late_minus_early(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0

    midpoint = max(1, values.size // 2)

    early = values[:midpoint]
    late = values[midpoint:]

    if late.size == 0:
        return 0.0

    return float(
        late.mean() - early.mean()
    )


def _series_statistics(
    values: np.ndarray,
) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "min": float(values.min()),
        "max": float(values.max()),
        "p95": float(np.quantile(values, 0.95)),
        "last": float(values[-1]),
        "slope": _temporal_slope(values),
        "late_minus_early": _late_minus_early(values),
    }


def _incident_feature_row(
    incident: pd.DataFrame,
    services: Iterable[str] = SERVICES,
    metrics: Iterable[str] = METRICS,
) -> dict[str, float]:
    features: dict[str, float] = {}

    for service in services:
        service_frame = (
            incident.loc[
                incident["service"] == service
            ]
            .sort_values("timestep")
        )

        if service_frame.empty:
            raise ValueError(
                f"Incident is missing telemetry for service {service!r}"
            )

        for metric in metrics:
            values = (
                service_frame[metric]
                .to_numpy(dtype=np.float64)
            )

            statistics = _series_statistics(values)

            for statistic, value in statistics.items():
                feature_name = (
                    f"{service}__{metric}__{statistic}"
                )
                features[feature_name] = value

    return features


def build_incident_features(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Convert telemetry rows into incident-level features and labels."""

    _validate_input(frame)

    feature_rows: list[dict[str, float]] = []
    labels: list[str] = []
    incident_ids: list[int] = []

    grouped = frame.groupby(
        "incident_id",
        sort=True,
    )

    for incident_id, incident in grouped:
        root_causes = incident[
            "root_cause"
        ].drop_duplicates()

        if len(root_causes) != 1:
            raise ValueError(
                f"Incident {incident_id} has multiple root-cause labels"
            )

        feature_rows.append(
            _incident_feature_row(incident)
        )

        labels.append(
            str(root_causes.iloc[0])
        )

        incident_ids.append(
            int(incident_id)
        )

    features = pd.DataFrame(
        feature_rows,
        index=pd.Index(
            incident_ids,
            name="incident_id",
        ),
    )

    targets = pd.Series(
        labels,
        index=features.index,
        name="root_cause",
        dtype="string",
    )

    values = features.to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Engineered feature matrix contains non-finite values"
        )

    return features, targets
