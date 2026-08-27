import numpy as np

from src.data.generate import (
    METRICS,
    SERVICES,
    TRAIN_REGIME,
    generate_dataset,
)
from src.features.temporal_features import (
    STATISTICS,
    build_incident_features,
)


def test_feature_matrix_has_one_row_per_incident() -> None:
    incidents = 12

    telemetry = generate_dataset(
        incidents=incidents,
        seed=123,
        regime=TRAIN_REGIME,
        timesteps=8,
    )

    features, targets = build_incident_features(
        telemetry
    )

    assert len(features) == incidents
    assert len(targets) == incidents


def test_feature_matrix_has_expected_width() -> None:
    telemetry = generate_dataset(
        incidents=12,
        seed=321,
        regime=TRAIN_REGIME,
        timesteps=8,
    )

    features, _ = build_incident_features(
        telemetry
    )

    expected_features = (
        len(SERVICES)
        * len(METRICS)
        * len(STATISTICS)
    )

    assert features.shape[1] == expected_features


def test_engineered_features_are_finite() -> None:
    telemetry = generate_dataset(
        incidents=12,
        seed=7,
        regime=TRAIN_REGIME,
        timesteps=8,
    )

    features, _ = build_incident_features(
        telemetry
    )

    assert np.isfinite(
        features.to_numpy()
    ).all()


def test_feature_engineering_is_deterministic() -> None:
    telemetry = generate_dataset(
        incidents=12,
        seed=55,
        regime=TRAIN_REGIME,
        timesteps=8,
    )

    first_features, first_targets = (
        build_incident_features(
            telemetry
        )
    )

    second_features, second_targets = (
        build_incident_features(
            telemetry
        )
    )

    assert first_features.equals(
        second_features
    )

    assert first_targets.equals(
        second_targets
    )


def test_labels_are_not_present_in_feature_columns() -> None:
    telemetry = generate_dataset(
        incidents=12,
        seed=88,
        regime=TRAIN_REGIME,
        timesteps=8,
    )

    features, _ = build_incident_features(
        telemetry
    )

    assert "root_cause" not in features.columns
