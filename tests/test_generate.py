import numpy as np

from src.data.generate import (
    EVALUATION_REGIME,
    METRICS,
    ROOT_CAUSES,
    SERVICES,
    TRAIN_REGIME,
    generate_dataset,
)


def test_generator_produces_expected_shape() -> None:
    incidents = 12
    timesteps = 8

    dataset = generate_dataset(
        incidents=incidents,
        seed=123,
        regime=TRAIN_REGIME,
        timesteps=timesteps,
    )

    expected_rows = (
        incidents
        * timesteps
        * len(SERVICES)
    )

    assert len(dataset) == expected_rows


def test_generator_is_deterministic() -> None:
    first = generate_dataset(
        incidents=12,
        seed=99,
        regime=TRAIN_REGIME,
        timesteps=8,
    )

    second = generate_dataset(
        incidents=12,
        seed=99,
        regime=TRAIN_REGIME,
        timesteps=8,
    )

    assert first.equals(second)


def test_generator_contains_all_root_causes() -> None:
    dataset = generate_dataset(
        incidents=24,
        seed=5,
        regime=EVALUATION_REGIME,
        timesteps=8,
    )

    labels = set(
        dataset["root_cause"].unique()
    )

    assert labels == set(ROOT_CAUSES)


def test_metric_values_are_finite_and_bounded() -> None:
    dataset = generate_dataset(
        incidents=12,
        seed=8,
        regime=TRAIN_REGIME,
        timesteps=8,
    )

    values = dataset[list(METRICS)].to_numpy()

    assert np.isfinite(values).all()
    assert (values >= 0.0).all()
    assert (values <= 1.0).all()
