from pathlib import Path

from src.data.generate import (
    EVALUATION_REGIME,
    TRAIN_REGIME,
    generate_dataset,
)
from src.training.train_baselines import (
    run_benchmark,
    write_report,
)


def test_baseline_benchmark_runs(
    tmp_path: Path,
) -> None:
    train = generate_dataset(
        incidents=24,
        seed=10,
        regime=TRAIN_REGIME,
        timesteps=8,
    )

    evaluation = generate_dataset(
        incidents=24,
        seed=20,
        regime=EVALUATION_REGIME,
        timesteps=8,
    )

    train_path = (
        tmp_path / "train.csv"
    )

    evaluation_path = (
        tmp_path / "evaluation.csv"
    )

    train.to_csv(
        train_path,
        index=False,
    )

    evaluation.to_csv(
        evaluation_path,
        index=False,
    )

    results = run_benchmark(
        train_path=train_path,
        evaluation_path=evaluation_path,
        random_state=42,
    )

    assert len(results) == 2

    names = {
        result.model
        for result in results
    }

    assert names == {
        "logistic_regression",
        "hist_gradient_boosting",
    }


def test_baseline_metrics_are_bounded(
    tmp_path: Path,
) -> None:
    train = generate_dataset(
        incidents=24,
        seed=30,
        regime=TRAIN_REGIME,
        timesteps=8,
    )

    evaluation = generate_dataset(
        incidents=24,
        seed=40,
        regime=EVALUATION_REGIME,
        timesteps=8,
    )

    train_path = (
        tmp_path / "train.csv"
    )

    evaluation_path = (
        tmp_path / "evaluation.csv"
    )

    train.to_csv(
        train_path,
        index=False,
    )

    evaluation.to_csv(
        evaluation_path,
        index=False,
    )

    results = run_benchmark(
        train_path=train_path,
        evaluation_path=evaluation_path,
    )

    for result in results:
        for metrics in (
            result.train_regime,
            result.evaluation_regime,
        ):
            assert 0.0 <= metrics.accuracy <= 1.0
            assert 0.0 <= metrics.macro_f1 <= 1.0
            assert 0.0 <= metrics.weighted_f1 <= 1.0
            assert metrics.inference_latency_ms >= 0.0
            assert metrics.incidents_per_second > 0.0


def test_benchmark_report_is_written(
    tmp_path: Path,
) -> None:
    train = generate_dataset(
        incidents=24,
        seed=50,
        regime=TRAIN_REGIME,
        timesteps=8,
    )

    evaluation = generate_dataset(
        incidents=24,
        seed=60,
        regime=EVALUATION_REGIME,
        timesteps=8,
    )

    train_path = (
        tmp_path / "train.csv"
    )

    evaluation_path = (
        tmp_path / "evaluation.csv"
    )

    report_path = (
        tmp_path / "metrics.json"
    )

    train.to_csv(
        train_path,
        index=False,
    )

    evaluation.to_csv(
        evaluation_path,
        index=False,
    )

    results = run_benchmark(
        train_path=train_path,
        evaluation_path=evaluation_path,
    )

    write_report(
        results=results,
        output_path=report_path,
    )

    assert report_path.is_file()

    content = report_path.read_text(
        encoding="utf-8"
    )

    assert "logistic_regression" in content
    assert "hist_gradient_boosting" in content
