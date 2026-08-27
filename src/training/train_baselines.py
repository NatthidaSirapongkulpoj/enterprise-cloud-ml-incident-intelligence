"""Train and benchmark classical ML baselines.

The pipeline evaluates incident root-cause classifiers on both the training
operating regime and a shifted evaluation regime to quantify robustness.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.temporal_features import build_incident_features


@dataclass(frozen=True)
class ModelMetrics:
    model: str
    accuracy: float
    macro_f1: float
    weighted_f1: float
    inference_latency_ms: float
    incidents_per_second: float


@dataclass(frozen=True)
class BenchmarkResult:
    model: str
    train_regime: ModelMetrics
    evaluation_regime: ModelMetrics
    macro_f1_shift_delta: float


def _evaluate(
    model_name: str,
    model: Any,
    features: pd.DataFrame,
    targets: pd.Series,
) -> ModelMetrics:
    start = time.perf_counter()

    predictions = model.predict(features)

    elapsed = time.perf_counter() - start

    incidents = len(features)

    latency_ms = (
        elapsed * 1000.0
    )

    throughput = (
        incidents / elapsed
        if elapsed > 0.0
        else float("inf")
    )

    return ModelMetrics(
        model=model_name,
        accuracy=float(
            accuracy_score(
                targets,
                predictions,
            )
        ),
        macro_f1=float(
            f1_score(
                targets,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        weighted_f1=float(
            f1_score(
                targets,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        inference_latency_ms=float(
            latency_ms
        ),
        incidents_per_second=float(
            throughput
        ),
    )


def _build_models(
    random_state: int,
) -> dict[str, Any]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(
                learning_rate=0.08,
                max_iter=250,
                max_leaf_nodes=31,
                l2_regularization=0.1,
                random_state=random_state,
            )
        ),
    }


def run_benchmark(
    train_path: Path,
    evaluation_path: Path,
    random_state: int = 42,
) -> list[BenchmarkResult]:
    train_telemetry = pd.read_csv(
        train_path
    )

    evaluation_telemetry = pd.read_csv(
        evaluation_path
    )

    train_features, train_targets = (
        build_incident_features(
            train_telemetry
        )
    )

    evaluation_features, evaluation_targets = (
        build_incident_features(
            evaluation_telemetry
        )
    )

    if list(train_features.columns) != list(
        evaluation_features.columns
    ):
        raise ValueError(
            "Train and evaluation feature schemas do not match"
        )

    results: list[BenchmarkResult] = []

    for model_name, model in _build_models(
        random_state=random_state
    ).items():
        model.fit(
            train_features,
            train_targets,
        )

        train_metrics = _evaluate(
            model_name=model_name,
            model=model,
            features=train_features,
            targets=train_targets,
        )

        evaluation_metrics = _evaluate(
            model_name=model_name,
            model=model,
            features=evaluation_features,
            targets=evaluation_targets,
        )

        results.append(
            BenchmarkResult(
                model=model_name,
                train_regime=train_metrics,
                evaluation_regime=evaluation_metrics,
                macro_f1_shift_delta=float(
                    evaluation_metrics.macro_f1
                    - train_metrics.macro_f1
                ),
            )
        )

    return results


def write_report(
    results: list[BenchmarkResult],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "benchmark": "cloud_incident_root_cause_classification",
        "results": [
            {
                "model": result.model,
                "train_regime": asdict(
                    result.train_regime
                ),
                "evaluation_regime": asdict(
                    result.evaluation_regime
                ),
                "macro_f1_shift_delta": (
                    result.macro_f1_shift_delta
                ),
            }
            for result in results
        ],
    }

    output_path.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def print_summary(
    results: list[BenchmarkResult],
) -> None:
    print()
    print(
        "Model Benchmark"
    )
    print(
        "=" * 92
    )

    header = (
        f"{'Model':28}"
        f"{'Train F1':>12}"
        f"{'Eval F1':>12}"
        f"{'Shift Δ':>12}"
        f"{'Eval Acc':>12}"
        f"{'Latency ms':>16}"
    )

    print(header)
    print("-" * len(header))

    for result in results:
        print(
            f"{result.model:28}"
            f"{result.train_regime.macro_f1:12.3f}"
            f"{result.evaluation_regime.macro_f1:12.3f}"
            f"{result.macro_f1_shift_delta:12.3f}"
            f"{result.evaluation_regime.accuracy:12.3f}"
            f"{result.evaluation_regime.inference_latency_ms:16.3f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train classical ML baselines and evaluate "
            "distribution-shift robustness."
        )
    )

    parser.add_argument(
        "--train",
        type=Path,
        default=Path(
            "data/train_sample.csv"
        ),
    )

    parser.add_argument(
        "--evaluation",
        type=Path,
        default=Path(
            "data/evaluation_sample.csv"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/baseline_metrics.json"
        ),
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    results = run_benchmark(
        train_path=args.train,
        evaluation_path=args.evaluation,
        random_state=args.random_state,
    )

    write_report(
        results=results,
        output_path=args.output,
    )

    print_summary(results)

    print()
    print(
        f"Benchmark report written to {args.output}"
    )


if __name__ == "__main__":
    main()
