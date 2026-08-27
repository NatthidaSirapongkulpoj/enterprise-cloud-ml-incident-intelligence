"""Synthetic cloud telemetry generator for ML experimentation.

The generator creates multivariate time-series incidents across a small
microservice topology. It supports separate training and evaluation regimes
so models can be tested under controlled operational distribution shift.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_CAUSES = (
    "cpu_saturation",
    "memory_pressure",
    "dependency_latency",
    "packet_loss",
    "queue_backlog",
    "database_contention",
)

SERVICES = (
    "gateway",
    "orders",
    "payments",
    "inventory",
    "database",
)

METRICS = (
    "cpu_utilization",
    "memory_utilization",
    "request_rate",
    "latency_ms",
    "error_rate",
    "queue_depth",
)


@dataclass(frozen=True)
class TelemetryRegime:
    """Operational parameters controlling telemetry generation."""

    baseline_noise: float
    traffic_low: float
    traffic_high: float
    fault_severity_low: float
    fault_severity_high: float
    propagation_strength: float


TRAIN_REGIME = TelemetryRegime(
    baseline_noise=0.035,
    traffic_low=0.85,
    traffic_high=1.15,
    fault_severity_low=0.65,
    fault_severity_high=0.95,
    propagation_strength=0.35,
)

EVALUATION_REGIME = TelemetryRegime(
    baseline_noise=0.055,
    traffic_low=0.70,
    traffic_high=1.35,
    fault_severity_low=0.50,
    fault_severity_high=1.10,
    propagation_strength=0.45,
)


def _bounded(
    values: np.ndarray,
    low: float = 0.0,
    high: float = 1.0,
) -> np.ndarray:
    return np.clip(values, low, high)


def _base_incident(
    rng: np.random.Generator,
    timesteps: int,
    regime: TelemetryRegime,
) -> np.ndarray:
    """Create baseline telemetry with correlated traffic behavior."""

    service_count = len(SERVICES)
    metric_count = len(METRICS)

    data = np.zeros(
        (timesteps, service_count, metric_count),
        dtype=np.float32,
    )

    traffic_scale = rng.uniform(
        regime.traffic_low,
        regime.traffic_high,
    )

    phase = rng.uniform(0.0, 2.0 * np.pi)
    time_axis = np.linspace(0.0, 2.0 * np.pi, timesteps)

    demand = (
        0.55
        + 0.12 * np.sin(time_axis + phase)
        + rng.normal(0.0, regime.baseline_noise, timesteps)
    )
    demand = _bounded(demand * traffic_scale)

    for service_index in range(service_count):
        service_bias = rng.normal(0.0, 0.025)

        data[:, service_index, 0] = _bounded(
            0.30
            + 0.45 * demand
            + service_bias
            + rng.normal(0.0, regime.baseline_noise, timesteps)
        )

        data[:, service_index, 1] = _bounded(
            0.35
            + 0.30 * demand
            + rng.normal(0.0, regime.baseline_noise, timesteps)
        )

        data[:, service_index, 2] = _bounded(
            demand
            + rng.normal(0.0, regime.baseline_noise, timesteps)
        )

        data[:, service_index, 3] = _bounded(
            0.15
            + 0.30 * demand
            + rng.normal(0.0, regime.baseline_noise, timesteps)
        )

        data[:, service_index, 4] = _bounded(
            0.02
            + rng.normal(
                0.0,
                regime.baseline_noise * 0.25,
                timesteps,
            )
        )

        data[:, service_index, 5] = _bounded(
            0.08
            + 0.18 * demand
            + rng.normal(0.0, regime.baseline_noise, timesteps)
        )

    return data


def _fault_window(
    rng: np.random.Generator,
    timesteps: int,
) -> tuple[int, int]:
    start_low = max(2, timesteps // 4)
    start_high = max(start_low + 1, timesteps // 2)

    start = int(rng.integers(start_low, start_high))
    duration = int(
        rng.integers(
            max(3, timesteps // 5),
            max(4, timesteps // 2),
        )
    )
    end = min(timesteps, start + duration)

    return start, end


def _apply_fault(
    data: np.ndarray,
    root_cause: str,
    rng: np.random.Generator,
    regime: TelemetryRegime,
) -> None:
    """Inject a root-cause-specific temporal fault signature."""

    timesteps = data.shape[0]

    start, end = _fault_window(rng, timesteps)

    severity = rng.uniform(
        regime.fault_severity_low,
        regime.fault_severity_high,
    )

    fault_service = int(
        rng.integers(
            0,
            len(SERVICES),
        )
    )

    window = slice(start, end)

    if root_cause == "cpu_saturation":
        data[window, fault_service, 0] += 0.55 * severity
        data[window, fault_service, 3] += 0.25 * severity
        data[window, fault_service, 4] += 0.10 * severity

    elif root_cause == "memory_pressure":
        data[window, fault_service, 1] += 0.55 * severity
        data[window, fault_service, 3] += 0.20 * severity
        data[window, fault_service, 4] += 0.08 * severity

    elif root_cause == "dependency_latency":
        data[window, fault_service, 3] += 0.50 * severity

        downstream = min(
            fault_service + 1,
            len(SERVICES) - 1,
        )

        data[window, downstream, 3] += (
            0.30
            * severity
            * regime.propagation_strength
        )

        data[window, downstream, 5] += (
            0.20
            * severity
            * regime.propagation_strength
        )

    elif root_cause == "packet_loss":
        data[window, fault_service, 4] += 0.40 * severity
        data[window, fault_service, 3] += 0.25 * severity
        data[window, fault_service, 2] -= 0.15 * severity

    elif root_cause == "queue_backlog":
        data[window, fault_service, 5] += 0.60 * severity
        data[window, fault_service, 3] += 0.25 * severity

    elif root_cause == "database_contention":
        database_index = SERVICES.index("database")

        data[window, database_index, 0] += 0.25 * severity
        data[window, database_index, 3] += 0.50 * severity
        data[window, database_index, 5] += 0.35 * severity

        for service_index in range(len(SERVICES) - 1):
            data[window, service_index, 3] += (
                0.18
                * severity
                * regime.propagation_strength
            )

    else:
        raise ValueError(
            f"Unsupported root cause: {root_cause}"
        )

    np.clip(
        data,
        0.0,
        1.0,
        out=data,
    )


def generate_incident(
    incident_id: int,
    root_cause: str,
    rng: np.random.Generator,
    regime: TelemetryRegime,
    timesteps: int,
) -> pd.DataFrame:
    """Generate one cloud incident in long-form telemetry format."""

    data = _base_incident(
        rng=rng,
        timesteps=timesteps,
        regime=regime,
    )

    _apply_fault(
        data=data,
        root_cause=root_cause,
        rng=rng,
        regime=regime,
    )

    records: list[dict[str, object]] = []

    for timestep in range(timesteps):
        for service_index, service in enumerate(SERVICES):
            row: dict[str, object] = {
                "incident_id": incident_id,
                "timestep": timestep,
                "service": service,
                "root_cause": root_cause,
            }

            for metric_index, metric in enumerate(METRICS):
                row[metric] = float(
                    data[
                        timestep,
                        service_index,
                        metric_index,
                    ]
                )

            records.append(row)

    return pd.DataFrame.from_records(records)


def generate_dataset(
    incidents: int,
    seed: int,
    regime: TelemetryRegime,
    timesteps: int = 24,
) -> pd.DataFrame:
    """Generate a balanced synthetic cloud incident dataset."""

    if incidents < len(ROOT_CAUSES):
        raise ValueError(
            "incidents must be at least the number of root causes"
        )

    rng = np.random.default_rng(seed)

    labels = np.resize(
        np.asarray(ROOT_CAUSES, dtype=object),
        incidents,
    )

    rng.shuffle(labels)

    frames = [
        generate_incident(
            incident_id=incident_id,
            root_cause=str(root_cause),
            rng=rng,
            regime=regime,
            timesteps=timesteps,
        )
        for incident_id, root_cause in enumerate(labels)
    ]

    return pd.concat(
        frames,
        ignore_index=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic cloud incident telemetry."
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--incidents",
        type=int,
        default=600,
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=24,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--regime",
        choices=("train", "evaluation"),
        default="train",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    regime = (
        TRAIN_REGIME
        if args.regime == "train"
        else EVALUATION_REGIME
    )

    dataset = generate_dataset(
        incidents=args.incidents,
        seed=args.seed,
        regime=regime,
        timesteps=args.timesteps,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset.to_csv(
        args.output,
        index=False,
    )

    incident_labels = (
        dataset[
            [
                "incident_id",
                "root_cause",
            ]
        ]
        .drop_duplicates()
        ["root_cause"]
        .value_counts()
        .sort_index()
    )

    print(
        f"Wrote {len(dataset):,} telemetry rows "
        f"for {args.incidents:,} incidents "
        f"to {args.output}"
    )

    print()
    print("Incident label distribution:")
    print(incident_labels.to_string())


if __name__ == "__main__":
    main()
