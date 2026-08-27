"""Train and persist the production baseline classifier."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.temporal_features import build_incident_features


def build_model(
    random_state: int = 42,
) -> Pipeline:
    """Create the production baseline model."""

    return Pipeline(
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
    )


def file_sha256(
    path: Path,
) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def train_and_save(
    train_path: Path,
    model_path: Path,
    metadata_path: Path,
    random_state: int = 42,
) -> dict[str, object]:
    """Train the model and persist the artifact and metadata."""

    telemetry = pd.read_csv(
        train_path
    )

    features, targets = (
        build_incident_features(
            telemetry
        )
    )

    model = build_model(
        random_state=random_state
    )

    model.fit(
        features,
        targets,
    )

    predictions = model.predict(
        features
    )

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        {
            "model": model,
            "feature_columns": list(
                features.columns
            ),
        },
        model_path,
    )

    metadata = {
        "model_type": "logistic_regression",
        "random_state": random_state,
        "training_incidents": len(features),
        "feature_count": features.shape[1],
        "classes": sorted(
            targets.unique().tolist()
        ),
        "training_accuracy": float(
            accuracy_score(
                targets,
                predictions,
            )
        ),
        "training_macro_f1": float(
            f1_score(
                targets,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "artifact_sha256": file_sha256(
            model_path
        ),
    }

    metadata_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the production cloud incident classifier."
    )

    parser.add_argument(
        "--train",
        type=Path,
        default=Path(
            "data/train_sample.csv"
        ),
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=Path(
            "artifacts/model.joblib"
        ),
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path(
            "artifacts/model_metadata.json"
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

    metadata = train_and_save(
        train_path=args.train,
        model_path=args.model,
        metadata_path=args.metadata,
        random_state=args.random_state,
    )

    print(
        "Production model trained successfully"
    )

    print(
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
