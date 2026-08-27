from pathlib import Path

from src.data.generate import (
    TRAIN_REGIME,
    generate_dataset,
)
from src.inference.predictor import (
    IncidentPredictor,
)
from src.training.train_model import (
    train_and_save,
)


def test_model_artifact_and_inference(
    tmp_path: Path,
) -> None:
    telemetry = generate_dataset(
        incidents=24,
        seed=101,
        regime=TRAIN_REGIME,
        timesteps=8,
    )

    train_path = (
        tmp_path / "train.csv"
    )
    model_path = (
        tmp_path / "model.joblib"
    )
    metadata_path = (
        tmp_path / "metadata.json"
    )

    telemetry.to_csv(
        train_path,
        index=False,
    )

    train_and_save(
        train_path=train_path,
        model_path=model_path,
        metadata_path=metadata_path,
    )

    predictor = IncidentPredictor(
        model_path=model_path
    )

    predictions = predictor.predict(
        telemetry
    )

    assert len(predictions) == 24

    assert (
        predictions[
            "predicted_root_cause"
        ]
        .notna()
        .all()
    )

    assert (
        predictions["confidence"]
        .between(
            0.0,
            1.0,
        )
        .all()
    )
