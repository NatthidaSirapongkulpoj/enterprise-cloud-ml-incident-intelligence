from pathlib import Path

from fastapi.testclient import TestClient

from src.api import main as api_main
from src.data.generate import (
    TRAIN_REGIME,
    generate_dataset,
)
from src.training.train_model import train_and_save


def test_health_endpoint(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "model.joblib"

    monkeypatch.setattr(
        api_main,
        "MODEL_PATH",
        model_path,
    )

    client = TestClient(
        api_main.app
    )

    response = client.get(
        "/health"
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["status"] == "healthy"
    assert payload["model_loaded"] is False


def test_predict_endpoint(
    tmp_path: Path,
    monkeypatch,
) -> None:
    telemetry = generate_dataset(
        incidents=12,
        seed=303,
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

    monkeypatch.setattr(
        api_main,
        "MODEL_PATH",
        model_path,
    )

    api_main.get_predictor.cache_clear()

    client = TestClient(
        api_main.app
    )

    single_incident = (
        telemetry.loc[
            telemetry["incident_id"] == 0
        ]
        .copy()
    )

    single_incident["root_cause"] = "unknown"

    records = (
        single_incident
        .to_dict(
            orient="records"
        )
    )

    response = client.post(
        "/predict",
        json={
            "telemetry": records,
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert len(
        payload["predictions"]
    ) == 1

    prediction = (
        payload[
            "predictions"
        ][0]
    )

    assert prediction[
        "incident_id"
    ] == 0

    assert isinstance(
        prediction[
            "predicted_root_cause"
        ],
        str,
    )

    assert (
        0.0
        <= prediction[
            "confidence"
        ]
        <= 1.0
    )
