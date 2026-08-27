"""FastAPI service for cloud incident ML inference."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

from src.api.schemas import (
    HealthResponse,
    IncidentPrediction,
    PredictionRequest,
    PredictionResponse,
)
from src.inference.predictor import IncidentPredictor

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        "artifacts/model.joblib",
    )
)

app = FastAPI(
    title="Enterprise Cloud ML Incident Intelligence",
    version="0.1.0",
    description=(
        "Production-style API for cloud incident "
        "root-cause classification."
    ),
)


@lru_cache(maxsize=1)
def get_predictor() -> IncidentPredictor:
    return IncidentPredictor(
        model_path=MODEL_PATH
    )


@app.get(
    "/health",
    response_model=HealthResponse,
)
def health() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        service=(
            "enterprise-cloud-ml-incident-intelligence"
        ),
        model_loaded=MODEL_PATH.is_file(),
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    request: PredictionRequest,
) -> PredictionResponse:
    if not request.telemetry:
        raise HTTPException(
            status_code=400,
            detail="Telemetry payload must not be empty",
        )

    frame = pd.DataFrame(
        [
            record.model_dump()
            for record in request.telemetry
        ]
    )

    try:
        predictor = get_predictor()

        result = predictor.predict(
            frame
        )

    except (
        FileNotFoundError,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    predictions = [
        IncidentPrediction(
            incident_id=int(
                row.incident_id
            ),
            predicted_root_cause=str(
                row.predicted_root_cause
            ),
            confidence=float(
                row.confidence
            ),
        )
        for row in result.itertuples(
            index=False
        )
    ]

    return PredictionResponse(
        predictions=predictions
    )
