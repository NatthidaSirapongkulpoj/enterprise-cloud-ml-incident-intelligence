"""API request and response schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TelemetryRecord(BaseModel):
    incident_id: int
    timestep: int
    service: str
    root_cause: str = "unknown"

    cpu_utilization: float = Field(
        ge=0.0,
        le=1.0,
    )
    memory_utilization: float = Field(
        ge=0.0,
        le=1.0,
    )
    request_rate: float = Field(
        ge=0.0,
        le=1.0,
    )
    latency_ms: float = Field(
        ge=0.0,
        le=1.0,
    )
    error_rate: float = Field(
        ge=0.0,
        le=1.0,
    )
    queue_depth: float = Field(
        ge=0.0,
        le=1.0,
    )


class PredictionRequest(BaseModel):
    telemetry: list[TelemetryRecord]


class IncidentPrediction(BaseModel):
    incident_id: int
    predicted_root_cause: str
    confidence: float


class PredictionResponse(BaseModel):
    predictions: list[IncidentPrediction]


class HealthResponse(BaseModel):
    status: str
    service: str
    model_loaded: bool
