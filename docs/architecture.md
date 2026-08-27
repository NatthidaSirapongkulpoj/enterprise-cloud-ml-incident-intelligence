# Architecture

## System Overview

Enterprise Cloud ML Incident Intelligence implements an end-to-end ML and software engineering workflow for cloud incident diagnosis.

Synthetic Telemetry Generator
        |
        v
Long-Form Service Telemetry
        |
        v
Temporal Feature Engineering
        |
        v
Classical ML Benchmarking
        |
        v
Production Model Training
        |
        v
Versioned Model Artifact
        |
        v
Inference Wrapper
        |
        v
FastAPI REST Service
        |
        v
Containerized Deployment

## Data Layer

The synthetic telemetry generator creates multivariate time-series observations across multiple cloud services and six incident root-cause categories.

Separate training and evaluation regimes simulate controlled operational distribution shift.

## Feature Engineering

Each incident is transformed into temporal statistics per service and metric, including:

- Mean
- Standard deviation
- Minimum
- Maximum
- 95th percentile
- Final value
- Temporal slope
- Late-minus-early change

The current pipeline produces 240 engineered features per incident.

## Model Layer

Current benchmarks include:

- Logistic Regression
- Histogram Gradient Boosting

The production baseline currently uses standardized Logistic Regression because it provides stronger evaluation-regime robustness.

## Inference Layer

The model artifact stores:

- Fitted estimator
- Ordered feature schema
- Model metadata
- SHA-256 artifact digest

The inference wrapper reconstructs temporal features and returns deterministic predictions with class probabilities.

## API Layer

FastAPI exposes:

- GET /health
- POST /predict

Pydantic validates request and response schemas.

## Reliability Engineering

The project includes:

- Deterministic synthetic data generation
- Reproducible random seeds
- Unit tests
- API integration tests
- Artifact validation
- GitHub Actions CI
- Docker containerization
