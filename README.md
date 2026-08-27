# Enterprise Cloud ML Incident Intelligence

[![CI](https://github.com/NatthidaSirapongkulpoj/enterprise-cloud-ml-incident-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/NatthidaSirapongkulpoj/enterprise-cloud-ml-incident-intelligence/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![ML](https://img.shields.io/badge/ML-scikit--learn-orange)
![API](https://img.shields.io/badge/API-FastAPI-009688)
![Tests](https://img.shields.io/badge/tests-15%20passed-success)

> **Recruiter Summary:** End-to-end ML engineering project demonstrating cloud incident classification, temporal feature engineering, distribution-shift evaluation, reproducible training, FastAPI inference, automated testing, and CI/CD.

### Benchmark Highlight

| Metric | Result |
|---|---:|
| Root-cause classes | 6 |
| Engineered features | 240 |
| Evaluation Macro F1 | **0.867** |
| Evaluation Accuracy | **0.867** |
| Shift Macro F1 delta | **-0.133** |
| Automated tests | **15 passing** |
| CI status | **Green** |

Enterprise-grade machine learning platform for cloud incident root-cause intelligence, temporal feature engineering, controlled distribution-shift evaluation, and API-driven inference.

## Executive Summary

This repository demonstrates an end-to-end ML engineering system for classifying cloud incident root causes from multivariate service telemetry.

**Key engineering outcomes:**

- 6-class cloud incident root-cause classification
- 240 engineered temporal features per incident
- Controlled train-to-evaluation distribution shift
- **0.867 evaluation Macro F1** with the selected production baseline
- Deterministic model artifact generation with SHA-256 provenance
- FastAPI inference service with Pydantic validation
- 15 automated unit and integration tests
- Ruff static analysis with clean quality gate
- GitHub Actions CI verified green on `main`
- Modular data, training, inference, API, and evaluation architecture

---

## Overview

Modern cloud platforms generate large volumes of operational telemetry across distributed services. Diagnosing the root cause of an incident requires reasoning across multiple metrics, services, and time windows while remaining robust to changing workload conditions.

**Enterprise Cloud ML Incident Intelligence** addresses this problem by building a reproducible machine learning pipeline that classifies cloud incident root causes from multivariate time-series telemetry.

The system is designed around three engineering goals:

- **ML robustness** — evaluate model behavior under controlled operational distribution shift
- **Software reliability** — provide deterministic, tested, API-driven inference
- **Production engineering** — separate training, artifact persistence, inference, validation, CI/CD, and containerization concerns

---

## System Architecture

```text
Synthetic Cloud Telemetry
          |
          v
Operational Time-Series Dataset
          |
          v
Temporal Feature Engineering
          |
          v
Incident-Level Feature Matrix
          |
          +-----------------------------+
          |                             |
          v                             v
Model Benchmarking              Production Training
          |                             |
          v                             v
Shift Evaluation               Versioned Model Artifact
                                        |
                                        v
                                 Inference Layer
                                        |
                                        v
                                  FastAPI Service
                                        |
                                        v
                              Containerized Deployment
```

The architecture intentionally separates data generation, feature engineering, model training, evaluation, inference, and serving into independent modules to support maintainability, reproducibility, and future extension.

See [`docs/architecture.md`](docs/architecture.md) for additional implementation details.

---

## Machine Learning Problem

### Objective

Given multivariate telemetry from several interconnected cloud services over time, predict the most likely root cause of an operational incident.

### Root-Cause Classes

The current synthetic incident taxonomy includes:

- CPU saturation
- Memory pressure
- Dependency latency
- Packet loss
- Queue backlog
- Database contention

Each incident contains time-dependent telemetry across multiple services and operational metrics.

---

## Telemetry Model

The synthetic data generator produces correlated operational telemetry across five logical services:

- Gateway
- Orders
- Payments
- Inventory
- Database

Each service contains six normalized telemetry signals:

- CPU utilization
- Memory utilization
- Request rate
- Latency
- Error rate
- Queue depth

Fault signatures are injected into controlled time windows while downstream propagation introduces realistic cross-service behavior.

The generator supports separate **training** and **evaluation** regimes to simulate operational distribution shift.

---

## Operational Distribution Shift

One of the core ML engineering objectives of this project is to evaluate how models behave when production conditions differ from training conditions.

The evaluation regime modifies factors including:

- Workload variability
- Telemetry noise
- Fault severity
- Service propagation strength

This allows the project to measure not only model accuracy, but also **robustness under changing operational conditions**.

Strong in-sample performance does not guarantee reliable behavior in production environments, so the project explicitly measures degradation under shifted conditions.

---

## Temporal Feature Engineering

Raw telemetry is transformed into an incident-level representation using statistical and temporal behavior across every service and metric.

For each time series, the pipeline calculates:

- Mean
- Standard deviation
- Minimum
- Maximum
- 95th percentile
- Final observed value
- Temporal slope
- Late-minus-early change

With:

```text
5 services
× 6 telemetry metrics
× 8 temporal statistics
= 240 engineered features per incident
```

The feature pipeline is deterministic and explicitly tested to prevent target leakage.

---

## Baseline Model Benchmark

The current benchmark compares two classical ML approaches under the same controlled distribution shift.

| Model | Train Macro F1 | Evaluation Macro F1 | Shift Delta | Evaluation Accuracy |
|---|---:|---:|---:|---:|
| Logistic Regression | 1.000 | **0.867** | -0.133 | **0.867** |
| Histogram Gradient Boosting | 1.000 | 0.286 | -0.714 | 0.325 |

### Engineering Interpretation

Both models achieve perfect performance on the training regime, but their behavior changes substantially under the shifted evaluation regime.

The standardized Logistic Regression model retains significantly stronger generalization:

```text
Evaluation Macro F1: 0.867
Shift degradation:   -0.133
```

Histogram Gradient Boosting experiences a considerably larger degradation:

```text
Evaluation Macro F1: 0.286
Shift degradation:   -0.714
```

This experiment demonstrates an important production ML principle:

> Increased model complexity does not automatically translate into stronger robustness under distribution shift.

For the current system, the standardized Logistic Regression pipeline is therefore selected as the production baseline.

---

## Production Training Pipeline

The production training workflow:

1. Loads incident telemetry
2. Reconstructs temporal features
3. Trains the selected classification pipeline
4. Persists the fitted estimator
5. Stores the ordered feature schema
6. Generates model metadata
7. Computes a SHA-256 artifact digest

Example metadata:

```json
{
  "model_type": "logistic_regression",
  "feature_count": 240,
  "training_incidents": 120,
  "random_state": 42
}
```

Generated model artifacts are intentionally excluded from Git source control.

---

## Model Artifact Management

The serialized model bundle contains:

- Fitted estimator
- Ordered feature schema
- Model metadata
- SHA-256 artifact fingerprint

The feature schema is persisted with the model to ensure deterministic feature ordering during inference.

This design reduces training-serving skew and provides a basic artifact provenance mechanism.

---

## Inference Architecture

The inference layer is implemented independently from the training pipeline.

```text
Telemetry Input
      |
      v
Schema Validation
      |
      v
Temporal Feature Reconstruction
      |
      v
Feature Schema Validation
      |
      v
Model Prediction
      |
      v
Class Probabilities
      |
      v
Incident Prediction
```

The predictor returns:

- Incident ID
- Predicted root cause
- Confidence score
- Per-class probabilities

---

## FastAPI Inference Service

The project exposes model inference through a REST API built with FastAPI and Pydantic.

### Health Endpoint

```http
GET /health
```

Example response:

```json
{
  "status": "healthy",
  "service": "enterprise-cloud-ml-incident-intelligence",
  "model_loaded": true
}
```

### Prediction Endpoint

```http
POST /predict
```

The endpoint accepts structured telemetry records, reconstructs incident-level temporal features, validates the trained feature schema, and returns root-cause predictions with confidence scores.

---

## API Validation

Pydantic models provide request-level validation for:

- Incident identifiers
- Timesteps
- Service names
- Telemetry values
- Prediction requests
- Prediction responses

Operational metric values are validated against expected normalized ranges before reaching the ML inference layer.

---

## Software Engineering Architecture

The repository follows a modular production-style structure:

```text
src/
├── api/
│   ├── main.py
│   └── schemas.py
├── data/
│   └── generate.py
├── evaluation/
├── features/
│   └── temporal_features.py
├── inference/
│   ├── model_loader.py
│   └── predictor.py
├── models/
├── monitoring/
└── training/
    ├── train_baselines.py
    └── train_model.py
```

This separation supports independent evolution of:

- Data generation
- Feature engineering
- Model development
- Evaluation
- Inference
- Monitoring
- API serving

---

## Testing Strategy

The project currently includes automated tests covering:

- Synthetic telemetry generation
- Deterministic dataset generation
- Root-cause class coverage
- Metric range validation
- Temporal feature dimensions
- Numerical feature integrity
- Feature determinism
- Target leakage prevention
- Baseline model benchmarking
- Model artifact generation
- Model loading
- Batch inference
- FastAPI health endpoint
- FastAPI prediction endpoint

Current result:

```text
15 passed
```

The test suite is executed with `pytest`.

---

## Code Quality

Static analysis is enforced using Ruff.

Current quality gate:

```text
All checks passed!
```

The project also validates Python syntax and Git staged diffs before commits.

---

## CI/CD

GitHub Actions provides automated continuous integration for every push and pull request.

The CI workflow performs:

```text
Checkout
   |
   v
Python Environment Setup
   |
   v
Dependency Installation
   |
   v
Ruff Static Analysis
   |
   v
Pytest Test Suite
```

Workflow configuration:

```text
.github/workflows/ci.yml
```

---

## Containerization

The API includes a Dockerfile based on:

```text
python:3.13-slim
```

Container design includes:

- Minimal Python base image
- Non-root runtime user
- Explicit working directory
- Dependency installation
- FastAPI/Uvicorn serving
- Port 8000 exposure
- Docker build-context exclusions

Example build command:

```bash
docker build -t enterprise-cloud-ml-incident-intelligence .
```

Example run command:

```bash
docker run -p 8000:8000 enterprise-cloud-ml-incident-intelligence
```

---

## Reproducibility

The project prioritizes reproducible ML experimentation through:

- Explicit random seeds
- Deterministic synthetic data generation
- Fixed feature schema
- Version-controlled source code
- Artifact hashing
- Isolated training and evaluation regimes
- Automated testing
- Dependency-managed Python runtime

---

## Technology Stack

### Machine Learning

- Scikit-learn
- NumPy
- Pandas

### Backend Engineering

- Python
- FastAPI
- Pydantic
- Uvicorn

### MLOps & Engineering

- Joblib
- Pytest
- Ruff
- Docker
- GitHub Actions
- Git

### Planned ML Extensions

The architecture is designed to support future experimentation with:

- PyTorch
- Temporal neural networks
- Sequence models
- Attention-based architectures
- Model monitoring
- Drift detection

---

## Local Development

### Requirements

- Python 3.13
- `uv`

Clone the repository:

```bash
git clone https://github.com/NatthidaSirapongkulpoj/enterprise-cloud-ml-incident-intelligence.git
cd enterprise-cloud-ml-incident-intelligence
```

Install dependencies:

```bash
uv sync
```

Run tests:

```bash
uv run pytest -q
```

Run static analysis:

```bash
uv run ruff check .
```

---

## Generate Synthetic Training Data

```bash
uv run python -m src.data.generate \
  --output data/train_sample.csv \
  --incidents 120 \
  --timesteps 24 \
  --seed 42 \
  --regime train
```

Generate shifted evaluation data:

```bash
uv run python -m src.data.generate \
  --output data/evaluation_sample.csv \
  --incidents 120 \
  --timesteps 24 \
  --seed 2026 \
  --regime evaluation
```

---

## Run Model Benchmark

```bash
uv run python -m src.training.train_baselines \
  --train data/train_sample.csv \
  --evaluation data/evaluation_sample.csv
```

The benchmark compares model performance across the training and shifted evaluation regimes.

---

## Train Production Model

```bash
uv run python -m src.training.train_model \
  --train data/train_sample.csv \
  --model artifacts/model.joblib \
  --metadata artifacts/model_metadata.json
```

---

## Run the API

After generating a model artifact:

```bash
uv run uvicorn src.api.main:app \
  --host 0.0.0.0 \
  --port 8000
```

Interactive API documentation:

```text
http://localhost:8000/docs
```

---

## Engineering Decisions

### Why Synthetic Telemetry?

Synthetic telemetry provides a controlled environment for testing ML behavior without relying on proprietary cloud incident datasets.

It allows precise manipulation of:

- Fault signatures
- Workload ranges
- Noise
- Propagation behavior
- Distribution shift

### Why Temporal Features?

Incident diagnosis depends not only on metric magnitude but also on how system behavior evolves over time.

Temporal statistics provide a lightweight and interpretable representation of operational dynamics.

### Why Evaluate Distribution Shift?

Production environments rarely match training conditions exactly.

Explicit distribution-shift evaluation provides a stronger engineering signal than reporting in-sample accuracy alone.

### Why Start With Classical ML?

Classical models provide:

- Strong baselines
- Lower inference cost
- Faster iteration
- Better interpretability
- Clear comparison points for future neural architectures

The benchmark demonstrates that the simpler model currently provides substantially stronger robustness.

---

## Future Roadmap

Planned engineering extensions include:

- Temporal convolutional neural networks
- Sequence-based PyTorch models
- Attention-based incident classification
- Probability calibration
- Per-class error analysis
- Confusion-matrix reporting
- Drift detection
- Feature monitoring
- Model performance monitoring
- ML experiment tracking
- Cloud-native deployment
- Model registry integration
- Observability dashboards

---

## Project Highlights

- End-to-end ML engineering architecture
- Multivariate cloud telemetry modeling
- Six-class incident root-cause classification
- 240 engineered temporal features
- Controlled operational distribution shift
- Quantitative model robustness benchmarking
- 0.867 evaluation Macro F1 for the selected baseline
- Reproducible model artifact generation
- SHA-256 artifact provenance
- FastAPI model serving
- Pydantic validation
- Automated unit and integration testing
- GitHub Actions CI
- Docker containerization
- Modular production-style Python architecture

---

## Disclaimer

This project uses fully synthetic cloud telemetry and independently developed code for educational, portfolio, and ML engineering demonstration purposes.

It does not contain proprietary production telemetry, private customer information, or confidential third-party datasets.

---

## Author

**Natthida Sirapongkulpoj**

Machine Learning | AI Engineering | Cloud & Software Engineering

GitHub: [NatthidaSirapongkulpoj](https://github.com/NatthidaSirapongkulpoj)
