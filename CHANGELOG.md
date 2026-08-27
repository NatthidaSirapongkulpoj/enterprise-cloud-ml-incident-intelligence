# Changelog

All notable project milestones are documented in this file.

## [1.0.0] - 2026-08-27

### Added

- Synthetic multivariate cloud telemetry generator
- Six-class cloud incident root-cause taxonomy
- Separate training and evaluation operational regimes
- Temporal feature engineering pipeline with 240 incident-level features
- Classical ML benchmarking with Logistic Regression and Histogram Gradient Boosting
- Distribution-shift robustness evaluation
- Production Logistic Regression training pipeline
- Model artifact persistence with ordered feature schema
- SHA-256 model artifact provenance
- Deterministic inference wrapper
- FastAPI health and prediction endpoints
- Pydantic request and response validation
- Automated unit and API integration tests
- Ruff static analysis
- GitHub Actions CI
- Docker container configuration
- Architecture documentation
- Enterprise-grade project README

### Benchmark

Selected production baseline:

- Evaluation Macro F1: 0.867
- Evaluation Accuracy: 0.867
- Distribution-shift Macro F1 delta: -0.133

### Quality

- 15 automated tests passing
- Ruff quality gate passing
- GitHub Actions CI green on `main`
