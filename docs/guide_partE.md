# Study Guide — Part E: Serving, MLOps, Monitoring, Drift, and Responsible AI

## What Part E Does
Part E wraps the Part B models and Part D support assistant inside one production-minded FastAPI service, packages it with Docker, enforces automated release gates, instruments structured logging and latency percentiles, detects data drift, and documents fairness, privacy, model cards, and architecture decisions.

## Key Files to Read
- `app/main.py` — FastAPI application with lifespan model loading, strict Pydantic schemas, and 6 endpoints.
- `tests/api_checks.py` — Automated online/offline parity (`< 1e-9`), HTTP 422 validation, and injection-refusal assertions.
- `Dockerfile`, `.dockerignore`, `requirements.txt` — Reproducible container packaging using the lean CPU PyTorch wheel.
- `mlops/pipeline_gates.py` — Data-quality, model, and output release gates (exit 0 on pass, exit 1 on fail).
- `mlops/monitoring.py` — Counters, rolling 100-request cancel-flag gauge, latency distribution, and PII-free JSONL logging.
- `mlops/drift.py` — Two-sample KS test + quantile/categorical PSI on unshifted and shifted test data.
- `scripts/partE_mlops_and_rai.py`, `reports/partE_serving_and_responsible_ai.md`, `docs/model_card_*.md`, `docs/decisions.md`, `docs/verification_log.md`.

## Core Concepts You Should Know
1. **Why `with TestClient(app) as client:` is required:** A bare `TestClient(app)` skips FastAPI's `lifespan` startup hook, leaving models unloaded. Using the context manager loads models once at startup exactly like Uvicorn in production.
2. **Release gates in CI/CD:** Gating data quality (no constant columns, zero post-imputation NaNs, minority-class floor), model performance (>= 30% ETA RMSE cut, >= 2x no-skill cancel PR-AUC), and output contracts prevents broken artifacts from ever reaching production.
3. **Why P99 beats mean latency:** Across 200 requests, P50 is `20.85 ms` and P99 is `22.80 ms`; monitoring P99 catches tail spikes that harm high-volume checkout flows even when averages look healthy.
4. **PSI drift thresholds:** `PSI < 0.10` = no drift, `0.10–0.20` = monitor, `> 0.20` = significant drift. Shifting `distance_km + 4` drives PSI to `4.8945`, and shifting `heavy_rain` to 25% drives weather PSI to `0.2326`, cleanly firing our automated retraining rule while unshifted test data stays `<= 0.0031`.
5. **Responsible AI in practice:** Auditing per-city fairness (DPD `0.0346`, EOD `0.1358`, selection ratio `0.8067`), omitting all direct/quasi-identifiers from `logs/predictions.jsonl`, and routing high-risk cancellations (`p >= 0.76`) to human support calls rather than automated order blocks keep the system accountable.
