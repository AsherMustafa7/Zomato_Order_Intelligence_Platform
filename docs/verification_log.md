# Verification Log — Zomato Order Intelligence Platform (Part E)

All commands below were executed from the repository root (`d:\Zomato_Order_Intelligence_Platform`) using Python 3.12.7 with `PYTHONPATH=.` and pinned dependencies from `requirements.txt`.

---

## 1. API Parity, Validation, and Guardrail Checks (`tests/api_checks.py`)

Command:
```text
PYTHONPATH=. python tests/api_checks.py
```

Verbatim output:
```text
[PASS] GET / -> 200 (Welcome to the Zomato Order Intelligence Platform API.)
[PASS] GET /health -> 200 ({'status': 'ok'})
[PASS] GET /info -> 200 (loaded=True)
[PASS] Invalid body (items=0) -> 422 on /predict/eta and /predict/cancel-risk
[PASS] 5-row online/offline parity: max_eta_diff=7.11e-15, max_cancel_diff=0.00e+00 (both < 1e-9)
[PASS] POST /support/ask (valid) -> 200 | refused=False | sources=['ZPOL-GC-04', 'ZPOL-RF-02', 'ZPOL-RF-01']
[PASS] POST /support/ask (injection) -> 200 | refused=True | reason=prompt_injection
ALL API CHECKS PASSED (exit 0)
EXIT=0
```

---

## 2. Release Gates (`mlops/pipeline_gates.py`) — Passing and Deliberately Failing Runs

### 2a. Passing Run (Exit Status `0`)

Command:
```text
PYTHONPATH=. python mlops/pipeline_gates.py
```

Verbatim output:
```text
[PASS] data_quality_gate: All data-quality checks passed (features=20, post_impute_nans=0, minority_share=0.0654 >= 0.05)
[PASS] model_gate: All model checks passed (ETA RMSE=4.9142 vs baseline=14.7496 [66.68% reduction >= 30%]; cancel PR-AUC=0.3534 >= 2x pos_rate 0.1313; 0 NaNs)
[PASS] output_gate: All output checks passed (min ETA=19.26 min > 0; cancel labels strictly in {0, 1}, flagged=385/2392)
OVERALL RELEASE GATES: PASS
EXIT=0
```

### 2b. Deliberately Failing Run — Constant Feature Injected (Exit Status `1`)

Command:
```text
PYTHONPATH=. python mlops/pipeline_gates.py --simulate-constant-feature
```

Verbatim output:
```text
[FAIL] data_quality_gate: Constant feature column(s) detected: ['rider_load']
[PASS] model_gate: All model checks passed (ETA RMSE=4.9142 vs baseline=14.7496 [66.68% reduction >= 30%]; cancel PR-AUC=0.3534 >= 2x pos_rate 0.1313; 0 NaNs)
[PASS] output_gate: All output checks passed (min ETA=19.26 min > 0; cancel labels strictly in {0, 1}, flagged=385/2392)
OVERALL RELEASE GATES: FAIL
EXIT=1
```

---

## 3. Structured Logging and 200-Request Latency Benchmark

Command:
```text
PYTHONPATH=. python scripts/partE_mlops_and_rai.py
```

Latency summary across 200 simulated requests (100 `POST /predict/eta` + 100 `POST /predict/cancel-risk` via FastAPI `TestClient`):

| Percentile / Metric | Latency (ms) |
| :--- | ---: |
| Mean | 20.692 |
| **P50** | **20.853** |
| **P95** | **21.813** |
| **P99** | **22.804** |

Why P99 matters more than the average: At food-delivery scale handling thousands of orders per hour, a low average latency hides tail spikes that stall checkout or trigger upstream timeouts for dozens of customers every hour, so SLAs must protect the 99th percentile.

### Twenty Sample Structured Log Lines (`logs/predictions.jsonl`, gitignored)

Every line records strictly `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms` — never raw request bodies, personal data, or keys:

```json
{"timestamp": "2026-12-18T16:07:46.508472+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 89.6981, "confidence": 0.94806, "latency_ms": 19.408}
{"timestamp": "2026-12-18T16:07:46.537645+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.830315, "flag": 1}, "confidence": 0.830315, "latency_ms": 21.805}
{"timestamp": "2026-12-18T16:07:46.562645+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 49.693, "confidence": 0.910008, "latency_ms": 18.524}
{"timestamp": "2026-12-18T16:07:46.588156+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.235507, "flag": 0}, "confidence": 0.764493, "latency_ms": 19.331}
{"timestamp": "2026-12-18T16:07:46.616204+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 63.5655, "confidence": 0.928239, "latency_ms": 20.218}
{"timestamp": "2026-12-18T16:07:46.643734+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.154181, "flag": 0}, "confidence": 0.845819, "latency_ms": 20.85}
{"timestamp": "2026-12-18T16:07:46.671734+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 53.246, "confidence": 0.915506, "latency_ms": 20.24}
{"timestamp": "2026-12-18T16:07:46.697733+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.329128, "flag": 0}, "confidence": 0.670872, "latency_ms": 20.163}
{"timestamp": "2026-12-18T16:07:46.724737+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 39.8723, "confidence": 0.890275, "latency_ms": 19.519}
{"timestamp": "2026-12-18T16:07:46.752824+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.218089, "flag": 0}, "confidence": 0.781911, "latency_ms": 21.261}
{"timestamp": "2026-12-18T16:07:46.779824+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 66.2303, "confidence": 0.930926, "latency_ms": 20.388}
{"timestamp": "2026-12-18T16:07:46.807824+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.316526, "flag": 0}, "confidence": 0.683474, "latency_ms": 20.695}
{"timestamp": "2026-12-18T16:07:46.835824+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 68.3771, "confidence": 0.93295, "latency_ms": 20.03}
{"timestamp": "2026-12-18T16:07:46.863824+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.493618, "flag": 0}, "confidence": 0.506382, "latency_ms": 21.315}
{"timestamp": "2026-12-18T16:07:46.890889+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 44.7382, "confidence": 0.901028, "latency_ms": 20.379}
{"timestamp": "2026-12-18T16:07:46.918889+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.580243, "flag": 0}, "confidence": 0.580243, "latency_ms": 20.958}
{"timestamp": "2026-12-18T16:07:46.945889+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 65.7554, "confidence": 0.930462, "latency_ms": 20.215}
{"timestamp": "2026-12-18T16:07:46.974889+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.340457, "flag": 0}, "confidence": 0.659543, "latency_ms": 21.64}
{"timestamp": "2026-12-18T16:07:47.003889+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 62.004, "confidence": 0.926564, "latency_ms": 20.933}
{"timestamp": "2026-12-18T16:07:47.031932+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.62134, "flag": 1}, "confidence": 0.62134, "latency_ms": 20.708}
```

---

## 4. Drift Detection (`mlops/drift.py`)

Command:
```text
PYTHONPATH=. python mlops/drift.py
```

Verbatim output:
```text
=== Unshifted Drift (train.csv vs test.csv) ===
  items            | bins= 6 | KS=0.0080 (p=0.9996) | PSI=0.0007 | no drift
  order_value_inr  | bins=10 | KS=0.0133 (p=0.8861) | PSI=0.0017 | no drift
  distance_km      | bins=10 | KS=0.0142 (p=0.8471) | PSI=0.0031 | no drift
  prep_time_min    | bins=10 | KS=0.0144 (p=0.8324) | PSI=0.0030 | no drift
  rider_load       | bins= 5 | KS=0.0048 (p=1.0000) | PSI=0.0009 | no drift
  promo_used       | bins= 1 | KS=0.0080 (p=0.9996) | PSI=0.0000 | no drift
  weather          | bins= 4 | categorical PSI=0.0007 | no drift

=== Shifted Drift (distance_km+4, heavy_rain 184->598 by relabelling 414 rows) ===
  items            | bins= 6 | KS=0.0080 (p=9.9962e-01) | PSI=0.0007 | no drift
  order_value_inr  | bins=10 | KS=0.0133 (p=8.8611e-01) | PSI=0.0017 | no drift
  distance_km      | bins=10 | KS=0.6178 (p=3.4091e-321) | PSI=4.8945 | significant drift
  prep_time_min    | bins=10 | KS=0.0144 (p=8.3238e-01) | PSI=0.0030 | no drift
  rider_load       | bins= 5 | KS=0.0048 (p=1.0000e+00) | PSI=0.0009 | no drift
  promo_used       | bins= 1 | KS=0.0080 (p=9.9962e-01) | PSI=0.0000 | no drift
  weather          | bins= 4 | categorical PSI=0.2326 | significant drift
EXIT=0
```

---

## 5. Container Packaging (`Dockerfile`), `docker build`, `docker run`, and `/health` Verification

The container image was built from `Dockerfile` (`python:3.12-slim`, layer-cached `requirements.txt` with the CPU PyTorch wheel index, `data/restaurants.csv` included for `build_features`, and Uvicorn on `0.0.0.0:8000`) and verified live on Docker Desktop (`desktop-linux`). Note: because `chroma_store/` and the Hugging Face cache are gitignored and intentionally absent from the slim container image, `/support/ask` inside the container degrades gracefully by returning `I don't have information about that. Please contact support.` with `refused: true`, while `/health`, `/info`, `/predict/eta`, and `/predict/cancel-risk` serve at full parity.

### 5a. Docker Image Build

Command:
```text
docker build -t zomato-order-intel:v1 .
```

Verbatim key build output:
```text
#0 building with "desktop-linux" instance using docker driver
#5 [ 1/12] FROM docker.io/library/python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
#7 [ 2/12] WORKDIR /app
#8 [ 3/12] COPY requirements.txt .
#9 [ 4/12] RUN pip install --no-cache-dir -r requirements.txt
#9 1.125 Looking in indexes: https://pypi.org/simple, https://download.pytorch.org/whl/cpu
#9 167.9 Successfully installed ... fastapi-0.168.3 ... scikit-learn-1.10.0 ... shap-0.54.1 ... torch-2.16.0+cpu ... transformers-5.27.1 ... uvicorn-0.58.0 ... xgboost-3.4.1 ...
#10 [ 5/12] COPY src/ ./src/
#11 [ 6/12] COPY app/ ./app/
#12 [ 7/12] COPY guardrails/ ./guardrails/
#13 [ 8/12] COPY mlops/ ./mlops/
#14 [ 9/12] COPY prompts/ ./prompts/
#15 [10/12] COPY models/ ./models/
#16 [11/12] COPY data/restaurants.csv ./data/restaurants.csv
#17 [12/12] COPY data/help_center.json ./data/help_center.json
#18 naming to docker.io/library/zomato-order-intel:v1 done
```

Image inspection (`docker images zomato-order-intel:v1`):
```text
IMAGE                   ID             DISK USAGE   CONTENT SIZE   EXTRA
zomato-order-intel:v1   78b134efb5ef       3.32GB          848MB
```

### 5b. Container Run and Live `/health` + Prediction Checks

Commands:
```text
docker run -d --rm -p 8000:8000 --name zomato-api-check zomato-order-intel:v1
curl -s http://127.0.0.1:8000/health
```

Verbatim responses and container logs:
```text
GET /health -> {"status":"ok"}
POST /predict/eta -> {"eta_minutes":59.95618561296701,"model_version":"eta-lasso-v1.0"}
POST /predict/cancel-risk -> {"cancel_probability":0.24754613637924194,"flag":0,"threshold":0.61,"model_version":"cancel-xgb-v1.0"}

--- docker logs zomato-api-check ---
INFO:     Started server process [1]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     172.17.0.1:53132 - "GET /health HTTP/1.1" 200 OK
INFO:     172.17.0.1:53132 - "POST /predict/eta HTTP/1.1" 200 OK
INFO:     172.17.0.1:53132 - "POST /predict/cancel-risk HTTP/1.1" 200 OK
```
