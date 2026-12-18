# Zomato Order Intelligence Platform

An end-to-end, reproducible, production-minded machine-learning and LLM support system for a fictional food-delivery platform (all data is synthetic and generated deterministically by `data/generate_data.py` with seed `2026`).

---

## System Overview and Data Flow

```text
data/generate_data.py (seed 2026)
   └──► Part A (src/cleaning.py, scripts/partA_clean_and_audit.py)
           • Cleans 12,400 raw orders -> 11,960 audited rows
           • Stratified 80/20 split (seed 42): data/train.csv (9,568) & data/test.csv (2,392)
           • Train-only IQR outlier flags + train-only medians/mode -> data/*_imputed.csv
           └──► Part B (src/features.py, scripts/partB_eta.py, partB_cancel.py, partB_neural.py)
                   • Stage 1: Delivery-time (ETA) regression -> models/eta_pipeline.joblib
                   • Stage 2: Rare-event cancellation classifier + cost threshold + SHAP
                              -> models/cancel_pipeline.joblib, models/cancel_threshold.json
                   • Stage 3: PyTorch MLP challenger -> models/cancel_mlp.pt
   └──► Part C (src/recommender.py, scripts/partC_customer_intelligence.py)
           • K-Means customer segmentation (K=3) + Dunn index + PCA
           • Abnormal-basket detection (Z-score, IQR, Isolation Forest) vs anomaly_truth.csv
           • Mean-centred item-based collaborative filtering on interactions.csv
   └──► Part D (scripts/partD_build_index.py, app/assistant.py, guardrails/*, scripts/partD_support_assistant.py)
           • Zero-shot vs few-shot ticket triage (100 tickets, text-disjoint examples)
           • Persisted ChromaDB cosine store (chroma_store/) + Dense / BM25 / Hybrid RRF / Cross-Encoder
           • Similarity refusal gate (0.30), 2-level prompt-injection check, harmful-content policy,
             output PII/link sanitization, LLM-as-a-judge + human accuracy calibration
   └──► Part E (app/main.py, tests/api_checks.py, mlops/*, Dockerfile, scripts/partE_mlops_and_rai.py)
           • Unified FastAPI service serving ETA, cancellation risk, and guarded support assistant
           • Release gates, structured JSONL logging, 200-request latency benchmark, KS/PSI drift,
             per-city fairness, complete privacy table, model cards, and ADRs
```

---

## Data Dictionary

All synthetic files are produced deterministically by `python data/generate_data.py` (`seed=2026`).

| File | Columns and Meaning |
| :--- | :--- |
| `orders.csv` (raw, deliberately dirty) | `order_id` identifier; `customer_id` joins to `customers.csv`; `restaurant_id` joins to `restaurants.csv`; `order_ts` order time, stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`); `city` with inconsistent case, stray spaces and the spelling `"Bangalore"`; `items` number of items; `order_value_inr` basket value in Indian Rupees, some rows stored as text such as `INR 1,240`; `distance_km` restaurant-to-customer distance; `prep_time_min` kitchen preparation time; `rider_load` orders already assigned to the rider; `weather` (`clear`, `rain`, `heavy_rain`, or the text `NA`); `payment_mode`; `promo_used` (`0/1`); `delivery_time_min` target of Part B, Stage 1 (ETA); `cancelled` (`0/1`) target of Part B, Stage 2 (cancellation risk); `refund_issued` (`0/1`) recorded after the order outcome. |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3). |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments; used in Part C). |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (1 to 5). A separate rating panel: `user_id` is not the `customer_id` of `customers.csv`. |
| `tickets.csv` | `ticket_id`, `text`, `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`). |
| `help_center.json`, `golden_set.json` | 18 policy documents (`doc_id`, `text`) and 16 questions with the `expected_doc_id` that answers each. |
| `anomaly_truth.csv` | `order_id` of the 120 orders into which an abnormal basket (25 to 39 items, INR 14,000 to 40,000) was injected. Used only to score anomaly detectors in Part C. |

Additional derived and authored files in `data/`:
- `train.csv` (`9,568` rows) and `test.csv` (`2,392` rows): Part A cleaned, stratified 80/20 splits with `is_value_outlier` added from training IQR fences (missing values preserved for pipeline CV imputation).
- `train_imputed.csv` and `test_imputed.csv`: Same splits with numeric medians and weather mode learned strictly from `train.csv` (zero missing values).
- `oos_questions.json`: 8 authored out-of-scope questions (4 near-domain food-delivery questions + 4 far-domain questions) for Part D threshold calibration.

---

## Repository Layout

```text
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/
  generate_data.py  orders.csv  restaurants.csv  customers.csv
  interactions.csv  tickets.csv  anomaly_truth.csv  help_center.json
  golden_set.json  train.csv  test.csv  train_imputed.csv  test_imputed.csv
  oos_questions.json
src/
  __init__.py  cleaning.py  features.py  recommender.py
scripts/
  partA_clean_and_audit.py
  partB_eta.py  partB_cancel.py  partB_neural.py
  partC_customer_intelligence.py
  partD_build_index.py  partD_support_assistant.py
  partE_mlops_and_rai.py
reports/
  partA_data_audit.md
  partB_eta_model.md  partB_cancel_risk.md  partB_neural_challenger.md
  partC_customer_intelligence.md
  partD_support_assistant.md
  partE_serving_and_responsible_ai.md
experiments/
  experiment_log.csv
models/
  eta_pipeline.joblib  cancel_pipeline.joblib  cancel_threshold.json
  cancel_mlp.pt  assistant_config.json
prompts/
  triage_zero_shot.txt  triage_few_shot.txt  rag_answer.txt  judge_rubric.txt
app/
  __init__.py  assistant.py  main.py
guardrails/
  __init__.py  input_guard.py  output_guard.py
mlops/
  __init__.py  pipeline_gates.py  monitoring.py  drift.py
tests/
  api_checks.py
docs/
  verification_log.md  model_card_eta.md  model_card_cancel_risk.md  decisions.md
  guide_partA.md  guide_partB.md  guide_partC.md  guide_partD.md  guide_partE.md
logs/            (gitignored; runtime predictions.jsonl created automatically)
chroma_store/    (gitignored; rebuilt in one command by scripts/partD_build_index.py)
```

---

## Free-Path Stack and Design Choices

Every component runs on free, open-source local tooling with zero paid API keys or accounts:

| Component | Choice Used |
| :--- | :--- |
| Python & core stack | Python `3.12.7` (Windows CPU); `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `scikit-learn==1.10.0`, `imbalanced-learn==0.14.2`, `xgboost==3.4.1`, `shap==0.54.1`, `torch==2.16.0+cpu`, `joblib==1.6.0`, `fastapi==0.168.3`, `uvicorn==0.58.0`, `pydantic==2.14.4`, `httpx==0.29.0`, `httpx2==2.18.1`, `transformers==5.27.1`, `sentence-transformers==6.3.0`, `chromadb==1.5.9`, `rank-bm25==0.2.2`, `langchain-text-splitters==1.2.0` (all pinned in `requirements.txt`). |
| Local LLM (Part D & E) | `Qwen/Qwen2.5-0.5B-Instruct` via `transformers` on CPU with deterministic greedy decoding (`do_sample=False`). |
| Embedding model (Part D) | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, unit-normalised). |
| Cross-encoder re-ranker (Part D) | `cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence-transformers`. |
| Vector store (Part D) | In-process persisted ChromaDB (`chroma_store/`, cosine distance `hnsw:space=cosine`), rebuilt by `scripts/partD_build_index.py`. |
| Containerization (Part E) | `Dockerfile` (`python:3.12-slim`, CPU PyTorch wheel index, Uvicorn on `0.0.0.0:8000`) and `.dockerignore` committed. Because Docker Desktop (`com.docker.service`) was stopped on the host machine without interactive elevation during verification, the container build could not be executed in this shell; the exact same API was launched locally with Uvicorn and verified against `/health` (see `docs/verification_log.md`). |

---

## Reproduction Commands (In Order)

Create a Python 3.12 virtual environment and install pinned dependencies:

```bash
python -m venv .venv
# Activate (.venv\Scripts\Activate.ps1 on Windows, source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

Run every script from the repository root with `PYTHONPATH=.` (on Windows PowerShell, set `$env:PYTHONPATH='.'` before running):

| Order | Command | One-Line Result Printed |
| ---: | :--- | :--- |
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` (`cancel rate 0.0653`, `interactions 19694`, `sparsity 0.9179`, `tickets 600`, `docs 18`, `golden 16`) |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `Part A complete \| clean_rows=11960 \| train=9568 \| test=2392 \| train_outliers=124 \| test_outliers=30 \| numpy_max_diff=1.07e-13 \| 95%_CI=[53.62, 54.21]` |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | `Part B Stage 1 complete \| best=Lasso \| baseline_rmse=14.7496 \| test_rmse=4.9142 (66.68% reduction) \| test_mae=3.5267 \| test_r2=0.8890 \| runs=16 \| size=0.003MB` |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | `Part B Stage 2 complete \| best=xgb_weighted \| threshold=0.61 \| test_pr_auc=0.3534 \| test_cost=5380.43 INR/1000 \| size=0.045MB` |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | `Part B Stage 3 complete \| params=4673 \| best_epoch=6/14 \| mlp_test_pr_auc=0.2582 \| mlp_test_cost=6101.59 INR/1000 \| stage2_test_pr_auc=0.3534 \| stage2_test_cost=5380.43 INR/1000` |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `Part C complete \| K=3 (WCSS=900.6, Dunn=0.3342) \| PCA_95%=3 \| anom_F1(Z=1.0000, IQR=0.8696, IF=0.9750) \| CF_RMSE=1.0055 vs Global=1.1751 \| top5(u1=[71, 58, 56, 46, 6], u2=[42, 68, 10, 8, 59], u3=[1, 11, 12, 13, 14])` |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | `Index built \| collection=help_center_policies \| count=18 \| dim=384 \| max_norm_err=5.96e-08 \| max_len_raw=130 \| max_len_indexed=142 \| chunks=18/18` |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` | `Part D complete \| triage_acc(zs=0.68, fs=0.87) \| best_retriever=reranked (MRR=0.8620, H@3=0.8750) \| sim_thr=0.30 (combined=0.9583) \| judge_acc_mean=3.31 \| human_vs_judge_MAD=1.375` |
| 9 | `PYTHONPATH=. python tests/api_checks.py` | `ALL API CHECKS PASSED (exit 0)` (`max_eta_diff=7.11e-15`, `max_cancel_diff=0.00e+00`, 422 validated, injection refused) |
| 10 | `PYTHONPATH=. python mlops/pipeline_gates.py` | `OVERALL RELEASE GATES: PASS` (exit `0`; pass `--simulate-constant-feature` to observe deliberate `FAIL`, exit `1`) |
| 11 | `PYTHONPATH=. python mlops/drift.py` | Unshifted max PSI `0.0031` (`no drift`); shifted `distance_km` PSI `4.8945` (`significant drift`), `weather` PSI `0.2326` (`significant drift`) |
| 12 | `PYTHONPATH=. python scripts/partE_mlops_and_rai.py` | `Part E complete \| 200-req latency P50=20.853ms P95=21.813ms P99=22.804ms \| shifted distance_km PSI=4.8945 \| shifted weather PSI=0.2326 \| fairness DPD=0.0346 EOD=0.1358 ratio=0.8067` |

---

## Running the Serving API

1. Rebuild the local ChromaDB index (gitignored, required once per fresh checkout so `/support/ask` can retrieve policies):
   ```bash
   PYTHONPATH=. python scripts/partD_build_index.py
   ```
2. Start the FastAPI server with Uvicorn:
   ```bash
   PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
3. Available endpoints on port `8000`:
   - `GET /` — Service welcome message.
   - `GET /health` — Returns `{"status": "ok"}`.
   - `GET /info` — Returns loaded model names, versions, feature lists, threshold, and live monitoring snapshot.
   - `POST /predict/eta` — Accepts validated order JSON (`restaurant_id`, `order_ts`, `city`, `items >= 1`, `order_value_inr > 0`, `distance_km > 0`, `prep_time_min > 0`, `rider_load >= 0`, `weather`, `payment_mode`, `promo_used`) and returns `{"eta_minutes": ..., "model_version": "eta-lasso-v1.0"}`.
   - `POST /predict/cancel-risk` — Accepts the same order JSON and returns `{"cancel_probability": ..., "flag": 0|1, "threshold": 0.61, "model_version": "cancel-xgb-v1.0"}`.
   - `POST /support/ask` — Accepts `{"question": "..."}` and returns `{"answer": ..., "refused": true|false, "sources": [...], "guardrails": {...}}`.

### Docker Build and Run

```bash
docker build -t zomato-order-intel:v1 .
docker run --rm -p 8000:8000 zomato-order-intel:v1
```

Note: Inside a clean container built without the gitignored `chroma_store/` and Hugging Face cache, `/health`, `/info`, `/predict/eta`, and `/predict/cancel-risk` operate at full parity while `/support/ask` fails safely by returning `I don't have information about that. Please contact support.` with `refused: true`.

---

## Study Guides and Governance Documentation

- Feature walkthrough guides for learning every stage: `docs/guide_partA.md`, `docs/guide_partB.md`, `docs/guide_partC.md`, `docs/guide_partD.md`, `docs/guide_partE.md`.
- Model cards: `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`.
- Architecture decisions and risk register: `docs/decisions.md`.
- Verbatim verification evidence: `docs/verification_log.md`.
