# Part E — Serving, MLOps, Monitoring, Drift, and Responsible AI

## 1. Serving API and Training-Serving Parity (`app/main.py`)

- **Service endpoints:** `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask`.
- **Zero training-serving skew:** Both `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib` embed `FunctionTransformer(build_features, kw_args={"freq_counts": ...})` as step 0, loaded once at FastAPI lifespan startup. Verified in `tests/api_checks.py` (`with TestClient(app) as client:`) that API predictions match offline pipelines within `< 1e-9` across five complete rows of `data/test.csv`, invalid payloads (`items=0`) return HTTP `422`, and prompt-injection requests to `/support/ask` are refused.

## 2. Release Gates (`mlops/pipeline_gates.py`)

Three automated release gates (`data_quality_gate`, `model_gate`, `output_gate`) validate data integrity, model lift, and output contracts, exiting with status `0` on pass and non-zero (`1`) on any failure. Full passing and deliberately failing outputs are recorded verbatim in `docs/verification_log.md`.

- **Why the 5% minority-class threshold is configurable:** In rare-event domains such as fraud or order cancellation (where true prevalence can legitimately be 0.5%–3%), the minority-share floor must be configurable and relaxed so genuine rare-event datasets are not falsely rejected while still catching catastrophic label collapse to 0%.

## 3. Structured Logging and 200-Request Latency Benchmark (`mlops/monitoring.py`)

Every prediction appends one JSON line to `logs/predictions.jsonl` (gitignored) containing strictly `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms` — never raw request bodies, customer/order IDs, PII, or secrets. `mlops/monitoring.py` maintains all three observability types: counters (`total_predictions`, `total_errors`), a rolling gauge (`recent_cancel_flag_rate` over the last 100 cancel-risk calls), and a latency distribution.

| Metric (200 Simulated Requests: 100 ETA + 100 Cancel-Risk) | Value |
| :--- | ---: |
| Total predictions logged | 200 |
| Total errors | 0 |
| Rolling cancel-risk flag gauge (last 100) | 0.1900 |
| Mean latency (ms) | 20.791 |
| **P50 latency (ms)** | **20.853** |
| **P95 latency (ms)** | **21.813** |
| **P99 latency (ms)** | **22.804** |

**Why P99 matters more than the average:** At food-delivery scale handling thousands of orders per hour, a low average latency hides tail spikes that stall checkout or trigger upstream timeouts for dozens of customers every hour, so SLAs must protect the 99th percentile.

## 4. Drift Detection (`mlops/drift.py`)

Reference distribution: `data/train.csv` (`9,568` rows). Numeric PSI uses 10 reference quantile bins with duplicate edges dropped (actual bin count reported; `1e-4` added to empty bins; binary `promo_used` collapses to 1 bin with PSI = `0.0` by definition). Weather PSI covers all four explicit categories (`clear`, `rain`, `heavy_rain`, `missing`).

### 4a. Unshifted Comparison (`data/train.csv` vs. `data/test.csv`)

| Feature | Model Feature? | Bins Used | KS Statistic | KS p-value | PSI | Drift Status |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| `items` | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| `order_value_inr` | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| `distance_km` | yes | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| `prep_time_min` | yes | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| `rider_load` | yes | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| `promo_used` | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| `weather` (4 categories incl. `missing`) | yes | 4 | — | — | 0.0007 | no drift |

### 4b. Shifted Comparison (`distance_km + 4.0`; `heavy_rain` relabelled from `184` to `598` / `2392` = 25.0%, seed 42)

| Feature | Model Feature? | Bins Used | KS Statistic | KS p-value | PSI | Drift Status |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| `items` | yes | 6 | 0.0080 | 9.9962e-01 | 0.0007 | no drift |
| `order_value_inr` | yes | 10 | 0.0133 | 8.8611e-01 | 0.0017 | no drift |
| `distance_km` | yes | 10 | 0.6178 | 3.4091e-321 | 4.8945 | significant drift |
| `prep_time_min` | yes | 10 | 0.0144 | 8.3238e-01 | 0.0030 | no drift |
| `rider_load` | yes | 5 | 0.0048 | 1.0000e+00 | 0.0009 | no drift |
| `promo_used` | yes | 1 | 0.0080 | 9.9962e-01 | 0.0000 | no drift |
| `weather` (4 categories incl. `missing`) | yes | 4 | — | — | 0.2326 | significant drift |

**Retraining rule:** Whenever any core predictive feature (`distance_km`, `prep_time_min`, `rider_load`, or `weather`) crosses `PSI > 0.20` (significant drift) for two consecutive daily windows — or when `0.10 <= PSI <= 0.20` coincides with a >= 10% degradation in live ETA RMSE or cancellation PR-AUC — the team triggers an automated retraining pipeline on the latest rolling 90-day window. Candidate models must pass all three release gates (`mlops/pipeline_gates.py`) and a 48-hour shadow evaluation before replacing the active production artifact.

## 5. Responsible AI

### 5a. Fairness Audit Across Cities (Cancel-Risk Threshold = `0.61`, Test Set)

| City | Test Orders | Actual Positives | Selection Rate | TPR (Recall) | FPR | Precision |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 518 | 33 | 0.1641 | 0.4848 | 0.1423 | 0.1882 |
| Delhi | 450 | 25 | 0.1444 | 0.5600 | 0.1200 | 0.2154 |
| Hyderabad | 426 | 29 | 0.1596 | 0.5862 | 0.1285 | 0.2500 |
| Mumbai | 525 | 29 | 0.1790 | 0.6207 | 0.1532 | 0.1915 |
| Pune | 473 | 41 | 0.1543 | 0.5366 | 0.1181 | 0.3014 |

- **Demographic Parity Difference (DPD):** `0.0346`
- **Equal Opportunity Difference (EOD):** `0.1358`
- **Selection Ratio (`min / max` selection rate):** **`0.8067`** (NOT FLAGGED (>= 0.80))

**Honest interpretation, mitigation, and trade-off:** Each city has only ~25–40 actual test cancellations, so sampling noise alone causes multi-point swings in TPR and precision across cities; even with identical underlying cancellation physics, minor differences in test-set weather or COD share shift city selection rates. If a persistent disparity emerged in production, we could mitigate it via post-processing city-calibrated probability thresholds (equalizing TPR or selection rates across cities), trading off a slight increase in aggregate false-positive confirmation calls (higher INR/1,000 cost) and slightly different probability cutoffs per city.

### 5b. Privacy Classification Across Every Generated File

| File | Column / Key | Privacy Classification | Rationale |
| :--- | :--- | :--- | :--- |
| `orders.csv` | `order_id` | Direct identifier | Unique transaction key directly linkable to a specific order receipt. |
| `orders.csv` | `customer_id` | Direct identifier | Account-level user ID directly identifying an individual customer. |
| `orders.csv` | `restaurant_id` | Quasi-identifier | Merchant key that combined with timestamp and city narrows down specific users. |
| `orders.csv` | `order_ts` | Quasi-identifier | Exact minute-level timestamp enabling linkage with payment or location logs. |
| `orders.csv` | `city` | Quasi-identifier | Coarse geographic location that narrows re-identification when combined with other fields. |
| `orders.csv` | `items` | Non-identifying | Aggregate basket item count with no personal attribution. |
| `orders.csv` | `order_value_inr` | Quasi-identifier | Exact rupee amount can match bank/UPI statements when paired with order_ts. |
| `orders.csv` | `distance_km` | Quasi-identifier | Route distance from a known restaurant narrows a customer's residence ring. |
| `orders.csv` | `prep_time_min` | Non-identifying | Kitchen preparation duration reflecting merchant operations. |
| `orders.csv` | `rider_load` | Non-identifying | Fleet dispatch load count independent of customer identity. |
| `orders.csv` | `weather` | Non-identifying | Public ambient weather category. |
| `orders.csv` | `payment_mode` | Non-identifying | Broad payment channel (UPI/card/COD/wallet) without account credentials. |
| `orders.csv` | `promo_used` | Non-identifying | Binary coupon usage indicator. |
| `orders.csv` | `delivery_time_min` | Non-identifying | Operational delivery duration outcome. |
| `orders.csv` | `cancelled` | Non-identifying | Binary order completion outcome. |
| `orders.csv` | `refund_issued` | Non-identifying | Binary post-order refund indicator without payment details. |
| `restaurants.csv` | `restaurant_id` | Direct identifier | Unique merchant partner identifier. |
| `restaurants.csv` | `cuisine` | Non-identifying | Public menu category. |
| `restaurants.csv` | `rating` | Non-identifying | Public aggregate restaurant score. |
| `restaurants.csv` | `avg_prep_min` | Non-identifying | Aggregate merchant operational statistic. |
| `restaurants.csv` | `price_tier` | Non-identifying | Coarse 1-to-3 public price bracket. |
| `customers.csv` | `customer_id` | Direct identifier | Unique customer account identifier. |
| `customers.csv` | `city` | Quasi-identifier | Customer home city. |
| `customers.csv` | `monthly_orders` | Quasi-identifier | Behavioural cadence that helps fingerprint heavy users when combined with city/AOV. |
| `customers.csv` | `avg_order_value_inr` | Quasi-identifier | Continuous spend average that can assist singling out extreme spenders. |
| `customers.csv` | `promo_share` | Quasi-identifier | Behavioural ratio contributing to a customer's uniqueness profile. |
| `customers.csv` | `late_night_share` | Quasi-identifier | Temporal lifestyle pattern that narrows identity alongside city and spend. |
| `interactions.csv` | `user_id` | Direct identifier | Panel user identifier linking a single person's rating history. |
| `interactions.csv` | `restaurant_id` | Quasi-identifier | Co-rated restaurant sets can uniquely fingerprint a user across panels. |
| `interactions.csv` | `rating` | Non-identifying | 1-to-5 integer preference score alone. |
| `tickets.csv` | `ticket_id` | Direct identifier | Unique support case identifier. |
| `tickets.csv` | `text` | Quasi-identifier | Free-text customer message that may incidentally contain PII, order details, or unique phrasing. |
| `tickets.csv` | `category` | Non-identifying | Coarse 6-class support routing label. |
| `anomaly_truth.csv` | `order_id` | Direct identifier | Direct foreign key linking to flagged order transactions. |
| `help_center.json` | `doc_id` | Non-identifying | Public policy document code (e.g., ZPOL-RF-01). |
| `help_center.json` | `text` | Non-identifying | Public platform help-centre policy text. |
| `golden_set.json` | `question` | Non-identifying | Synthetic benchmark policy question with no customer PII. |
| `golden_set.json` | `expected_doc_id` | Non-identifying | Reference policy document code for retrieval evaluation. |

- **Prediction logging decision:** Store **no direct or quasi-identifiers at all** in `logs/predictions.jsonl` (only UTC timestamp, model version, endpoint, prediction, confidence, and latency_ms), because latency monitoring, flag-rate gauges, and model health tracking do not require customer or order IDs and omitting them removes prediction logs from re-identification and data-erasure risk.
- **Pseudonymisation:** Replacing direct identifiers with a reversible token or keyed hash so individual records remain linkable only by parties holding the separate secret key.
- **Anonymisation:** Irreversibly removing, aggregating, or generalizing identifying attributes so an individual can no longer be re-identified even when combined with external datasets.

### 5c. Human Oversight Policy (Three Cancel-Risk Bands)

Bands are derived directly from the Part B Stage 2 cost sweep (`threshold = 0.61`, high-risk escalation cut = `0.76`), evaluated on `data/test.csv` (`2,392` orders) and scaled to expected volume per 1,000 orders.

| Risk Band | Action | Expected Orders / 1,000 | Observed Cancel Rate | Cost Implication |
| :--- | :--- | ---: | ---: | :--- |
| Low Risk (`p < 0.61`) | No action (normal automated dispatch) | 839.0 | 0.0349 | INR 3511.71 / 1,000 orders from unflagged cancellations (INR 120 FN each) |
| Moderate Risk (`0.61 <= p < 0.76`) | Automated proactive confirmation SMS / in-app prompt | 98.2 | 0.1404 | INR 1266.72 / 1,000 orders in confirmation outreach on completed orders (INR 15 FP each) |
| High Risk (`p >= 0.76`) | Human support confirmation call before rider dispatch | 62.7 | 0.3600 | INR 602.01 / 1,000 orders in FP outreach while intercepting ~22.6 cancellations / 1,000 orders |

### 5d. Governance Documentation
- Model cards: `docs/model_card_eta.md` and `docs/model_card_cancel_risk.md`.
- Architecture decision records and risk register: `docs/decisions.md`.
- End-to-end verification log (API checks, release gates, latency benchmark, sample logs, Docker build & `/health`): `docs/verification_log.md`.
