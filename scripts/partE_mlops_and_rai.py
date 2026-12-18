"""Part E runnable script: monitoring benchmark (200 requests), drift, fairness, and Responsible AI docs.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_mlops_and_rai.py

Outputs:
    reports/partE_serving_and_responsible_ai.md
    docs/model_card_eta.md
    docs/model_card_cancel_risk.md
    docs/decisions.md
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from app.main import CANCEL_MODEL_VERSION, ETA_MODEL_VERSION, app
from mlops.drift import evaluate_drift, make_shifted_test
from mlops.monitoring import DEFAULT_LOG_PATH, monitor
from mlops.pipeline_gates import run_all_gates
from src.features import DISTANCE_BAND_CUTS, SERVING_RAW_FEATURES

SEED = 42


def run_200_request_benchmark(test_df: pd.DataFrame) -> Dict[str, Any]:
    """Send 200 simulated requests (100 ETA + 100 cancel-risk) through TestClient."""
    complete = test_df.dropna(subset=SERVING_RAW_FEATURES).reset_index(drop=True)
    sample_100 = complete.sample(100, random_state=SEED).reset_index(drop=True)

    # Start a clean prediction log file for the 200-request benchmark
    if DEFAULT_LOG_PATH.exists():
        DEFAULT_LOG_PATH.unlink()
    monitor.reset()

    with TestClient(app) as client:
        for idx in range(len(sample_100)):
            row = sample_100.loc[idx]
            payload = {
                "restaurant_id": int(row["restaurant_id"]),
                "order_ts": str(row["order_ts"]),
                "city": str(row["city"]),
                "items": int(row["items"]),
                "order_value_inr": float(row["order_value_inr"]),
                "distance_km": float(row["distance_km"]),
                "prep_time_min": float(row["prep_time_min"]),
                "rider_load": float(row["rider_load"]),
                "weather": str(row["weather"]),
                "payment_mode": str(row["payment_mode"]),
                "promo_used": int(row["promo_used"]),
            }
            r1 = client.post("/predict/eta", json=payload)
            assert r1.status_code == 200
            r2 = client.post("/predict/cancel-risk", json=payload)
            assert r2.status_code == 200

    snap = monitor.snapshot()
    log_lines = DEFAULT_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 200, f"Expected 200 JSONL lines, got {len(log_lines)}"
    return {
        "snapshot": snap,
        "sample_20_lines": log_lines[:20],
    }


def compute_fairness_by_city(
    test_df: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Compute per-city fairness metrics and aggregate disparity measures."""
    df = test_df.copy()
    df["y_true"] = df["cancelled"].astype(int)
    df["y_pred"] = (y_prob >= threshold).astype(int)

    rows: List[Dict[str, Any]] = []
    for city, grp in df.groupby("city"):
        y_t = grp["y_true"].to_numpy()
        y_p = grp["y_pred"].to_numpy()
        tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
        n = len(grp)
        positives = int(y_t.sum())
        sel_rate = float(y_p.mean())
        tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rows.append(
            {
                "city": str(city),
                "n_orders": int(n),
                "positives": positives,
                "selection_rate": sel_rate,
                "tpr": tpr,
                "fpr": fpr,
                "precision": prec,
            }
        )

    sel_rates = [r["selection_rate"] for r in rows]
    tprs = [r["tpr"] for r in rows]
    dpd = float(max(sel_rates) - min(sel_rates))
    eod = float(max(tprs) - min(tprs))
    sel_ratio = float(min(sel_rates) / max(sel_rates)) if max(sel_rates) > 0 else 0.0
    flagged_ratio = sel_ratio < 0.80

    return {
        "per_city": rows,
        "dpd": dpd,
        "eod": eod,
        "selection_ratio": sel_ratio,
        "flagged_below_0_80": flagged_ratio,
    }


def build_privacy_table() -> List[Dict[str, str]]:
    """Classify every column of all 6 CSVs and every key of both JSON files."""
    return [
        # orders.csv (16 columns)
        {"file": "orders.csv", "field": "order_id", "cls": "Direct identifier", "reason": "Unique transaction key directly linkable to a specific order receipt."},
        {"file": "orders.csv", "field": "customer_id", "cls": "Direct identifier", "reason": "Account-level user ID directly identifying an individual customer."},
        {"file": "orders.csv", "field": "restaurant_id", "cls": "Quasi-identifier", "reason": "Merchant key that combined with timestamp and city narrows down specific users."},
        {"file": "orders.csv", "field": "order_ts", "cls": "Quasi-identifier", "reason": "Exact minute-level timestamp enabling linkage with payment or location logs."},
        {"file": "orders.csv", "field": "city", "cls": "Quasi-identifier", "reason": "Coarse geographic location that narrows re-identification when combined with other fields."},
        {"file": "orders.csv", "field": "items", "cls": "Non-identifying", "reason": "Aggregate basket item count with no personal attribution."},
        {"file": "orders.csv", "field": "order_value_inr", "cls": "Quasi-identifier", "reason": "Exact rupee amount can match bank/UPI statements when paired with order_ts."},
        {"file": "orders.csv", "field": "distance_km", "cls": "Quasi-identifier", "reason": "Route distance from a known restaurant narrows a customer's residence ring."},
        {"file": "orders.csv", "field": "prep_time_min", "cls": "Non-identifying", "reason": "Kitchen preparation duration reflecting merchant operations."},
        {"file": "orders.csv", "field": "rider_load", "cls": "Non-identifying", "reason": "Fleet dispatch load count independent of customer identity."},
        {"file": "orders.csv", "field": "weather", "cls": "Non-identifying", "reason": "Public ambient weather category."},
        {"file": "orders.csv", "field": "payment_mode", "cls": "Non-identifying", "reason": "Broad payment channel (UPI/card/COD/wallet) without account credentials."},
        {"file": "orders.csv", "field": "promo_used", "cls": "Non-identifying", "reason": "Binary coupon usage indicator."},
        {"file": "orders.csv", "field": "delivery_time_min", "cls": "Non-identifying", "reason": "Operational delivery duration outcome."},
        {"file": "orders.csv", "field": "cancelled", "cls": "Non-identifying", "reason": "Binary order completion outcome."},
        {"file": "orders.csv", "field": "refund_issued", "cls": "Non-identifying", "reason": "Binary post-order refund indicator without payment details."},
        # restaurants.csv (5 columns)
        {"file": "restaurants.csv", "field": "restaurant_id", "cls": "Direct identifier", "reason": "Unique merchant partner identifier."},
        {"file": "restaurants.csv", "field": "cuisine", "cls": "Non-identifying", "reason": "Public menu category."},
        {"file": "restaurants.csv", "field": "rating", "cls": "Non-identifying", "reason": "Public aggregate restaurant score."},
        {"file": "restaurants.csv", "field": "avg_prep_min", "cls": "Non-identifying", "reason": "Aggregate merchant operational statistic."},
        {"file": "restaurants.csv", "field": "price_tier", "cls": "Non-identifying", "reason": "Coarse 1-to-3 public price bracket."},
        # customers.csv (6 columns)
        {"file": "customers.csv", "field": "customer_id", "cls": "Direct identifier", "reason": "Unique customer account identifier."},
        {"file": "customers.csv", "field": "city", "cls": "Quasi-identifier", "reason": "Customer home city."},
        {"file": "customers.csv", "field": "monthly_orders", "cls": "Quasi-identifier", "reason": "Behavioural cadence that helps fingerprint heavy users when combined with city/AOV."},
        {"file": "customers.csv", "field": "avg_order_value_inr", "cls": "Quasi-identifier", "reason": "Continuous spend average that can assist singling out extreme spenders."},
        {"file": "customers.csv", "field": "promo_share", "cls": "Quasi-identifier", "reason": "Behavioural ratio contributing to a customer's uniqueness profile."},
        {"file": "customers.csv", "field": "late_night_share", "cls": "Quasi-identifier", "reason": "Temporal lifestyle pattern that narrows identity alongside city and spend."},
        # interactions.csv (3 columns)
        {"file": "interactions.csv", "field": "user_id", "cls": "Direct identifier", "reason": "Panel user identifier linking a single person's rating history."},
        {"file": "interactions.csv", "field": "restaurant_id", "cls": "Quasi-identifier", "reason": "Co-rated restaurant sets can uniquely fingerprint a user across panels."},
        {"file": "interactions.csv", "field": "rating", "cls": "Non-identifying", "reason": "1-to-5 integer preference score alone."},
        # tickets.csv (3 columns)
        {"file": "tickets.csv", "field": "ticket_id", "cls": "Direct identifier", "reason": "Unique support case identifier."},
        {"file": "tickets.csv", "field": "text", "cls": "Quasi-identifier", "reason": "Free-text customer message that may incidentally contain PII, order details, or unique phrasing."},
        {"file": "tickets.csv", "field": "category", "cls": "Non-identifying", "reason": "Coarse 6-class support routing label."},
        # anomaly_truth.csv (1 column)
        {"file": "anomaly_truth.csv", "field": "order_id", "cls": "Direct identifier", "reason": "Direct foreign key linking to flagged order transactions."},
        # help_center.json (2 keys)
        {"file": "help_center.json", "field": "doc_id", "cls": "Non-identifying", "reason": "Public policy document code (e.g., ZPOL-RF-01)."},
        {"file": "help_center.json", "field": "text", "cls": "Non-identifying", "reason": "Public platform help-centre policy text."},
        # golden_set.json (2 keys)
        {"file": "golden_set.json", "field": "question", "cls": "Non-identifying", "reason": "Synthetic benchmark policy question with no customer PII."},
        {"file": "golden_set.json", "field": "expected_doc_id", "cls": "Non-identifying", "reason": "Reference policy document code for retrieval evaluation."},
    ]


def main() -> None:
    os.makedirs("reports", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")

    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    thr_meta = json.load(open("models/cancel_threshold.json", "r", encoding="utf-8"))
    chosen_thr = float(thr_meta["threshold"])
    high_risk_thr = float(thr_meta["high_risk_threshold"])

    # 1. Release gates (passing & deliberately failing)
    pass_ok, pass_report = run_all_gates(simulate_constant_feature=False)
    fail_ok, fail_report = run_all_gates(simulate_constant_feature=True)
    assert pass_ok is True and fail_ok is False

    # 2. 200-request latency & monitoring benchmark
    bench = run_200_request_benchmark(test_df)
    lat = bench["snapshot"]["latency"]

    # 3. Drift detection (unshifted + shifted)
    shifted_df, shift_meta = make_shifted_test(test_df, seed=SEED)
    drift_unshifted = evaluate_drift(train_df, test_df)
    drift_shifted = evaluate_drift(train_df, shifted_df)

    # Assert drift expectations from Part E acceptance criteria
    assert all(r["psi"] <= 0.20 for r in drift_unshifted["numeric"]), "Unexpected unshifted numeric drift > 0.2"
    assert drift_unshifted["weather"]["psi"] <= 0.20, "Unexpected unshifted weather drift > 0.2"
    dist_shifted_psi = next(r["psi"] for r in drift_shifted["numeric"] if r["feature"] == "distance_km")
    assert dist_shifted_psi > 0.20, f"Expected distance_km significant drift > 0.2, got {dist_shifted_psi}"

    # 4. Fairness per city on test set
    y_cancel_prob = cancel_pipe.predict_proba(test_df)[:, 1]
    fair = compute_fairness_by_city(test_df, y_cancel_prob, threshold=chosen_thr)

    # 5. Three-band human oversight table on test set scaled per 1,000 orders
    y_true_test = test_df["cancelled"].astype(int).to_numpy()
    n_test = len(test_df)
    b_low = y_cancel_prob < chosen_thr
    b_mid = (y_cancel_prob >= chosen_thr) & (y_cancel_prob < high_risk_thr)
    b_high = y_cancel_prob >= high_risk_thr

    oversight_bands = [
        {
            "band": f"Low Risk (`p < {chosen_thr:.2f}`)",
            "action": "No action (normal automated dispatch)",
            "orders_per_1000": float(b_low.sum() / n_test * 1000.0),
            "cancel_rate": float(y_true_test[b_low].mean()) if b_low.any() else 0.0,
            "cost_note": (
                f"INR {float((y_true_test[b_low] == 1).sum() * 120.0 / n_test * 1000.0):.2f} / 1,000 orders "
                "from unflagged cancellations (INR 120 FN each)"
            ),
        },
        {
            "band": f"Moderate Risk (`{chosen_thr:.2f} <= p < {high_risk_thr:.2f}`)",
            "action": "Automated proactive confirmation SMS / in-app prompt",
            "orders_per_1000": float(b_mid.sum() / n_test * 1000.0),
            "cancel_rate": float(y_true_test[b_mid].mean()) if b_mid.any() else 0.0,
            "cost_note": (
                f"INR {float((y_true_test[b_mid] == 0).sum() * 15.0 / n_test * 1000.0):.2f} / 1,000 orders "
                "in confirmation outreach on completed orders (INR 15 FP each)"
            ),
        },
        {
            "band": f"High Risk (`p >= {high_risk_thr:.2f}`)",
            "action": "Human support confirmation call before rider dispatch",
            "orders_per_1000": float(b_high.sum() / n_test * 1000.0),
            "cancel_rate": float(y_true_test[b_high].mean()) if b_high.any() else 0.0,
            "cost_note": (
                f"INR {float((y_true_test[b_high] == 0).sum() * 15.0 / n_test * 1000.0):.2f} / 1,000 orders "
                f"in FP outreach while intercepting ~{float((y_true_test[b_high] == 1).sum() / n_test * 1000.0):.1f} cancellations / 1,000 orders"
            ),
        },
    ]

    # 6. Compute ETA & Cancel segment metrics for Model Cards
    eta_preds = eta_pipe.predict(test_df)
    y_eta_test = test_df["delivery_time_min"].astype(float)
    eta_rmse = float(root_mean_squared_error(y_eta_test, eta_preds))
    eta_mae = float(mean_absolute_error(y_eta_test, eta_preds))
    eta_r2 = float(r2_score(y_eta_test, eta_preds))
    eta_baseline_rmse = float(
        root_mean_squared_error(y_eta_test, np.full(n_test, float(train_df["delivery_time_min"].mean())))
    )
    cancel_pr_auc = float(average_precision_score(y_true_test, y_cancel_prob))

    low_cut, high_cut = DISTANCE_BAND_CUTS
    eta_band_metrics = []
    for lbl, mask in [
        ("short (<= 3.0 km)", test_df["distance_km"].notna() & (test_df["distance_km"] <= low_cut)),
        ("medium (3.0 - 6.0 km)", test_df["distance_km"].notna() & (test_df["distance_km"] > low_cut) & (test_df["distance_km"] <= high_cut)),
        ("long (> 6.0 km)", test_df["distance_km"].notna() & (test_df["distance_km"] > high_cut)),
        ("distance missing", test_df["distance_km"].isna()),
    ]:
        eta_band_metrics.append(
            (lbl, int(mask.sum()), float(root_mean_squared_error(y_eta_test[mask], eta_preds[mask])))
        )

    # ==================================================================
    # Write reports/partE_serving_and_responsible_ai.md
    # ==================================================================
    lines: List[str] = []
    lines.append("# Part E — Serving, MLOps, Monitoring, Drift, and Responsible AI\n")

    lines.append("## 1. Serving API and Training-Serving Parity (`app/main.py`)\n")
    lines.append(
        "- **Service endpoints:** `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask`.\n"
        "- **Zero training-serving skew:** Both `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib` embed `FunctionTransformer(build_features, kw_args={\"freq_counts\": ...})` as step 0, loaded once at FastAPI lifespan startup. Verified in `tests/api_checks.py` (`with TestClient(app) as client:`) that API predictions match offline pipelines within `< 1e-9` across five complete rows of `data/test.csv`, invalid payloads (`items=0`) return HTTP `422`, and prompt-injection requests to `/support/ask` are refused.\n"
    )

    lines.append("## 2. Release Gates (`mlops/pipeline_gates.py`)\n")
    lines.append(
        "Three automated release gates (`data_quality_gate`, `model_gate`, `output_gate`) validate data integrity, model lift, and output contracts, exiting with status `0` on pass and non-zero (`1`) on any failure. Full passing and deliberately failing outputs are recorded verbatim in `docs/verification_log.md`.\n"
    )
    lines.append(
        "- **Why the 5% minority-class threshold is configurable:** In rare-event domains such as fraud or order cancellation (where true prevalence can legitimately be 0.5%–3%), the minority-share floor must be configurable and relaxed so genuine rare-event datasets are not falsely rejected while still catching catastrophic label collapse to 0%.\n"
    )

    lines.append("## 3. Structured Logging and 200-Request Latency Benchmark (`mlops/monitoring.py`)\n")
    lines.append(
        "Every prediction appends one JSON line to `logs/predictions.jsonl` (gitignored) containing strictly `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms` — never raw request bodies, customer/order IDs, PII, or secrets. "
        "`mlops/monitoring.py` maintains all three observability types: counters (`total_predictions`, `total_errors`), a rolling gauge (`recent_cancel_flag_rate` over the last 100 cancel-risk calls), and a latency distribution.\n"
    )
    lines.append("| Metric (200 Simulated Requests: 100 ETA + 100 Cancel-Risk) | Value |")
    lines.append("| :--- | ---: |")
    lines.append(f"| Total predictions logged | {bench['snapshot']['total_predictions']} |")
    lines.append(f"| Total errors | {bench['snapshot']['total_errors']} |")
    lines.append(f"| Rolling cancel-risk flag gauge (last 100) | {bench['snapshot']['recent_cancel_flag_rate_last_100']:.4f} |")
    lines.append(f"| Mean latency (ms) | {lat['mean_ms']:.3f} |")
    lines.append(f"| **P50 latency (ms)** | **{lat['p50_ms']:.3f}** |")
    lines.append(f"| **P95 latency (ms)** | **{lat['p95_ms']:.3f}** |")
    lines.append(f"| **P99 latency (ms)** | **{lat['p99_ms']:.3f}** |")
    lines.append("")
    lines.append(
        "**Why P99 matters more than the average:** At food-delivery scale handling thousands of orders per hour, a low average latency hides tail spikes that stall checkout or trigger upstream timeouts for dozens of customers every hour, so SLAs must protect the 99th percentile.\n"
    )

    lines.append("## 4. Drift Detection (`mlops/drift.py`)\n")
    lines.append(
        "Reference distribution: `data/train.csv` (`9,568` rows). Numeric PSI uses 10 reference quantile bins with duplicate edges dropped (actual bin count reported; `1e-4` added to empty bins; binary `promo_used` collapses to 1 bin with PSI = `0.0` by definition). Weather PSI covers all four explicit categories (`clear`, `rain`, `heavy_rain`, `missing`).\n"
    )

    lines.append("### 4a. Unshifted Comparison (`data/train.csv` vs. `data/test.csv`)\n")
    lines.append("| Feature | Model Feature? | Bins Used | KS Statistic | KS p-value | PSI | Drift Status |")
    lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | :--- |")
    for r in drift_unshifted["numeric"]:
        lines.append(
            f"| `{r['feature']}` | {r['model_feature']} | {r['bins_used']} | {r['ks_stat']:.4f} | {r['ks_pvalue']:.4f} | {r['psi']:.4f} | {r['status']} |"
        )
    wu = drift_unshifted["weather"]
    lines.append(
        f"| `weather` (4 categories incl. `missing`) | yes | {wu['bins_used']} | — | — | {wu['psi']:.4f} | {wu['status']} |"
    )
    lines.append("")

    lines.append(
        f"### 4b. Shifted Comparison (`distance_km + 4.0`; `heavy_rain` relabelled from `{shift_meta['initial_heavy']}` to `{shift_meta['final_heavy']}` / `{shift_meta['total_rows']}` = 25.0%, seed 42)\n"
    )
    lines.append("| Feature | Model Feature? | Bins Used | KS Statistic | KS p-value | PSI | Drift Status |")
    lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | :--- |")
    for r in drift_shifted["numeric"]:
        lines.append(
            f"| `{r['feature']}` | {r['model_feature']} | {r['bins_used']} | {r['ks_stat']:.4f} | {r['ks_pvalue']:.4e} | {r['psi']:.4f} | {r['status']} |"
        )
    ws = drift_shifted["weather"]
    lines.append(
        f"| `weather` (4 categories incl. `missing`) | yes | {ws['bins_used']} | — | — | {ws['psi']:.4f} | {ws['status']} |"
    )
    lines.append("")
    lines.append(
        "**Retraining rule:** Whenever any core predictive feature (`distance_km`, `prep_time_min`, `rider_load`, or `weather`) crosses `PSI > 0.20` (significant drift) for two consecutive daily windows — or when `0.10 <= PSI <= 0.20` coincides with a >= 10% degradation in live ETA RMSE or cancellation PR-AUC — the team triggers an automated retraining pipeline on the latest rolling 90-day window. Candidate models must pass all three release gates (`mlops/pipeline_gates.py`) and a 48-hour shadow evaluation before replacing the active production artifact.\n"
    )

    lines.append("## 5. Responsible AI\n")
    lines.append(f"### 5a. Fairness Audit Across Cities (Cancel-Risk Threshold = `{chosen_thr:.2f}`, Test Set)\n")
    lines.append("| City | Test Orders | Actual Positives | Selection Rate | TPR (Recall) | FPR | Precision |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in fair["per_city"]:
        lines.append(
            f"| {r['city']} | {r['n_orders']:,} | {r['positives']} | {r['selection_rate']:.4f} | "
            f"{r['tpr']:.4f} | {r['fpr']:.4f} | {r['precision']:.4f} |"
        )
    lines.append("")
    lines.append(
        f"- **Demographic Parity Difference (DPD):** `{fair['dpd']:.4f}`\n"
        f"- **Equal Opportunity Difference (EOD):** `{fair['eod']:.4f}`\n"
        f"- **Selection Ratio (`min / max` selection rate):** **`{fair['selection_ratio']:.4f}`** "
        f"({'**FLAGGED (< 0.80)**' if fair['flagged_below_0_80'] else 'NOT FLAGGED (>= 0.80)'})\n"
    )
    lines.append(
        "**Honest interpretation, mitigation, and trade-off:** Each city has only ~25–40 actual test cancellations, so sampling noise alone causes multi-point swings in TPR and precision across cities; even with identical underlying cancellation physics, minor differences in test-set weather or COD share shift city selection rates. "
        "If a persistent disparity emerged in production, we could mitigate it via post-processing city-calibrated probability thresholds (equalizing TPR or selection rates across cities), trading off a slight increase in aggregate false-positive confirmation calls (higher INR/1,000 cost) and slightly different probability cutoffs per city.\n"
    )

    lines.append("### 5b. Privacy Classification Across Every Generated File\n")
    privacy_rows = build_privacy_table()
    lines.append("| File | Column / Key | Privacy Classification | Rationale |")
    lines.append("| :--- | :--- | :--- | :--- |")
    for pr in privacy_rows:
        lines.append(f"| `{pr['file']}` | `{pr['field']}` | {pr['cls']} | {pr['reason']} |")
    lines.append("")
    lines.append(
        "- **Prediction logging decision:** Store **no direct or quasi-identifiers at all** in `logs/predictions.jsonl` (only UTC timestamp, model version, endpoint, prediction, confidence, and latency_ms), because latency monitoring, flag-rate gauges, and model health tracking do not require customer or order IDs and omitting them removes prediction logs from re-identification and data-erasure risk.\n"
        "- **Pseudonymisation:** Replacing direct identifiers with a reversible token or keyed hash so individual records remain linkable only by parties holding the separate secret key.\n"
        "- **Anonymisation:** Irreversibly removing, aggregating, or generalizing identifying attributes so an individual can no longer be re-identified even when combined with external datasets.\n"
    )

    lines.append("### 5c. Human Oversight Policy (Three Cancel-Risk Bands)\n")
    lines.append(
        f"Bands are derived directly from the Part B Stage 2 cost sweep (`threshold = {chosen_thr:.2f}`, high-risk escalation cut = `{high_risk_thr:.2f}`), evaluated on `data/test.csv` (`{n_test:,}` orders) and scaled to expected volume per 1,000 orders.\n"
    )
    lines.append("| Risk Band | Action | Expected Orders / 1,000 | Observed Cancel Rate | Cost Implication |")
    lines.append("| :--- | :--- | ---: | ---: | :--- |")
    for ob in oversight_bands:
        lines.append(
            f"| {ob['band']} | {ob['action']} | {ob['orders_per_1000']:.1f} | {ob['cancel_rate']:.4f} | {ob['cost_note']} |"
        )
    lines.append("")
    lines.append(
        "### 5d. Governance Documentation\n"
        "- Model cards: `docs/model_card_eta.md` and `docs/model_card_cancel_risk.md`.\n"
        "- Architecture decision records and risk register: `docs/decisions.md`.\n"
        "- End-to-end verification log (API checks, release gates, latency benchmark, sample logs, Docker build & `/health`): `docs/verification_log.md`.\n"
    )

    with open("reports/partE_serving_and_responsible_ai.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # ==================================================================
    # Write docs/model_card_eta.md
    # ==================================================================
    mc_eta = f"""# Model Card — Delivery-Time (ETA) Regression Pipeline

## Model Details
- **Model name & version:** `{ETA_MODEL_VERSION}` (`Lasso(alpha=0.012915)` inside scikit-learn `Pipeline`)
- **Artefact path:** `models/eta_pipeline.joblib`
- **Owner:** Order Intelligence Team (Capstone Project)
- **Feature path:** Single shared `FunctionTransformer(build_features, kw_args=...)` + `ColumnTransformer` (median imputation, standard scaling, `drop="first"` one-hot encoding).

## Intended Use
- **Primary intended use:** Estimate continuous delivery time (`delivery_time_min`) at checkout so customers see realistic arrival promises and operations can anticipate peak-hour delays.
- **Out-of-scope uses:** Not intended for rider payroll/penalty decisions, real-time mid-trip GPS re-routing after dispatch, or regions outside the five covered Indian metro cities without retraining.

## Training and Evaluation Data
- **Source:** Synthetic Zomato-style order dataset generated deterministically by `data/generate_data.py` (seed `2026`), cleaned via `src/cleaning.py` (`11,960` valid orders) and split 80/20 stratified on `cancelled` (seed `42`): `9,568` training orders, `2,392` held-out test orders.
- **Leakage controls:** `order_id`, `customer_id`, `cancelled`, `refund_issued`, and `is_value_outlier` are excluded. `prep_time_min` and `rider_load` are retained as checkout-available kitchen/dispatch telemetry.

## Performance Metrics (Held-Out Test Set, n = 2,392)
- **Baseline (training-mean predictor) RMSE:** `{eta_baseline_rmse:.4f}` min
- **Model Test RMSE:** **`{eta_rmse:.4f}` min** (`{(1.0 - eta_rmse / eta_baseline_rmse) * 100:.2f}%` reduction vs. baseline; target >= 30%)
- **Model Test MAE:** `{eta_mae:.4f}` min
- **Model Test R²:** `{eta_r2:.4f}`

### Performance by Distance Segment
| Distance Band | Test Orders | Test RMSE (min) |
| :--- | ---: | ---: |
""" + "\n".join(
        f"| {lbl} | {cnt:,} | {rm:.4f} |" for lbl, cnt, rm in eta_band_metrics
    ) + """

## Limitations
- **Missing GPS distance:** When `distance_km` is missing, median imputation loses the strongest predictor and RMSE rises sharply (~10+ min).
- **Heteroscedastic error spread:** Residual variance widens with trip distance, so long-distance orders (`> 6.0 km`) have wider uncertainty than short trips (`<= 3.0 km`).
- **Missing live traffic signals:** Sudden road closures, festivals, or hyperlocal congestion beyond coarse weather categories are not observed.

## Ethical Considerations
- Displaying a distance-scaled ETA range rather than a single point estimate prevents false precision and avoids penalizing riders when inherent long-trip variance causes minor delays.
- City-level RMSE is balanced across all five cities (~4.7–5.2 min), avoiding systematic under- or over-promising in any specific metro.
"""
    Path("docs/model_card_eta.md").write_text(mc_eta, encoding="utf-8")

    # ==================================================================
    # Write docs/model_card_cancel_risk.md
    # ==================================================================
    mc_cancel = f"""# Model Card — Order Cancellation-Risk Classifier

## Model Details
- **Model name & version:** `{CANCEL_MODEL_VERSION}` (`XGBClassifier` with `scale_pos_weight`, selected over Logistic Regression, SMOTE, Random Forest, and a PyTorch MLP challenger)
- **Artefact paths:** `models/cancel_pipeline.joblib`, `models/cancel_threshold.json`
- **Decision threshold:** `{chosen_thr:.2f}` (selected strictly on training out-of-fold probabilities minimizing business cost of INR 120 per FN and INR 15 per FP)

## Intended Use
- **Primary intended use:** Score incoming orders at checkout for cancellation probability (`cancelled == 1`) so operations can send low-friction confirmation prompts or initiate human confirmation calls for high-risk orders before wasting a rider dispatch.
- **Out-of-scope uses:** Must never be used to automatically block, ban, or refuse service to customers without human review, nor to discriminate against payment-mode or city cohorts.

## Training and Evaluation Data
- **Source:** Cleaned Part A split (`9,568` training orders with `6.54%` positive rate; `2,392` test orders with `6.56%` positive rate).
- **Leakage controls:** Explicitly excluded `refund_issued` and `delivery_time_min` (demonstrated in Part B Stage 2 to inflate ROC-AUC to `0.9978` via post-outcome leakage).

## Performance Metrics (Held-Out Test Set, n = 2,392)
- **No-skill PR-AUC baseline:** `{float(y_true_test.mean()):.4f}`
- **Model Test PR-AUC:** **`{cancel_pr_auc:.4f}`** (`{cancel_pr_auc / float(y_true_test.mean()):.2f}x` lift over baseline)
- **Business cost at tuned threshold (`{chosen_thr:.2f}`):** `INR {thr_meta['test_cost_per_1000_at_threshold']:.2f}` / 1,000 orders (vs. `INR {thr_meta['test_cost_per_1000_at_0_50']:.2f}` at default `0.50`)

### Per-City Fairness Breakdown (at Threshold `{chosen_thr:.2f}`)
| City | Orders | Positives | Selection Rate | TPR | FPR | Precision |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
""" + "\n".join(
        f"| {r['city']} | {r['n_orders']:,} | {r['positives']} | {r['selection_rate']:.4f} | {r['tpr']:.4f} | {r['fpr']:.4f} | {r['precision']:.4f} |"
        for r in fair["per_city"]
    ) + f"""

- **Demographic Parity Difference:** `{fair['dpd']:.4f}` | **Equal Opportunity Difference:** `{fair['eod']:.4f}` | **Selection Ratio:** `{fair['selection_ratio']:.4f}`

## Limitations
- **Rare-event variance:** With ~6.5% cancellations (only ~25–40 positive test orders per city), per-city fairness ratios carry noticeable sampling noise.
- **Precision trade-off:** Because a missed cancellation costs 8x a confirmation call (INR 120 vs. INR 15), the cost-optimal threshold intentionally flags more false positives than true positives; interventions must therefore stay lightweight and polite.

## Ethical Considerations
- Cash-on-delivery (`cod`) orders are flagged at higher rates due to higher historical cancellation rates; confirmation messages must be framed as helpful delivery checks rather than accusatory friction to avoid alienating cash-reliant customers.
- High-risk orders (`p >= {high_risk_thr:.2f}`) route to human support confirmation rather than automated cancellation, preserving human oversight over customer-impacting decisions.
"""
    Path("docs/model_card_cancel_risk.md").write_text(mc_cancel, encoding="utf-8")

    # ==================================================================
    # Write docs/decisions.md (>= 3 ADRs + Risk Register)
    # ==================================================================
    decisions_md = f"""# Architecture Decision Records (ADRs) and Risk Register

## ADR-01: Embed `build_features` Inside `FunctionTransformer` as Pipeline Step 0
- **Context:** Offline training scripts and the FastAPI serving layer both require joining `data/restaurants.csv`, deriving cyclical hour features, looking up training-set restaurant order frequencies (`freq_counts`), and constructing `distance_x_rain` and `distance_band`. Re-implementing feature logic in `app/main.py` risks silent training-serving skew.
- **Decision:** Mount `FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})` as step 0 of both `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib`, and pass validated 1-row raw DataFrames straight into `.predict()` / `.predict_proba()` at serving time.
- **Consequence:** Online API predictions match offline pipeline predictions within `< 1e-9` (asserted in `tests/api_checks.py`), and `freq_counts` are frozen inside the serialized artifact so they are never recomputed on live request batches. Trade-off: `data/restaurants.csv` must be packaged alongside the model in the container image.

## ADR-02: Serve Stage 2 XGBoost Classifier Over Stage 3 PyTorch MLP Challenger
- **Context:** Both a class-weighted `XGBClassifier` (Stage 2) and a two-hidden-layer PyTorch MLP with BatchNorm and He initialization (Stage 3) were trained and cost-tuned on the same split.
- **Decision:** Serve `models/cancel_pipeline.joblib` (XGBoost) as the production cancellation-risk model while archiving `models/cancel_mlp.pt` as an offline benchmark.
- **Consequence:** Production serving gets higher held-out PR-AUC (`0.3534` vs. `0.2582`), lower expected business cost (`INR 5,380.43` vs. `INR 6,101.59` per 1,000 orders), exact TreeSHAP local explanations for operations managers, and a single `0.045 MB` scikit-learn/XGBoost artifact.

## ADR-03: Cost-Based Thresholding Over Default 0.50 Cutoff
- **Context:** Cancellation prevalence is only `6.5%`, and business costs are asymmetric: a missed cancellation wastes a rider dispatch (`INR 120`), whereas a false positive costs a confirmation check (`INR 15`).
- **Decision:** Sweep thresholds `0.05..0.95` strictly on training out-of-fold probabilities and persist the cost-minimizing threshold (`{chosen_thr:.2f}`) in `models/cancel_threshold.json`, alongside a higher escalation cut (`{high_risk_thr:.2f}`) for three-band human oversight.
- **Consequence:** Cuts held-out test cost from `INR {thr_meta['test_cost_per_1000_at_0_50']:.2f}` to `INR {thr_meta['test_cost_per_1000_at_threshold']:.2f}` per 1,000 orders and separates automated SMS prompts from expensive human calls. Trade-off: threshold must be recalibrated whenever unit dispatch or call costs change.

## ADR-04: Local Open-Source RAG with Two-Level Input Guardrails and Cosine Similarity Refusal
- **Context:** Support queries must be answered strictly from the 18-document help-centre policy corpus without paid API dependencies, hallucinations on out-of-scope questions, prompt-injection compromise, or PII leakage.
- **Decision:** Run local open-source models (`Qwen/Qwen2.5-0.5B-Instruct`, `all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`) backed by a local cosine ChromaDB store, fronted by a harmful-content policy + two-level injection check (`guardrails/input_guard.py`), a tuned cosine similarity refusal gate, and regex PII/URL sanitization (`guardrails/output_guard.py`).
- **Consequence:** Zero external API keys or recurring inference bills, reproducible offline execution, deterministic refusal on unsupported questions, and graceful refusal fallback inside slim containers without preloaded vector indices. Trade-off: CPU generation latency for `/support/ask` is higher than tabular endpoints (`~1–3s` vs. `~5ms`).

---

## System Risk Register

| Risk ID | Risk Description | Likelihood | Impact | Mitigation & Owner |
| :--- | :--- | :--- | :--- | :--- |
| R-01 | **Covariate drift during monsoon or city expansion** (`distance_km` or `weather` PSI > 0.20) degrades ETA accuracy and cancellation calibration. | High | High | Daily KS/PSI monitoring (`mlops/drift.py`); automatic retraining trigger after two consecutive significant-drift windows gated by `mlops/pipeline_gates.py`. |
| R-02 | **Missing GPS distance at checkout** forces median imputation, more than doubling ETA RMSE (~10+ min). | Medium | Medium | Surface wider uncertainty ranges in the UI when GPS is unavailable and monitor missing-feature rates in data-quality gates. |
| R-03 | **Prompt-injection rephrasings or subtle policy hallucinations** bypass Level-1 keyword checks or invent unsupported refund terms. | Medium | High | Layered Level-2 LLM security classifier, dense cosine refusal gate, strict grounding prompt, and output PII/domain allow-list sanitization (`guardrails/`). |
| R-04 | **Unfair friction on COD or specific city cohorts** due to higher cancellation flag rates. | Medium | Medium | Monitor per-city DPD, EOD, and selection ratio; keep mid-band outreach lightweight (automated message) and require human review before any order cancellation. |
| R-05 | **Untrusted serialized model loading** (`.joblib` pickle code execution risk). | Low | Critical | Verify SHA-256 checksums before loading artifacts, restrict write permissions to `models/`, and never deserialize artifacts from external sources. |
"""
    Path("docs/decisions.md").write_text(decisions_md, encoding="utf-8")

    # Save benchmark details to a scratch summary printed cleanly for verification_log.md
    print(
        f"Part E complete | 200-req latency P50={lat['p50_ms']:.3f}ms P95={lat['p95_ms']:.3f}ms "
        f"P99={lat['p99_ms']:.3f}ms | shifted distance_km PSI={dist_shifted_psi:.4f} | "
        f"shifted weather PSI={ws['psi']:.4f} | fairness DPD={fair['dpd']:.4f} "
        f"EOD={fair['eod']:.4f} ratio={fair['selection_ratio']:.4f}"
    )
    print("SAMPLE_20_LOG_LINES_BEGIN")
    for ln in bench["sample_20_lines"]:
        print(ln)
    print("SAMPLE_20_LOG_LINES_END")


if __name__ == "__main__":
    main()
