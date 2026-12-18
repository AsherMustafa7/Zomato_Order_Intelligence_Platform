"""Part E Release Gates: data-quality gate, model gate, and output gate.

Run from the repository root:
    PYTHONPATH=. python mlops/pipeline_gates.py
    PYTHONPATH=. python mlops/pipeline_gates.py --simulate-constant-feature

Exits with status 0 when all three gates pass and status 1 if any gate fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SERVING_RAW_FEATURES,
    build_features,
    compute_restaurant_freq_counts,
)

EXPECTED_ENGINEERED_FEATURES = len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)


def run_data_quality_gate(
    train_df: pd.DataFrame,
    eta_pipeline: Any,
    min_minority_share: float = 0.05,
) -> Tuple[bool, List[str]]:
    """Gate 1: Data-quality checks on data/train.csv."""
    reasons: List[str] = []

    # 1. Exact expected engineered feature count & serving columns present
    missing_cols = [c for c in SERVING_RAW_FEATURES if c not in train_df.columns]
    if missing_cols:
        reasons.append(f"Missing required serving columns: {missing_cols}")
        return False, reasons

    freq_counts = compute_restaurant_freq_counts(train_df)
    feats = build_features(train_df, freq_counts)
    if feats.shape[1] != EXPECTED_ENGINEERED_FEATURES:
        reasons.append(
            f"Expected {EXPECTED_ENGINEERED_FEATURES} engineered features, got {feats.shape[1]}"
        )

    # 2. Zero missing values after pipeline's imputation/preprocessing
    X_proc = eta_pipeline.named_steps["preprocess"].transform(
        eta_pipeline.named_steps["features"].transform(train_df)
    )
    if hasattr(X_proc, "toarray"):
        X_proc = X_proc.toarray()
    n_nan_after_imp = int(np.isnan(X_proc).sum())
    if n_nan_after_imp > 0:
        reasons.append(f"Found {n_nan_after_imp} NaN values after pipeline imputation")

    # 3. Binary cancelled target
    if "cancelled" not in train_df.columns:
        reasons.append("Missing target column 'cancelled'")
    else:
        uniq_y = set(train_df["cancelled"].dropna().unique().tolist())
        if uniq_y != {0, 1}:
            reasons.append(f"Target 'cancelled' is not strictly binary {{0, 1}}: {uniq_y}")
        minority_share = float(train_df["cancelled"].mean())
        if minority_share < min_minority_share:
            reasons.append(
                f"Minority-class share {minority_share:.4f} is below threshold {min_minority_share:.4f}"
            )

    # 4. No constant feature among raw serving inputs
    constant_cols = [
        col for col in SERVING_RAW_FEATURES if train_df[col].nunique(dropna=True) <= 1
    ]
    if constant_cols:
        reasons.append(f"Constant feature column(s) detected: {constant_cols}")

    passed = len(reasons) == 0
    if passed:
        reasons.append(
            f"All data-quality checks passed (features={feats.shape[1]}, "
            f"post_impute_nans=0, minority_share={float(train_df['cancelled'].mean()):.4f} >= {min_minority_share:.2f})"
        )
    return passed, reasons


def run_model_gate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    eta_pipeline: Any,
    cancel_pipeline: Any,
) -> Tuple[bool, List[str], np.ndarray, np.ndarray]:
    """Gate 2: Model-performance and numerical-stability checks on held-out test set."""
    reasons: List[str] = []

    y_eta_train = train_df["delivery_time_min"].astype(float)
    y_eta_test = test_df["delivery_time_min"].astype(float)
    baseline_rmse = float(
        root_mean_squared_error(y_eta_test, np.full(len(y_eta_test), float(y_eta_train.mean())))
    )
    eta_preds = np.asarray(eta_pipeline.predict(test_df), dtype=np.float64)
    eta_rmse = float(root_mean_squared_error(y_eta_test, eta_preds))
    reduction_pct = (1.0 - eta_rmse / baseline_rmse) * 100.0
    if reduction_pct < 30.0:
        reasons.append(
            f"ETA RMSE reduction {reduction_pct:.2f}% is below required 30.0% "
            f"(model={eta_rmse:.4f}, baseline={baseline_rmse:.4f})"
        )

    y_cancel_test = test_df["cancelled"].astype(int).to_numpy()
    pos_rate = float(y_cancel_test.mean())
    cancel_probs = np.asarray(cancel_pipeline.predict_proba(test_df)[:, 1], dtype=np.float64)

    if np.isnan(cancel_probs).any():
        reasons.append("Predicted cancellation probabilities contain NaN values")
    elif ((cancel_probs < 0.0) | (cancel_probs > 1.0)).any():
        reasons.append("Predicted cancellation probabilities fall outside [0, 1]")
    else:
        pr_auc = float(average_precision_score(y_cancel_test, cancel_probs))
        if pr_auc < 2.0 * pos_rate:
            reasons.append(
                f"Cancel-risk PR-AUC {pr_auc:.4f} is below 2x positive rate ({2.0 * pos_rate:.4f})"
            )

    passed = len(reasons) == 0
    if passed:
        pr_auc = float(average_precision_score(y_cancel_test, cancel_probs))
        reasons.append(
            f"All model checks passed (ETA RMSE={eta_rmse:.4f} vs baseline={baseline_rmse:.4f} "
            f"[{reduction_pct:.2f}% reduction >= 30%]; cancel PR-AUC={pr_auc:.4f} >= 2x pos_rate {2*pos_rate:.4f}; 0 NaNs)"
        )
    return passed, reasons, eta_preds, cancel_probs


def run_output_gate(
    eta_preds: np.ndarray,
    cancel_probs: np.ndarray,
    threshold: float,
) -> Tuple[bool, List[str]]:
    """Gate 3: Output-contract checks on ETA and cancellation predictions."""
    reasons: List[str] = []

    if np.isnan(eta_preds).any() or (eta_preds <= 0.0).any():
        n_bad = int((np.isnan(eta_preds) | (eta_preds <= 0.0)).sum())
        reasons.append(f"ETA predictions contain {n_bad} non-positive or NaN value(s)")

    cancel_labels = (cancel_probs >= threshold).astype(int)
    label_set = set(np.unique(cancel_labels).tolist())
    if not label_set.issubset({0, 1}):
        reasons.append(f"Cancel-risk labels contain invalid values outside {{0, 1}}: {label_set}")

    passed = len(reasons) == 0
    if passed:
        reasons.append(
            f"All output checks passed (min ETA={float(eta_preds.min()):.2f} min > 0; "
            f"cancel labels strictly in {{0, 1}}, flagged={int(cancel_labels.sum())}/{len(cancel_labels)})"
        )
    return passed, reasons


def run_all_gates(
    train_path: str = "data/train.csv",
    test_path: str = "data/test.csv",
    min_minority_share: float = 0.05,
    simulate_constant_feature: bool = False,
) -> Tuple[bool, Dict[str, Any]]:
    """Run all three release gates and return (overall_passed, detailed_report)."""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    if simulate_constant_feature:
        # Deliberate failure injection on an in-memory copy (never mutates disk)
        train_df = train_df.copy()
        train_df["rider_load"] = 2.0

    eta_pipeline = joblib.load("models/eta_pipeline.joblib")
    cancel_pipeline = joblib.load("models/cancel_pipeline.joblib")
    thr_meta = json.load(open("models/cancel_threshold.json", "r", encoding="utf-8"))
    threshold = float(thr_meta["threshold"])

    g1_ok, g1_reasons = run_data_quality_gate(
        train_df, eta_pipeline, min_minority_share=min_minority_share
    )
    g2_ok, g2_reasons, eta_preds, cancel_probs = run_model_gate(
        train_df, test_df, eta_pipeline, cancel_pipeline
    )
    g3_ok, g3_reasons = run_output_gate(eta_preds, cancel_probs, threshold=threshold)

    overall = bool(g1_ok and g2_ok and g3_ok)
    report = {
        "overall_passed": overall,
        "gates": {
            "data_quality_gate": {"passed": g1_ok, "reasons": g1_reasons},
            "model_gate": {"passed": g2_ok, "reasons": g2_reasons},
            "output_gate": {"passed": g3_ok, "reasons": g3_reasons},
        },
    }
    return overall, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part E MLOps release gates.")
    parser.add_argument("--train-path", default="data/train.csv")
    parser.add_argument("--test-path", default="data/test.csv")
    parser.add_argument("--min-minority-share", type=float, default=0.05)
    parser.add_argument(
        "--simulate-constant-feature",
        action="store_true",
        help="Inject a constant column ('rider_load'=2.0) into an in-memory copy to test failure exit.",
    )
    args = parser.parse_args()

    overall, report = run_all_gates(
        train_path=args.train_path,
        test_path=args.test_path,
        min_minority_share=args.min_minority_share,
        simulate_constant_feature=args.simulate_constant_feature,
    )

    for gname, gres in report["gates"].items():
        status = "PASS" if gres["passed"] else "FAIL"
        print(f"[{status}] {gname}: " + "; ".join(gres["reasons"]))

    print(f"OVERALL RELEASE GATES: {'PASS' if overall else 'FAIL'}")
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
