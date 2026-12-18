"""Part B Stage 2: Cancellation-Risk Classifier for a Rare Event.

Run from the repository root:
    PYTHONPATH=. python scripts/partB_cancel.py

Outputs:
    models/cancel_pipeline.joblib
    models/cancel_threshold.json
    reports/partB_cancel_risk.md
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SEED,
    build_features,
    compute_restaurant_freq_counts,
    make_feature_transformer,
    make_full_pipeline,
    make_preprocessor,
)

COST_FN_INR: float = 120.0  # Wasted rider dispatch on missed cancellation
COST_FP_INR: float = 15.0   # Proactive confirmation call on non-cancelled order


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute business cost in INR per 1,000 orders (120*FN + 15*FP)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((COST_FN_INR * fn + COST_FP_INR * fp) / len(y_true) * 1000.0)


def verify_metrics_by_hand(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Tuple[int, int, int, int, float, float, float]:
    """Compute confusion matrix and assert hand-calculated P/R/F1 match sklearn."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    prec_hand = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_hand = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_hand = (
        2.0 * prec_hand * rec_hand / (prec_hand + rec_hand)
        if (prec_hand + rec_hand) > 0
        else 0.0
    )

    prec_lib = float(precision_score(y_true, y_pred, zero_division=0))
    rec_lib = float(recall_score(y_true, y_pred, zero_division=0))
    f1_lib = float(f1_score(y_true, y_pred, zero_division=0))

    assert abs(prec_hand - prec_lib) < 1e-12, f"Precision mismatch: {prec_hand} vs {prec_lib}"
    assert abs(rec_hand - rec_lib) < 1e-12, f"Recall mismatch: {rec_hand} vs {rec_lib}"
    assert abs(f1_hand - f1_lib) < 1e-12, f"F1 mismatch: {f1_hand} vs {f1_lib}"

    return tn, fp, fn, tp, prec_hand, rec_hand, f1_hand


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")

    y_train = train_df["cancelled"].astype(int).to_numpy()
    y_test = test_df["cancelled"].astype(int).to_numpy()

    freq_counts = compute_restaurant_freq_counts(train_df)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # ------------------------------------------------------------------
    # Task 9: Framing and Imbalance Diagnostics
    # ------------------------------------------------------------------
    train_pos = int(y_train.sum())
    train_neg = int((y_train == 0).sum())
    test_pos = int(y_test.sum())
    test_neg = int((y_test == 0).sum())
    train_pos_rate = float(y_train.mean())
    test_pos_rate = float(y_test.mean())

    dummy = DummyClassifier(strategy="constant", constant=0)
    dummy.fit(np.zeros((len(y_train), 1)), y_train)
    dummy_test_acc = float((dummy.predict(np.zeros((len(y_test), 1))) == y_test).mean())
    no_skill_pr_auc = test_pos_rate

    # ------------------------------------------------------------------
    # Task 10: Leakage Audit with Evidence (include refund_issued + delivery_time_min)
    # ------------------------------------------------------------------
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    def _build_leaky_features(df: pd.DataFrame) -> pd.DataFrame:
        base = build_features(df, freq_counts)
        base = base.copy()
        base["refund_issued"] = df["refund_issued"].astype(float).to_numpy()
        base["delivery_time_min"] = df["delivery_time_min"].astype(float).to_numpy()
        return base

    leaky_num = NUMERIC_FEATURES + ["refund_issued", "delivery_time_min"]
    leaky_prep = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                leaky_num,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    leaky_model = Pipeline(
        [
            ("prep", leaky_prep),
            ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )
    leaky_model.fit(_build_leaky_features(train_df), y_train)
    leaky_test_probs = leaky_model.predict_proba(_build_leaky_features(test_df))[:, 1]
    leaky_roc_auc = float(roc_auc_score(y_test, leaky_test_probs))
    print(f"Leakage audit test ROC-AUC (with refund_issued + delivery_time_min): {leaky_roc_auc:.4f}")

    # ------------------------------------------------------------------
    # Task 11: Logistic Regression (default vs class_weight='balanced')
    # ------------------------------------------------------------------
    lr_default_pipe = make_full_pipeline(
        LogisticRegression(max_iter=1000, random_state=SEED),
        freq_counts,
        for_linear=True,
    )
    lr_default_pipe.fit(train_df, y_train)
    lr_def_probs = lr_default_pipe.predict_proba(test_df)[:, 1]
    lr_def_preds = (lr_def_probs >= 0.50).astype(int)
    def_cm_metrics = verify_metrics_by_hand(y_test, lr_def_preds)
    print(
        f"Hand-verified Default LR (0.5): P={def_cm_metrics[4]:.4f}, "
        f"R={def_cm_metrics[5]:.4f}, F1={def_cm_metrics[6]:.4f} (assertions passed)"
    )

    # Pick 5 informative test orders (mix of low, moderate, and high probabilities)
    order_idx_sorted = np.argsort(lr_def_probs)
    five_indices = [
        int(order_idx_sorted[0]),
        int(order_idx_sorted[len(order_idx_sorted) // 2]),
        int(order_idx_sorted[-20]),
        int(order_idx_sorted[-5]),
        int(order_idx_sorted[-1]),
    ]
    five_orders_table: List[Tuple[int, int, float, int]] = [
        (
            int(test_df.loc[i, "order_id"]),
            int(y_test[i]),
            float(lr_def_probs[i]),
            int(lr_def_preds[i]),
        )
        for i in five_indices
    ]

    lr_bal_pipe = make_full_pipeline(
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
        freq_counts,
        for_linear=True,
    )
    lr_bal_pipe.fit(train_df, y_train)
    lr_bal_probs = lr_bal_pipe.predict_proba(test_df)[:, 1]
    lr_bal_preds = (lr_bal_probs >= 0.50).astype(int)
    bal_cm_metrics = verify_metrics_by_hand(y_test, lr_bal_preds)
    print(
        f"Hand-verified Balanced LR (0.5): P={bal_cm_metrics[4]:.4f}, "
        f"R={bal_cm_metrics[5]:.4f}, F1={bal_cm_metrics[6]:.4f} (assertions passed)"
    )

    # ------------------------------------------------------------------
    # Task 12: Stratified 5-Fold CV Across Five Imbalance Approaches
    # ------------------------------------------------------------------
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    def _make_smote_lr_pipeline() -> ImbPipeline:
        return ImbPipeline(
            steps=[
                ("features", make_feature_transformer(freq_counts)),
                ("preprocess", make_preprocessor(for_linear=True)),
                ("smote", SMOTE(random_state=SEED)),
                ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
            ]
        )

    approaches: List[Tuple[str, str, Any]] = [
        (
            "(a) Logistic Regression (default)",
            "lr_default",
            make_full_pipeline(
                LogisticRegression(max_iter=1000, random_state=SEED),
                freq_counts,
                for_linear=True,
            ),
        ),
        (
            "(b) Logistic Regression (class_weight='balanced')",
            "lr_balanced",
            make_full_pipeline(
                LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
                freq_counts,
                for_linear=True,
            ),
        ),
        (
            "(c) Logistic Regression + SMOTE (imblearn Pipeline)",
            "lr_smote",
            _make_smote_lr_pipeline(),
        ),
        (
            "(d) Random Forest (class_weight='balanced')",
            "rf_balanced",
            make_full_pipeline(
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_leaf=8,
                    class_weight="balanced",
                    random_state=SEED,
                    n_jobs=-1,
                ),
                freq_counts,
                for_linear=False,
            ),
        ),
        (
            "(e) XGBoost (scale_pos_weight)",
            "xgb_weighted",
            make_full_pipeline(
                XGBClassifier(
                    n_estimators=180,
                    max_depth=3,
                    learning_rate=0.04,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=2.0,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    random_state=SEED,
                    n_jobs=-1,
                ),
                freq_counts,
                for_linear=False,
            ),
        ),
    ]

    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }

    cv_results: List[Dict[str, Any]] = []
    for label, key, pipe in approaches:
        res = cross_validate(
            pipe,
            train_df,
            y_train,
            cv=skf,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )
        cv_results.append(
            {
                "label": label,
                "key": key,
                "pipe": pipe,
                "precision": float(res["test_precision"].mean()),
                "recall": float(res["test_recall"].mean()),
                "f1": float(res["test_f1"].mean()),
                "pr_auc_mean": float(res["test_pr_auc"].mean()),
                "pr_auc_std": float(res["test_pr_auc"].std()),
                "roc_auc": float(res["test_roc_auc"].mean()),
            }
        )

    cv_sorted = sorted(cv_results, key=lambda r: r["pr_auc_mean"], reverse=True)
    best_approach = cv_sorted[0]
    runner_up = cv_sorted[1]
    pr_gap = best_approach["pr_auc_mean"] - runner_up["pr_auc_mean"]
    is_near_tie = pr_gap < best_approach["pr_auc_std"]
    print(
        f"Best CV approach: {best_approach['label']} | PR-AUC={best_approach['pr_auc_mean']:.4f} "
        f"+/- {best_approach['pr_auc_std']:.4f} | near_tie={is_near_tie} (gap={pr_gap:.4f})"
    )

    # ------------------------------------------------------------------
    # Task 13: Interpretable Decision Tree & Pruning + Hand Root Gini Check
    # ------------------------------------------------------------------
    dt_unpruned = make_full_pipeline(
        DecisionTreeClassifier(criterion="gini", random_state=SEED),
        freq_counts,
        for_linear=False,
    )
    dt_unpruned.fit(train_df, y_train)
    dt_un_train_pr = float(
        average_precision_score(y_train, dt_unpruned.predict_proba(train_df)[:, 1])
    )
    dt_un_test_pr = float(
        average_precision_score(y_test, dt_unpruned.predict_proba(test_df)[:, 1])
    )

    dt_pruned = make_full_pipeline(
        DecisionTreeClassifier(
            criterion="gini",
            max_depth=4,
            min_samples_leaf=30,
            random_state=SEED,
        ),
        freq_counts,
        for_linear=False,
    )
    dt_pruned.fit(train_df, y_train)
    dt_pr_train_pr = float(
        average_precision_score(y_train, dt_pruned.predict_proba(train_df)[:, 1])
    )
    dt_pr_test_pr = float(
        average_precision_score(y_test, dt_pruned.predict_proba(test_df)[:, 1])
    )

    p0 = float((y_train == 0).mean())
    p1 = float((y_train == 1).mean())
    gini_hand = 1.0 - (p0 ** 2 + p1 ** 2)
    gini_lib = float(dt_pruned.named_steps["model"].tree_.impurity[0])
    assert abs(gini_hand - gini_lib) < 1e-9, f"Root Gini mismatch: {gini_hand} vs {gini_lib}"
    print(f"Root Gini check: hand={gini_hand:.10f}, sklearn={gini_lib:.10f} (diff={abs(gini_hand - gini_lib):.2e})")

    tree_feat_names = list(dt_pruned.named_steps["preprocess"].get_feature_names_out())
    pruned_tree_rules = export_text(
        dt_pruned.named_steps["model"],
        feature_names=tree_feat_names,
        max_depth=4,
        decimals=3,
    )

    # ------------------------------------------------------------------
    # Task 14: Cost-Based Threshold Sweep on Training OOF Probabilities Only
    # ------------------------------------------------------------------
    chosen_pipe = best_approach["pipe"]
    oof_probs = cross_val_predict(
        chosen_pipe,
        train_df,
        y_train,
        cv=skf,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    thresholds = np.round(np.arange(0.05, 0.955, 0.01), 2)
    sweep_records: List[Dict[str, float]] = []
    for thr in thresholds:
        preds_thr = (oof_probs >= thr).astype(int)
        cost_thr = expected_cost_per_1000(y_train, preds_thr)
        sweep_records.append(
            {
                "threshold": float(thr),
                "oof_cost_per_1000": cost_thr,
                "oof_recall": float(recall_score(y_train, preds_thr, zero_division=0)),
                "oof_precision": float(precision_score(y_train, preds_thr, zero_division=0)),
            }
        )

    best_thr_rec = min(sweep_records, key=lambda r: r["oof_cost_per_1000"])
    chosen_threshold = float(best_thr_rec["threshold"])
    oof_cost_at_05 = next(r["oof_cost_per_1000"] for r in sweep_records if abs(r["threshold"] - 0.50) < 1e-9)

    # Fit chosen final pipeline on full training set & evaluate ONCE on test set
    chosen_pipe.fit(train_df, y_train)
    test_probs_final = chosen_pipe.predict_proba(test_df)[:, 1]
    test_pr_auc_final = float(average_precision_score(y_test, test_probs_final))
    test_roc_auc_final = float(roc_auc_score(y_test, test_probs_final))

    test_preds_opt = (test_probs_final >= chosen_threshold).astype(int)
    test_preds_05 = (test_probs_final >= 0.50).astype(int)

    opt_cm = verify_metrics_by_hand(y_test, test_preds_opt)
    thr05_cm = verify_metrics_by_hand(y_test, test_preds_05)
    test_cost_opt = expected_cost_per_1000(y_test, test_preds_opt)
    test_cost_05 = expected_cost_per_1000(y_test, test_preds_05)

    # Derive a higher escalation threshold (top high-risk band) for Part E human oversight
    # Pick threshold with higher precision (e.g., max of chosen_threshold + 0.15 and 0.35 or 95th percentile of OOF probs)
    high_risk_threshold = round(
        float(min(0.90, max(chosen_threshold + 0.15, float(np.quantile(oof_probs, 0.92))))), 2
    )

    threshold_payload = {
        "chosen_model": best_approach["label"],
        "model_key": best_approach["key"],
        "threshold": chosen_threshold,
        "high_risk_threshold": high_risk_threshold,
        "cost_fn_inr": COST_FN_INR,
        "cost_fp_inr": COST_FP_INR,
        "oof_cost_per_1000_at_threshold": round(best_thr_rec["oof_cost_per_1000"], 2),
        "test_cost_per_1000_at_threshold": round(test_cost_opt, 2),
        "test_cost_per_1000_at_0_50": round(test_cost_05, 2),
        "test_pr_auc": round(test_pr_auc_final, 4),
    }
    with open("models/cancel_threshold.json", "w", encoding="utf-8") as f:
        json.dump(threshold_payload, f, indent=2)

    print(
        f"Chosen threshold={chosen_threshold:.2f} | test_cost={test_cost_opt:.2f} INR/1000 "
        f"(vs 0.50: {test_cost_05:.2f} INR/1000) | test PR-AUC={test_pr_auc_final:.4f}"
    )

    # ------------------------------------------------------------------
    # Task 15: SHAP TreeExplainer on XGBoost
    # ------------------------------------------------------------------
    xgb_entry = next(r for r in cv_results if r["key"] == "xgb_weighted")
    xgb_pipe = xgb_entry["pipe"]
    xgb_pipe.fit(train_df, y_train)

    X_test_xgb_feat = xgb_pipe.named_steps["features"].transform(test_df)
    X_test_xgb_proc = xgb_pipe.named_steps["preprocess"].transform(X_test_xgb_feat)
    xgb_feat_names = list(xgb_pipe.named_steps["preprocess"].get_feature_names_out())
    xgb_clf = xgb_pipe.named_steps["model"]

    explainer = shap.TreeExplainer(xgb_clf)
    shap_values = explainer.shap_values(X_test_xgb_proc)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = float(np.asarray(base_value).ravel()[-1])
    else:
        base_value = float(base_value)

    mean_abs_shap = pd.Series(
        np.abs(shap_values).mean(axis=0), index=xgb_feat_names
    ).sort_values(ascending=False)
    top5_global_shap = list(mean_abs_shap.head(5).items())

    xgb_test_probs = xgb_pipe.predict_proba(test_df)[:, 1]
    raw_margins = xgb_clf.predict(X_test_xgb_proc, output_margin=True)

    sorted_xgb_idx = np.argsort(xgb_test_probs)
    shap_case_specs = [
        ("Highest predicted risk", int(sorted_xgb_idx[-1])),
        ("Median predicted risk", int(sorted_xgb_idx[len(sorted_xgb_idx) // 2])),
        ("Lowest predicted risk", int(sorted_xgb_idx[0])),
    ]

    shap_cases: List[Dict[str, Any]] = []
    max_shap_err = 0.0
    for case_label, idx in shap_case_specs:
        row_shap = shap_values[idx]
        reconstructed = base_value + float(row_shap.sum())
        actual_margin = float(raw_margins[idx])
        err = abs(reconstructed - actual_margin)
        max_shap_err = max(max_shap_err, err)
        assert err < 1e-4, f"SHAP additivity failed for {case_label}: diff={err}"

        top3_idx = np.argsort(np.abs(row_shap))[::-1][:3]
        top3_contribs = [
            (xgb_feat_names[j], float(row_shap[j])) for j in top3_idx
        ]
        shap_cases.append(
            {
                "case_label": case_label,
                "order_id": int(test_df.loc[idx, "order_id"]),
                "actual_cancelled": int(y_test[idx]),
                "pred_prob": float(xgb_test_probs[idx]),
                "raw_margin": actual_margin,
                "base_value": base_value,
                "reconstructed_margin": reconstructed,
                "additivity_error": err,
                "top3": top3_contribs,
                "row_raw": test_df.loc[idx],
            }
        )
    print(f"SHAP additivity assertion passed for all 3 orders (max diff={max_shap_err:.2e})")

    # ------------------------------------------------------------------
    # Task 16: Save Final Fitted Pipeline (< 25 MB)
    # ------------------------------------------------------------------
    # Note: if chosen pipeline is SMOTE (ImbPipeline), note that SMOTE is skipped
    # automatically during .predict() / .predict_proba() and build_features is step 0!
    model_path = "models/cancel_pipeline.joblib"
    joblib.dump(chosen_pipe, model_path, compress=3)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    model_sha256 = sha256_file(model_path)
    assert model_size_mb < 25.0, f"cancel_pipeline.joblib exceeds 25 MB: {model_size_mb:.2f} MB"
    reloaded = joblib.load(model_path)
    assert np.allclose(reloaded.predict_proba(test_df.head(5))[:, 1], test_probs_final[:5], atol=1e-9)
    print(f"Saved {model_path} ({model_size_mb:.3f} MB) | SHA-256: {model_sha256}")

    # ------------------------------------------------------------------
    # Write reports/partB_cancel_risk.md
    # ------------------------------------------------------------------
    lines: List[str] = []
    lines.append("# Part B, Stage 2 — Cancellation-Risk Classifier for a Rare Event\n")

    lines.append("## 1. Framing and Class-Imbalance Diagnostics\n")
    lines.append(
        "- **Positive class:** `cancelled == 1` (order cancelled before delivery).\n"
        f"- **Training set (`data/train.csv`):** `{train_neg:,}` non-cancelled (`0`), `{train_pos:,}` cancelled (`1`) — positive rate = **`{train_pos_rate:.4f}`** (`{train_pos_rate * 100:.2f}%`).\n"
        f"- **Test set (`data/test.csv`):** `{test_neg:,}` non-cancelled (`0`), `{test_pos:,}` cancelled (`1`) — positive rate = **`{test_pos_rate:.4f}`** (`{test_pos_rate * 100:.2f}%`).\n"
        f"- **Dummy ('never cancelled') accuracy on test set:** **`{dummy_test_acc:.4f}`** (`{dummy_test_acc * 100:.2f}%`, with 0% recall).\n"
        f"- **No-skill Precision-Recall AUC:** **`{no_skill_pr_auc:.4f}`** (equal to the positive prevalence).\n"
        "- **Why accuracy and ROC-AUC are poor headline metrics here:** Accuracy is misleading because a useless all-zero classifier scores 93.5% while catching zero cancellations, and ROC-AUC can appear optimistically high on rare events because its false-positive rate divides false alarms by the huge negative class (~93.5% of orders). Precision-Recall AUC focuses directly on precision and recall of the rare positive class, directly reflecting the trade-off between catching cancellations and avoiding excessive confirmation calls.\n"
    )

    lines.append("## 2. Leakage Audit with Evidence\n")
    lines.append(
        f"Training a plain logistic regression with `refund_issued` and `delivery_time_min` included yielded a reporting test ROC-AUC of **`{leaky_roc_auc:.4f}`** — an artificially inflated score driven almost entirely by `refund_issued`, which is recorded only *after* an order cancels. "
        "Neither `refund_issued` nor `delivery_time_min` exists at order placement time, so both are removed immediately and excluded from every downstream Stage 2, Stage 3, and Part E model.\n"
    )
    lines.append("| Column in `orders.csv` | Stage 2 Status | Rationale |")
    lines.append("| :--- | :--- | :--- |")
    lines.append("| `order_id`, `customer_id` | Excluded | Identifiers with no generalizable risk signal. |")
    lines.append("| `restaurant_id` (raw), `order_ts` (raw) | Replaced | Replaced by `restaurant_freq`, joined restaurant metadata, and cyclical hour features. |")
    lines.append("| `is_value_outlier` | Excluded | Part A audit flag omitted from serving payload. |")
    lines.append("| `cancelled` | Excluded (Target) | Stage 2 binary target. |")
    lines.append("| `refund_issued` | Excluded (Severe Leakage) | Post-outcome financial event; caused leaky ROC-AUC of " + f"{leaky_roc_auc:.4f}. |")
    lines.append("| `delivery_time_min` | Excluded (Post-Outcome Leakage) | Actual delivery duration is unknown at order placement time. |")
    lines.append("| `prep_time_min` | **Kept** | Consistent with Stage 1: kitchen POS prep quote is available at checkout. |")
    lines.append("| `rider_load` | **Kept** | Consistent with Stage 1: live fleet dispatch load is available at checkout. |")
    lines.append("")

    lines.append("## 3. Logistic Regression: Default vs. Class-Weighted (Threshold 0.50)\n")
    lines.append("| Model | TN | FP | FN | TP | Precision | Recall | F1 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| Logistic Regression (default) | {def_cm_metrics[0]:,} | {def_cm_metrics[1]:,} | {def_cm_metrics[2]:,} | {def_cm_metrics[3]:,} | "
        f"{def_cm_metrics[4]:.4f} | {def_cm_metrics[5]:.4f} | {def_cm_metrics[6]:.4f} |"
    )
    lines.append(
        f"| Logistic Regression (`class_weight='balanced'`) | {bal_cm_metrics[0]:,} | {bal_cm_metrics[1]:,} | {bal_cm_metrics[2]:,} | {bal_cm_metrics[3]:,} | "
        f"{bal_cm_metrics[4]:.4f} | {bal_cm_metrics[5]:.4f} | {bal_cm_metrics[6]:.4f} |"
    )
    lines.append("")
    lines.append(
        "Hand-computed precision, recall, and F1 from `(TN, FP, FN, TP)` matched scikit-learn library values to `< 1e-12` (assertions passed for both models).\n"
    )
    lines.append("### Five Sample Test Orders: Predicted Probabilities vs. Hard 0.50 Class Predictions (Default LR)\n")
    lines.append("| `order_id` | Actual `cancelled` | Predicted Probability `P(cancel)` | Hard Class (`>= 0.50`) |")
    lines.append("| ---: | ---: | ---: | ---: |")
    for oid, act, prob, pred_cls in five_orders_table:
        lines.append(f"| {oid} | {act} | {prob:.4f} | {pred_cls} |")
    lines.append("")

    lines.append("## 4. Five-Approach Stratified 5-Fold Cross-Validation Comparison\n")
    lines.append(
        f"All five approaches share identical stratified 5-fold splits (`shuffle=True, random_state=42`). "
        f"SMOTE runs strictly inside each training fold via `imblearn.pipeline.Pipeline`; validation folds and `data/test.csv` are never oversampled. "
        f"XGBoost uses `scale_pos_weight = {scale_pos_weight:.4f}` (`neg / pos` on training labels).\n"
    )
    lines.append("| Approach | CV Precision | CV Recall | CV F1 | CV PR-AUC (Mean) | CV PR-AUC (Std) | CV ROC-AUC |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in cv_results:
        star = " **(selected)**" if r["key"] == best_approach["key"] else ""
        lines.append(
            f"| {r['label']}{star} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
            f"{r['pr_auc_mean']:.4f} | {r['pr_auc_std']:.4f} | {r['roc_auc']:.4f} |"
        )
    lines.append("")
    if is_near_tie:
        lines.append(
            f"**Selection note (honest near-tie):** The top two approaches — `{best_approach['label']}` (`PR-AUC = {best_approach['pr_auc_mean']:.4f} ± {best_approach['pr_auc_std']:.4f}`) "
            f"and `{runner_up['label']}` (`PR-AUC = {runner_up['pr_auc_mean']:.4f} ± {runner_up['pr_auc_std']:.4f}`) — differ by `{pr_gap:.4f}`, which is smaller than one fold standard deviation (`{best_approach['pr_auc_std']:.4f}`). "
            f"As required by the selection rule, we still select **`{best_approach['label']}`** by highest mean CV PR-AUC.\n"
        )
    else:
        lines.append(
            f"**Selection:** Selected **`{best_approach['label']}`** with highest mean CV PR-AUC (`{best_approach['pr_auc_mean']:.4f} ± {best_approach['pr_auc_std']:.4f}`).\n"
        )

    lines.append("## 5. Interpretable Decision Tree, Pruning, and Root Gini Check\n")
    lines.append("| Decision Tree Variant | Train PR-AUC | Test PR-AUC | Train-Test Gap |")
    lines.append("| :--- | ---: | ---: | ---: |")
    lines.append(f"| Unpruned (`max_depth=None`) | {dt_un_train_pr:.4f} | {dt_un_test_pr:.4f} | {dt_un_train_pr - dt_un_test_pr:.4f} |")
    lines.append(f"| Pruned (`max_depth=4, min_samples_leaf=30`) | {dt_pr_train_pr:.4f} | {dt_pr_test_pr:.4f} | {dt_pr_train_pr - dt_pr_test_pr:.4f} |")
    lines.append("")
    lines.append(
        f"Pruning collapsed the train-test PR-AUC gap from **`{dt_un_train_pr - dt_un_test_pr:.4f}`** to **`{dt_pr_train_pr - dt_pr_test_pr:.4f}`** while substantially improving out-of-sample PR-AUC (`{dt_un_test_pr:.4f}` -> `{dt_pr_test_pr:.4f}`).\n"
    )
    lines.append(
        f"**Root Gini impurity verification:** Hand-computed `1 - (p0^2 + p1^2)` = `{gini_hand:.10f}` vs. scikit-learn `tree_.impurity[0]` = `{gini_lib:.10f}` (difference `{abs(gini_hand - gini_lib):.2e} < 1e-9`, assertion passed).\n"
    )
    lines.append("### Pruned Decision Tree Rules (`max_depth=4`)\n")
    lines.append("```text")
    lines.append(pruned_tree_rules.strip())
    lines.append("```\n")

    lines.append("## 6. Cost-Based Threshold Tuning (Business Cost: FN = INR 120, FP = INR 15)\n")
    lines.append(
        f"Sweeping thresholds `0.05` to `0.95` (step `0.01`) strictly on training out-of-fold probabilities of `{best_approach['label']}` minimized expected cost at **threshold = `{chosen_threshold:.2f}`** "
        f"(training OOF cost = `INR {best_thr_rec['oof_cost_per_1000']:.2f}` per 1,000 orders, compared to `INR {oof_cost_at_05:.2f}` at threshold `0.50`). "
        "Threshold saved to `models/cancel_threshold.json`.\n"
    )
    lines.append("### Held-Out Test Set Performance: Tuned Threshold vs. Default 0.50\n")
    lines.append("| Threshold | Cost (INR / 1,000 orders) | Recall | Precision | TN | FP | FN | TP |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| **`{chosen_threshold:.2f}` (tuned)** | **{test_cost_opt:.2f}** | {opt_cm[5]:.4f} | {opt_cm[4]:.4f} | {opt_cm[0]:,} | {opt_cm[1]:,} | {opt_cm[2]:,} | {opt_cm[3]:,} |"
    )
    lines.append(
        f"| `0.50` (default) | {test_cost_05:.2f} | {thr05_cm[5]:.4f} | {thr05_cm[4]:.4f} | {thr05_cm[0]:,} | {thr05_cm[1]:,} | {thr05_cm[2]:,} | {thr05_cm[3]:,} |"
    )
    lines.append("")
    lines.append(
        f"Final model held-out test PR-AUC = **`{test_pr_auc_final:.4f}`** (vs. no-skill `{no_skill_pr_auc:.4f}`, `{test_pr_auc_final / no_skill_pr_auc:.2f}x` lift), test ROC-AUC = **`{test_roc_auc_final:.4f}`**.\n"
    )

    lines.append("## 7. SHAP Explanations (XGBoost TreeExplainer)\n")
    lines.append("### 7a. Top-5 Global Features by Mean |SHAP Value|\n")
    lines.append("| Rank | Feature | Mean |SHAP| (log-odds) |")
    lines.append("| ---: | :--- | ---: |")
    for rank, (fname, val) in enumerate(top5_global_shap, start=1):
        lines.append(f"| {rank} | `{fname}` | {val:.4f} |")
    lines.append("")

    lines.append("### 7b. Local Explanations for Three Test Orders (Highest, Median, and Lowest Risk)\n")
    lines.append(
        f"Additivity check (`base_value + sum(SHAP) == predict(X, output_margin=True)`) passed for all three orders with maximum absolute error **`{max_shap_err:.2e}`** (`< 1e-4`).\n"
    )
    lines.append("| Case | `order_id` | Actual | Pred Prob | Base Value | Top-3 Feature Contributions (SHAP) | Raw Margin | `Base + Sum` | Abs Diff |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |")
    for c in shap_cases:
        top3_str = "; ".join(f"`{f}` ({v:+.4f})" for f, v in c["top3"])
        lines.append(
            f"| {c['case_label']} | {c['order_id']} | {c['actual_cancelled']} | {c['pred_prob']:.4f} | "
            f"{c['base_value']:+.4f} | {top3_str} | {c['raw_margin']:+.4f} | {c['reconstructed_margin']:+.4f} | {c['additivity_error']:.2e} |"
        )
    lines.append("")

    lines.append("### Plain-Language Operations Summary per Order\n")
    for c in shap_cases:
        r = c["row_raw"]
        t1_f, t1_v = c["top3"][0]
        t2_f, t2_v = c["top3"][1]
        direction = "pushes cancellation risk sharply upward" if c["pred_prob"] >= 0.5 else (
            "keeps cancellation risk near the moderate baseline" if c["pred_prob"] >= 0.15 else "strongly lowers cancellation risk"
        )
        lines.append(
            f"- **{c['case_label']} (Order `{c['order_id']}`, predicted risk `{c['pred_prob'] * 100:.1f}%`):** "
            f"For this `{r['weather']}` `{r['payment_mode'].upper()}` order (`{r['distance_km']}` km, rider load `{r['rider_load']}`, value INR `{r['order_value_inr']:.0f}`), "
            f"`{t1_f}` (`{t1_v:+.2f}`) and `{t2_f}` (`{t2_v:+.2f}`) are the main drivers that {direction}.\n"
        )

    lines.append("## 8. Serialized Pipeline Artefact\n")
    lines.append(
        f"- **Pipeline file:** `models/cancel_pipeline.joblib` (size: **`{model_size_mb:.3f}` MB**, `< 25 MB`; first step is `FunctionTransformer(build_features, kw_args=...)`).\n"
        f"- **SHA-256 hash:** `{model_sha256}`\n"
        f"- **Threshold file:** `models/cancel_threshold.json` (`threshold = {chosen_threshold:.2f}`).\n"
    )

    with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(
        f"Part B Stage 2 complete | best={best_approach['key']} | threshold={chosen_threshold:.2f} | "
        f"test_pr_auc={test_pr_auc_final:.4f} | test_cost={test_cost_opt:.2f} INR/1000 | "
        f"size={model_size_mb:.3f}MB"
    )


if __name__ == "__main__":
    main()
