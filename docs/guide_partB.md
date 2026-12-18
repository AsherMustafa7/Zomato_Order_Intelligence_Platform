# Study Guide — Part B: Predictive Modelling (ETA, Cancellation Risk, Neural Challenger)

## What Part B Does
Part B trains three predictive systems on the exact Part A split (`data/train.csv` / `data/test.csv`):
1. **Stage 1 (`scripts/partB_eta.py`):** Predicts `delivery_time_min` (regression, RMSE in minutes).
2. **Stage 2 (`scripts/partB_cancel.py`):** Predicts rare order cancellations (`cancelled == 1`, ~6.5% positive rate) with business-cost thresholding and SHAP explanations.
3. **Stage 3 (`scripts/partB_neural.py`):** Trains a PyTorch MLP challenger (`CancelMLP`) and decides honestly whether it beats Stage 2.

## Key Files to Read
- `src/features.py` — Shared `build_features(df, freq_counts)` mounted as `FunctionTransformer` step 0 of every saved pipeline.
- `scripts/partB_eta.py`, `experiments/experiment_log.csv`, `reports/partB_eta_model.md`
- `scripts/partB_cancel.py`, `models/cancel_threshold.json`, `reports/partB_cancel_risk.md`
- `scripts/partB_neural.py`, `models/cancel_mlp.pt`, `reports/partB_neural_challenger.md`

## Core Concepts You Should Know
1. **Eliminating training-serving skew:** Embedding `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` inside the saved `.joblib` pipeline freezes the training-set restaurant frequencies and guarantees the FastAPI API runs the exact same transformation as offline training.
2. **Full column rank for linear models:** Keeping all one-hot dummies alongside an intercept makes the design matrix rank-deficient (dummy variable trap). Using `OneHotEncoder(drop="first")` gives exact full rank (`32 / 32`).
3. **Why Lasso won Stage 1 (`test_rmse = 4.91 min`, 66.7% below baseline):** Because delivery time is driven primarily by linear effects of distance, prep time, rider load, weather, and peak hour, L1 regularization zeros out noisy features (cuisines, city dummies) while preserving exact linear slopes.
4. **Why PR-AUC and business cost matter in Stage 2:** With 6.5% cancellations, a dummy all-zero model gets 93.5% accuracy while catching nothing. Sweeping thresholds on training out-of-fold probabilities with `INR 120 * FN + INR 15 * FP` drops test cost from `INR 5,574.83` (at 0.50) to `INR 5,380.43` per 1,000 orders (at threshold `0.61`).
5. **Leakage discipline:** Including `refund_issued` and `delivery_time_min` inflated test ROC-AUC to `0.9978` because refunds only happen *after* an order cancels.
6. **Why Stage 2 XGBoost beat Stage 3 PyTorch MLP:** On 9,568 tabular rows, XGBoost achieved higher test PR-AUC (`0.3534` vs. `0.2582`), lower operating cost (`INR 5,380.43` vs. `INR 6,101.59`), exact TreeSHAP additivity (`1.06e-06`), and simpler serving.
