# Part B, Stage 2 — Cancellation-Risk Classifier for a Rare Event

## 1. Framing and Class-Imbalance Diagnostics

- **Positive class:** `cancelled == 1` (order cancelled before delivery).
- **Training set (`data/train.csv`):** `8,942` non-cancelled (`0`), `626` cancelled (`1`) — positive rate = **`0.0654`** (`6.54%`).
- **Test set (`data/test.csv`):** `2,235` non-cancelled (`0`), `157` cancelled (`1`) — positive rate = **`0.0656`** (`6.56%`).
- **Dummy ('never cancelled') accuracy on test set:** **`0.9344`** (`93.44%`, with 0% recall).
- **No-skill Precision-Recall AUC:** **`0.0656`** (equal to the positive prevalence).
- **Why accuracy and ROC-AUC are poor headline metrics here:** Accuracy is misleading because a useless all-zero classifier scores 93.5% while catching zero cancellations, and ROC-AUC can appear optimistically high on rare events because its false-positive rate divides false alarms by the huge negative class (~93.5% of orders). Precision-Recall AUC focuses directly on precision and recall of the rare positive class, directly reflecting the trade-off between catching cancellations and avoiding excessive confirmation calls.

## 2. Leakage Audit with Evidence

Training a plain logistic regression with `refund_issued` and `delivery_time_min` included yielded a reporting test ROC-AUC of **`0.9978`** — an artificially inflated score driven almost entirely by `refund_issued`, which is recorded only *after* an order cancels. Neither `refund_issued` nor `delivery_time_min` exists at order placement time, so both are removed immediately and excluded from every downstream Stage 2, Stage 3, and Part E model.

| Column in `orders.csv` | Stage 2 Status | Rationale |
| :--- | :--- | :--- |
| `order_id`, `customer_id` | Excluded | Identifiers with no generalizable risk signal. |
| `restaurant_id` (raw), `order_ts` (raw) | Replaced | Replaced by `restaurant_freq`, joined restaurant metadata, and cyclical hour features. |
| `is_value_outlier` | Excluded | Part A audit flag omitted from serving payload. |
| `cancelled` | Excluded (Target) | Stage 2 binary target. |
| `refund_issued` | Excluded (Severe Leakage) | Post-outcome financial event; caused leaky ROC-AUC of 0.9978. |
| `delivery_time_min` | Excluded (Post-Outcome Leakage) | Actual delivery duration is unknown at order placement time. |
| `prep_time_min` | **Kept** | Consistent with Stage 1: kitchen POS prep quote is available at checkout. |
| `rider_load` | **Kept** | Consistent with Stage 1: live fleet dispatch load is available at checkout. |

## 3. Logistic Regression: Default vs. Class-Weighted (Threshold 0.50)

| Model | TN | FP | FN | TP | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (default) | 2,227 | 8 | 144 | 13 | 0.6190 | 0.0828 | 0.1461 |
| Logistic Regression (`class_weight='balanced'`) | 1,646 | 589 | 42 | 115 | 0.1634 | 0.7325 | 0.2671 |

Hand-computed precision, recall, and F1 from `(TN, FP, FN, TP)` matched scikit-learn library values to `< 1e-12` (assertions passed for both models).

### Five Sample Test Orders: Predicted Probabilities vs. Hard 0.50 Class Predictions (Default LR)

| `order_id` | Actual `cancelled` | Predicted Probability `P(cancel)` | Hard Class (`>= 0.50`) |
| ---: | ---: | ---: | ---: |
| 107441 | 0 | 0.0000 | 0 |
| 109392 | 0 | 0.0364 | 0 |
| 101997 | 0 | 0.5085 | 1 |
| 105510 | 1 | 0.6885 | 1 |
| 108498 | 1 | 0.8194 | 1 |

## 4. Five-Approach Stratified 5-Fold Cross-Validation Comparison

All five approaches share identical stratified 5-fold splits (`shuffle=True, random_state=42`). SMOTE runs strictly inside each training fold via `imblearn.pipeline.Pipeline`; validation folds and `data/test.csv` are never oversampled. XGBoost uses `scale_pos_weight = 14.2843` (`neg / pos` on training labels).

| Approach | CV Precision | CV Recall | CV F1 | CV PR-AUC (Mean) | CV PR-AUC (Std) | CV ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) Logistic Regression (default) | 0.4894 | 0.0495 | 0.0894 | 0.2631 | 0.0353 | 0.7790 |
| (b) Logistic Regression (class_weight='balanced') | 0.1531 | 0.6854 | 0.2502 | 0.2514 | 0.0299 | 0.7767 |
| (c) Logistic Regression + SMOTE (imblearn Pipeline) | 0.1539 | 0.6870 | 0.2514 | 0.2545 | 0.0304 | 0.7755 |
| (d) Random Forest (class_weight='balanced') | 0.2043 | 0.5240 | 0.2937 | 0.2503 | 0.0333 | 0.7725 |
| (e) XGBoost (scale_pos_weight) **(selected)** | 0.1681 | 0.6550 | 0.2674 | 0.2749 | 0.0304 | 0.7831 |

**Selection note (honest near-tie):** The top two approaches — `(e) XGBoost (scale_pos_weight)` (`PR-AUC = 0.2749 ± 0.0304`) and `(a) Logistic Regression (default)` (`PR-AUC = 0.2631 ± 0.0353`) — differ by `0.0118`, which is smaller than one fold standard deviation (`0.0304`). As required by the selection rule, we still select **`(e) XGBoost (scale_pos_weight)`** by highest mean CV PR-AUC.

## 5. Interpretable Decision Tree, Pruning, and Root Gini Check

| Decision Tree Variant | Train PR-AUC | Test PR-AUC | Train-Test Gap |
| :--- | ---: | ---: | ---: |
| Unpruned (`max_depth=None`) | 1.0000 | 0.0796 | 0.9204 |
| Pruned (`max_depth=4, min_samples_leaf=30`) | 0.2136 | 0.2102 | 0.0034 |

Pruning collapsed the train-test PR-AUC gap from **`0.9204`** to **`0.0034`** while substantially improving out-of-sample PR-AUC (`0.0796` -> `0.2102`).

**Root Gini impurity verification:** Hand-computed `1 - (p0^2 + p1^2)` = `0.1222916096` vs. scikit-learn `tree_.impurity[0]` = `0.1222916096` (difference `1.11e-16 < 1e-9`, assertion passed).

### Pruned Decision Tree Rules (`max_depth=4`)

```text
|--- distance_km <= 1.517
|   |--- payment_mode_cod <= 0.500
|   |   |--- order_value_inr <= 0.021
|   |   |   |--- rider_load <= 0.361
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.361
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.021
|   |   |   |--- rider_load <= 1.073
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.073
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.500
|   |   |--- rider_load <= 1.784
|   |   |   |--- order_value_inr <= 0.049
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.049
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.784
|   |   |   |--- order_value_inr <= -0.069
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.069
|   |   |   |   |--- class: 1
|--- distance_km >  1.517
|   |--- rider_load <= 0.361
|   |   |--- payment_mode_cod <= 0.500
|   |   |   |--- order_value_inr <= -0.001
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.001
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.500
|   |   |   |--- order_value_inr <= -0.159
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.159
|   |   |   |   |--- class: 0
|   |--- rider_load >  0.361
|   |   |--- order_value_inr <= -0.268
|   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.268
|   |   |   |--- cuisine_Pizza <= 0.500
|   |   |   |   |--- class: 0
|   |   |   |--- cuisine_Pizza >  0.500
|   |   |   |   |--- class: 0
```

## 6. Cost-Based Threshold Tuning (Business Cost: FN = INR 120, FP = INR 15)

Sweeping thresholds `0.05` to `0.95` (step `0.01`) strictly on training out-of-fold probabilities of `(e) XGBoost (scale_pos_weight)` minimized expected cost at **threshold = `0.61`** (training OOF cost = `INR 5650.08` per 1,000 orders, compared to `INR 5886.81` at threshold `0.50`). Threshold saved to `models/cancel_threshold.json`.

### Held-Out Test Set Performance: Tuned Threshold vs. Default 0.50

| Threshold | Cost (INR / 1,000 orders) | Recall | Precision | TN | FP | FN | TP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`0.61` (tuned)** | **5380.43** | 0.5541 | 0.2260 | 1,937 | 298 | 70 | 87 |
| `0.50` (default) | 5574.83 | 0.6815 | 0.1795 | 1,746 | 489 | 50 | 107 |

Final model held-out test PR-AUC = **`0.3534`** (vs. no-skill `0.0656`, `5.38x` lift), test ROC-AUC = **`0.8032`**.

## 7. SHAP Explanations (XGBoost TreeExplainer)

### 7a. Top-5 Global Features by Mean |SHAP Value|

| Rank | Feature | Mean |SHAP| (log-odds) |
| ---: | :--- | ---: |
| 1 | `rider_load` | 0.4430 |
| 2 | `payment_mode_cod` | 0.4002 |
| 3 | `distance_km` | 0.3932 |
| 4 | `order_value_inr` | 0.3829 |
| 5 | `promo_used` | 0.1981 |

### 7b. Local Explanations for Three Test Orders (Highest, Median, and Lowest Risk)

Additivity check (`base_value + sum(SHAP) == predict(X, output_margin=True)`) passed for all three orders with maximum absolute error **`1.06e-06`** (`< 1e-4`).

| Case | `order_id` | Actual | Pred Prob | Base Value | Top-3 Feature Contributions (SHAP) | Raw Margin | `Base + Sum` | Abs Diff |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| Highest predicted risk | 107570 | 1 | 0.9403 | +0.0545 | `distance_km` (+0.7608); `weather_heavy_rain` (+0.6640); `payment_mode_cod` (+0.4888) | +2.7566 | +2.7566 | 1.06e-06 |
| Median predicted risk | 111977 | 0 | 0.3047 | +0.0545 | `items` (-0.6245); `order_value_inr` (+0.5948); `promo_used` (-0.4310) | -0.8249 | -0.8249 | 3.09e-07 |
| Lowest predicted risk | 104266 | 0 | 0.0388 | +0.0545 | `rider_load` (-0.9986); `promo_used` (-0.5381); `avg_prep_min` (-0.4890) | -3.2097 | -3.2097 | 8.23e-07 |

### Plain-Language Operations Summary per Order

- **Highest predicted risk (Order `107570`, predicted risk `94.0%`):** For this `heavy_rain` `COD` order (`10.66` km, rider load `3.0`, value INR `1353`), `distance_km` (`+0.76`) and `weather_heavy_rain` (`+0.66`) are the main drivers that pushes cancellation risk sharply upward.

- **Median predicted risk (Order `111977`, predicted risk `30.5%`):** For this `clear` `WALLET` order (`3.96` km, rider load `4.0`, value INR `16530`), `items` (`-0.62`) and `order_value_inr` (`+0.59`) are the main drivers that keeps cancellation risk near the moderate baseline.

- **Lowest predicted risk (Order `104266`, predicted risk `3.9%`):** For this `clear` `WALLET` order (`nan` km, rider load `0.0`, value INR `919`), `rider_load` (`-1.00`) and `promo_used` (`-0.54`) are the main drivers that strongly lowers cancellation risk.

## 8. Serialized Pipeline Artefact

- **Pipeline file:** `models/cancel_pipeline.joblib` (size: **`0.045` MB**, `< 25 MB`; first step is `FunctionTransformer(build_features, kw_args=...)`).
- **SHA-256 hash:** `718f161071b76be88593a0f276be71d79f5eaeca1755071ba9ce313f3502c481`
- **Threshold file:** `models/cancel_threshold.json` (`threshold = 0.61`).
