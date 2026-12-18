# Part B, Stage 1 — Delivery-Time (ETA) Regression Model

## 1. Problem Framing and Success Criterion

- **Business objective:** Show customers a reliable delivery-time estimate at checkout so expectations match actual arrival.
- **ML formulation:** Supervised tabular regression predicting continuous `delivery_time_min` (minutes).
- **Primary metric:** Root Mean Squared Error (RMSE, in minutes), which penalises large late-delivery misses more heavily than MAE.
- **Mean-predictor baseline:** Always predicting the training-set mean (`53.9166` min) yields a reporting test RMSE of **`14.7496` min**.
- **Success criterion:** Achieve at least a **30% RMSE reduction** relative to baseline (test RMSE `<= 10.3247` min).
- **Final outcome (`FINAL` row of `experiments/experiment_log.csv`):** `Lasso` achieved test RMSE = **`4.9142` min** (MAE = `3.5267` min, R² = `0.8890`), a **`66.68%`** reduction over baseline — **MET**.

## 2. Feature Engineering, Design-Matrix Rank, and Leakage Register

All engineered features are produced by `build_features(df, freq_counts)` inside `src/features.py`, mounted as the first step of every saved pipeline via `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`. Because `freq_counts` counts training orders per `restaurant_id` without using any target label, computing it once on `data/train.csv` and embedding it in the serialized pipeline is leak-free and prevents training-serving skew.

**Full-column-rank verification (linear-family design matrix with `OneHotEncoder(drop="first", handle_unknown="ignore")`):** `np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))` = **`32`** vs. `X.shape[1] + 1` = **`32`** (full rank confirmed).

**Dropped baseline categories (linear-family models):** `city` -> `Bengaluru`, `weather` -> `clear`, `payment_mode` -> `card`, `cuisine` -> `Biryani`, `distance_band` -> `long`.

### Leakage Register and Feature Availability Decisions

| Column in `orders.csv` | Status | Rationale |
| :--- | :--- | :--- |
| `order_id` | Excluded | Arbitrary sequential identifier; no causal signal and risks memorisation. |
| `customer_id` | Excluded | High-cardinality entity ID; excluded to avoid overfitting individual customers. |
| `restaurant_id` (raw) | Replaced | Replaced by target-free training frequency (`restaurant_freq`) and joined static metadata (`cuisine`, `rating`, `avg_prep_min`, `price_tier`). |
| `order_ts` (raw) | Replaced | Replaced by `hour`, `is_peak_hour` (19–21), `hour_sin`, and `hour_cos`. |
| `is_value_outlier` | Excluded | Part A audit flag derived from `order_value_inr`; redundant with basket value and omitted from serving payload. |
| `delivery_time_min` | Excluded (Target) | Stage 1 regression target itself. |
| `cancelled` | Excluded (Leakage) | Post-order outcome unknown when quoting ETA at checkout. |
| `refund_issued` | Excluded (Leakage) | Post-outcome financial event recorded only after delivery/cancellation. |
| `prep_time_min` | **Kept** | Real-time kitchen preparation estimate emitted by the merchant POS/kitchen load system at order checkout; passed in Part E serving requests. |
| `rider_load` | **Kept** | Active concurrent orders assigned to the dispatch fleet from live dispatch telemetry at checkout; passed in Part E serving requests. |

## 3. Linear Regression and K-Nearest Neighbours

5-fold CV RMSE for OLS Linear Regression: **`4.7965` ± `0.1450` min** (ETA validation RMSE: `4.7902` min).

### Three Largest OLS Coefficients (by Absolute Value)

| Rank | Feature | Coefficient (min) | Interpretation |
| ---: | :--- | ---: | :--- |
| 1 | `weather_heavy_rain` | +14.0762 | One-hot dummy for `weather == heavy_rain`: difference of +14.08 min relative to baseline category `clear`. |
| 2 | `distance_km` | +11.3172 | Numeric (standardized): +1 SD (2.71 units) changes predicted ETA by +11.32 min (about +4.17 min per raw unit), holding other features constant. |
| 3 | `weather_rain` | +6.0254 | One-hot dummy for `weather == rain`: difference of +6.03 min relative to baseline category `clear`. |

### KNN 5-Fold Cross-Validation RMSE Across Odd `k` (3 to 31)

| `k` | Mean CV RMSE (min) | Std CV RMSE (min) |
| ---: | ---: | ---: |
| 3 | 7.9101 | 0.2293 |
| 5 | 7.4836 | 0.2439 |
| 7 | 7.3000 | 0.2601 |
| 9 | 7.2284 | 0.2537 |
| 11 | 7.1882 | 0.2571 |
| 13 | 7.1870 | 0.2606 |
| 15 **(best)** | 7.1866 | 0.2651 |
| 17 | 7.1933 | 0.2550 |
| 19 | 7.2033 | 0.2584 |
| 21 | 7.2071 | 0.2532 |
| 23 | 7.2200 | 0.2482 |
| 25 | 7.2377 | 0.2479 |
| 27 | 7.2545 | 0.2451 |
| 29 | 7.2677 | 0.2505 |
| 31 | 7.2887 | 0.2508 |

## 4. Regularisation: Ridge, Lasso, and ElasticNet

| Model | Best Penalty Params | Mean CV RMSE (min) | Std CV RMSE (min) | ETA Val RMSE (min) |
| :--- | :--- | ---: | ---: | ---: |
| Ridge | `alpha=2.1544` | 4.7965 | 0.1454 | 4.7895 |
| Lasso | `alpha=0.012915` | 4.7937 | 0.1474 | 4.7825 |
| ElasticNet (GridSearchCV) | `alpha=0.003594, l1_ratio=0.8` | 4.7956 | 0.1466 | 4.7865 |

**Lasso sparsity at `alpha=0.012915`:** Lasso set **`10`** of `31` coefficients exactly to zero: `items`, `price_tier`, `hour_sin`, `hour_cos`, `city_Mumbai`, `city_Pune`, `payment_mode_cod`, `payment_mode_wallet`, `cuisine_Pizza`, `distance_band_short`. A zeroed dummy variable indicates no statistically distinguishable difference from its dropped baseline category once other predictors are accounted for.

**Why Lasso zeros coefficients while Ridge cannot:** Lasso's L1 penalty (`alpha * sum(|w_j|)`) has a non-differentiable corner at zero whose diamond-shaped constraint boundary intersects squared-error contours directly on coordinate axes, setting weak weights exactly to `0`. Ridge's L2 penalty (`alpha * sum(w_j^2)`) has a smooth spherical constraint boundary whose gradient shrinks proportionally to `w_j`, pulling coefficients arbitrarily close to zero without ever reaching exact zero.

## 5. Tree Ensembles, Early Stopping, and Feature Importance

- **Random Forest OOB vs. Validation R² (80/20 ETA split, seed 42):** OOB R² = **`0.8681`**, ETA Validation R² = **`0.8649`** (Val RMSE = `5.2592` min), and reporting test R² = `0.8653` (reporting only, excluded from `experiment_log.csv`). Close agreement between OOB R² and validation R² confirms that out-of-bag predictions provide an honest internal generalization estimate.
- **XGBoost early stopping (evaluated only on the 20% ETA validation split, never inside CV):** Stopped at `best_iteration = 196` (`n_estimators = 197`), achieving ETA Validation RMSE = **`4.9168` min** (equivalent fixed-tree 5-fold CV RMSE = `4.9322` ± `0.1373` min).

### Random Forest Top-5 Features: Impurity vs. Permutation Importance

| Rank | Impurity-Based Feature | Impurity Importance | Permutation-Based Feature | Permutation Importance (RMSE drop, min) |
| ---: | :--- | ---: | :--- | ---: |
| 1 | `distance_km` | 0.6547 | `distance_km` | 10.2209 |
| 2 | `prep_time_min` | 0.1492 | `prep_time_min` | 3.2665 |
| 3 | `distance_x_rain` | 0.0586 | `distance_x_rain` | 1.5441 |
| 4 | `rider_load` | 0.0271 | `rider_load` | 0.7426 |
| 5 | `is_peak_hour` | 0.0228 | `is_peak_hour` | 0.7170 |

Impurity-based importance and permutation importance can disagree because impurity importance is computed in-sample on training splits and favors continuous or high-cardinality features with many split points, whereas permutation importance measures true out-of-sample error increase on validation data and can split credit across correlated features (such as `distance_km` and `distance_x_rain`).

## 6. Validation Protocol, Hyperparameter Tuning, and Experiment Log

Every model family was compared strictly via 5-fold CV and the single 80/20 ETA validation split (`data/train.csv` SHA-256: `074f6298b4c02ca670deee802549323b2545f3211f28fb55f6262017b5ce29de`). Exhaustive `GridSearchCV` was run on ElasticNet (30 configurations) and Random Forest (12 configurations); `RandomizedSearchCV` sampled 24 configurations for XGBoost (without `early_stopping_rounds` inside CV). All **16** runs are recorded in `experiments/experiment_log.csv`, with test metrics populated exclusively in the single `FINAL` row (`Lasso`, chosen from `RUN-04` by lowest `cv_rmse_mean = 4.7937` min).

## 7. Residual and Segment Error Analysis (Held-Out Test Set)

- **Overall residual distribution (`actual - predicted`):** mean = `-0.0484` min (near zero, indicating minimal systematic bias), std = `4.9150` min, RMSE = `4.9142` min, MAE = `3.5267` min, R² = `0.8890`.

### 7a. Test RMSE and Residuals by City

| City | Orders | Test RMSE (min) | Residual Mean (min) | Residual Std (min) |
| :--- | ---: | ---: | ---: | ---: |
| Bengaluru | 518 | 4.6162 | +0.0524 | 4.6204 |
| Delhi | 450 | 4.7384 | +0.0760 | 4.7431 |
| Hyderabad | 426 | 4.9210 | -0.0238 | 4.9268 |
| Mumbai | 525 | 4.8186 | +0.0219 | 4.8232 |
| Pune | 473 | 5.4630 | -0.3773 | 5.4558 |

### 7b. Test RMSE and Residuals by Distance Band (Cut Points: 3.0 km and 6.0 km)

| Distance Band | Orders | Test RMSE (min) | Residual Mean (min) | Residual Std (min) |
| :--- | ---: | ---: | ---: | ---: |
| short (<= 3.0 km) | 950 | 3.5913 | -0.1783 | 3.5887 |
| medium (3.0 - 6.0 km) | 866 | 4.1523 | -0.0557 | 4.1544 |
| long (> 6.0 km) | 485 | 5.2284 | +0.0174 | 5.2338 |
| distance missing | 91 | 13.7972 | +1.0270 | 13.8352 |

**Heteroscedasticity (widening error spread):** Residual standard deviation increases monotonically across distance bands (short: `3.59` min -> medium: `4.15` min -> long: `5.23` min), confirming that travel uncertainty widens with route length. In the customer app, ETA should therefore be displayed as a distance-scaled time range (for example, ±4 min on short trips and ±8 min on long trips) rather than a single false-precision minute value.

**Business translation and limitations:** For a typical order, our ETA estimate is off by about **3.5 minutes** (MAE) with an RMSE of **4.9 minutes**, beating the baseline by **66.7%**. However, the model's least reliable segment is orders with missing GPS distance (`distance missing`, RMSE = **13.80 min**), where median imputation loses the single strongest predictor; long-distance trips (`> 6.0 km`, RMSE = **5.23 min**) also exhibit higher variance because live traffic incidents and rider route deviations are not captured in static checkout features.

## 8. Serialized Pipeline Artefact

- **File:** `models/eta_pipeline.joblib` (size: **`0.003` MB**, well under the 25 MB limit; saved with `compress=3`).
- **SHA-256 hash:** `6f3eb2f63ac3cbb3a2549efa496b4e01efea89f6d81d7b8f8ec7389a3ced9353`
- **Reload verification (5 rows of `data/test.csv`):** Loaded cleanly and matched offline predictions within `1e-9` (sample predictions: `[49.39, 57.13, 58.79, 35.47, 58.68]`).
- **Security warning:** Serialized `.joblib` / pickle model files can execute arbitrary code during deserialization; **never load a model file from an untrusted source**, and verify its SHA-256 checksum before serving.
