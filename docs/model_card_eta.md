# Model Card — Delivery-Time (ETA) Regression Pipeline

## Model Details
- **Model name & version:** `eta-lasso-v1.0` (`Lasso(alpha=0.012915)` inside scikit-learn `Pipeline`)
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
- **Baseline (training-mean predictor) RMSE:** `14.7496` min
- **Model Test RMSE:** **`4.9142` min** (`66.68%` reduction vs. baseline; target >= 30%)
- **Model Test MAE:** `3.5267` min
- **Model Test R²:** `0.8890`

### Performance by Distance Segment
| Distance Band | Test Orders | Test RMSE (min) |
| :--- | ---: | ---: |
| short (<= 3.0 km) | 950 | 3.5913 |
| medium (3.0 - 6.0 km) | 866 | 4.1523 |
| long (> 6.0 km) | 485 | 5.2284 |
| distance missing | 91 | 13.7972 |

## Limitations
- **Missing GPS distance:** When `distance_km` is missing, median imputation loses the strongest predictor and RMSE rises sharply (~10+ min).
- **Heteroscedastic error spread:** Residual variance widens with trip distance, so long-distance orders (`> 6.0 km`) have wider uncertainty than short trips (`<= 3.0 km`).
- **Missing live traffic signals:** Sudden road closures, festivals, or hyperlocal congestion beyond coarse weather categories are not observed.

## Ethical Considerations
- Displaying a distance-scaled ETA range rather than a single point estimate prevents false precision and avoids penalizing riders when inherent long-trip variance causes minor delays.
- City-level RMSE is balanced across all five cities (~4.7–5.2 min), avoiding systematic under- or over-promising in any specific metro.
