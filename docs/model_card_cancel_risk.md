# Model Card — Order Cancellation-Risk Classifier

## Model Details
- **Model name & version:** `cancel-xgb-v1.0` (`XGBClassifier` with `scale_pos_weight`, selected over Logistic Regression, SMOTE, Random Forest, and a PyTorch MLP challenger)
- **Artefact paths:** `models/cancel_pipeline.joblib`, `models/cancel_threshold.json`
- **Decision threshold:** `0.61` (selected strictly on training out-of-fold probabilities minimizing business cost of INR 120 per FN and INR 15 per FP)

## Intended Use
- **Primary intended use:** Score incoming orders at checkout for cancellation probability (`cancelled == 1`) so operations can send low-friction confirmation prompts or initiate human confirmation calls for high-risk orders before wasting a rider dispatch.
- **Out-of-scope uses:** Must never be used to automatically block, ban, or refuse service to customers without human review, nor to discriminate against payment-mode or city cohorts.

## Training and Evaluation Data
- **Source:** Cleaned Part A split (`9,568` training orders with `6.54%` positive rate; `2,392` test orders with `6.56%` positive rate).
- **Leakage controls:** Explicitly excluded `refund_issued` and `delivery_time_min` (demonstrated in Part B Stage 2 to inflate ROC-AUC to `0.9978` via post-outcome leakage).

## Performance Metrics (Held-Out Test Set, n = 2,392)
- **No-skill PR-AUC baseline:** `0.0656`
- **Model Test PR-AUC:** **`0.3534`** (`5.38x` lift over baseline)
- **Business cost at tuned threshold (`0.61`):** `INR 5380.43` / 1,000 orders (vs. `INR 5574.83` at default `0.50`)

### Per-City Fairness Breakdown (at Threshold `0.61`)
| City | Orders | Positives | Selection Rate | TPR | FPR | Precision |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 518 | 33 | 0.1641 | 0.4848 | 0.1423 | 0.1882 |
| Delhi | 450 | 25 | 0.1444 | 0.5600 | 0.1200 | 0.2154 |
| Hyderabad | 426 | 29 | 0.1596 | 0.5862 | 0.1285 | 0.2500 |
| Mumbai | 525 | 29 | 0.1790 | 0.6207 | 0.1532 | 0.1915 |
| Pune | 473 | 41 | 0.1543 | 0.5366 | 0.1181 | 0.3014 |

- **Demographic Parity Difference:** `0.0346` | **Equal Opportunity Difference:** `0.1358` | **Selection Ratio:** `0.8067`

## Limitations
- **Rare-event variance:** With ~6.5% cancellations (only ~25–40 positive test orders per city), per-city fairness ratios carry noticeable sampling noise.
- **Precision trade-off:** Because a missed cancellation costs 8x a confirmation call (INR 120 vs. INR 15), the cost-optimal threshold intentionally flags more false positives than true positives; interventions must therefore stay lightweight and polite.

## Ethical Considerations
- Cash-on-delivery (`cod`) orders are flagged at higher rates due to higher historical cancellation rates; confirmation messages must be framed as helpful delivery checks rather than accusatory friction to avoid alienating cash-reliant customers.
- High-risk orders (`p >= 0.76`) route to human support confirmation rather than automated cancellation, preserving human oversight over customer-impacting decisions.
