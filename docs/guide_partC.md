# Study Guide — Part C: Customer Segmentation, Anomaly Detection, and Recommendation

## What Part C Does
Part C builds three unsupervised / collaborative intelligence components: customer segmentation on `customers.csv`, abnormal-basket detection on cleaned orders, and an item-based collaborative filtering recommender on `interactions.csv`.

## Key Files to Read
- `src/recommender.py` — Exact mean-centred item-item cosine collaborative filter (`ItemBasedCF`).
- `scripts/partC_customer_intelligence.py` — Runs K-Means + Dunn index + PCA, anomaly detection + sensitivity sweep, and CF evaluation.
- `reports/partC_customer_intelligence.md` — Complete tables and business recommendations.

## Core Concepts You Should Know
1. **Choosing `K = 3` with WCSS + Dunn Index:** Standardising all four behavioural features prevents `avg_order_value_inr` (hundreds of rupees) from dominating `promo_share` (0 to 1). At `K = 3`, WCSS shows a sharp elbow (`900.6`) and the Dunn index peaks (`0.3342`), cleanly recovering the three segments: *Occasional Budget Diners*, *High-Frequency Promo Hunters*, and *Premium Late-Night Spenders*.
2. **PCA limits:** Three components explain >= 95% of variance (`sum == 1.000000`). PCA is useful for visualizing cluster centroids in 2D, but linear orthogonal axes mix raw behavioural variables and are harder for marketing teams to act on directly.
3. **Anomaly detection & Z-score masking:** Z-score (`|z| > 3`) achieved F1 = `1.0000` and Isolation Forest (`contamination=0.01`) achieved F1 = `0.9750` against `anomaly_truth.csv`. Even though `order_value_inr` has high skewness (`10.58`), masking did not hide the injected baskets because they represent only 1% of orders and sit 15x–40x above normal orders.
4. **Item-based collaborative filtering:** On a `91.8%` sparse `3,000 x 80` rating matrix, mean-centring each user's ratings removes user leniency bias, and top-10 positive-similarity restaurant neighbours lower test RMSE from `1.1751` (global mean) to `1.0055`. Refitting on all ratings produces clean, unrated top-5 lists for users 1, 2, and 3.
