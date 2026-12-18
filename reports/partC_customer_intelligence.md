# Part C — Customer Segmentation, Anomaly Detection, and Restaurant Recommendation

## 1. Customer Segmentation (K-Means on Standardised Behavioural Features)

The four behavioural columns of `data/customers.csv` (`1,800` rows) — `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` — were standardised with `StandardScaler` and clustered with `KMeans(n_init=10, random_state=42)` for `K = 2` to `7`.

| `K` | WCSS (Inertia) | Dunn Index (min inter / max intra) |
| ---: | ---: | ---: |
| 2 | 3587.04 | 0.1740 |
| 3 **(chosen)** | 900.64 | 0.3342 |
| 4 | 811.79 | 0.0108 |
| 5 | 741.75 | 0.0138 |
| 6 | 702.15 | 0.0282 |
| 7 | 667.21 | 0.0282 |

**Choice of `K = 3`:** Moving from `K = 2` to `K = 3` cuts WCSS sharply by **`74.9%`** (`3587.0` -> `900.6`), whereas adding a fourth cluster (`K = 3` -> `K = 4`) reduces WCSS by only **`9.9%`** (`900.6` -> `811.8`), forming a textbook elbow at `K = 3`. Simultaneously, the Dunn index peaks at `K = 3` (`0.3342` vs. `0.1740` at `K = 2` and `0.0108` at `K = 4`), confirming the best balance of compact clusters and inter-cluster separation.

## 2. Segment Profiles and PCA Dimensionality Reduction

| Cluster | Business Name | Size (% of Customers) | Mean Monthly Orders | Mean Order Value (INR) | Mean Promo Share | Mean Late-Night Share | Recommended Action |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | **Occasional Budget Diners** | 842 (46.8%) | 3.06 | 280.62 | 0.101 | 0.054 | Run targeted weekday re-engagement offers (e.g., INR 50 off on 2nd order of the month) to build ordering habit without eroding full-price margins. |
| 2 | **High-Frequency Promo Hunters** | 620 (34.4%) | 9.01 | 421.31 | 0.451 | 0.097 | Shift from blanket coupons to tiered loyalty milestones or Gold subscription nudges to retain order frequency while lowering promo spend per order. |
| 0 | **Premium Late-Night Spenders** | 338 (18.8%) | 5.08 | 647.27 | 0.150 | 0.402 | Prioritize late-night fleet availability (after 10 PM) and showcase curated high-tier restaurants with priority dispatch guarantees. |

### 2a. PCA Explained Variance Ratio

| Principal Component | Explained Variance Ratio | Cumulative Explained Variance |
| :--- | ---: | ---: |
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

- **Variance sum assertion:** `sum(explained_variance_ratio_)` = `1.000000` (equals `1.0` within `1e-6`, passed).
- **Components needed for >= 95% variance:** **`3`** components (cumulative variance = `97.24%`).

### 2b. Cluster Centroids in 2D PCA Space

| Cluster | Business Name | PC1 | PC2 |
| ---: | :--- | ---: | ---: |
| 1 | Occasional Budget Diners | -1.5106 | +0.0398 |
| 2 | High-Frequency Promo Hunters | +1.2697 | -1.2700 |
| 0 | Premium Late-Night Spenders | +1.4340 | +2.2305 |

**Limitation of PCA on these customer data:** PCA only finds linear orthogonal combinations maximizing overall variance, so it can obscure non-linear customer behaviours and cannot guarantee optimal class separation when cluster structure lies along low-variance directions. Additionally, the composite principal axes mix all four behavioural variables together, making PC1 and PC2 harder for marketing stakeholders to act on directly than raw metrics such as monthly order count or promo share.

## 3. Anomaly Detection on Cleaned Orders (`11,960` Rows)

Evaluated against `data/anomaly_truth.csv` (`120` injected extreme-basket anomalies present after Part A cleaning; missing numeric inputs imputed with column medians).

| Method | Flagged Count | True Positives | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| (a) Z-score (`|z| > 3` on `order_value_inr`) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule (`1.5 * IQR` on `order_value_inr`) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| (c) Isolation Forest (`contamination=0.01`, 5 features) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Isolation Forest Contamination Sensitivity and Z-Score Limits

| Contamination | Flagged Count | True Positives | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.020 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Deployment choice and Z-score limits (98 words):** Based on our evaluation table, we would deploy the Z-score rule (`|z| > 3` on `order_value_inr`) (F1 = 1.0000), paired with Isolation Forest (`contamination=0.01`, F1 = 0.9750) when multi-feature anomalies beyond basket value matter. A z-score rule fails under strong skewness or when many extreme values inflate the mean and standard deviation (masking), pushing real anomalies below |z| = 3. Although `order_value_inr` is heavily right-skewed here (Part A skewness = 10.58), the injected baskets are only 1% of orders and sit 15x–40x above normal baskets, so masking does not hide them (Z-score precision = 1.0000, recall = 1.0000).

## 5. Item-Based Collaborative Filtering (`data/interactions.csv`)

- **Matrix sparsity:** `19,694` ratings across the `3,000 x 80` panel = **`0.9179`** (`91.79%` sparse; `0.9178` over `2,996` active users x `80` restaurants).
- **Neighbour rule:** Training-only 80/20 holdout (seed 42), user mean-centering (unrated = 0), item-item cosine similarity, top `k = 10` positively correlated neighbours rated by user `u` (ties broken by smaller `restaurant_id`), fallback to user mean or global training mean.

| Predictor | Held-Out Test RMSE |
| :--- | ---: |
| (i) Global-mean predictor (`mean = 2.9384`) | 1.1751 |
| (ii) Item-based collaborative filtering (`k <= 10`, positive sim) | **1.0055** |

**Why item-based CF achieves lower RMSE (`1.0055` vs. `1.1751`):** Even though the matrix is `91.8%` sparse, having only 80 restaurants means each restaurant averages ~246 ratings, providing dense enough item-item overlaps to capture users' underlying cuisine preferences that a single global average completely ignores.

### Top-5 Recommended Restaurants (Refit on All Interactions, Excluding Already Rated)

#### User `1` (7 existing ratings, user mean = `2.1429`)

| Rank | `restaurant_id` | Cuisine | Predicted Rating |
| ---: | ---: | :--- | ---: |
| 1 | 71 | Chinese | 2.469076 |
| 2 | 58 | Chinese | 2.343936 |
| 3 | 56 | Biryani | 2.288605 |
| 4 | 46 | Biryani | 2.282392 |
| 5 | 6 | Chinese | 2.278685 |

#### User `2` (6 existing ratings, user mean = `3.0000`)

| Rank | `restaurant_id` | Cuisine | Predicted Rating |
| ---: | ---: | :--- | ---: |
| 1 | 42 | Biryani | 4.781524 |
| 2 | 68 | Biryani | 4.723649 |
| 3 | 10 | Chinese | 4.698831 |
| 4 | 8 | Chinese | 4.680101 |
| 5 | 59 | Biryani | 4.644614 |

#### User `3` (3 existing ratings, user mean = `2.6667`)

| Rank | `restaurant_id` | Cuisine | Predicted Rating |
| ---: | ---: | :--- | ---: |
| 1 | 1 | Desserts | 4.000000 |
| 2 | 11 | Pizza | 4.000000 |
| 3 | 12 | Pizza | 4.000000 |
| 4 | 13 | Pizza | 4.000000 |
| 5 | 14 | Desserts | 4.000000 |
