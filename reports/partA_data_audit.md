# Part A — Data Foundation and Statistical Audit

## 1. Cleaning Pipeline Audit Log

Raw `data/orders.csv` is loaded with `keep_default_na=False, na_values=[""]` so literal `"NA"` entries in `weather` remain text until Cleaning Step 2. All splitting (80/20 stratified on `cancelled`, seed 42) occurs strictly before outlier fencing, imputation, exploratory statistics, and hypothesis tests; test rows are never used to fit any median, mode, fence, skewness, or test statistic.

| Step | Action | Row Count | Missing Cells (`distance_km`, `prep_time_min`, `rider_load`, `weather`) | Notes |
| :--- | :--- | ---: | ---: | :--- |
| Raw input | Load raw orders.csv (keep_default_na=False, na_values=['']) | 12,400 | 1,245 | Literal 'NA' in weather still stored as text |
| Cleaning Step 1 | Remove exact duplicate rows (keep first) | 12,000 | 1,200 | Removed 400 exact duplicate rows |
| Cleaning Step 2 | Standardise city strings; convert weather 'NA' to NaN | 12,000 | 1,440 | Converted 240 literal 'NA' weather entries to missing |
| Cleaning Step 3 | Parse order_value_inr to float and order_ts with two explicit formats | 12,000 | 1,440 | Parsed 1200 'INR ...' text values and all timestamps |
| Cleaning Step 4 | Remove impossible values (items == 0 or distance_km < 0) | 11,960 | 1,437 | Removed 40 rows (25 items==0, 15 distance_km<0); extreme baskets preserved for Part C |
| Task 4a: Outlier flagging | Add is_value_outlier using training-set IQR fences (rows kept intact) | 11,960 | 1,437 | Train flagged: 124 / 9568; Test flagged: 30 / 2392 (fences: [-589.00, 2059.00]) |
| Task 4b: Train-only imputation | Impute numeric medians & weather mode learned on train only | 11,960 | 0 | Medians: distance_km=3.56, prep_time_min=18.2, rider_load=2.0; mode weather='clear' |

**Cleaned row count:** `11,960` (training set: `9,568`, test set: `2,392`). All post-cleaning assertions passed.

**Outlier flagging summary (training IQR fences only):** Q1 = INR 404.00, Q3 = INR 1066.00, IQR = INR 662.00, fences = [INR -589.00, INR 2059.00]. Flagged rows kept intact: **124** in `data/train.csv` and **30** in `data/test.csv`.

**Imputation summary (training statistics only):** `distance_km` median = 3.56, `prep_time_min` median = 18.2, `rider_load` median = 2.0, `weather` mode = `clear`. Remaining missing values in `data/train_imputed.csv` and `data/test_imputed.csv`: **0**.

## 2. Relational Merge Integrity and Pandas vs. NumPy Verification

`data/train_imputed.csv` (`9,568` rows) was left-joined with `data/restaurants.csv` (`indicator="_merge_restaurant"`) and `data/customers.csv` (with `customers.city` dropped to avoid duplicate city columns, `indicator="_merge_customer"`). Rows with `left_only` in `_merge_restaurant`: **0**; in `_merge_customer`: **0**.

### 2a. Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather (Training Set)

| City | Weather | Order Count | Mean Delivery Time (min) | Cancellation Rate |
| :--- | :--- | ---: | ---: | ---: |
| Bengaluru | clear | 1,332 | 51.6830 | 0.0593 |
| Bengaluru | heavy_rain | 140 | 65.6164 | 0.1643 |
| Bengaluru | rain | 420 | 57.9879 | 0.0524 |
| Delhi | clear | 1,304 | 51.3877 | 0.0521 |
| Delhi | heavy_rain | 149 | 64.7141 | 0.1342 |
| Delhi | rain | 409 | 57.2132 | 0.0465 |
| Hyderabad | clear | 1,249 | 51.4180 | 0.0568 |
| Hyderabad | heavy_rain | 119 | 65.8387 | 0.1176 |
| Hyderabad | rain | 365 | 56.6504 | 0.0630 |
| Mumbai | clear | 1,502 | 51.4955 | 0.0732 |
| Mumbai | heavy_rain | 186 | 64.6113 | 0.1344 |
| Mumbai | rain | 431 | 58.1499 | 0.0742 |
| Pune | clear | 1,372 | 51.6214 | 0.0510 |
| Pune | heavy_rain | 162 | 67.6938 | 0.1605 |
| Pune | rain | 428 | 57.2152 | 0.0561 |

### 2b. Per-City Share of Orders with Delivery Time Above 60 Minutes (Pandas vs. NumPy)

| City | Pandas (% > 60 min) | NumPy (% > 60 min) | Abs Difference |
| :--- | ---: | ---: | ---: |
| Bengaluru | 30.285412% | 30.285412% | 0.00e+00 |
| Delhi | 30.719656% | 30.719656% | 0.00e+00 |
| Hyderabad | 29.197923% | 29.197923% | 0.00e+00 |
| Mumbai | 30.108542% | 30.108542% | 0.00e+00 |
| Pune | 30.020387% | 30.020387% | 0.00e+00 |

### 2c. 5 x 3 Matrix of Mean Delivery Time (min) by City and Weather (NumPy Vectorized)

| City | `clear` | `rain` | `heavy_rain` |
| :--- | ---: | ---: | ---: |
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

**Numerical parity check:** Maximum absolute difference between pure NumPy Boolean-mask/axis computations and pandas tables = `1.07e-13` (tolerance `< 1e-6`, assertion passed).

## 3. Exploratory Analysis (Training Set Only)

### 3a. Distribution Skewness Before and After Natural Log Transform

| Feature | Skewness (Raw) | Skewness (`log(x)`) | Interpretation |
| :--- | ---: | ---: | :--- |
| `delivery_time_min` | 0.7173 | -0.0892 | Moderate right skew reduced closer to symmetric under log transform |
| `order_value_inr` | 10.5778 | 0.6672 | Extreme right skew driven by injected bulk-basket anomalies; log transform sharply compresses tail |

### 3b. Top Three Features Most Correlated with `delivery_time_min`

| Rank | Feature | Pearson Correlation (`r`) |
| ---: | :--- | ---: |
| 1 | `distance_km` | 0.7820 |
| 2 | `prep_time_min` | 0.3703 |
| 3 | `rider_load` | 0.1915 |

### 3c. Four-Dimension Data Quality Audit

| Dimension | Concrete Defect Found | Affected Rows | Cleaning Step That Fixed It |
| :--- | :--- | ---: | :--- |
| Accuracy | Impossible values (`items == 0`: 25 rows; `distance_km < 0`: 15 rows) plus 400 exact duplicate rows | 40 impossible + 400 duplicate | Cleaning Step 1 (duplicates) & Cleaning Step 4 (impossible values) |
| Completeness | Missing numeric values across `distance_km`, `prep_time_min`, `rider_load` (1200 cells across 1165 deduplicated rows) and literal `"NA"` strings in `weather` (240 rows) | 1382 deduplicated rows | Cleaning Step 2 (`NA` -> `NaN`) & Task 4b (train-only imputation) |
| Consistency | Mixed `order_ts` date formats (`DD/MM/YYYY`: 2400 rows), city case/spacing/spelling variants including `Bangalore` (1438 rows), and `order_value_inr` stored as `"INR ..."` text (1200 rows) | 4408 deduplicated rows | Cleaning Step 2 (city standardisation) & Cleaning Step 3 (numeric & explicit date parsing) |
| Timeliness | Timestamps checked against stated window `2026-01-01 00:00` to `2026-04-30 23:59` (none found outside window or in the future) | 0 rows | Verified in Task 3 post-cleaning assertions |

## 4. Hypothesis Tests (Imputed Training Set, alpha = 0.05)

### Test 1 — Clear vs. Rain Delivery Time

- **Normality check (Shapiro-Wilk, n = 500 per group, seed 42):** `clear` W = 0.9619 (p = 4.3140e-10); `rain` W = 0.9763 (p = 3.0709e-07).
- **Test chosen:** Mann-Whitney U test (two-sided). Both samples reject normality strongly (p < 0.05 due to right skew from gamma-distributed distances), so the non-parametric Mann-Whitney U test is more appropriate than an independent t-test.
- **H0:** Delivery time distributions for `clear` and `rain` orders have equal central tendency.
- **H1:** Delivery time distributions for `clear` and `rain` orders differ.
- **Result:** Test statistic = `5216525.0000`, p-value = `3.2699e-65`, alpha = `0.05` (`clear` mean = 51.52 min, median = 49.70 min; `rain` mean = 57.47 min, median = 55.50 min).
- **Business decision:** Reject H0 — rain adds roughly 5.9 minutes on average to deliveries, so ETA promises and dispatch buffers must explicitly adjust when rain starts.

### Test 2 — Delivery Time Across the Five Cities

- **Test chosen:** Kruskal-Wallis H test (consistent with the non-normality observed in Test 1).
- **H0:** All five cities share the same delivery-time distribution / central location.
- **H1:** At least one city differs in delivery-time location from the others.
- **Result:** Test statistic = `2.9936`, p-value = `5.5890e-01`, alpha = `0.05` (city means: Bengaluru: 54.11 min, Delhi: 53.73 min, Hyderabad: 53.51 min, Mumbai: 54.00 min, Pune: 54.17 min).
- **Business decision:** Fail to reject H0 — there is no statistically significant difference in delivery time across the five cities, so a unified national ETA baseline is appropriate rather than separate city-only SLA targets.

### Test 3 — Independence of `payment_mode` and `cancelled`

- **Test chosen:** Pearson Chi-Square test of independence.
- **H0:** Order cancellation is independent of payment mode.
- **H1:** Order cancellation is associated with payment mode.
- **Result:** chi2 = `182.2249`, dof = `3`, p-value = `2.9172e-39`, alpha = `0.05`.
- **Business decision:** Reject H0 — cash-on-delivery (`cod`) orders cancel at a markedly higher rate than prepaid modes, making payment mode a strong operational risk signal for confirmation checks.
- **Correlation vs. causation:** A significant chi-square association only shows that cancellation rates differ across payment modes and does not prove payment mode causes cancellations, because unobserved confounders such as customer intent, basket size, or impulse ordering may drive both choosing COD and cancelling.

#### Observed Frequencies (`payment_mode` x `cancelled`)

| Payment Mode | Not Cancelled (0) | Cancelled (1) | Total |
| :--- | ---: | ---: | ---: |
| `card` | 1,841 | 96 | 1,937 |
| `cod` | 1,574 | 247 | 1,821 |
| `upi` | 4,653 | 245 | 4,898 |
| `wallet` | 874 | 38 | 912 |

#### Expected Frequencies Under Independence

| Payment Mode | Expected Not Cancelled (0) | Expected Cancelled (1) |
| :--- | ---: | ---: |
| `card` | 1810.27 | 126.73 |
| `cod` | 1701.86 | 119.14 |
| `upi` | 4577.54 | 320.46 |
| `wallet` | 852.33 | 59.67 |

### Test 4 — 95% Confidence Interval for Mean Delivery Time & Error Definitions

- **Sample statistics (imputed training set, n = 9,568):** x-bar = `53.9166` min, s = `14.5575` min, margin of error = `1.96 * s / sqrt(n)` = `0.2917` min.
- **95% Confidence Interval:** `[53.6249, 54.2083]` minutes.
- **Interpretation:** If we repeatedly drew independent order samples of this size and constructed intervals using this procedure, 95% of those intervals would contain the true population mean delivery time.
- **Type I and Type II errors (for Test 1):** A Type I error (false positive) would mean concluding that rain changes delivery times when in reality rain has no effect (unnecessarily padding ETAs and hurting order conversion), whereas a Type II error (false negative) would mean failing to detect a real rain delay (promising unrealistically fast ETAs during storms and triggering customer complaints).
