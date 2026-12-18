# Study Guide — Part A: Data Foundation and Statistical Audit

## What Part A Does
Part A turns the deliberately messy raw `data/orders.csv` (`12,400` rows) into clean, validated, leak-free splits (`data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, `data/test_imputed.csv`) and proves key business hypotheses statistically.

## Key Files to Read
- `data/generate_data.py` — Deterministic (`seed=2026`) synthetic generator producing all 8 raw files.
- `src/cleaning.py` — Reusable cleaning, assertion, outlier-flagging, and imputation functions.
- `scripts/partA_clean_and_audit.py` — End-to-end Part A runner producing the splits and `reports/partA_data_audit.md`.

## Core Concepts You Should Know
1. **Why `keep_default_na=False, na_values=[""]` matters:** By default, `pandas.read_csv` converts the text `"NA"` into `NaN` immediately during loading. Keeping `"NA"` as text until Step 2 lets the cleaning audit table prove that Step 2 explicitly standardized `"NA"` weather entries into missing values (missing cell count rises from `1,200` to `1,440`).
2. **Why we never use `pd.to_datetime(..., format="mixed")`:** In pandas 3.x, mixed format inference silently swaps day and month on ambiguous dates where `day <= 12`. Parsing `%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M` separately with regex masks eliminates silent date corruption.
3. **Why splitting happens BEFORE stats, outlier fences, and imputation:** Computing Q1/Q3/IQR fences, medians, or modes across the full dataset leaks test-set distribution information into training. `data/train.csv` and `data/test.csv` keep their missing values so Part B pipelines can impute cleanly *inside* each cross-validation fold.
4. **Vectorized NumPy vs. pandas:** Broadcasting masks `(N, 5)` and `(N, 5, 3)` computes per-city late rates and the `5 x 3` city-by-weather matrix with zero Python row loops and matches pandas to `1.07e-13`.
5. **Statistical tests:** Shapiro-Wilk strongly rejected normality on `delivery_time_min`, so we used non-parametric Mann-Whitney U (clear vs. rain: rain adds ~5.9 min, p < 0.001) and Kruskal-Wallis across the 5 cities (no significant difference, p = 0.56). Chi-square showed a strong association between `payment_mode` and `cancelled` (COD cancels far more often), though association alone never proves causation.
