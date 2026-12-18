"""Part A data-cleaning, validation, outlier-flagging, and imputation utilities.

This module enforces a strict training-only statistical protocol:
1. Raw orders are loaded with ``keep_default_na=False, na_values=[""]`` so that
   the literal string ``"NA"`` in ``weather`` remains visible until Step 2.
2. Cleaning Steps 1 to 4 run in deterministic order while logging row counts
   and missing-cell totals across ``distance_km``, ``prep_time_min``,
   ``rider_load``, and ``weather``.
3. Outlier IQR fences and imputation statistics (medians/mode) are computed
   exclusively on the training split and then applied to both train and test.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

# Columns tracked for missing-cell counts across the cleaning audit table.
MISSING_TRACK_COLS: List[str] = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]

NUMERIC_IMPUTE_COLS: List[str] = [
    "distance_km",
    "prep_time_min",
    "rider_load",
]

CATEGORICAL_IMPUTE_COL: str = "weather"

VALID_CITIES: set[str] = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
VALID_WEATHER: set[str] = {"clear", "rain", "heavy_rain"}

WINDOW_START: pd.Timestamp = pd.Timestamp("2026-01-01 00:00")
WINDOW_END: pd.Timestamp = pd.Timestamp("2026-04-30 23:59")


def load_raw_orders(path: str = "data/orders.csv") -> pd.DataFrame:
    """Load raw orders while keeping literal 'NA' strings intact until Step 2."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def count_tracked_missing(df: pd.DataFrame) -> int:
    """Return total missing cells across the four tracked columns."""
    return int(df[MISSING_TRACK_COLS].isna().sum().sum())


def _parse_mixed_order_timestamps(series: pd.Series) -> pd.Series:
    """Parse order_ts explicitly using separate format strings for each pattern.

    Using ``format='mixed'`` in pandas 3.x silently swaps day and month on
    ambiguous dates where day <= 12. Splitting by regex prefix avoids any swap.
    """
    text = series.astype(str).str.strip()
    iso_mask = text.str.match(r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}$")
    dmy_mask = text.str.match(r"^\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}$")

    if not (iso_mask | dmy_mask).all():
        bad_examples = text[~(iso_mask | dmy_mask)].head(5).tolist()
        raise ValueError(f"Unrecognized order_ts format examples: {bad_examples}")

    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    parsed.loc[iso_mask] = pd.to_datetime(
        text.loc[iso_mask], format="%Y-%m-%d %H:%M", errors="raise"
    )
    parsed.loc[dmy_mask] = pd.to_datetime(
        text.loc[dmy_mask], format="%d/%m/%Y %H:%M", errors="raise"
    )
    return parsed


def clean_orders(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Apply Cleaning Steps 1 through 4 in exact order and return (df, audit_log).

    Parameters
    ----------
    df:
        Raw DataFrame loaded via :func:`load_raw_orders`.

    Returns
    -------
    cleaned_df:
        Cleaned DataFrame with remaining genuine NaNs and extreme baskets intact.
    audit_log:
        Ordered list of step dictionaries with row counts and missing-cell totals.
    """
    work = df.copy()
    audit_log: List[Dict[str, Any]] = [
        {
            "step": "Raw input",
            "action": "Load raw orders.csv (keep_default_na=False, na_values=[''])",
            "rows": int(len(work)),
            "missing_cells": count_tracked_missing(work),
            "notes": "Literal 'NA' in weather still stored as text",
        }
    ]

    # --- Cleaning Step 1: Remove exact duplicate rows (keep first) ---
    n_before = len(work)
    work = work.drop_duplicates(keep="first").reset_index(drop=True)
    n_dups_removed = n_before - len(work)
    audit_log.append(
        {
            "step": "Cleaning Step 1",
            "action": "Remove exact duplicate rows (keep first)",
            "rows": int(len(work)),
            "missing_cells": count_tracked_missing(work),
            "notes": f"Removed {n_dups_removed} exact duplicate rows",
        }
    )

    # --- Cleaning Step 2: Standardise strings & convert literal 'NA' to NaN ---
    work["city"] = (
        work["city"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    weather_stripped = work["weather"].astype(str).str.strip()
    n_na_weather = int((weather_stripped == "NA").sum())
    work["weather"] = weather_stripped.replace({"NA": np.nan, "": np.nan})
    audit_log.append(
        {
            "step": "Cleaning Step 2",
            "action": "Standardise city strings; convert weather 'NA' to NaN",
            "rows": int(len(work)),
            "missing_cells": count_tracked_missing(work),
            "notes": f"Converted {n_na_weather} literal 'NA' weather entries to missing",
        }
    )

    # --- Cleaning Step 3: Correct types (order_value_inr -> float, order_ts -> datetime) ---
    raw_val_str = work["order_value_inr"].astype(str).str.strip()
    n_inr_formatted = int(raw_val_str.str.startswith("INR").sum())
    work["order_value_inr"] = (
        raw_val_str.str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )
    work["order_ts"] = _parse_mixed_order_timestamps(work["order_ts"])
    audit_log.append(
        {
            "step": "Cleaning Step 3",
            "action": "Parse order_value_inr to float and order_ts with two explicit formats",
            "rows": int(len(work)),
            "missing_cells": count_tracked_missing(work),
            "notes": f"Parsed {n_inr_formatted} 'INR ...' text values and all timestamps",
        }
    )

    # --- Cleaning Step 4: Remove impossible values (items == 0 or distance_km < 0) ---
    bad_items = work["items"] <= 0
    bad_dist = work["distance_km"].notna() & (work["distance_km"] < 0)
    impossible_mask = bad_items | bad_dist
    n_removed_impossible = int(impossible_mask.sum())
    work = work.loc[~impossible_mask].reset_index(drop=True)
    audit_log.append(
        {
            "step": "Cleaning Step 4",
            "action": "Remove impossible values (items == 0 or distance_km < 0)",
            "rows": int(len(work)),
            "missing_cells": count_tracked_missing(work),
            "notes": (
                f"Removed {n_removed_impossible} rows "
                f"({int(bad_items.sum())} items==0, {int(bad_dist.sum())} distance_km<0); "
                "extreme baskets preserved for Part C"
            ),
        }
    )

    return work, audit_log


def assert_cleaned_orders(df: pd.DataFrame) -> None:
    """Run strict post-cleaning assertions that fail loudly on any violation."""
    assert int(df.duplicated().sum()) == 0, "Duplicate rows remain after cleaning"
    assert set(df["city"].unique()) == VALID_CITIES, (
        f"Unexpected city values: {set(df['city'].unique())}"
    )
    assert (df["items"] >= 1).all(), "Found rows with items < 1"
    present_dist = df["distance_km"].dropna()
    assert (present_dist > 0).all(), "Found non-positive distance_km values"
    assert pd.api.types.is_datetime64_any_dtype(df["order_ts"]), (
        "order_ts is not datetime64"
    )
    assert df["order_ts"].notna().all(), "Found unparsed NaT in order_ts"
    assert (df["order_ts"] >= WINDOW_START).all(), "Found order_ts before 2026-01-01"
    assert (df["order_ts"] <= WINDOW_END).all(), "Found order_ts after 2026-04-30 23:59"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), (
        "order_value_inr is not numeric"
    )
    assert df["order_value_inr"].notna().all(), "Found missing order_value_inr"
    present_weather = set(df["weather"].dropna().unique())
    assert present_weather.issubset(VALID_WEATHER), (
        f"Unexpected weather categories: {present_weather}"
    )


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Flag IQR outliers on order_value_inr using training-set fences only.

    Flagged rows are kept intact (neither dropped nor capped) so downstream
    anomaly detection and realistic error analysis see the true distribution.
    """
    train_out = train.copy()
    test_out = test.copy()

    q1 = float(train_out["order_value_inr"].quantile(0.25))
    q3 = float(train_out["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    train_out["is_value_outlier"] = (
        (train_out["order_value_inr"] < lower_fence)
        | (train_out["order_value_inr"] > upper_fence)
    ).astype(int)
    test_out["is_value_outlier"] = (
        (test_out["order_value_inr"] < lower_fence)
        | (test_out["order_value_inr"] > upper_fence)
    ).astype(int)

    info: Dict[str, Any] = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "train_flagged": int(train_out["is_value_outlier"].sum()),
        "test_flagged": int(test_out["is_value_outlier"].sum()),
    }
    return train_out, test_out, info


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Impute numeric medians and weather mode learned strictly from training data."""
    train_imp = train.copy()
    test_imp = test.copy()

    learned: Dict[str, Any] = {}
    for col in NUMERIC_IMPUTE_COLS:
        median_val = float(train_imp[col].median())
        learned[col] = median_val
        train_imp[col] = train_imp[col].fillna(median_val)
        test_imp[col] = test_imp[col].fillna(median_val)

    weather_mode = str(train_imp[CATEGORICAL_IMPUTE_COL].mode(dropna=True).iloc[0])
    learned[CATEGORICAL_IMPUTE_COL] = weather_mode
    train_imp[CATEGORICAL_IMPUTE_COL] = train_imp[CATEGORICAL_IMPUTE_COL].fillna(
        weather_mode
    )
    test_imp[CATEGORICAL_IMPUTE_COL] = test_imp[CATEGORICAL_IMPUTE_COL].fillna(
        weather_mode
    )

    assert int(train_imp.isna().sum().sum()) == 0, "Missing values remain in train_imputed"
    assert int(test_imp.isna().sum().sum()) == 0, "Missing values remain in test_imputed"

    return train_imp, test_imp, learned
