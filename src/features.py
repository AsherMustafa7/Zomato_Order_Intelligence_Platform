"""Shared leak-free feature engineering and preprocessing pipelines for Parts B & E.

Design invariants:
1. ``build_features(df, freq_counts)`` is always mounted as the first step of
   every saved scikit-learn / imbalanced-learn pipeline via
   ``FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})``.
   Training-set restaurant order counts travel inside the serialized pipeline
   and are never recomputed at inference time.
2. Static restaurant metadata is joined from ``data/restaurants.csv`` relative
   to the repository root so offline scripts and the FastAPI service execute
   the exact same transformation path (zero training-serving skew).
3. Linear-family models use ``OneHotEncoder(drop="first", handle_unknown="ignore")``
   to guarantee a full-column-rank design matrix when paired with an intercept.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED: int = 42

# Raw order columns expected at both training and API serving time.
SERVING_RAW_FEATURES: List[str] = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]

# Post-build_features numeric and categorical columns fed to ColumnTransformer.
NUMERIC_FEATURES: List[str] = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_freq",
    "distance_x_rain",
]

CATEGORICAL_FEATURES: List[str] = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]

# Distance-band thresholds (in km) shared between feature engineering and error analysis.
DISTANCE_BAND_CUTS: Tuple[float, float] = (3.0, 6.0)

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def load_restaurants_lookup() -> pd.DataFrame:
    """Load static restaurant metadata once from data/restaurants.csv."""
    rest_path = _REPO_ROOT / "data" / "restaurants.csv"
    return pd.read_csv(rest_path)


def compute_restaurant_freq_counts(train_df: pd.DataFrame) -> Dict[int, int]:
    """Compute {restaurant_id: training_order_count} from training rows only.

    Uses no target information, so computing once on the training set and
    storing inside FunctionTransformer kw_args is leak-free.
    """
    counts = train_df["restaurant_id"].value_counts().to_dict()
    return {int(k): int(v) for k, v in counts.items()}


def build_features(
    df: pd.DataFrame, freq_counts: Dict[int, int] | None = None
) -> pd.DataFrame:
    """Create all engineered features deterministically from raw order rows.

    Steps performed:
      (a) Left-join ``data/restaurants.csv`` on ``restaurant_id``.
      (b) Extract ``hour`` and ``is_peak_hour`` (19 <= hour <= 21) from ``order_ts``.
      (c) Add cyclical encodings ``hour_sin`` and ``hour_cos``.
      (d) Frequency-encode ``restaurant_id`` using ``freq_counts`` (0 if unseen).
      (e) Add interaction feature ``distance_x_rain`` and binned ``distance_band``.
    """
    work = df.copy()
    restaurants = load_restaurants_lookup()

    # Drop restaurant attributes if already joined so repeated calls remain idempotent.
    rest_cols = ["cuisine", "rating", "avg_prep_min", "price_tier"]
    existing_rest = [c for c in rest_cols if c in work.columns]
    if existing_rest:
        work = work.drop(columns=existing_rest)

    work = work.merge(restaurants, on="restaurant_id", how="left")

    # Parse timestamps and derive temporal features.
    ts = pd.to_datetime(work["order_ts"])
    hour = ts.dt.hour.astype(int)
    work["hour"] = hour
    work["is_peak_hour"] = ((hour >= 19) & (hour <= 21)).astype(int)
    work["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    work["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    # Frequency encoding from fixed training-set lookup dictionary.
    lookup = freq_counts or {}
    work["restaurant_freq"] = (
        work["restaurant_id"]
        .map(lambda rid: lookup.get(int(rid), 0) if pd.notna(rid) else 0)
        .astype(float)
    )

    # Interaction feature: distance multiplied by adverse-weather (rain or heavy_rain) flag.
    rain_indicator = work["weather"].isin(["rain", "heavy_rain"]).astype(float)
    work["distance_x_rain"] = work["distance_km"].astype(float) * rain_indicator

    # Binned distance band (NaN preserved so ColumnTransformer imputes inside CV).
    low_cut, high_cut = DISTANCE_BAND_CUTS
    dist_vals = work["distance_km"].astype(float)
    band = pd.Series(np.nan, index=work.index, dtype=object)
    band.loc[dist_vals.notna() & (dist_vals <= low_cut)] = "short"
    band.loc[dist_vals.notna() & (dist_vals > low_cut) & (dist_vals <= high_cut)] = "medium"
    band.loc[dist_vals.notna() & (dist_vals > high_cut)] = "long"
    work["distance_band"] = band

    return work[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_preprocessor(for_linear: bool = False) -> ColumnTransformer:
    """Build the ColumnTransformer for numeric imputation/scaling and OHE."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    ohe = (
        OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
        if for_linear
        else OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", ohe),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_feature_transformer(freq_counts: Dict[int, int]) -> FunctionTransformer:
    """Wrap build_features with fixed training-set frequency counts."""
    return FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False,
    )


def make_full_pipeline(
    estimator: Any,
    freq_counts: Dict[int, int],
    for_linear: bool = False,
) -> Pipeline:
    """Build an end-to-end Pipeline starting with build_features."""
    return Pipeline(
        steps=[
            ("features", make_feature_transformer(freq_counts)),
            ("preprocess", make_preprocessor(for_linear=for_linear)),
            ("model", estimator),
        ]
    )


def get_eta_val_split(
    train_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Single canonical 80/20 random validation split for Part B Stage 1 (seed 42)."""
    tr, val = train_test_split(train_df, test_size=0.20, random_state=SEED)
    return tr.reset_index(drop=True), val.reset_index(drop=True)
