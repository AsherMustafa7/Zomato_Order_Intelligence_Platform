"""Part E Drift Detection: Two-sample KS test and Quantile/Categorical PSI.

Run from the repository root:
    PYTHONPATH=. python mlops/drift.py

Monitors all six numeric inputs (``items``, ``order_value_inr``, ``distance_km``,
``prep_time_min``, ``rider_load``, ``promo_used``) and the four-category
``weather`` variable (``clear``, ``rain``, ``heavy_rain``, ``missing``) comparing
``data/train.csv`` (reference) against:
  (a) unshifted ``data/test.csv``
  (b) shifted ``data/test.csv`` (+4.0 km distance_km; non-heavy_rain rows including
      missing weather randomly relabelled ``heavy_rain`` with seed 42 until
      ``heavy_rain`` is exactly 25% of rows rounded to nearest integer).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

SEED = 42
NUMERIC_DRIFT_COLS: List[str] = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]
WEATHER_CATEGORIES: List[str] = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def psi_status(psi_val: float) -> str:
    if psi_val < 0.10:
        return "no drift"
    if psi_val <= 0.20:
        return "monitor"
    return "significant drift"


def compute_numeric_psi_and_ks(
    ref_series: pd.Series,
    cur_series: pd.Series,
    n_quantiles: int = 10,
) -> Dict[str, Any]:
    """Compute KS test and quantile-bin PSI (dropping duplicate quantile edges)."""
    ref = ref_series.dropna().to_numpy(dtype=np.float64)
    cur = cur_series.dropna().to_numpy(dtype=np.float64)

    ks_stat, ks_p = ks_2samp(ref, cur)

    raw_edges = np.quantile(ref, np.linspace(0.0, 1.0, n_quantiles + 1))
    unique_edges = np.unique(raw_edges)

    # When only 2 unique edges exist for a binary feature like promo_used (0 and 1),
    # all interior quantiles collapse to 0 or 1, leaving 1 bin -> PSI = 0 by definition.
    if len(unique_edges) <= 2:
        return {
            "bins_used": 1,
            "ks_stat": float(ks_stat),
            "ks_pvalue": float(ks_p),
            "psi": 0.0,
            "status": psi_status(0.0),
        }

    # Extend outer edges to -inf/+inf so out-of-range shifted observations are captured
    edges = unique_edges.copy()
    edges[0] = -np.inf
    edges[-1] = np.inf
    bins_used = len(edges) - 1

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    exp_share = ref_counts / max(1, len(ref))
    act_share = cur_counts / max(1, len(cur))

    exp_share = np.where(exp_share == 0.0, EPS, exp_share)
    act_share = np.where(act_share == 0.0, EPS, act_share)

    psi_val = float(np.sum((act_share - exp_share) * np.log(act_share / exp_share)))
    return {
        "bins_used": int(bins_used),
        "ks_stat": float(ks_stat),
        "ks_pvalue": float(ks_p),
        "psi": psi_val,
        "status": psi_status(psi_val),
    }


def compute_weather_psi(ref_series: pd.Series, cur_series: pd.Series) -> Dict[str, Any]:
    """Compute categorical PSI across clear, rain, heavy_rain, and missing."""
    ref_cat = ref_series.fillna("missing").astype(str)
    cur_cat = cur_series.fillna("missing").astype(str)

    exp_shares = []
    act_shares = []
    counts_ref = {}
    counts_cur = {}
    for cat in WEATHER_CATEGORIES:
        rc = int((ref_cat == cat).sum())
        cc = int((cur_cat == cat).sum())
        counts_ref[cat] = rc
        counts_cur[cat] = cc
        es = rc / len(ref_cat)
        as_ = cc / len(cur_cat)
        exp_shares.append(es if es > 0.0 else EPS)
        act_shares.append(as_ if as_ > 0.0 else EPS)

    exp_arr = np.asarray(exp_shares, dtype=np.float64)
    act_arr = np.asarray(act_shares, dtype=np.float64)
    psi_val = float(np.sum((act_arr - exp_arr) * np.log(act_arr / exp_arr)))
    return {
        "bins_used": len(WEATHER_CATEGORIES),
        "psi": psi_val,
        "status": psi_status(psi_val),
        "ref_counts": counts_ref,
        "cur_counts": counts_cur,
    }


def make_shifted_test(test_df: pd.DataFrame, seed: int = SEED) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Create the shifted test copy:
    - distance_km += 4.0 (for non-missing values)
    - relabel random non-heavy_rain rows (including missing weather) to 'heavy_rain'
      until heavy_rain == round(0.25 * len(test_df)).
    """
    shifted = test_df.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4.0

    target_heavy = int(round(0.25 * len(shifted)))
    is_heavy = shifted["weather"].fillna("missing") == "heavy_rain"
    current_heavy = int(is_heavy.sum())
    n_to_relabel = max(0, target_heavy - current_heavy)

    rng = np.random.default_rng(seed)
    eligible_idx = shifted.index[~is_heavy].to_numpy()
    chosen_idx = rng.choice(eligible_idx, size=n_to_relabel, replace=False)
    shifted.loc[chosen_idx, "weather"] = "heavy_rain"

    final_heavy = int((shifted["weather"].fillna("missing") == "heavy_rain").sum())
    assert final_heavy == target_heavy, f"Expected {target_heavy} heavy_rain rows, got {final_heavy}"
    return shifted, {
        "total_rows": int(len(shifted)),
        "initial_heavy": current_heavy,
        "relabelled": n_to_relabel,
        "final_heavy": final_heavy,
    }


def evaluate_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute numeric KS/PSI table + weather PSI between ref_df and cur_df."""
    numeric_rows: List[Dict[str, Any]] = []
    for col in NUMERIC_DRIFT_COLS:
        res = compute_numeric_psi_and_ks(ref_df[col], cur_df[col])
        numeric_rows.append(
            {
                "feature": col,
                "model_feature": "yes",
                **res,
            }
        )
    weather_res = compute_weather_psi(ref_df["weather"], cur_df["weather"])
    return {
        "numeric": numeric_rows,
        "weather": weather_res,
    }


def main() -> None:
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    shifted_df, shift_meta = make_shifted_test(test_df, seed=SEED)

    unshifted_res = evaluate_drift(train_df, test_df)
    shifted_res = evaluate_drift(train_df, shifted_df)

    print("=== Unshifted Drift (train.csv vs test.csv) ===")
    for r in unshifted_res["numeric"]:
        print(
            f"  {r['feature']:16s} | bins={r['bins_used']:2d} | KS={r['ks_stat']:.4f} (p={r['ks_pvalue']:.4f}) | "
            f"PSI={r['psi']:.4f} | {r['status']}"
        )
    w_u = unshifted_res["weather"]
    print(f"  {'weather':16s} | bins={w_u['bins_used']:2d} | categorical PSI={w_u['psi']:.4f} | {w_u['status']}")

    print(
        f"\n=== Shifted Drift (distance_km+4, heavy_rain {shift_meta['initial_heavy']}->{shift_meta['final_heavy']} "
        f"by relabelling {shift_meta['relabelled']} rows) ==="
    )
    for r in shifted_res["numeric"]:
        print(
            f"  {r['feature']:16s} | bins={r['bins_used']:2d} | KS={r['ks_stat']:.4f} (p={r['ks_pvalue']:.4e}) | "
            f"PSI={r['psi']:.4f} | {r['status']}"
        )
    w_s = shifted_res["weather"]
    print(f"  {'weather':16s} | bins={w_s['bins_used']:2d} | categorical PSI={w_s['psi']:.4f} | {w_s['status']}")


if __name__ == "__main__":
    main()
