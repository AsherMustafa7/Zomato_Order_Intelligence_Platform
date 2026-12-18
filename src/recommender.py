"""Item-based collaborative filtering recommender for Part C.

Implements the exact mean-centred cosine item-item similarity algorithm:
1. Build user x restaurant matrix from training ratings.
2. Mean-centre each user's ratings using that user's training mean (unrated = 0).
3. Compute item-item cosine similarity across mean-centred restaurant columns.
4. Predict r_hat(u, i) from up to k=10 restaurants rated by u with strictly
   positive similarity to i (ties in similarity broken by smaller restaurant_id).
5. Fall back to u's mean when no positive-similarity neighbour exists, and to
   the global training mean for cold-start users.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


class ItemBasedCF:
    """Mean-centred item-item cosine collaborative filtering recommender."""

    def __init__(self, max_neighbors: int = 10) -> None:
        self.max_neighbors = max_neighbors
        self.global_mean_: float = 0.0
        self.user_means_: Dict[int, float] = {}
        self.user_centered_ratings_: Dict[int, Dict[int, float]] = {}
        self.item_ids_: List[int] = []
        self.item_to_idx_: Dict[int, int] = {}
        self.sim_matrix_: np.ndarray = np.empty((0, 0), dtype=np.float64)

    def fit(self, ratings_df: pd.DataFrame) -> "ItemBasedCF":
        """Fit user means and item-item cosine similarity matrix on ratings_df."""
        self.global_mean_ = float(ratings_df["rating"].mean())

        # Sorted unique user and restaurant IDs for deterministic indexing
        user_ids = sorted(int(u) for u in ratings_df["user_id"].unique())
        self.item_ids_ = sorted(int(i) for i in ratings_df["restaurant_id"].unique())
        user_to_idx = {u: idx for idx, u in enumerate(user_ids)}
        self.item_to_idx_ = {i: idx for idx, i in enumerate(self.item_ids_)}

        # Compute each user's mean rating over the provided ratings
        user_mean_series = ratings_df.groupby("user_id")["rating"].mean()
        self.user_means_ = {int(u): float(m) for u, m in user_mean_series.items()}

        # Build dense mean-centred user x item matrix (unrated entries remain 0.0)
        centered = np.zeros((len(user_ids), len(self.item_ids_)), dtype=np.float64)
        self.user_centered_ratings_ = {u: {} for u in user_ids}

        for row in ratings_df.itertuples(index=False):
            u = int(row.user_id)
            i = int(row.restaurant_id)
            r = float(row.rating)
            c = r - self.user_means_[u]
            centered[user_to_idx[u], self.item_to_idx_[i]] = c
            self.user_centered_ratings_[u][i] = c

        # Item-item cosine similarity between columns of centered matrix
        norms = np.linalg.norm(centered, axis=0)
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        normed_cols = centered / safe_norms[None, :]
        sim = normed_cols.T @ normed_cols
        # Zero out columns whose original norm was zero
        zero_mask = norms == 0.0
        sim[zero_mask, :] = 0.0
        sim[:, zero_mask] = 0.0
        self.sim_matrix_ = sim
        return self

    def predict_one(self, user_id: int, restaurant_id: int) -> float:
        """Predict rating for (user_id, restaurant_id) using exact top-10 positive rule."""
        u = int(user_id)
        i = int(restaurant_id)
        if u not in self.user_means_:
            return self.global_mean_

        u_mean = self.user_means_[u]
        if i not in self.item_to_idx_:
            return u_mean

        i_idx = self.item_to_idx_[i]
        rated_items = self.user_centered_ratings_[u]

        # Collect neighbours rated by u with strictly positive similarity to i
        neighbors: List[Tuple[float, int, float]] = []
        for j, centered_r in rated_items.items():
            if j == i or j not in self.item_to_idx_:
                continue
            s = float(self.sim_matrix_[i_idx, self.item_to_idx_[j]])
            if s > 0.0:
                neighbors.append((s, j, centered_r))

        if not neighbors:
            return u_mean

        # Keep at most max_neighbors highest similarity, ties broken by smaller restaurant_id
        neighbors.sort(key=lambda item: (-item[0], item[1]))
        top_neighbors = neighbors[: self.max_neighbors]

        num = sum(s * cr for s, _, cr in top_neighbors)
        den = sum(abs(s) for s, _, _ in top_neighbors)
        if den <= 0.0:
            return u_mean
        return float(u_mean + num / den)

    def predict_batch(self, df: pd.DataFrame) -> np.ndarray:
        """Predict ratings for all (user_id, restaurant_id) rows in df."""
        return np.array(
            [
                self.predict_one(int(r.user_id), int(r.restaurant_id))
                for r in df.itertuples(index=False)
            ],
            dtype=np.float64,
        )

    def recommend_top_n(
        self,
        user_id: int,
        rated_set: set[int],
        n: int = 5,
    ) -> List[Tuple[int, float]]:
        """Return top-n unrated restaurants sorted by 6-decimal rating desc, id asc."""
        candidates: List[Tuple[int, float]] = []
        for rid in self.item_ids_:
            if rid in rated_set:
                continue
            pred = self.predict_one(user_id, rid)
            candidates.append((rid, pred))

        # Order by predicted rating rounded to 6 decimals desc, ties broken by smaller restaurant_id
        candidates.sort(key=lambda pair: (-round(pair[1], 6), pair[0]))
        return candidates[:n]
