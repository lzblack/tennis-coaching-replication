"""Least squares with standard errors clustered one way at a time, by player and by tournament."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fit:
    """The first k coefficients and their two covariance matrices."""

    coef: np.ndarray
    cov_player: np.ndarray
    cov_tourney: np.ndarray

    def contrast(self, w: Sequence[float]) -> tuple[float, float]:
        """w'b and the larger of its two clustered standard errors."""
        v = np.asarray(w, float)
        return float(v @ self.coef), float(max(v @ c @ v for c in (self.cov_player, self.cov_tourney)) ** 0.5)


def cluster_cov(influence: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Sandwich from per-observation influences, with the factor G/(G-1) for G clusters."""
    c = np.unique(ids, return_inverse=True)[1]
    n = int(c.max()) + 1
    s = np.column_stack([np.bincount(c, influence[:, j], minlength=n) for j in range(influence.shape[1])])
    return s.T @ s * n / (n - 1)


def fit(X: np.ndarray, y: np.ndarray, player: np.ndarray, tourney: np.ndarray, k: int = 1) -> Fit:
    """Regress y on X and return the first k coefficients; redundant columns after them are allowed."""
    B = np.linalg.pinv(X.T @ X, rcond=1e-12, hermitian=True)
    b = B @ (X.T @ y)
    influence = (X @ B[:, :k]) * (y - X @ b)[:, None]
    return Fit(b[:k], cluster_cov(influence, player), cluster_cov(influence, tourney))
