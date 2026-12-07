"""Fuzzy C-Means clustering (manual implementation)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np


@dataclass
class FCMResult:
    centers: np.ndarray          # (c, d)
    U: np.ndarray                # (n, c)
    n_iter: int
    objective_history: list
    converged: bool
    m: float
    seed: int


def _init_membership(n: int, c: int, rng: np.random.Generator) -> np.ndarray:
    u = rng.random((n, c))
    u = np.clip(u, 1e-8, None)
    u = u / u.sum(axis=1, keepdims=True)
    return u


def fcm_fit(X: np.ndarray, c: int = 4, m: float = 2.0, max_iter: int = 1000,
            tol: float = 1e-5, seed: int = 42) -> FCMResult:
    """Fit FCM on X (n_samples, n_features)."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    if c < 2:
        raise ValueError("c must be >= 2")
    if c > n:
        raise ValueError("c must be <= n_samples")
    if m <= 1:
        raise ValueError("m must be > 1")
    rng = np.random.default_rng(seed)
    U = _init_membership(n, c, rng)
    obj_hist = []
    converged = False
    centers = np.zeros((c, d), dtype=float)
    for it in range(1, max_iter + 1):
        um = U ** m  # (n,c)
        # centers
        denom = um.sum(axis=0, keepdims=True).T  # (c,1)
        denom = np.where(denom == 0, 1e-12, denom)
        centers = (um.T @ X) / denom
        # distances (n,c)
        dist = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        dist = np.maximum(dist, 1e-12)
        # objective
        obj = float(np.sum((U ** m) * (dist ** 2)))
        obj_hist.append(obj)
        # update U
        expo = 2.0 / (m - 1.0)
        ratio = dist[:, :, None] / dist[:, None, :]  # (n,c,c)
        U_new = 1.0 / np.sum(ratio ** expo, axis=2)
        U_new = np.clip(U_new, 1e-12, None)
        U_new = U_new / U_new.sum(axis=1, keepdims=True)
        # convergence
        delta = float(np.max(np.abs(U_new - U)))
        U = U_new
        if delta < tol:
            converged = True
            break
    return FCMResult(centers=centers, U=U, n_iter=it, objective_history=obj_hist, converged=converged, m=m, seed=seed)


def fcm_predict_membership(X: np.ndarray, centers: np.ndarray, m: float = 2.0) -> np.ndarray:
    """Compute membership of X to given centers."""
    X = np.asarray(X, dtype=float)
    centers = np.asarray(centers, dtype=float)
    dist = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
    dist = np.maximum(dist, 1e-12)
    expo = 2.0 / (m - 1.0)
    ratio = dist[:, :, None] / dist[:, None, :]
    U = 1.0 / np.sum(ratio ** expo, axis=2)
    U = np.clip(U, 1e-12, None)
    U = U / U.sum(axis=1, keepdims=True)
    return U


def fcm_hard_labels(U: np.ndarray) -> np.ndarray:
    return np.argmax(U, axis=1)


def gaussian_params_from_fcm(X: np.ndarray, U: np.ndarray, centers: np.ndarray, m: float = 2.0,
                             sigma_min: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Gaussian sigma per cluster per feature from FCM memberships.

    centers: (c,d), U: (n,c)
    Returns (centers_copy, sigmas) shape (c,d).
    """
    X = np.asarray(X, dtype=float)
    U = np.asarray(U, dtype=float)
    c, d = centers.shape
    um = U ** m
    sigmas = np.zeros((c, d), dtype=float)
    for j in range(c):
        weights = um[:, j]
        denom = np.sum(weights)
        if denom <= 0:
            sigmas[j, :] = sigma_min
            continue
        diff2 = (X - centers[j]) ** 2
        var = np.sum(weights[:, None] * diff2, axis=0) / denom
        sigma = np.sqrt(np.maximum(var, 1e-12))
        sigma = np.maximum(sigma, sigma_min)
        sigmas[j, :] = sigma
    return centers.copy(), sigmas


def cluster_validation_indices(X: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> Dict[str, Optional[float]]:
    """Compute silhouette and Davies-Bouldin on training data."""
    from sklearn.metrics import silhouette_score, davies_bouldin_score
    out = {"silhouette": None, "davies_bouldin": None}
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(X):
        return out
    try:
        out["silhouette"] = float(silhouette_score(X, labels))
    except Exception:
        out["silhouette"] = None
    try:
        out["davies_bouldin"] = float(davies_bouldin_score(X, labels))
    except Exception:
        out["davies_bouldin"] = None
    return out
