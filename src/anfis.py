"""ANFIS (TSK order-1, Gaussian membership, hybrid learning)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class ANFISParams:
    centers: np.ndarray   # (R,D)
    sigmas: np.ndarray    # (R,D)
    consequent: np.ndarray  # (R,D+1): [a_r0, a_r1, ..., a_rD]


@dataclass
class ANFISHistory:
    history: List[Dict]


def gaussian_membership(X: np.ndarray, centers: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """(n,R,D) memberships."""
    X = np.asarray(X, dtype=float)
    centers = np.asarray(centers, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)
    sigmas = np.maximum(sigmas, 1e-12)
    return np.exp(-((X[:, None, :] - centers[None, :, :]) ** 2) / (2.0 * sigmas[None, :, :] ** 2))


def firing_strengths(X: np.ndarray, centers: np.ndarray, sigmas: np.ndarray, and_operator: str = "product", eps: float = 1e-9) -> Tuple[np.ndarray, np.ndarray]:
    mu = gaussian_membership(X, centers, sigmas)  # (n,R,D)
    if and_operator == "min":
        w = np.min(mu, axis=2)
    else:
        w = np.prod(mu, axis=2)
    w = np.maximum(w, eps)
    wbar = w / w.sum(axis=1, keepdims=True)
    return w, wbar


def rule_outputs(X: np.ndarray, consequent: np.ndarray) -> np.ndarray:
    """(n,R) local TSK outputs."""
    X = np.asarray(X, dtype=float)
    A = np.concatenate([np.ones((len(X), 1)), X], axis=1)
    return A @ np.asarray(consequent, dtype=float).T


def anfis_predict(X: np.ndarray, params: ANFISParams, and_operator: str = "product", eps: float = 1e-9,
                  clip_output: bool = False) -> Tuple[np.ndarray, Dict]:
    w, wbar = firing_strengths(X, params.centers, params.sigmas, and_operator, eps)
    f = rule_outputs(X, params.consequent)
    raw = np.sum(wbar * f, axis=1)
    out = np.clip(raw, 0.0, 1.0) if clip_output else raw
    trace = {
        "membership": gaussian_membership(X, params.centers, params.sigmas),
        "w": w,
        "wbar": wbar,
        "rule_outputs": f,
        "raw_output": raw,
        "output": out,
    }
    return out, trace


def _ridge_lse(A: np.ndarray, y: np.ndarray, wbar: np.ndarray, lam: float) -> np.ndarray:
    """Weighted ridge least squares for rule consequents."""
    R = wbar.shape[1]
    d = A.shape[1]
    P = np.zeros((R, d, d), dtype=float)
    q = np.zeros((R, d), dtype=float)
    for r in range(R):
        wr = wbar[:, r]
        Aw = A * np.sqrt(wr)[:, None]
        yw = y * np.sqrt(wr)
        P[r] = Aw.T @ Aw + lam * np.eye(d)
        q[r] = Aw.T @ yw
    params = np.zeros((R, d), dtype=float)
    for r in range(R):
        try:
            params[r] = np.linalg.solve(P[r], q[r])
        except np.linalg.LinAlgError:
            params[r] = np.linalg.lstsq(P[r], q[r], rcond=None)[0]
    return params


def fit_anfis(X: np.ndarray, y: np.ndarray, centers_init: np.ndarray, sigmas_init: np.ndarray,
              and_operator: str = "product", lam: float = 1e-4, max_epochs: int = 100,
              lr: float = 0.01, sigma_min: float = 0.05, firing_eps: float = 1e-9,
              verbose: bool = False) -> Tuple[ANFISParams, List[Dict]]:
    """Hybrid learning: forward ridge LSE for consequents, backward gradient for Gaussian params."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    centers = np.asarray(centers_init, dtype=float).copy()
    sigmas = np.asarray(sigmas_init, dtype=float).copy()
    R, D = centers.shape
    A = np.concatenate([np.ones((len(X), 1)), X], axis=1)
    # initialize consequents via ridge with initial memberships
    w, wbar = firing_strengths(X, centers, sigmas, and_operator, firing_eps)
    consequent = _ridge_lse(A, y, wbar, lam)
    hist: List[Dict] = []
    for epoch in range(1, max_epochs + 1):
        # ---- forward pass ----
        w, wbar = firing_strengths(X, centers, sigmas, and_operator, firing_eps)
        f = rule_outputs(X, consequent)
        raw = np.sum(wbar * f, axis=1)
        loss = float(np.mean((raw - y) ** 2))
        hist.append({"epoch": epoch, "loss_mse": loss})
        # ---- consequent update (ridge LSE) ----
        consequent = _ridge_lse(A, y, wbar, lam)
        # recompute after consequent update
        f = rule_outputs(X, consequent)
        raw = np.sum(wbar * f, axis=1)
        err = raw - y
        # ---- backward pass: gradient descent on centers/sigmas ----
        # L = (1/n) sum (raw-y)^2
        # dL/d(raw) = 2/n * (raw-y)
        # d(raw)/d(mu_rk) = (wbar_r / mu_rk) * (f_r - raw)
        # d(mu)/d(c) = mu * (x-c)/sigma^2
        # d(mu)/d(sigma) = mu * (x-c)^2/sigma^3
        mu = gaussian_membership(X, centers, sigmas)  # (n,R,D)
        mu_safe = np.maximum(mu, firing_eps)
        coef = (2.0 * err)[:, None, None]  # (n,1,1)
        base = coef * (wbar[:, :, None] / mu_safe) * (f[:, :, None] - raw[:, None, None])  # (n,R,1)
        grad_c = base * mu * (X[:, None, :] - centers[None, :, :]) / (sigmas[None, :, :] ** 2)  # (n,R,D)
        diff2 = (X[:, None, :] - centers[None, :, :]) ** 2
        grad_s = base * mu * diff2 / (sigmas[None, :, :] ** 3)
        grad_c_mean = grad_c.mean(axis=0)
        grad_s_mean = grad_s.mean(axis=0)
        centers = centers - lr * grad_c_mean
        sigmas = sigmas - lr * grad_s_mean
        sigmas = np.maximum(sigmas, sigma_min)
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"epoch {epoch}: loss={loss:.6f}")
    params = ANFISParams(centers=centers, sigmas=sigmas, consequent=consequent)
    return params, hist


def save_anfis_params(params: ANFISParams, path: str) -> None:
    import json
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "centers": params.centers.tolist(),
            "sigmas": params.sigmas.tolist(),
            "consequent": params.consequent.tolist(),
        }, f)


def load_anfis_params(path: str) -> ANFISParams:
    import json
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return ANFISParams(centers=np.asarray(d["centers"]), sigmas=np.asarray(d["sigmas"]), consequent=np.asarray(d["consequent"]))
