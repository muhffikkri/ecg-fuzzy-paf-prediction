"""Evaluation metrics and grouped cross-validation helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold


def make_group_split(y: np.ndarray, groups: np.ndarray, n_splits: int = 5,
                     strategy: str = "StratifiedGroupKFold", shuffle: bool = True,
                     seed: int = 42) -> Tuple[object, np.ndarray, str]:
    """Return (splitter, group_fold_map, actual_strategy)."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        raise ValueError("Need at least 2 distinct groups for grouped CV")
    if n_splits > n_groups:
        n_splits = n_groups
    actual = strategy
    if strategy == "StratifiedGroupKFold":
        try:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=shuffle, random_state=seed if shuffle else None)
            # validate viability
            list(splitter.split(np.zeros((len(y), 1)), y, groups))
        except Exception:
            actual = "GroupKFold"
            splitter = GroupKFold(n_splits=n_splits)
    else:
        actual = "GroupKFold"
        splitter = GroupKFold(n_splits=n_splits)
    splitter.n_splits = n_splits
    return splitter, groups, actual


def assign_group_folds(groups: np.ndarray, splitter, y: np.ndarray) -> pd.DataFrame:
    """Return mapping of group -> fold using first occurrence assignment."""
    rows = []
    for fold, (_, va_idx) in enumerate(splitter.split(np.zeros((len(y), 1)), y, groups)):
        for g in np.unique(groups[va_idx]):
            rows.append({"group": g, "fold": fold})
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def safe_metric(fn, y_true, y_pred, default=None):
    try:
        return float(fn(y_true, y_pred))
    except Exception:
        return default


def compute_classification_metrics(y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray,
                                   threshold: float = 0.5) -> Dict:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = np.asarray(y_pred, dtype=int)
    classes = np.unique(y_true)
    m = {
        "accuracy": safe_metric(accuracy_score, y_true, y_pred),
        "precision": safe_metric(lambda a, b: precision_score(a, b, zero_division=0), y_true, y_pred),
        "recall_sensitivity": safe_metric(lambda a, b: recall_score(a, b, zero_division=0), y_true, y_pred),
        "f1_score": safe_metric(lambda a, b: f1_score(a, b, zero_division=0), y_true, y_pred),
        "roc_auc": None,
        "n_samples": int(len(y_true)),
        "n_pos": int(np.sum(y_true == 1)),
        "n_neg": int(np.sum(y_true == 0)),
        "threshold": threshold,
    }
    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        m["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    except Exception:
        m["specificity"] = None
    if len(classes) == 2:
        try:
            m["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except Exception:
            m["roc_auc"] = None
    else:
        m["roc_auc"] = None
    try:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        m["tn"], m["fp"], m["fn"], m["tp"] = [int(x) for x in cm.ravel()]
    except Exception:
        m["tn"] = m["fp"] = m["fn"] = m["tp"] = None
    return m


def aggregate_metrics(per_fold: List[Dict]) -> Dict:
    keys = ["accuracy", "precision", "recall_sensitivity", "specificity", "f1_score", "roc_auc"]
    out = {}
    for k in keys:
        vals = [f.get(k) for f in per_fold if f.get(k) is not None and np.isfinite(f.get(k, np.nan))]
        out[f"{k}_mean"] = float(np.mean(vals)) if vals else None
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if vals else None)
        out[f"{k}_n_folds"] = int(len(vals))
    # aggregate confusion matrix
    for k in ["tn", "fp", "fn", "tp"]:
        vals = [f.get(k) for f in per_fold if f.get(k) is not None]
        out[f"{k}_sum"] = int(np.sum(vals)) if vals else 0
    # aggregate by pooled predictions is handled by caller
    return out


def baseline_predictions(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, baseline: str, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    if baseline == "majority":
        maj = 1 if np.mean(y_train) >= 0.5 else 0
        pred = np.full(len(X_test), maj, dtype=int)
        return pred.astype(float), pred
    if baseline == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import MinMaxScaler
        sc = MinMaxScaler().fit(X_train)
        model = LogisticRegression(max_iter=1000, random_state=seed)
        model.fit(sc.transform(X_train), y_train)
        score = model.predict_proba(sc.transform(X_test))[:, 1]
        pred = (score >= 0.5).astype(int)
        return score, pred
    raise ValueError(f"Unknown baseline: {baseline}")
