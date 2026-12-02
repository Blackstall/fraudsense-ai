"""Evaluation helpers: threshold selection, metrics at operating points, curves and drift references."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from fraudsense.monitoring import psi  # noqa: F401  (re-exported for callers)

# Operating-point targets chosen on the validation month (design choices for this demo):
HIGH_PRECISION_TARGET = 0.90  # "High" alerts should be right at least 9 times in 10
MEDIUM_RECALL_TARGET = 0.95  # "Medium or High" alerts should catch nearly all detectable fraud


def ranking_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def choose_thresholds(y: np.ndarray, p: np.ndarray) -> dict:
    precision, recall, thr = precision_recall_curve(y, p)
    precision, recall = precision[:-1], recall[:-1]  # align with thresholds
    ok = precision >= HIGH_PRECISION_TARGET
    high = float(thr[ok][np.argmax(recall[ok])]) if ok.any() else float(thr[-1])
    ok = recall >= MEDIUM_RECALL_TARGET
    medium = float(thr[ok].max()) if ok.any() else float(thr[0])
    medium = min(medium, high * 0.999)
    return {"medium": round(medium, 6), "high": round(high, 6)}


def at_threshold(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(t),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "alert_rate": float(pred.mean()),
        "alerts": int(pred.sum()),
        "reviews_per_fraud_caught": float((tp + fp) / tp) if tp else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def curves(y: np.ndarray, p: np.ndarray, points: int = 120) -> dict:
    precision, recall, _ = precision_recall_curve(y, p)
    fpr, tpr, _ = roc_curve(y, p)

    def thin(a: np.ndarray, b: np.ndarray) -> list[list[float]]:
        idx = np.unique(np.linspace(0, len(a) - 1, min(points, len(a))).astype(int))
        return [[round(float(a[i]), 4), round(float(b[i]), 4)] for i in idx]

    return {"pr": thin(recall, precision), "roc": thin(fpr, tpr)}


def threshold_sweep(y: np.ndarray, p: np.ndarray) -> list[dict]:
    """Precision/recall/alert volume across thresholds, for the dashboard's what-if slider."""
    out = []
    for t in np.round(np.concatenate([np.linspace(0.01, 0.1, 10), np.linspace(0.12, 0.96, 43)]), 3):
        m = at_threshold(y, p, float(t))
        out.append({k: m[k] for k in ("threshold", "precision", "recall", "f1", "alerts")} | m["confusion_matrix"])
    return out


def score_histogram(y: np.ndarray, p: np.ndarray, bins: int = 20) -> dict:
    edges = np.linspace(0, 1, bins + 1)
    return {
        "edges": [round(float(e), 3) for e in edges],
        "legitimate": np.histogram(p[y == 0], edges)[0].tolist(),
        "fraud": np.histogram(p[y == 1], edges)[0].tolist(),
    }


def reference_distribution(df: pd.DataFrame, columns: list[str], bins: int = 10) -> dict:
    """Quantile bins and proportions on the training data, used for PSI drift checks."""
    ref = {}
    for col in columns:
        x = df[col].dropna().to_numpy()
        edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:  # binary / near-constant feature: use value bins
            edges = np.array([-np.inf, 0.5, np.inf]) if set(np.unique(x)) <= {0.0, 1.0} else np.array([-np.inf, np.median(x), np.inf])
        else:
            edges[0], edges[-1] = -np.inf, np.inf
        counts = np.histogram(x, edges)[0]
        ref[col] = {
            "edges": [float(e) for e in edges],
            "proportions": (counts / max(1, counts.sum())).round(6).tolist(),
            "missing_rate": float(df[col].isna().mean()),
        }
    return ref
