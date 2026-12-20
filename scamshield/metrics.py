"""Evaluation helpers: macro-F1, PR-AUC and per-slice reporting."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score

from . import config as C
from .data import slice_masks


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def get_scores(model, X):
    """Class scores with columns ordered as config.CLASSES (probabilities if available)."""
    if hasattr(model, "predict_proba"):
        s = model.predict_proba(X)
    else:
        s = model.decision_function(X)
    order = [list(model.classes_).index(c) for c in C.CLASSES]
    return np.asarray(s)[:, order]


def get_probs(model, X):
    """Probabilities with columns ordered as config.CLASSES (softmax of scores if needed)."""
    if hasattr(model, "predict_proba"):
        return get_scores(model, X)
    return softmax(get_scores(model, X))


def compute_metrics(y_true, y_pred, scores=None) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = [c for c in C.CLASSES if c in set(y_true)]
    out = {
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "pr_auc": np.nan,
    }
    if scores is not None:
        aps = []
        for c in labels:
            pos = (y_true == c)
            if 0 < pos.sum() < len(pos):
                aps.append(average_precision_score(pos, scores[:, C.CLASSES.index(c)]))
        if aps:
            out["pr_auc"] = float(np.mean(aps))
    return out


def evaluate_by_slice(df, y_pred, scores=None) -> pd.DataFrame:
    """Metrics for each evaluation slice (all / public_english / custom / hinglish)."""
    rows = []
    y_true = df.label.values
    for name, mask in slice_masks(df).items():
        if mask.sum() == 0:
            continue
        m = compute_metrics(y_true[mask], np.asarray(y_pred)[mask], None if scores is None else scores[mask])
        rows.append({"slice": name, **m})
    return pd.DataFrame(rows)


def unsafe_metrics(y_true, p_unsafe, threshold=0.5) -> dict:
    """Binary view (safe vs spam/scam): used for the cost analysis and the bias audit."""
    y = np.isin(np.asarray(y_true), C.UNSAFE).astype(int)
    pred = (np.asarray(p_unsafe) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "recall_unsafe": tp / max(tp + fn, 1),
        "false_positive_rate": fp / max(fp + tn, 1),
        "precision_unsafe": tp / max(tp + fp, 1),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
