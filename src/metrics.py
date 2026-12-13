"""Metrik multi-label dan pencarian threshold per kelas (hanya dari validation set)."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)


def best_thresholds(y_val, p_val):
    grid = np.arange(5, 96) / 100            # 0.05 .. 0.95, langkah 0.01
    out = []
    for c in range(y_val.shape[1]):
        scores = [f1_score(y_val[:, c], p_val[:, c] >= t, zero_division=0) for t in grid]
        out.append(float(grid[int(np.argmax(scores))]))
    return np.array(out)


def evaluate(y, p, thresholds):
    pred = (p >= thresholds).astype(int)
    res = {
        "macro_roc_auc": roc_auc_score(y, p, average="macro"),
        "micro_roc_auc": roc_auc_score(y, p, average="micro"),
        "macro_pr_auc": average_precision_score(y, p, average="macro"),
        "subset_accuracy": accuracy_score(y, pred),
    }
    for avg in ("macro", "micro", "weighted"):
        res[f"{avg}_f1"] = f1_score(y, pred, average=avg, zero_division=0)
    res["macro_precision"] = precision_score(y, pred, average="macro", zero_division=0)
    res["macro_recall"] = recall_score(y, pred, average="macro", zero_division=0)
    res = {k: float(v) for k, v in res.items()}
    res["per_class"] = {
        "roc_auc": roc_auc_score(y, p, average=None).tolist(),
        "pr_auc": average_precision_score(y, p, average=None).tolist(),
        "f1": f1_score(y, pred, average=None, zero_division=0).tolist(),
    }
    return res
