"""Evaluation: threshold selection and metrics, overall and per view position (AP / PA)."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, recall_score, precision_score

VIEWS = ["AP", "PA"]


def youden_threshold(labels, probs):
    """Threshold maximizing sensitivity - false positive rate (Youden's J)."""
    fpr, tpr, thresholds = roc_curve(labels, probs)
    return thresholds[np.argmax(tpr - fpr)]


def recall_threshold(labels, probs, target):
    """Highest threshold that reaches at least the target recall (sensitivity)."""
    fpr, tpr, thresholds = roc_curve(labels, probs)      # tpr grows as the threshold decreases
    return thresholds[np.argmax(tpr >= target)]          # first point where the target is reached


def per_view_thresholds(labels, probs, views, method="recall", target=0.85):
    """One threshold for each view position, computed on that view's images only."""
    thresholds = {}
    for view in VIEWS:
        m = views == view
        if method == "recall":
            thresholds[view] = recall_threshold(labels[m], probs[m], target)
        else:
            thresholds[view] = youden_threshold(labels[m], probs[m])
    return thresholds


def apply_thresholds(probs, views, thresholds):
    """Binary predictions. thresholds: a single number, or a dict {"AP": t1, "PA": t2}."""
    if isinstance(thresholds, dict):
        thresholds = np.where(views == "AP", thresholds["AP"], thresholds["PA"])
    return (probs >= thresholds).astype(int)


def report(probs, labels, views, thresholds):
    """Metrics overall and per view position.
    mean_prob_neg = mean probability given to negatives: a gap between AP and PA reveals the confounder."""
    preds = apply_thresholds(probs, views, thresholds)
    rows = []
    for group in ["All"] + VIEWS:
        m = np.ones(len(labels), dtype=bool) if group == "All" else (views == group)
        negatives = labels[m] == 0
        rows.append({
            "group": group,
            "AUC": roc_auc_score(labels[m], probs[m]),
            "recall": recall_score(labels[m], preds[m]),
            "precision": precision_score(labels[m], preds[m], zero_division=0),
            "false_pos_rate": (preds[m][negatives] == 1).mean(),    # % of negatives flagged as pneumonia
            "mean_prob_neg": probs[m][negatives].mean() if group != "All" else np.nan,
        })
    return pd.DataFrame(rows).set_index("group").round(3)
