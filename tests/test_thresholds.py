"""Tests of threshold selection and metrics."""
import numpy as np
import pytest

from pneumonia.evaluate import (apply_thresholds, per_view_thresholds,
                                recall_threshold, report)


def make_fake_predictions(n=3000, seed=0):
    """Fake model outputs with the AP/PA confounder: AP images have more pneumonia and higher probabilities."""
    rng = np.random.default_rng(seed)
    views = rng.choice(["AP", "PA"], n)
    labels = (rng.random(n) < np.where(views == "AP", 0.38, 0.09)).astype(int)
    probs = np.clip(0.3 * labels + 0.3 * (views == "AP") + rng.normal(0.3, 0.15, n), 0, 1)
    return probs, labels, views


@pytest.mark.parametrize("target", [0.70, 0.85, 0.95])
def test_recall_threshold_reaches_target(target):
    """Requirement: the chosen threshold gives at least the target sensitivity."""
    probs, labels, _ = make_fake_predictions()
    threshold = recall_threshold(labels, probs, target)
    recall = (probs[labels == 1] >= threshold).mean()
    assert recall >= target


def test_per_view_thresholds_differ_when_views_differ():
    """With a confounder, AP needs a higher threshold than PA."""
    probs, labels, views = make_fake_predictions()
    thresholds = per_view_thresholds(labels, probs, views, target=0.85)
    assert thresholds["AP"] > thresholds["PA"]


def test_recall_target_met_in_each_view():
    """Requirement: with per-view thresholds, sensitivity reaches the target in BOTH AP and PA."""
    probs, labels, views = make_fake_predictions()
    thresholds = per_view_thresholds(labels, probs, views, target=0.85)
    table = report(probs, labels, views, thresholds)
    assert table.loc["AP", "recall"] >= 0.85
    assert table.loc["PA", "recall"] >= 0.85


def test_apply_thresholds_per_view():
    """Each image is compared with the threshold of its own view position."""
    probs, views = np.array([0.5, 0.5]), np.array(["AP", "PA"])
    preds = apply_thresholds(probs, views, {"AP": 0.6, "PA": 0.4})
    assert preds.tolist() == [0, 1]


def test_apply_single_threshold_is_inclusive():
    """A probability equal to the threshold counts as positive."""
    preds = apply_thresholds(np.array([0.3, 0.5, 0.7]), np.array(["AP"] * 3), 0.5)
    assert preds.tolist() == [0, 1, 1]


def test_report_structure():
    probs, labels, views = make_fake_predictions()
    table = report(probs, labels, views, 0.5)
    assert list(table.index) == ["All", "AP", "PA"]
    assert {"AUC", "recall", "precision", "false_pos_rate", "mean_prob_neg"} <= set(table.columns)


def test_report_shows_the_confounder():
    """The mean probability given to negatives is higher in AP than in PA."""
    probs, labels, views = make_fake_predictions()
    table = report(probs, labels, views, 0.5)
    assert table.loc["AP", "mean_prob_neg"] > table.loc["PA", "mean_prob_neg"]


def test_report_handles_no_predicted_positives():
    """Edge case: a threshold so high that nothing is flagged must not crash the report."""
    probs, labels, views = make_fake_predictions()
    table = report(probs, labels, views, 2.0)
    assert (table["recall"] == 0).all()
    assert (table["precision"] == 0).all()


def test_perfect_classifier_has_auc_one():
    labels = np.array([0, 1] * 50)
    views = np.array(["AP", "AP", "PA", "PA"] * 25)     # each view contains both classes
    probs = labels * 0.9 + 0.05
    table = report(probs, labels, views, 0.5)
    assert (table["AUC"] == 1.0).all()                   # overall, AP and PA
