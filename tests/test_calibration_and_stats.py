"""Tests for Platt calibration invariance/Brier gain and DeLong + paired bootstrap stats."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.calibration import PlattCalibrator, ece
from src.models.common import KEYS, validation_leader
from src.stats_tests import Ranked, bootstrap_indices, delong_test, holm_adjust


def test_platt_preserves_ranking_and_improves_brier():
    rng = np.random.default_rng(42)
    y = rng.binomial(1, 0.20, size=2000)
    raw = np.clip(0.38 + 0.28 * y + rng.normal(0, 0.14, size=2000), 1e-4, 1 - 1e-4)
    cal = PlattCalibrator().fit(raw[:1000], y[:1000])
    p_cal = cal.transform(raw[1000:])
    y_test = y[1000:]

    assert abs(roc_auc_score(y_test, p_cal) - roc_auc_score(y_test, raw[1000:])) < 1e-12
    assert abs(average_precision_score(y_test, p_cal) - average_precision_score(y_test, raw[1000:])) < 1e-12
    assert brier_score_loss(y_test, p_cal) < brier_score_loss(y_test, raw[1000:])
    assert ece(y_test, p_cal) < ece(y_test, raw[1000:])


def test_delong_bootstrap_and_committed_artifacts():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=300)
    a = np.clip(0.2 + 0.5 * y + rng.normal(0, 0.12, 300), 0.01, 0.99)
    b = np.clip(0.4 + 0.1 * y + rng.normal(0, 0.20, 300), 0.01, 0.99)
    dl = delong_test(y, a, b)
    assert dl["difference"] > 0 and 0.0 <= dl["p_value"] <= 1.0
    assert dl["ci95"][0] < dl["difference"] < dl["ci95"][1]

    w = bootstrap_indices(y, n_bootstrap=40, seed=7)
    draws = np.asarray([Ranked(y, a).metrics(row) for row in w])
    assert draws.shape == (40, 3)
    assert list(holm_adjust([0.001, 0.02, 0.4])) == [0.003, 0.04, 0.4]

    sig = json.loads(Path("artifacts/metrics/significance_tests.json").read_text(encoding="utf-8"))
    assert sig["n_bootstrap"] == 1000
    assert sig["model_cis"]["catboost"]["brier_score"]["estimate"] < sig["model_cis"]["dummy_baseline"]["brier_score"]["estimate"]

def test_policy_model_selection_uses_validation_only():
    scores = {k: {"val_pr_auc": 0.4, "val_roc_auc": 0.7, "test_pr_auc": 1.0} for k in KEYS}
    scores["decision_tree"].update(val_pr_auc=0.5, test_pr_auc=0.1)
    assert validation_leader(scores) == "decision_tree"
    scores["catboost"].update(val_pr_auc=0.5, val_roc_auc=0.71)
    assert validation_leader(scores) == "catboost"
    scores["decision_tree"]["val_roc_auc"] = 0.71
    assert validation_leader(scores) == "catboost"
