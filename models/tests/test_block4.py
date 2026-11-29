"""Block 4 (P4) tests. CI-safe: synthetic data plus tracked artifacts only (no data/ directory needed)."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from models import block4
from scores.evaluation import calibration as cal
from scores.evaluation.metrics import evaluate
from models.utils.io import digest


def synthetic(n=20_000, shift=1.5, seed=0):
    """True probabilities q; scores p are q pushed up in log-odds (like class-weighted training)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(-1.4, 1.0, n)
    y = (rng.random(n) < expit(z)).astype(int)
    return y, expit(z + shift)


def test_platt_removes_prior_odds_shift():
    y, p = synthetic()
    fitted = cal.Platt().fit(p, y)
    assert fitted.slope_ == pytest.approx(1.0, abs=0.05)
    assert fitted.intercept_ == pytest.approx(-1.5, abs=0.1)
    assert cal.ece(y, fitted.transform(p)) < 0.01 < cal.ece(y, p)


def test_isotonic_is_monotone_and_bounded():
    y, p = synthetic()
    q = cal.Isotonic().fit(p, y).transform(np.sort(p))
    assert np.all(np.diff(q) >= 0) and q.min() > 0 and q.max() < 1


def test_ece_matches_evaluate_definition():
    y, p = synthetic(shift=0.4)
    result = evaluate(y, p, "val", "synthetic", None, n_bootstrap=1)
    assert cal.ece(y, p) == pytest.approx(result["ece"])


def test_cross_fit_is_out_of_fold_and_complete():
    y, p = synthetic(n=5_000)
    oof = cal.cross_fit(y, p, "isotonic", folds=5, seed=1)
    in_sample = cal.Isotonic().fit(p, y).transform(p)
    assert oof.shape == p.shape and np.isfinite(oof).all()
    assert not np.allclose(oof, in_sample)


def test_bayes_threshold_rule():
    assert cal.bayes_thresholds([5, 10, 15]) == {"5.0": 1 / 6, "10.0": 1 / 11, "15.0": 1 / 16}


def test_summary_reports_bayes_and_tuned_costs():
    y, p = synthetic(shift=0.0)
    row = cal.summary(y, p, [10.0], tuned_thresholds={"10.0": 0.2})
    assert {"bayes_cost_10", "tuned_cost_10", "ece", "cal_slope"} <= row.keys()
    assert row["cal_slope"] == pytest.approx(1.0, abs=0.08)


def test_shap_field_mapping_and_additive_aggregation():
    from scores.analysis.block4_shap import aggregate, field_of
    fields = ["grade", "sub_grade", "emp_length", "int_rate", "loan_to_income"]
    assert field_of("category__sub_grade_B3", fields) == "sub_grade"  # longest prefix wins over "grade"
    assert field_of("category__grade_B", fields) == "grade"
    assert field_of("missing__missingindicator_emp_length", fields) == "emp_length"
    assert field_of("numeric__loan_to_income", fields) == "loan_to_income"
    assert field_of("int_rate", fields) == "int_rate"  # CatBoost native names have no prefix
    names = ["numeric__int_rate", "category__grade_A", "category__grade_B", "missing__missingindicator_emp_length"]
    values = np.arange(8, dtype=float).reshape(2, 4)
    agg = aggregate(values, names, fields)
    assert agg.loc[0, "grade"] == 3.0 and np.allclose(agg.sum(axis=1), values.sum(axis=1))


def _frame(n=2_000, seed=0):
    import pandas as pd
    rng = np.random.default_rng(seed)
    loan, term, rate = rng.uniform(1e3, 3e4, n), rng.choice([36.0, 60.0], n), rng.uniform(5, 25, n)
    from scores.analysis.block4_sensitivity import amortized_installment
    return pd.DataFrame(dict(loan_amnt=loan, term=term, int_rate=rate,
                             installment=amortized_installment(loan, term, rate), grade=rng.choice(list("ABC"), n)))


def test_rate_shock_reprices_installment_consistently():
    from scores.analysis.block4_sensitivity import amortized_installment, rate_shock
    X = _frame()
    assert amortized_installment(10_000, 36, 10.99) == pytest.approx(327.34, abs=0.01)  # real LC loan
    shocked = rate_shock(X, 2.0)
    assert np.allclose(shocked.int_rate, X.int_rate + 2) and (shocked.installment > X.installment).all()
    assert np.allclose(rate_shock(X, 2.0, reprice=False).installment, X.installment)


def test_noise_skips_discrete_fields_and_stays_in_support():
    from scores.analysis.block4_sensitivity import gaussian_noise, inject_missing
    X = _frame()
    noisy = gaussian_noise(X, 0.25, np.random.default_rng(1))
    assert noisy.term.equals(X.term) and noisy.grade.equals(X.grade)  # two-level / categorical untouched
    assert not np.allclose(noisy.int_rate, X.int_rate)
    assert noisy.int_rate.between(X.int_rate.min(), X.int_rate.max()).all()
    holes = inject_missing(X, 0.2, np.random.default_rng(1))
    assert 0.15 < holes.loan_amnt.isna().mean() < 0.25 and holes.grade.notna().all()


def test_psi_zero_for_identical_and_large_for_shift():
    from scores.analysis.block4_sensitivity import psi
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 10_000)
    assert psi(a, a) == pytest.approx(0.0, abs=1e-9)
    assert psi(a, a + 1.0) > 0.25


def test_holm_adjustment():
    from scores.analysis.block4_ablation import holm
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_ablation_arms_drop_whole_groups():
    from scores.analysis.block4_ablation import arms
    from preprocessing.features.block2 import FEATURE_GROUPS
    cols = sorted(set().union(*[g for k, g in FEATURE_GROUPS.items() if k != "engineered"]))[:200]
    spec = arms(cols)
    assert spec["full"] == ([], True) and spec["drop_engineered"] == ([], False)
    assert set(spec["drop_lc_grade_and_int_rate"][0]) == {"grade", "sub_grade", "int_rate"}
    assert set(spec["drop_affordability"][0]) == FEATURE_GROUPS["affordability"] & set(cols)


@pytest.mark.skipif(block4.LOCK.exists(), reason="Test read-out already locked")
def test_test_predictions_blocked_before_lock():
    with pytest.raises(RuntimeError):
        block4.predictions("catboost", "test")


def test_p3_freeze_untouched():
    lock = json.loads(Path("scores/artifacts/p3/test_lock.json").read_text())
    assert lock["model_count"] == 26
    assert digest("scores/artifacts/p3/model_manifest.json") == lock["manifest_sha256"]


@pytest.mark.skipif(not block4.LOCK.exists(), reason="Test read-out not yet performed")
def test_p4_lock_matches_test_predictions():
    lock = json.loads(block4.LOCK.read_text())
    for name, sha in lock["p3_test_predictions_sha256"].items():
        assert digest(f"scores/artifacts/p3/predictions/{name}_test.parquet") == sha
    assert digest("scores/artifacts/p3/test_lock.json") == lock["p3_test_lock_sha256"]
