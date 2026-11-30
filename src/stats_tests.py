"""Statistical rigor: exact DeLong ROC-AUC tests, 1,000-resample paired bootstrap CIs, and Holm adjustment."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm, rankdata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.common import ALL_KEYS, BASELINE, DATA, METRICS, PREDS, validation_leader

NAMES = ("roc_auc", "pr_auc", "brier_score")
N_BOOTSTRAP = 1000
SEED = 42


def _inputs(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected aligned 1D arrays with both binary classes present.")
    return y, np.clip(p, 0.0, 1.0)


class Ranked:
    """Cache score sort order and tie blocks for fast O(N) weighted bootstrap metrics."""

    def __init__(self, y, p):
        self.y, self.p = _inputs(y, p)
        self.order = np.argsort(-self.p, kind="stable")
        score = self.p[self.order]
        self.end = np.flatnonzero(np.r_[score[:-1] != score[1:], True])
        self.labels = self.y[self.order]
        self.squared = (self.p - self.y) ** 2

    def metrics(self, weights: np.ndarray) -> np.ndarray:
        w = weights[self.order]
        tp = np.cumsum(w * self.labels)[self.end]
        fp = np.cumsum(w * (1 - self.labels))[self.end]
        tpr = tp / tp[-1]
        fpr = fp / fp[-1]
        roc_auc = float(np.trapezoid(np.r_[0.0, tpr], np.r_[0.0, fpr]))
        precision = np.divide(tp, tp + fp, out=np.zeros(len(tp)), where=(tp + fp) > 0)
        pr_auc = float(np.sum(np.diff(tpr, prepend=0.0) * precision))
        brier = float(np.sum(weights * self.squared) / weights.sum())
        return np.array([roc_auc, pr_auc, brier], dtype=float)


def bootstrap_indices(y: np.ndarray, n_bootstrap: int = N_BOOTSTRAP, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    weights_list = []
    n = len(y)
    while len(weights_list) < n_bootstrap:
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        if w[y == 1].sum() > 0 and w[y == 0].sum() > 0:
            weights_list.append(w)
    return np.asarray(weights_list, dtype=int)


def delong_test(y_true, scores_a, scores_b) -> dict:
    """Exact paired DeLong test for correlated ROC-AUC comparison."""
    y, a = _inputs(y_true, scores_a)
    _, b = _inputs(y, scores_b)
    pos = y == 1
    m, n = int(pos.sum()), int((~pos).sum())
    if min(m, n) < 2:
        raise ValueError("Paired DeLong requires at least 2 observations per class.")
    effects = []
    for scores in (a, b):
        x, z = scores[pos], scores[~pos]
        ranks = rankdata(np.r_[x, z])
        effects.append(((ranks[:m] - rankdata(x)) / n, 1.0 - (ranks[m:] - rankdata(z)) / m))
    dx, dz = (effects[0][i] - effects[1][i] for i in (0, 1))
    diff = float(dx.mean())
    se = float(np.sqrt(dx.var(ddof=1) / m + dz.var(ddof=1) / n))
    z_stat = float(diff / se) if se > 0 else (None if diff else 0.0)
    p_val = float(2.0 * norm.sf(abs(z_stat))) if z_stat is not None else 0.0
    return dict(
        difference=diff,
        se=se,
        z=z_stat,
        p_value=p_val,
        ci95=[float(diff - 1.959964 * se), float(diff + 1.959964 * se)],
    )


def holm_adjust(p_values) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * ranked))
    out = np.empty_like(adj)
    out[order] = adj
    return out


def compute_all_tests(n_bootstrap: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    tuning = json.loads((METRICS / "tuning_summary.json").read_text())
    leader = validation_leader(tuning)
    yt = np.load(DATA / "y_test.npy")
    unit = np.ones(len(yt), dtype=int)
    weights = bootstrap_indices(yt, n_bootstrap=n_bootstrap, seed=seed)

    probs = {k: np.load(PREDS / f"{k}_test_cal.npy") for k in ALL_KEYS}
    ranked_objs = {k: Ranked(yt, probs[k]) for k in ALL_KEYS}

    boot_samples = {}
    ci_table = {}
    for k in ALL_KEYS:
        obs = ranked_objs[k].metrics(unit)
        draws = np.asarray([ranked_objs[k].metrics(w) for w in weights], dtype=float)
        boot_samples[k] = draws
        ci_table[k] = {
            name: {
                "estimate": float(obs[i]),
                "ci95": [float(np.quantile(draws[:, i], 0.025)), float(np.quantile(draws[:, i], 0.975))],
            }
            for i, name in enumerate(NAMES)
        }

    ml_keys = [k for k in ALL_KEYS if k != BASELINE]

    pairs = [(leader, other) for other in ALL_KEYS if other != leader]
    extra_pairs = [("catboost", "lightgbm"), ("catboost", "xgboost"), ("xgboost", "lightgbm"), ("random_forest", "logistic_regression"), ("decision_tree", "dummy_baseline")]
    for a, b in extra_pairs:
        if (a, b) not in pairs and (b, a) not in pairs and a != b:
            pairs.append((a, b))

    comparisons = []
    for a, b in pairs:
        dl = delong_test(yt, probs[a], probs[b])
        obs_delta = ranked_objs[a].metrics(unit) - ranked_objs[b].metrics(unit)
        delta_draws = boot_samples[a] - boot_samples[b]
        boot_dict = {}
        for i, name in enumerate(NAMES):
            d = delta_draws[:, i]
            p_boot = float((1 + np.count_nonzero(np.abs(d - obs_delta[i]) >= abs(obs_delta[i]))) / (len(d) + 1))
            boot_dict[name] = {
                "difference": float(obs_delta[i]),
                "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
                "p_value": p_boot,
            }
        comparisons.append({"model_a": a, "model_b": b, "delong_roc": dl, "paired_bootstrap": boot_dict})

    # Apply Holm adjustment across leader vs ML peers & top GBDTs
    p_dl = holm_adjust([c["delong_roc"]["p_value"] for c in comparisons])
    p_pr = holm_adjust([c["paired_bootstrap"]["pr_auc"]["p_value"] for c in comparisons])
    p_br = holm_adjust([c["paired_bootstrap"]["brier_score"]["p_value"] for c in comparisons])
    for i, c in enumerate(comparisons):
        c["delong_roc"]["p_holm"] = float(p_dl[i])
        c["paired_bootstrap"]["pr_auc"]["p_holm"] = float(p_pr[i])
        c["paired_bootstrap"]["brier_score"]["p_holm"] = float(p_br[i])

    # Verify calibration Brier improvement p-value vs uncalibrated test scores
    cal_brier_checks = {}
    for k in ml_keys:
        raw_p = np.load(PREDS / f"{k}_test_raw.npy")
        r_raw = Ranked(yt, raw_p)
        obs_diff = float(ranked_objs[k].metrics(unit)[2] - r_raw.metrics(unit)[2])
        raw_draws = np.asarray([r_raw.metrics(w)[2] for w in weights], dtype=float)
        d = boot_samples[k][:, 2] - raw_draws
        cal_brier_checks[k] = {
            "brier_calibrated": float(ranked_objs[k].metrics(unit)[2]),
            "brier_raw": float(r_raw.metrics(unit)[2]),
            "delta_brier": obs_diff,
            "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
        }

    out = {
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "test_rows": int(len(yt)),
        "leader": leader,
        "selection_split": "validation",
        "model_cis": ci_table,
        "pairwise_comparisons": comparisons,
        "calibration_brier_reduction": cal_brier_checks,
    }
    (METRICS / "significance_tests.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = compute_all_tests()
    print(f"Saved significance_tests.json (leader={res['leader']}, pairs={len(res['pairwise_comparisons'])})")
