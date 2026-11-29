"""Post-hoc Platt (sigmoid on logit) calibration fitted strictly on Validation scores."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

EPS = 1e-6


def _clip_logit(p) -> np.ndarray:
    p_arr = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return logit(p_arr).reshape(-1, 1)


class IdentityCalibrator:
    """Pass-through calibrator used for the unweighted dummy prior reference."""

    method = "identity"

    def fit(self, p, y=None):
        self.slope_ = 1.0
        self.intercept_ = 0.0
        return self

    def transform(self, p) -> np.ndarray:
        return np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)


class PlattCalibrator:
    """Two-parameter Platt scaling on log-odds: p_cal = sigmoid(a * logit(p) + b)."""

    method = "platt"

    def fit(self, p, y):
        lr = LogisticRegression(penalty=None, tol=1e-9, max_iter=1000).fit(
            _clip_logit(p), np.asarray(y, dtype=int)
        )
        self.slope_ = float(lr.coef_[0, 0])
        self.intercept_ = float(lr.intercept_[0])
        return self

    def transform(self, p) -> np.ndarray:
        z = self.slope_ * _clip_logit(p)[:, 0] + self.intercept_
        return np.clip(expit(z), EPS, 1.0 - EPS)


class CalibratedModel:
    """Picklable inference wrapper combining an estimator and a post-hoc calibrator."""

    def __init__(self, base_model, calibrator):
        self.base_model = base_model
        self.calibrator = calibrator

    def predict_proba_raw(self, X) -> np.ndarray:
        if hasattr(self.base_model, "booster_"):
            return np.asarray(self.base_model.booster_.predict(X, num_threads=4), dtype=float)
        return np.asarray(self.base_model.predict_proba(X)[:, 1], dtype=float)

    def predict_proba(self, X) -> np.ndarray:
        p = self.calibrator.transform(self.predict_proba_raw(X))
        return np.column_stack([1.0 - p, p])


def cross_fit_platt(p, y, folds: int = 5, seed: int = 42) -> np.ndarray:
    """Out-of-fold Platt predictions on Validation so threshold selection stays unbiased."""
    p_arr = np.asarray(p, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    out = np.empty_like(p_arr)
    for fit_ix, val_ix in StratifiedKFold(folds, shuffle=True, random_state=seed).split(p_arr, y_arr):
        out[val_ix] = PlattCalibrator().fit(p_arr[fit_ix], y_arr[fit_ix]).transform(p_arr[val_ix])
    return out


def ece(y, p, bins: int = 10) -> float:
    """10-bin Expected Calibration Error."""
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    idx = np.minimum((bins * p_arr).astype(int), bins - 1)
    return float(sum(abs((p_arr[idx == i] - y_arr[idx == i]).sum()) for i in range(bins)) / len(y_arr))


def slope_intercept(y, p) -> tuple[float, float]:
    lr = LogisticRegression(penalty=None, tol=1e-9, max_iter=1000).fit(
        _clip_logit(p), np.asarray(y, dtype=int)
    )
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])
