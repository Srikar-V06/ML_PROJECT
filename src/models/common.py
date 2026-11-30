"""Shared split loading, validation threshold selection, Platt calibration, and Test readout."""
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from threadpoolctl import threadpool_limits

from src.calibration import (
    CalibratedModel,
    IdentityCalibrator,
    PlattCalibrator,
    cross_fit_platt,
    ece,
    slope_intercept,
)

DATA = ROOT / "data/processed"
PREDS = DATA / "preds"
MODELS = ROOT / "artifacts/models"
METRICS = ROOT / "artifacts/metrics"
KEYS = (
    "logistic_regression",
    "pca_logistic_regression",
    "decision_tree",
    "random_forest",
    "adaboost",
    "gradient_boosting",
    "xgboost",
    "lightgbm",
    "catboost",
)
BASELINE = "dummy_baseline"
BASELINE_NAME = "Baseline (Majority / Prior)"
ALL_KEYS = (BASELINE, *KEYS)
MAX_CURVE_POINTS = 200


def validation_leader(tuning):
    """Choose by validation average precision, then validation ROC-AUC and model key."""
    return min(KEYS, key=lambda k: (-tuning[k]["val_pr_auc"], -tuning[k]["val_roc_auc"], k))


def _downsample_curve(x: np.ndarray, y: np.ndarray, t: np.ndarray | None = None, limit: int = MAX_CURVE_POINTS):
    n = len(x)
    if n <= limit:
        idx = np.arange(n)
    else:
        idx = np.unique(np.round(np.linspace(0, n - 1, limit)).astype(int))
    out = [x[idx].tolist(), y[idx].tolist()]
    if t is not None:
        # Handle threshold arrays which may be length n - 1 for PR curves or n for ROC curves
        t_vals = []
        for i in idx:
            val = t[min(i, len(t) - 1)] if len(t) > 0 else 0.5
            t_vals.append(float(val) if np.isfinite(val) else None)
        out.append(t_vals)
    return out


def complexity(key, model):
    if key == BASELINE:
        return "0 learned feature weights (prior probability constant)"
    if key in ("pca_logistic_regression", "logistic_regression"):
        lr = model if key == "logistic_regression" else model.named_steps["lr"]
        result = {"lr_parameters": int(lr.coef_.size + lr.intercept_.size)}
        if key == "pca_logistic_regression":
            pca = model.named_steps["pca"]
            result.update(
                pca_components=int(pca.n_components_),
                explained_variance=float(pca.explained_variance_ratio_.sum()),
            )
        return result
    if key == "xgboost":
        return {"trees": int(model.get_booster().num_boosted_rounds())}
    if key == "lightgbm":
        return {"trees": int(model.booster_.num_trees())}
    if key == "catboost":
        return {"trees": int(model.tree_count_), "total_leaves": int(model.get_tree_leaf_counts().sum())}
    trees = [model] if key == "decision_tree" else np.asarray(model.estimators_, dtype=object).ravel()
    return {
        "trees": int(len(trees)),
        "max_depth": int(max(t.tree_.max_depth for t in trees)),
        "total_leaves": int(sum(t.tree_.n_leaves for t in trees)),
    }


def _score_summary(y_true, y_prob) -> dict:
    return dict(
        roc_auc=float(roc_auc_score(y_true, y_prob)),
        pr_auc=float(average_precision_score(y_true, y_prob)),
        log_loss=float(log_loss(y_true, y_prob)),
        brier_score=float(brier_score_loss(y_true, y_prob)),
        ece=float(ece(y_true, y_prob)),
    )


def _best_f1_threshold(yv, val_prob) -> float:
    vp, vr, vt = precision_recall_curve(yv, val_prob)
    vf = 2 * vp[:-1] * vr[:-1] / np.maximum(vp[:-1] + vr[:-1], 1e-15)
    return float(vt[int(np.argmax(vf))])


def benchmark(key, build, configs):
    from src.models.search import fit_weights, probabilities, select

    PREDS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)

    meta = json.loads((DATA / "metadata.json").read_text())

    def split(name):
        return tuple(np.load(DATA / f"{prefix}_{name}.npy", mmap_mode="r") for prefix in ("X", "y"))

    X, y = split("train")
    Xv, yv = split("val")
    with threadpool_limits(limits=4), joblib.parallel_config(backend="threading"):
        reference = key == BASELINE
        tuning = (
            dict(
                best_params={},
                tuning_trials=[],
                tuning_time_sec=0.0,
                tuning_status="N/A - Non-ML Reference Baseline",
            )
            if reference
            else select(key, build, meta, configs, X, y, Xv, yv)
        )
        model = build(meta).set_params(**tuning["best_params"])
        kwargs = fit_weights(key, y)
        start = perf_counter()
        model.fit(X, y, **kwargs)
        train_sec = perf_counter() - start

        def predict_raw(rows):
            return probabilities(model, rows)

        val_raw = predict_raw(Xv)
        train_raw = predict_raw(X)
        Xt, yt = split("test")
        test_raw = predict_raw(Xt)

        # Fit post-hoc Platt calibration strictly on Validation
        if reference:
            calibrator = IdentityCalibrator().fit(val_raw, yv)
            val_cal = calibrator.transform(val_raw)
            train_cal = calibrator.transform(train_raw)
            test_cal = calibrator.transform(test_raw)
            threshold = 0.5
            threshold_raw = 0.5
        else:
            val_oof_cal = cross_fit_platt(val_raw, yv, folds=5, seed=42)
            calibrator = PlattCalibrator().fit(val_raw, yv)
            val_cal = calibrator.transform(val_raw)
            train_cal = calibrator.transform(train_raw)
            test_cal = calibrator.transform(test_raw)
            threshold = _best_f1_threshold(yv, val_oof_cal)
            threshold_raw = _best_f1_threshold(yv, val_raw)

        # Latency timings (base + calibrated transform is negligible)
        for _ in range(5):
            predict_raw(Xt[:1])
        start = perf_counter()
        for i in range(200):
            predict_raw(Xt[i : i + 1])
        single_ms = (perf_counter() - start) * 1000 / 200
        batch = Xt[:1000]
        predict_raw(batch)
        start = perf_counter()
        for _ in range(10):
            predict_raw(batch)
        batch_ms = (perf_counter() - start) * 1e6 / (10 * len(batch))

    # Persist predictions locally (gitignored) for downstream cost/significance modules
    np.save(PREDS / f"{key}_val_raw.npy", np.asarray(val_raw, dtype=np.float64))
    np.save(PREDS / f"{key}_val_cal.npy", np.asarray(val_cal, dtype=np.float64))
    np.save(PREDS / f"{key}_test_raw.npy", np.asarray(test_raw, dtype=np.float64))
    np.save(PREDS / f"{key}_test_cal.npy", np.asarray(test_cal, dtype=np.float64))

    model_path = MODELS / f"{key}.joblib"
    joblib.dump(model, model_path, compress=3)
    cal_model_path = MODELS / f"{key}_calibrated.joblib"
    joblib.dump(CalibratedModel(model, calibrator), cal_model_path, compress=3)

    scores_cal = _score_summary(yt, test_cal)
    scores_raw = _score_summary(yt, test_raw)
    slope_raw, intercept_raw = slope_intercept(yt, test_raw) if not reference else (None, None)
    slope_cal, intercept_cal = slope_intercept(yt, test_cal) if not reference else (None, None)

    metrics, matrices = {}, {}
    for label, cutoff in (("default", 0.5), ("tuned", threshold)):
        pred = test_cal >= cutoff
        metrics[label] = dict(
            **scores_cal,
            threshold=cutoff,
            f1=float(f1_score(yt, pred)),
            precision=float(precision_score(yt, pred, zero_division=0)),
            recall=float(recall_score(yt, pred)),
            accuracy=float(accuracy_score(yt, pred)),
        )
        matrices[label] = confusion_matrix(yt, pred, labels=[0, 1]).tolist()

    uncalibrated_tuned_pred = test_raw >= threshold_raw
    uncalibrated_metrics = dict(
        **scores_raw,
        threshold=threshold_raw,
        f1=float(f1_score(yt, uncalibrated_tuned_pred)),
        precision=float(precision_score(yt, uncalibrated_tuned_pred, zero_division=0)),
        recall=float(recall_score(yt, uncalibrated_tuned_pred)),
        accuracy=float(accuracy_score(yt, uncalibrated_tuned_pred)),
    )

    fpr, tpr, rt = roc_curve(yt, test_cal)
    precision, recall, pt = precision_recall_curve(yt, test_cal)
    fpr_ds, tpr_ds, rt_ds = _downsample_curve(fpr, tpr, rt)
    rec_ds, prec_ds, pt_ds = _downsample_curve(recall, precision, pt)

    true_cal, pred_cal = calibration_curve(yt, test_cal, n_bins=10)
    true_raw, pred_raw = calibration_curve(yt, test_raw, n_bins=10)

    diagnostics = {}
    for split_name, labels, probs in (("train", y, train_cal), ("val", yv, val_cal), ("test", yt, test_cal)):
        diagnostics[split_name + "_roc_auc"] = float(roc_auc_score(labels, probs))
        diagnostics[split_name + "_pr_auc"] = float(average_precision_score(labels, probs))
    for metric in ("roc_auc", "pr_auc"):
        diagnostics["overfit_gap_" + metric] = float(diagnostics["train_" + metric] - diagnostics["test_" + metric])

    result = dict(
        **tuning,
        **diagnostics,
        final_train_time_sec=train_sec,
        model_key=key,
        is_baseline=reference,
        metrics=metrics,
        uncalibrated_metrics=uncalibrated_metrics,
        calibration=dict(
            method=calibrator.method,
            platt_slope=float(calibrator.slope_),
            platt_intercept=float(calibrator.intercept_),
            test_slope_raw=slope_raw,
            test_intercept_raw=intercept_raw,
            test_slope_cal=slope_cal,
            test_intercept_cal=intercept_cal,
            brier_raw=scores_raw["brier_score"],
            brier_calibrated=scores_cal["brier_score"],
            ece_raw=scores_raw["ece"],
            ece_calibrated=scores_cal["ece"],
            roc_auc_invariance_diff=abs(scores_cal["roc_auc"] - scores_raw["roc_auc"]),
            pr_auc_invariance_diff=abs(scores_cal["pr_auc"] - scores_raw["pr_auc"]),
        ),
        confusion_matrix=matrices,
        validation=dict(
            f1=float(f1_score(yv, val_cal >= threshold)),
            pr_auc=float(average_precision_score(yv, val_cal)),
            rule="Fixed majority threshold 0.5"
            if reference
            else "Maximum 5-fold cross-fitted Validation F1 on Platt-calibrated scores.",
        ),
        roc_curve=dict(fpr=fpr_ds, tpr=tpr_ds, thresholds=rt_ds),
        pr_curve=dict(precision=prec_ds, recall=rec_ds, thresholds=pt_ds),
        calibration_curve=dict(
            prob_true=true_cal.tolist(),
            prob_pred=pred_cal.tolist(),
            prob_true_raw=true_raw.tolist(),
            prob_pred_raw=pred_raw.tolist(),
        ),
        train_time_sec=train_sec,
        single_inference_ms=single_ms,
        batch_inference_ms_per_1k=batch_ms,
        model_size_mb=cal_model_path.stat().st_size / 1e6,
        complexity_summary=complexity(key, model),
    )
    (METRICS / f"{key}.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"{key}: Test PR={scores_cal['pr_auc']:.4f}, ROC={scores_cal['roc_auc']:.4f}, "
        f"Brier raw={scores_raw['brier_score']:.4f} -> cal={scores_cal['brier_score']:.4f}, "
        f"ECE raw={scores_raw['ece']:.4f} -> cal={scores_cal['ece']:.4f}",
        flush=True,
    )
