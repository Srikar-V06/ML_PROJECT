"""Shared split loading, validation threshold selection and held-out evaluation."""
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                            confusion_matrix, f1_score, log_loss, precision_recall_curve,
                            precision_score, recall_score, roc_auc_score, roc_curve)
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
MODELS = ROOT / "artifacts/models"
METRICS = ROOT / "artifacts/metrics"
KEYS = ("logistic_regression", "pca_logistic_regression", "decision_tree", "random_forest",
        "adaboost", "gradient_boosting", "xgboost", "lightgbm", "catboost")


BASELINE = "dummy_baseline"
BASELINE_NAME = "Baseline (Majority / Prior)"
ALL_KEYS = (BASELINE, *KEYS)


def complexity(key, model):
    if key == BASELINE:
        return "0 learned feature weights (prior probability constant)"
    if key in ("pca_logistic_regression", "logistic_regression"):
        lr = model if key == "logistic_regression" else model.named_steps["lr"]
        result = {"lr_parameters": lr.coef_.size + lr.intercept_.size}
        if key == "pca_logistic_regression":
            pca = model.named_steps["pca"]
            result.update(pca_components=int(pca.n_components_),
                          explained_variance=float(pca.explained_variance_ratio_.sum()))
        return result
    if key == "xgboost":
        return {"trees": model.get_booster().num_boosted_rounds()}
    if key == "lightgbm":
        return {"trees": model.booster_.num_trees()}
    if key == "catboost":
        return {"trees": model.tree_count_, "total_leaves": int(model.get_tree_leaf_counts().sum())}
    trees = [model] if key == "decision_tree" else np.asarray(model.estimators_, dtype=object).ravel()
    return {"trees": len(trees), "max_depth": int(max(t.tree_.max_depth for t in trees)),
            "total_leaves": int(sum(t.tree_.n_leaves for t in trees))}


def benchmark(key, build, configs):
    from search import fit_weights, probabilities, select
    meta = json.loads((DATA / "metadata.json").read_text())
    def split(name):
        return tuple(np.load(DATA / f"{prefix}_{name}.npy", mmap_mode="r") for prefix in ("X", "y"))
    X, y = split("train")
    Xv, yv = split("val")
    with threadpool_limits(limits=4), joblib.parallel_config(backend="threading"):
        reference = key == BASELINE
        tuning = (dict(best_params={}, tuning_trials=[], tuning_time_sec=0.0,
                       tuning_status="N/A - Non-ML Reference Baseline") if reference else
                  select(key, build, meta, configs, X, y, Xv, yv))
        model = build(meta).set_params(**tuning["best_params"])
        kwargs = fit_weights(key, y)
        start = perf_counter()
        model.fit(X, y, **kwargs)
        train_sec = perf_counter() - start
        def predict(rows):
            return probabilities(model, rows)
        val_prob = predict(Xv)
        if reference:
            threshold = .5
        else:
            vp, vr, vt = precision_recall_curve(yv, val_prob)
            vf = 2 * vp[:-1] * vr[:-1] / np.maximum(vp[:-1] + vr[:-1], 1e-15)
            best = int(np.argmax(vf))
            threshold = float(vt[best])
        train_prob = predict(X)
        Xt, yt = split("test")
        prob = predict(Xt)
        for _ in range(5):
            predict(Xt[:1])
        start = perf_counter()
        for i in range(200):
            predict(Xt[i:i+1])
        single_ms = (perf_counter()-start)*1000/200
        batch = Xt[:1000]
        predict(batch)
        start = perf_counter()
        for _ in range(10):
            predict(batch)
        batch_ms = (perf_counter()-start)*1e6/(10*len(batch))
    model_path = MODELS / f"{key}.joblib"
    joblib.dump(model, model_path, compress=3)
    scores = dict(roc_auc=roc_auc_score(yt, prob), pr_auc=average_precision_score(yt, prob),
                  log_loss=log_loss(yt, prob), brier_score=brier_score_loss(yt, prob))
    metrics, matrices = {}, {}
    for label, cutoff in (("default", .5), ("tuned", threshold)):
        pred = prob >= cutoff
        metrics[label] = dict(**scores, threshold=cutoff, f1=f1_score(yt, pred),
                              precision=precision_score(yt, pred, zero_division=0),
                              recall=recall_score(yt, pred), accuracy=accuracy_score(yt, pred))
        matrices[label] = confusion_matrix(yt, pred, labels=[0,1]).tolist()
    fpr, tpr, rt = roc_curve(yt, prob)
    precision, recall, pt = precision_recall_curve(yt, prob)
    true, predicted = calibration_curve(yt, prob, n_bins=10)
    diagnostics = {}
    for split_name, labels, probs in (("train", y, train_prob), ("val", yv, val_prob), ("test", yt, prob)):
        diagnostics[split_name+"_roc_auc"] = roc_auc_score(labels, probs)
        diagnostics[split_name+"_pr_auc"] = average_precision_score(labels, probs)
    for metric in ("roc_auc", "pr_auc"):
        diagnostics["overfit_gap_"+metric] = diagnostics["train_"+metric]-diagnostics["test_"+metric]
    result = dict(**tuning, **diagnostics, final_train_time_sec=train_sec,
                  model_key=key, is_baseline=reference, metrics=metrics, confusion_matrix=matrices,
                  validation=dict(f1=f1_score(yv, val_prob >= threshold), pr_auc=average_precision_score(yv, val_prob),
                                  rule="Fixed majority threshold 0.5" if reference else "Maximum validation F1; lowest threshold on ties. PR-AUC is average precision and is threshold-independent."),
                  roc_curve=dict(fpr=fpr.tolist(), tpr=tpr.tolist(),
                                 thresholds=[float(t) if np.isfinite(t) else None for t in rt]),
                  pr_curve=dict(precision=precision.tolist(), recall=recall.tolist(), thresholds=pt.tolist()),
                  calibration_curve=dict(prob_true=true.tolist(), prob_pred=predicted.tolist()),
                  y_prob=prob.tolist(), train_time_sec=train_sec, single_inference_ms=single_ms,
                  batch_inference_ms_per_1k=batch_ms, model_size_mb=model_path.stat().st_size/1e6,
                  complexity_summary=complexity(key, model))
    (METRICS / f"{key}.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    print(f"{key}: test AP={scores['pr_auc']:.4f}, tuned F1={metrics['tuned']['f1']:.4f}", flush=True)
