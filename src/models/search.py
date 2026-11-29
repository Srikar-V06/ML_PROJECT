"""Holdout configuration selection. Only training and validation arrays enter this module."""
from time import perf_counter

import numpy as np
from lightgbm import early_stopping
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_sample_weight


def probabilities(model, rows):
    if hasattr(model, "booster_"):
        return model.booster_.predict(rows, num_threads=4)
    return model.predict_proba(rows)[:, 1]


def fit_weights(key, y):
    if key in ("adaboost", "gradient_boosting"):
        return {"sample_weight": compute_sample_weight("balanced", y)}
    return {}


def select(key, build, meta, configs, X, y, Xv, yv):
    start = perf_counter()
    if key in ("random_forest", "adaboost", "gradient_boosting"):
        sampler = StratifiedShuffleSplit(n_splits=1, train_size=60000, random_state=42)
        idx, _ = next(sampler.split(np.zeros(len(y)), y))
        X, y = X[idx], y[idx]
    trials = []
    for params in configs:
        model = build(meta).set_params(**params)
        kwargs = fit_weights(key, y)
        if key in ("xgboost", "lightgbm", "catboost"):
            kwargs["eval_set"] = [(Xv, yv)]
        if key == "xgboost":
            model.set_params(n_estimators=500, early_stopping_rounds=25, eval_metric="aucpr")
            kwargs["verbose"] = False
        elif key == "lightgbm":
            model.set_params(n_estimators=500, metric="average_precision")
            kwargs["callbacks"] = [early_stopping(25, first_metric_only=True, verbose=False)]
        elif key == "catboost":
            model.set_params(iterations=500, eval_metric="PRAUC:use_weights=false")
            kwargs.update(early_stopping_rounds=25, use_best_model=True)
        then = perf_counter()
        model.fit(X, y, **kwargs)
        prob = probabilities(model, Xv)
        final_params = params.copy()
        if key == "xgboost":
            final_params["n_estimators"] = model.best_iteration + 1
        elif key == "lightgbm":
            final_params["n_estimators"] = model.best_iteration_
        elif key == "catboost":
            final_params["iterations"] = model.tree_count_
        trial = dict(params=final_params, val_pr_auc=float(average_precision_score(yv, prob)),
                     val_roc_auc=float(roc_auc_score(yv, prob)), trial_time_sec=perf_counter()-then)
        trials.append(trial)
        print(f"{key} trial {len(trials)}/{len(configs)}: validation AP {trial['val_pr_auc']:.6f}", flush=True)
    winner = max(trials, key=lambda t: (t["val_pr_auc"], t["val_roc_auc"]))
    return dict(best_params=winner["params"], tuning_trials=trials, tuning_time_sec=perf_counter()-start,
                search_train_rows=len(y), validation_rows=len(yv))
