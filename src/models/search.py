"""Holdout hyperparameter selection with chronological train-tail early stopping (zero Val leakage)."""
from time import perf_counter

import numpy as np
from lightgbm import early_stopping
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_sample_weight

TAIL_FRACTION = 0.10
MAX_BOOST_ROUNDS = 2000
EARLY_STOP_PATIENCE = 50


def probabilities(model, rows):
    if hasattr(model, "booster_"):
        return model.booster_.predict(rows, num_threads=4)
    return model.predict_proba(rows)[:, 1]


def fit_weights(key, y):
    if key in ("adaboost", "gradient_boosting"):
        return {"sample_weight": compute_sample_weight("balanced", y)}
    return {}


def select(key, build, meta, configs, X, y, Xv, yv):
    """Select best hyperparameters on Val; boosters early-stop strictly on chronological Train tail."""
    start = perf_counter()
    if key in ("random_forest", "adaboost", "gradient_boosting"):
        sampler = StratifiedShuffleSplit(n_splits=1, train_size=60000, random_state=42)
        idx, _ = next(sampler.split(np.zeros(len(y)), y))
        X_search, y_search = X[idx], y[idx]
    else:
        X_search, y_search = X, y

    is_booster = key in ("xgboost", "lightgbm", "catboost")
    if is_booster:
        # Train array is pre-sorted chronologically (issue_d, id); carve latest 10% tail for early stopping.
        cut = round((1.0 - TAIL_FRACTION) * len(X_search))
        X_fit, y_fit = X_search[:cut], y_search[:cut]
        X_tail, y_tail = X_search[cut:], y_search[cut:]
    else:
        X_fit, y_fit = X_search, y_search

    trials = []
    for params in configs:
        model = build(meta).set_params(**params)
        kwargs = fit_weights(key, y_fit)
        if key == "xgboost":
            model.set_params(n_estimators=MAX_BOOST_ROUNDS, early_stopping_rounds=EARLY_STOP_PATIENCE, eval_metric="aucpr")
            kwargs.update(eval_set=[(X_tail, y_tail)], verbose=False)
        elif key == "lightgbm":
            model.set_params(n_estimators=MAX_BOOST_ROUNDS, metric="average_precision")
            kwargs.update(eval_set=[(X_tail, y_tail)], callbacks=[early_stopping(EARLY_STOP_PATIENCE, first_metric_only=True, verbose=False)])
        elif key == "catboost":
            model.set_params(iterations=MAX_BOOST_ROUNDS, eval_metric="PRAUC:use_weights=false")
            kwargs.update(eval_set=(X_tail, y_tail), early_stopping_rounds=EARLY_STOP_PATIENCE, use_best_model=True)

        then = perf_counter()
        model.fit(X_fit, y_fit, **kwargs)
        # Score strictly on Validation (Xv, yv) — never used for early stopping!
        prob = probabilities(model, Xv)
        final_params = params.copy()
        if key == "xgboost":
            best_iter = int(model.best_iteration + 1)
            final_params["n_estimators"] = max(1, round(best_iter / (1.0 - TAIL_FRACTION)))
        elif key == "lightgbm":
            best_iter = int(model.best_iteration_)
            final_params["n_estimators"] = max(1, round(best_iter / (1.0 - TAIL_FRACTION)))
        elif key == "catboost":
            best_iter = int(model.tree_count_)
            final_params["iterations"] = max(1, round(best_iter / (1.0 - TAIL_FRACTION)))

        trial = dict(
            params=final_params,
            val_pr_auc=float(average_precision_score(yv, prob)),
            val_roc_auc=float(roc_auc_score(yv, prob)),
            trial_time_sec=perf_counter() - then,
        )
        if is_booster:
            trial["train_tail_best_iter"] = best_iter
        trials.append(trial)
        print(f"{key} trial {len(trials)}/{len(configs)}: validation AP {trial['val_pr_auc']:.6f}", flush=True)

    winner = max(trials, key=lambda t: (t["val_pr_auc"], t["val_roc_auc"]))
    return dict(
        best_params=winner["params"],
        tuning_trials=trials,
        tuning_time_sec=perf_counter() - start,
        search_train_rows=len(X_fit),
        search_tail_rows=len(X_tail) if is_booster else 0,
        validation_rows=len(yv),
    )
