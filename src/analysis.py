"""Reproduce course analyses from the frozen cohort and nine fitted estimators."""
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.common import DATA, KEYS, METRICS, MODELS
from src.transformer import LoanTransformer

OUT = ROOT / "artifacts/analysis"
SEED = 42
FLAGS = "Missingness Indicator Flags"
TERMS = "Loan Terms"
FINANCE = "Borrower Financials & DTI"
PROFILE = "Borrower Profile & Purpose"
BUREAU = "Credit History & Bureau"


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, allow_nan=False, indent=1)+"\n", encoding="utf-8")


def split(name):
    return tuple(np.load(DATA / f"{k}_{name}.npy", mmap_mode="r") for k in ("X", "y", "id"))


def sample(y, size):
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=size, random_state=SEED)
    return np.sort(next(splitter.split(np.zeros(len(y)), y))[1])


def groups(transformer):
    raw = dict.fromkeys(transformer.columns_, BUREAU)
    for group, columns in {
        TERMS: "loan_amnt term int_rate installment grade sub_grade initial_list_status",
        FINANCE: "annual_inc annual_inc_joint verification_status verification_status_joint dti dti_joint",
        PROFILE: "emp_title emp_length home_ownership purpose addr_state application_type",
    }.items():
        raw.update(dict.fromkeys(columns.split(), group))
    processed = {}
    for name in transformer.names_:
        if name.endswith("_is_missing"):
            processed[name] = FLAGS
        else:
            source = max((c for c in raw if name == c or name.startswith(c+"_")), key=len)
            processed[name] = raw[source]
    return {"raw": raw, "processed": processed}


def probabilities(model, X):
    if hasattr(model, "booster_"):
        return model.booster_.predict(X, num_threads=4)
    return model.predict_proba(X)[:, 1]


def check_cohort(pre):
    """Match the original Parquet cohort to the frozen row order and schema."""
    parquet, = (ROOT / "data/raw").rglob("sample.parquet")
    frame = pd.read_parquet(parquet).sort_values(["issue_d", "id"])
    excluded = {"id", "issue_d", "target"}
    if set(frame.columns) - excluded != set(pre.columns_):
        raise ValueError("Parquet predictors differ from the fitted origination schema")
    offset = 0
    for name in ("train", "val", "test"):
        X, y, ids = split(name)
        part = frame.iloc[offset:offset+len(y)]
        np.testing.assert_array_equal(part.id, ids)
        np.testing.assert_array_equal(part.target, y)
        if X.shape != (len(y), len(pre.names_)):
            raise ValueError(f"Unexpected processed shape in {name}")
        offset += len(y)
    summary = json.loads((METRICS / "preprocessing_summary.json").read_text())
    n_train = summary["splits"]["train"]["rows"]
    varying = int((frame.iloc[:n_train][pre.columns_].nunique() > 1).sum())
    if (len(frame) != offset or offset != summary["modeling_rows"] or offset < 100000
            or varying != summary["raw_feature_count"] or varying < 50
            or len(pre.names_) != summary["processed_feature_count"]):
        raise ValueError("Cohort or feature audit failed")


def evaluate(model, X, y, Xv, yv, Xt, yt, key):
    weights = compute_sample_weight("balanced", y) if key in ("adaboost", "gradient_boosting") else None
    kwargs = {} if weights is None else {"sample_weight": weights}
    start = perf_counter()
    model.fit(X, y, **kwargs)
    seconds = perf_counter()-start
    precision, recall, thresholds = precision_recall_curve(yv, probabilities(model, Xv))
    f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1], 1e-15)
    threshold = float(thresholds[np.argmax(f1)])
    prob = probabilities(model, Xt)
    return dict(roc_auc=float(roc_auc_score(yt, prob)), pr_auc=float(average_precision_score(yt, prob)),
                f1=float(f1_score(yt, prob >= threshold)), threshold=threshold, train_time_sec=seconds)


def benchmark(models, pre):
    _, y, ids = split("train")
    _, yt, tids = split("test")
    _, yv, vids = split("val")
    raw = pd.read_csv(next((ROOT/"data/raw").rglob("sample_with_member_id.csv")), low_memory=False).set_index("id")
    tr, te = sample(y, 70000), sample(yt, 30000)
    fields = pre.columns_
    transformer = LoanTransformer().fit(raw.loc[ids[tr], fields])
    X = transformer.transform(raw.loc[ids[tr], fields])
    Xt = transformer.transform(raw.loc[tids[te], fields])
    Xv = transformer.transform(raw.loc[vids, fields])
    y, yt = y[tr], yt[te]
    names = transformer.names_
    mapping = groups(transformer)
    domains = np.array(list(mapping["processed"].values()))
    base, drops, top = {}, {}, {}
    for key in KEYS:
        model = clone(models[key])
        if "n_jobs" in model.get_params(deep=False):
            model.set_params(n_jobs=-1)
        if key == "xgboost":
            model.set_params(scale_pos_weight=float((y==0).sum()/y.sum()))
        base[key] = evaluate(model, X, y, Xv, yv, Xt, yt, key)
        if key == "logistic_regression":
            importance = np.abs(model.coef_[0])*X.std(axis=0, dtype=np.float64)
            order = np.argsort(-importance, kind="stable")
        def fit_variant(cols):
            return evaluate(clone(model), X[:, cols], y, Xv[:, cols], yv, Xt[:, cols], yt, key)
        domain_names = list(dict.fromkeys(domains))
        sizes = (10, 20, 35, 50)
        variants = [domains != group for group in domain_names] + [order[:k] for k in sizes]
        # These two sklearn ensembles fit on one core. Independent variants may share
        # read-only split arrays, but each needs its own unfitted estimator.
        workers = 4 if key in ("adaboost", "gradient_boosting") else 1
        results = joblib.Parallel(n_jobs=workers, prefer="threads")(
            joblib.delayed(fit_variant)(cols) for cols in variants)
        drops[key] = {}
        for group, result in zip(domain_names, results):
            result["delta"] = {m: result[m]-base[key][m] for m in ("roc_auc", "pr_auc", "f1")}
            drops[key][group] = result
        top[key] = dict(zip(map(str,sizes), results[len(domain_names):]))
        top[key]["All"] = base[key]
        print(f"Completed matched baseline, five group drops and four Top-K refits: {key}", flush=True)
    return dict(seed=SEED, train_rows=len(y), train_defaults=int(y.sum()), test_rows=len(yt),
                test_defaults=int(yt.sum()), validation_rows=len(yv), groups=mapping, baseline=base,
                ablation=drops, top_k=top, ranking_method="70k training LR absolute coefficient times training-column SD",
                ranking=[names[i] for i in order])


def pca_study(models, reports):
    X, y, _ = split("train")
    Xt, yt, _ = split("test")
    Xv, yv, _ = split("val")
    full = PCA(svd_solver="covariance_eigh").fit(X)
    rows = []
    selected = models["pca_logistic_regression"].named_steps["pca"].n_components
    for budget in sorted({.5,.7,.8,.9,.95,.99,1.0,selected}):
        key = "logistic_regression" if budget == 1 else "pca_logistic_regression"
        model = models[key]
        if budget in (selected, 1.0):
            r = reports[key]
            row = dict(r["metrics"]["tuned"], train_time_sec=r["train_time_sec"], single_inference_ms=r["single_inference_ms"])
        else:
            model = clone(model).set_params(pca__n_components=budget)
            row = evaluate(model, X, y, Xv, yv, Xt, yt, key)
            probabilities(model, Xt[:1])
            start = perf_counter()
            for i in range(200):
                probabilities(model, Xt[i:i+1])
            row["single_inference_ms"] = (perf_counter()-start)*5
        count = X.shape[1] if budget == 1 else int(model.named_steps["pca"].n_components_)
        rows.append(dict(budget=budget, components=count, **row))
    return dict(cumulative_variance=np.cumsum(full.explained_variance_ratio_,dtype=float).tolist(), budgets=rows)


def permutation_scores(model, X, y, names):
    imp = permutation_importance(model, X, y, scoring="average_precision",
                                 random_state=SEED, n_repeats=5, n_jobs=1)
    return {name:dict(mean=float(v),sd=float(s))
            for name,v,s in zip(names,imp.importances_mean,imp.importances_std)}


def importance_study(models, reports, names):
    X, _, _ = split("train")
    Xt, yt, _ = split("test")
    sd = X.std(axis=0, dtype=np.float64)
    native = {}
    for key, model in models.items():
        if key == "logistic_regression":
            scores = abs(model.coef_[0])*sd
        elif key == "pca_logistic_regression":
            scores = abs(model.named_steps["lr"].coef_[0] @ model.named_steps["pca"].components_)*sd
        else:
            scores = model.feature_importances_
        native[key] = {name:float(v) for name,v in zip(names,scores)}
    ix = sample(yt, 10000)
    picked = {max(KEYS,key=lambda k:reports[k]["metrics"]["tuned"][metric]) for metric in ("roc_auc","pr_auc")}
    if len(picked) == 1:
        picked.add(max((k for k in KEYS if k not in picked),
                       key=lambda k:reports[k]["metrics"]["tuned"]["pr_auc"]))
    permutation = {}
    for key in sorted(picked):
        print(f"Permutation importance: {key}", flush=True)
        permutation[key] = permutation_scores(models[key], Xt[ix], yt[ix], names)
    return dict(native=native, permutation=permutation, repeats=5, rows=len(ix), defaults=int(yt[ix].sum()), seed=SEED)


def run(reuse_studies=False):
    OUT.mkdir(parents=True,exist_ok=True)
    pre = joblib.load(MODELS/"preprocessor.joblib")
    models = {k:joblib.load(MODELS/f"{k}.joblib") for k in KEYS}
    check_cohort(pre)
    reports = {k:json.loads((METRICS/f"{k}.json").read_text()) for k in (*KEYS, "dummy_baseline")}
    if reuse_studies:
        result = json.loads((OUT/"ablation_studies.json").read_text())
    else:
        with threadpool_limits(limits=4), joblib.parallel_config(backend="threading"):
            result = benchmark(models,pre)
            result["full_groups"] = groups(pre)
            result["pca"] = pca_study(models,reports)
            result["importance"] = importance_study(models,reports,pre.names_)
        save("ablation_studies.json",result)
    from analysis_figures import render
    render(reports,result,split("test")[1],OUT,ROOT)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-studies", action="store_true", help="Render existing ML studies when the nine fitted classifiers are unchanged")
    run(parser.parse_args().reuse_studies)
