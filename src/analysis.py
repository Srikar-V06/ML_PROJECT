"""Run feature-group ablations, Top-K curves, PCA sweep, and permutation importance strictly on Validation."""
import json
from pathlib import Path
import sys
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
if str(ROOT) not in sys.path:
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
    (OUT / name).write_text(json.dumps(obj, allow_nan=False, indent=1) + "\n", encoding="utf-8")


def split(name):
    return tuple(np.load(DATA / f"{k}_{name}.npy", mmap_mode="r") for k in ("X", "y", "id"))


def sample(y, size):
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=size, random_state=SEED)
    return np.sort(next(splitter.split(np.zeros(len(y)), y))[1])


def _load_raw_cohort() -> pd.DataFrame:
    csvs = list((ROOT / "data/raw").rglob("sample_with_member_id.csv")) if (ROOT / "data/raw").exists() else []
    if csvs:
        return pd.read_csv(csvs[0], low_memory=False).set_index("id")
    parquet = ROOT / "data/processed/p1p2_300k/sample.parquet"
    frame = pd.read_parquet(parquet)
    for col in frame.columns:
        if pd.api.types.is_datetime64_any_dtype(frame[col]):
            s = frame[col].dt.strftime("%Y-%m-%d")
            frame[col] = s.astype(object).where(frame[col].notna(), np.nan)
        elif pd.api.types.is_string_dtype(frame[col]):
            frame[col] = frame[col].astype(object).where(frame[col].notna(), np.nan)
    return frame.set_index("id")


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
            source = max((c for c in raw if name == c or name.startswith(c + "_")), key=len)
            processed[name] = raw[source]
    return {"raw": raw, "processed": processed}


def probabilities(model, X):
    if hasattr(model, "booster_"):
        return model.booster_.predict(X, num_threads=4)
    return model.predict_proba(X)[:, 1]


def check_cohort(pre):
    parquet = ROOT / "data/processed/p1p2_300k/sample.parquet"
    if not parquet.is_file():
        return
    frame = pd.read_parquet(parquet).sort_values(["issue_d", "id"])
    excluded = {"id", "issue_d", "target"}
    if set(frame.columns) - excluded != set(pre.columns_):
        raise ValueError("Parquet predictors differ from the fitted origination schema")
    offset = 0
    for name in ("train", "val", "test"):
        X, y, ids = split(name)
        part = frame.iloc[offset : offset + len(y)]
        np.testing.assert_array_equal(part.id, ids)
        np.testing.assert_array_equal(part.target, y)
        if X.shape != (len(y), len(pre.names_)):
            raise ValueError(f"Unexpected processed shape in {name}")
        offset += len(y)
    summary = json.loads((METRICS / "preprocessing_summary.json").read_text())
    n_train = summary["splits"]["train"]["rows"]
    varying = int((frame.iloc[:n_train][pre.columns_].nunique() > 1).sum())
    if (
        len(frame) != offset
        or offset != summary["modeling_rows"]
        or offset < 100000
        or varying != summary["raw_feature_count"]
        or varying < 50
        or len(pre.names_) != summary["processed_feature_count"]
    ):
        raise ValueError("Cohort or feature audit failed")


def evaluate(model, X, y, X_val, y_val, key):
    """Tune threshold internally on Train-tail probe, refit on 100% of X, and evaluate strictly on Validation."""
    cut = round(0.90 * len(X))
    probe = clone(model)
    w_probe = compute_sample_weight("balanced", y[:cut]) if key in ("adaboost", "gradient_boosting") else None
    probe.fit(X[:cut], y[:cut], **({} if w_probe is None else {"sample_weight": w_probe}))
    precision, recall, thresholds = precision_recall_curve(y[cut:], probabilities(probe, X[cut:]))
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    threshold = float(thresholds[int(np.argmax(f1))])

    weights = compute_sample_weight("balanced", y) if key in ("adaboost", "gradient_boosting") else None
    start = perf_counter()
    model.fit(X, y, **({} if weights is None else {"sample_weight": weights}))
    seconds = perf_counter() - start
    prob = probabilities(model, X_val)
    return dict(
        roc_auc=float(roc_auc_score(y_val, prob)),
        pr_auc=float(average_precision_score(y_val, prob)),
        f1=float(f1_score(y_val, prob >= threshold)),
        threshold=threshold,
        train_time_sec=seconds,
    )


def benchmark(models, pre):
    _, y, ids = split("train")
    _, yv, vids = split("val")
    raw = _load_raw_cohort()
    tr, va = sample(y, 70000), sample(yv, 30000)
    fields = pre.columns_
    transformer = LoanTransformer().fit(raw.loc[ids[tr], fields])
    X = transformer.transform(raw.loc[ids[tr], fields])
    Xv = transformer.transform(raw.loc[vids[va], fields])
    y, yv = y[tr], yv[va]
    names = transformer.names_
    mapping = groups(transformer)
    domains = np.array(list(mapping["processed"].values()))
    base, drops, top = {}, {}, {}
    order = None
    for key in KEYS:
        model = clone(models[key])
        if "n_jobs" in model.get_params(deep=False):
            model.set_params(n_jobs=-1)
        if key == "xgboost":
            model.set_params(scale_pos_weight=float((y == 0).sum() / y.sum()))
        base[key] = evaluate(model, X, y, Xv, yv, key)
        if key == "logistic_regression":
            importance = np.abs(model.coef_[0]) * X.std(axis=0, dtype=np.float64)
            order = np.argsort(-importance, kind="stable")

        def fit_variant(cols):
            return evaluate(clone(model), X[:, cols], y, Xv[:, cols], yv, key)

        domain_names = list(dict.fromkeys(domains))
        sizes = (10, 20, 35, 50)
        variants = [domains != group for group in domain_names] + [order[:k] for k in sizes]
        workers = 4 if key in ("adaboost", "gradient_boosting") else 1
        results = joblib.Parallel(n_jobs=workers, prefer="threads")(
            joblib.delayed(fit_variant)(cols) for cols in variants
        )
        drops[key] = {}
        for group, result in zip(domain_names, results):
            result["delta"] = {m: result[m] - base[key][m] for m in ("roc_auc", "pr_auc", "f1")}
            drops[key][group] = result
        top[key] = dict(zip(map(str, sizes), results[len(domain_names) :]))
        top[key]["All"] = base[key]
        print(f"Completed Val-only group drops and Top-K refits: {key}", flush=True)

    return dict(
        seed=SEED,
        eval_split="val",
        train_rows=len(y),
        train_defaults=int(y.sum()),
        test_rows=len(yv),
        test_defaults=int(yv.sum()),
        validation_rows=len(yv),
        groups=mapping,
        baseline=base,
        ablation=drops,
        top_k=top,
        ranking_method="70k training LR absolute coefficient times training-column SD (evaluated strictly on 30k Validation)",
        ranking=[names[i] for i in order],
    )


def pca_study(models, reports):
    X, y, _ = split("train")
    Xv, yv, _ = split("val")
    full = PCA(svd_solver="covariance_eigh").fit(X)
    rows = []
    selected = models["pca_logistic_regression"].named_steps["pca"].n_components
    for budget in sorted({0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0, selected}):
        key = "logistic_regression" if budget == 1 else "pca_logistic_regression"
        model = clone(models[key])
        if budget < 1:
            model.set_params(pca__n_components=budget)
        row = evaluate(model, X, y, Xv, yv, key)
        probabilities(model, Xv[:1])
        start = perf_counter()
        for i in range(200):
            probabilities(model, Xv[i : i + 1])
        row["single_inference_ms"] = (perf_counter() - start) * 5
        count = X.shape[1] if budget == 1 else int(model.named_steps["pca"].n_components_)
        rows.append(dict(budget=budget, components=count, **row))
    return dict(
        eval_split="val",
        cumulative_variance=np.cumsum(full.explained_variance_ratio_, dtype=float).tolist(),
        budgets=rows,
    )


def permutation_scores(model, X, y, names):
    imp = permutation_importance(model, X, y, scoring="average_precision", random_state=SEED, n_repeats=5, n_jobs=1)
    return {name: dict(mean=float(v), sd=float(s)) for name, v, s in zip(names, imp.importances_mean, imp.importances_std)}


def importance_study(models, reports, names):
    X, _, _ = split("train")
    Xv, yv, _ = split("val")
    sd = X.std(axis=0, dtype=np.float64)
    native = {}
    for key, model in models.items():
        if key == "logistic_regression":
            scores = abs(model.coef_[0]) * sd
        elif key == "pca_logistic_regression":
            scores = abs(model.named_steps["lr"].coef_[0] @ model.named_steps["pca"].components_) * sd
        else:
            scores = model.feature_importances_
        native[key] = {name: float(v) for name, v in zip(names, scores)}
    ix = sample(yv, 10000)
    picked = {max(KEYS, key=lambda k: reports[k]["val_pr_auc"])}
    picked.add(max((k for k in KEYS if k not in picked), key=lambda k: reports[k]["val_pr_auc"]))
    permutation = {}
    for key in sorted(picked):
        print(f"Permutation importance (Validation 10k): {key}", flush=True)
        permutation[key] = permutation_scores(models[key], Xv[ix], yv[ix], names)
    return dict(
        eval_split="val",
        native=native,
        permutation=permutation,
        repeats=5,
        rows=len(ix),
        defaults=int(yv[ix].sum()),
        seed=SEED,
    )


def run(reuse_studies=False):
    OUT.mkdir(parents=True, exist_ok=True)
    pre = joblib.load(MODELS / "preprocessor.joblib")
    models = {k: joblib.load(MODELS / f"{k}.joblib") for k in KEYS}
    check_cohort(pre)
    reports = {k: json.loads((METRICS / f"{k}.json").read_text()) for k in (*KEYS, "dummy_baseline")}
    if reuse_studies:
        result = json.loads((OUT / "ablation_studies.json").read_text())
    else:
        with threadpool_limits(limits=4), joblib.parallel_config(backend="threading"):
            result = benchmark(models, pre)
            result["full_groups"] = groups(pre)
            result["pca"] = pca_study(models, reports)
            result["importance"] = importance_study(models, reports, pre.names_)
        save("ablation_studies.json", result)
    from src.analysis_figures import render

    render(reports, result, split("test")[1], OUT, ROOT)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-studies", action="store_true")
    run(parser.parse_args().reuse_studies)
