"""Paired CatBoost ablation of months since first origination; no production writes."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.common import DATA, METRICS, MODELS
from src.transformer import LoanTransformer


def scores(y, p):
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "brier": brier_score_loss(y, p)}


def run():
    saved = joblib.load(MODELS / "catboost.joblib")
    fields = joblib.load(MODELS / "preprocessor.joblib").columns_
    data = pd.read_csv(next((ROOT / "data/raw").rglob("sample_with_member_id.csv")),
                       low_memory=False).sort_values(["issue_d", "id"]).set_index("id")
    date = pd.to_datetime(data.issue_d)
    month = date.dt.year * 12 + date.dt.month
    month -= month.min()
    output = []

    def compare(label, train, test, X, Xt, original=None):
        before = original if original is not None else clone(saved).fit(X, train.target)
        extended = np.column_stack((X, month.loc[train.index].to_numpy(dtype=np.float32)))
        expanded_test = np.column_stack((Xt, month.loc[test.index].to_numpy(dtype=np.float32)))
        after = clone(saved).fit(extended, train.target)
        base = scores(test.target, before.predict_proba(Xt)[:, 1])
        dated = scores(test.target, after.predict_proba(expanded_test)[:, 1])
        result = dict(period=label, train_rows=len(train), evaluation_rows=len(test),
                      no_date=base, with_issue_month=dated,
                      delta={k: dated[k] - base[k] for k in base})
        output.append(result)
        print(label, result["delta"], flush=True)

    for start, end in [("2013-01", "2014-01"), ("2014-01", "2015-01"), ("2015-01", "2015-05")]:
        test = data.loc[(date >= start) & (date < end)]
        cutoff = month.loc[test.index].min()
        for mature in (False, True):
            eligible = month + data.term + 6 < cutoff if mature else month < cutoff
            train = data.loc[eligible]
            pre = LoanTransformer().fit(train[fields])
            compare(start + " to " + end + " (end exclusive), " +
                    ("term + 6 months elapsed" if mature else "all earlier originations"),
                    train, test, pre.transform(train[fields]), pre.transform(test[fields]))

    train = data.loc[np.load(DATA / "id_train.npy")]
    test = data.loc[np.load(DATA / "id_test.npy")]
    compare("Frozen 45k test", train, test, np.load(DATA / "X_train.npy", mmap_mode="r"),
            np.load(DATA / "X_test.npy", mmap_mode="r"), original=saved)
    official = json.loads((METRICS / "catboost.json").read_text())["metrics"]["tuned"]
    for key, ref in (("roc_auc","roc_auc"), ("pr_auc","pr_auc"), ("brier","brier_score")):
        np.testing.assert_allclose(output[-1]["no_date"][key], official[ref])
    path = ROOT / "artifacts/analysis/issue_month_study.json"
    path.write_text(json.dumps({"estimator": "catboost", "parameters": saved.get_params(),
        "feature": "Elapsed calendar months since June 2007",
        "method": "Fixed previously selected parameters and seed. Historical preprocessing fits only on eligible training rows. "
                  "Term plus six months is a maturity proxy; actual label publication dates are unavailable. "
                  "The frozen test was previously evaluated. Deltas are with date minus without date.", "results": output},
        indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
