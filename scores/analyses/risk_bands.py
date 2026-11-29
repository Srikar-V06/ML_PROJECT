"""Summarize frozen test predictions across all benchmark models at a common policy cutoff."""
from pathlib import Path

import pandas as pd

ROOT = Path("scores/artifacts/p3")


def summarize():
    records = []
    bands = ["0–5%", "5–10%", "10–20%", "20–40%", "40–100%"]
    for model in pd.read_csv(ROOT / "tables/benchmark.csv").model:
        pred = pd.read_parquet(ROOT / "predictions" / f"{model}_test.parquet")
        risk = pred.y_prob
        if not risk.between(0, 1).all() or not pred.y_true.isin([0, 1]).all():
            raise ValueError(f"Invalid scores or labels for {model}")
        pred["band"] = pd.cut(risk, [0, .05, .10, .20, .40, float("inf")], labels=bands, right=False)
        reject = risk >= 1 / 11
        pred["false_decline"] = reject & pred.y_true.eq(0)
        pred["missed_default"] = ~reject & pred.y_true.eq(1)
        groups = pred.groupby("band", observed=True)
        table = groups.agg(n=("y_true", "size"), actual_dr=("y_true", "mean"), mean_pred_p=("y_prob", "mean"),
                           fp_count=("false_decline", "sum"), fn_count=("missed_default", "sum"))
        table["error_rate"] = (table.fp_count + table.fn_count) / table.n
        records.append(table.reset_index().assign(model=model))
    pd.concat(records, ignore_index=True).to_csv("scores/analyses/risk_bands.csv", index=False)


if __name__ == "__main__":
    summarize()
