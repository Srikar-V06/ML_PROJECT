"""Cost-sensitive lending evaluation: Bayes cutoffs (R in [2, 20]), Val sweep, per-loan dollar profit, and Test policies."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.common import ALL_KEYS, BASELINE, DATA, METRICS, PREDS

FUNDING_COST_RATE = 0.04
COST_RATIOS = (2.0, 5.0, 8.0, 10.0, 12.0, 15.0, 20.0)


def unit_cost_per_1k(y_true: np.ndarray, rejected: np.ndarray, ratio: float) -> float:
    fp = np.sum(rejected & (y_true == 0))
    fn = np.sum((~rejected) & (y_true == 1))
    return float((fp + ratio * fn) * 1000.0 / len(y_true))


def empirical_min_cost_threshold(y_val: np.ndarray, p_val: np.ndarray, ratio: float) -> float:
    grid = np.linspace(0.01, 0.99, 99)
    costs = [unit_cost_per_1k(y_val, p_val >= t, ratio) for t in grid]
    return float(grid[int(np.argmin(costs))])


def estimate_train_economics() -> dict:
    sample_pq = ROOT / "data/processed/p1p2_300k/sample.parquet"
    audit_pq = ROOT / "data/processed/p1p2_300k/audit.parquet"
    id_train = np.load(DATA / "id_train.npy")
    if sample_pq.is_file() and audit_pq.is_file():
        s = pd.read_parquet(sample_pq, columns=["id", "target", "loan_amnt"]).set_index("id")
        a = pd.read_parquet(
            audit_pq, columns=["id", "funded_amnt", "total_rec_prncp", "recoveries", "total_rec_int"]
        ).set_index("id")
        df = s.loc[id_train].join(a, how="inner")
        funded = df["funded_amnt"].replace(0, np.nan)
        defaulters = df[df["target"] == 1]
        paid = df[df["target"] == 0]
        lgd = float(
            ((defaulters["funded_amnt"] - defaulters["total_rec_prncp"] - defaulters["recoveries"]) / funded.loc[defaulters.index])
            .clip(0.0, 1.0)
            .mean()
        )
        gross_margin = float((paid["total_rec_int"] / funded.loc[paid.index]).clip(0.0, 2.0).mean())
        net_margin = max(0.01, gross_margin - FUNDING_COST_RATE)
        avg_loan = float(df["loan_amnt"].mean())
        source = "data/processed/p1p2_300k/{sample,audit}.parquet (Train rows)"
    else:
        lgd = 0.5580
        gross_margin = 0.1933
        net_margin = 0.1533
        avg_loan = 14307.77
        source = "literature fallback"
    r_data = lgd / net_margin
    return {
        "source": source,
        "train_rows": int(len(id_train)),
        "lgd_mean": lgd,
        "gross_margin_mean": gross_margin,
        "funding_cost_assumed": FUNDING_COST_RATE,
        "net_margin_mean": net_margin,
        "cost_ratio_data": float(r_data),
        "bayes_threshold_data": float(1.0 / (1.0 + r_data)),
        "avg_loan_amnt": avg_loan,
    }


def _policy_row(
    name: str,
    approved: np.ndarray,
    y_true: np.ndarray,
    loan_amnt: np.ndarray,
    lgd: float,
    net_margin: float,
    r_data: float,
) -> dict:
    approved = np.asarray(approved, dtype=bool)
    rejected = ~approved
    tp = int(np.sum(rejected & (y_true == 1)))
    fp = int(np.sum(rejected & (y_true == 0)))
    fn = int(np.sum(approved & (y_true == 1)))
    tn = int(np.sum(approved & (y_true == 0)))
    n = len(y_true)
    dollar_flows = np.where(y_true == 0, net_margin * loan_amnt, -lgd * loan_amnt)
    total_profit = float(np.sum(dollar_flows[approved]))
    capital = float(np.sum(loan_amnt[approved]))
    return {
        "policy": name,
        "approval_rate": float(approved.mean()),
        "approved_n": int(approved.sum()),
        "default_rate_approved": float(y_true[approved].mean()) if approved.any() else 0.0,
        "TP_declined_defaulter": tp,
        "FP_declined_good": fp,
        "FN_approved_defaulter": fn,
        "TN_approved_good": tn,
        "unit_cost_per_1k_R10": unit_cost_per_1k(y_true, rejected, 10.0),
        "unit_cost_per_1k_Rdata": unit_cost_per_1k(y_true, rejected, r_data),
        "net_profit_total_usd": total_profit,
        "net_profit_per_applicant_usd": total_profit / n,
        "capital_deployed_usd": capital,
        "roi_pct": (100.0 * total_profit / capital) if capital > 0 else 0.0,
    }


def run() -> dict:
    econ = estimate_train_economics()
    lgd = econ["lgd_mean"]
    margin = econ["net_margin_mean"]
    r_data = econ["cost_ratio_data"]

    yv = np.load(DATA / "y_val.npy")
    yt = np.load(DATA / "y_test.npy")
    id_test = np.load(DATA / "id_test.npy")

    sample_pq = ROOT / "data/processed/p1p2_300k/sample.parquet"
    if sample_pq.is_file():
        test_meta = pd.read_parquet(sample_pq, columns=["id", "loan_amnt", "grade"]).set_index("id").loc[id_test]
        loan_amnt = test_meta["loan_amnt"].to_numpy(dtype=float)
        grades_abc = test_meta["grade"].isin(["A", "B", "C"]).to_numpy(dtype=bool)
    else:
        loan_amnt = np.full(len(yt), econ["avg_loan_amnt"], dtype=float)
        grades_abc = np.ones(len(yt), dtype=bool)

    mc = json.loads((METRICS / "model_comparison.json").read_text(encoding="utf-8"))
    ml_rows = [r for r in mc if not r.get("is_baseline", False)]
    leader = max(ml_rows, key=lambda r: r["tuned_pr_auc"])["model_key"]

    p_val_lead = np.load(PREDS / f"{leader}_val_cal.npy")
    p_test_lead = np.load(PREDS / f"{leader}_test_cal.npy")
    p_test_raw = np.load(PREDS / f"{leader}_test_raw.npy")

    # Sensitivity across R in [2, R_data, 5, 8, 10, 12, 15, 20]
    ratios = sorted({*COST_RATIOS, round(r_data, 2)})
    sensitivity = []
    for R in ratios:
        t_bayes = 1.0 / (1.0 + R)
        t_val_sweep = empirical_min_cost_threshold(yv, p_val_lead, R)
        sensitivity.append(
            {
                "cost_ratio": float(R),
                "bayes_threshold": float(t_bayes),
                "bayes_test_approval_rate": float((p_test_lead < t_bayes).mean()),
                "bayes_test_cost_per_1k": unit_cost_per_1k(yt, p_test_lead >= t_bayes, R),
                "val_sweep_threshold": float(t_val_sweep),
                "val_sweep_test_approval_rate": float((p_test_lead < t_val_sweep).mean()),
                "val_sweep_test_cost_per_1k": unit_cost_per_1k(yt, p_test_lead >= t_val_sweep, R),
                "raw_bayes_test_cost_per_1k": unit_cost_per_1k(yt, p_test_raw >= t_bayes, R),
            }
        )

    # Test policy comparison
    t_bayes_data = econ["bayes_threshold_data"]
    t_sweep_data = empirical_min_cost_threshold(yv, p_val_lead, r_data)
    t_bayes_10 = 1.0 / 11.0
    t_sweep_10 = empirical_min_cost_threshold(yv, p_val_lead, 10.0)
    t_f1 = next(r["tuned_threshold"] for r in ml_rows if r["model_key"] == leader)
    q80 = float(np.quantile(p_test_lead, 0.80))

    # Per-loan expected dollar rule: approve iff (1 - p) * margin * loan_amnt > p * lgd * loan_amnt
    approve_dollar_rule = ((1.0 - p_test_lead) * margin * loan_amnt) > (p_test_lead * lgd * loan_amnt)

    policies = [
        _policy_row("Approve All (status quo)", np.ones(len(yt), dtype=bool), yt, loan_amnt, lgd, margin, r_data),
        _policy_row("LendingClub Grades A-C only", grades_abc, yt, loan_amnt, lgd, margin, r_data),
        _policy_row(f"{leader} calibrated @ 0.50", p_test_lead < 0.50, yt, loan_amnt, lgd, margin, r_data),
        _policy_row(f"{leader} calibrated @ F1-tuned ({t_f1:.3f})", p_test_lead < t_f1, yt, loan_amnt, lgd, margin, r_data),
        _policy_row(f"{leader} @ Bayes R={r_data:.2f} ({t_bayes_data:.3f})", p_test_lead < t_bayes_data, yt, loan_amnt, lgd, margin, r_data),
        _policy_row(f"{leader} @ Dollar EV rule", approve_dollar_rule, yt, loan_amnt, lgd, margin, r_data),
        _policy_row(f"{leader} @ Val-swept R={r_data:.2f} ({t_sweep_data:.3f})", p_test_lead < t_sweep_data, yt, loan_amnt, lgd, margin, r_data),
        _policy_row(f"{leader} @ Bayes R=10 ({t_bayes_10:.3f})", p_test_lead < t_bayes_10, yt, loan_amnt, lgd, margin, r_data),
        _policy_row(f"{leader} @ Val-swept R=10 ({t_sweep_10:.3f})", p_test_lead < t_sweep_10, yt, loan_amnt, lgd, margin, r_data),
        _policy_row(f"{leader} @ Fixed 80% approval", p_test_lead <= q80, yt, loan_amnt, lgd, margin, r_data),
    ]

    # Summary cost comparison across all models at R=10 Bayes vs R=10 raw
    model_costs = []
    for k in ALL_KEYS:
        p_traw = np.load(PREDS / f"{k}_test_raw.npy")
        p_tcal = np.load(PREDS / f"{k}_test_cal.npy")
        model_costs.append(
            {
                "model_key": k,
                "is_baseline": k == BASELINE,
                "raw_bayes_10_cost": unit_cost_per_1k(yt, p_traw >= t_bayes_10, 10.0),
                "cal_bayes_10_cost": unit_cost_per_1k(yt, p_tcal >= t_bayes_10, 10.0),
                "cal_bayes_data_cost": unit_cost_per_1k(yt, p_tcal >= t_bayes_data, r_data),
                "cal_bayes_10_approval_rate": float((p_tcal < t_bayes_10).mean()),
                "cal_bayes_data_approval_rate": float((p_tcal < t_bayes_data).mean()),
            }
        )

    out = {
        "leader_model": leader,
        "train_economics": econ,
        "test_rows": int(len(yt)),
        "test_default_rate": float(yt.mean()),
        "sensitivity": sensitivity,
        "policies_test": policies,
        "model_costs_r10_and_rdata": model_costs,
    }
    (METRICS / "cost_analysis.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run()
    print(f"Saved cost_analysis.json (leader={res['leader_model']}, R_data={res['train_economics']['cost_ratio_data']:.2f})")
