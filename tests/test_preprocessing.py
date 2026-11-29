"""Tests for LoanTransformer invariants and leakage-free schema."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.transformer import LoanTransformer

LEAKAGE_COLS = {
    "recoveries", "collection_recovery_fee", "total_pymnt", "total_pymnt_inv",
    "total_rec_prncp", "total_rec_int", "last_pymnt_d", "last_pymnt_amnt",
    "out_prncp", "out_prncp_inv", "last_credit_pull_d", "last_fico_range_high",
    "last_fico_range_low", "loan_status", "target", "id", "member_id",
}


def test_schema_excludes_leakage_columns():
    schema = json.loads(Path("artifacts/schema.json").read_text(encoding="utf-8"))
    fields = set(schema["fields"])
    assert len(fields) >= 50
    assert fields.isdisjoint(LEAKAGE_COLS), f"Leaked fields present: {fields & LEAKAGE_COLS}"


def test_loan_transformer_output_clean():
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "loan_amnt": rng.uniform(2000, 35000, 60),
        "int_rate": rng.uniform(5.0, 26.0, 60),
        "annual_inc": np.where(np.arange(60) % 10 == 0, np.nan, rng.lognormal(11, 0.5, 60)),
        "dti": rng.uniform(1.0, 35.0, 60),
        "grade": rng.choice(["A", "B", "C", "D"], 60),
        "emp_title": rng.choice([f"role_{i}" for i in range(40)] + [None], 60),
    })
    t = LoanTransformer().fit(df.iloc[:40])
    Xt = t.transform(df.iloc[40:])
    assert Xt.shape == (20, len(t.get_feature_names_out()))
    assert np.isfinite(Xt).all()
