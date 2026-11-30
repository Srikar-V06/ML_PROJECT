"""Export static UI presets (`artifacts/presets.json`) so backend never reads data/ at runtime."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.common import DATA, MODELS, PREDS

from src.preprocessing import cohort_file

PRESET_NAMES = (
    "Low-Risk Prime Applicant",
    "Moderate-Risk Applicant",
    "High-Risk Distressed Applicant",
    "Sparse / Missing-Info Applicant",
)


def export_presets() -> list[dict]:
    pre = joblib.load(MODELS / "preprocessor.joblib")
    schema = json.loads((ROOT / "artifacts/schema.json").read_text(encoding="utf-8"))
    fields = schema["fields"]

    parquet = cohort_file("sample.parquet")
    if not parquet.is_file():
        raise FileNotFoundError(parquet)
    raw = pd.read_parquet(parquet).set_index("id")
    test = raw.loc[np.load(DATA / "id_test.npy"), pre.columns_]

    prob = np.load(PREDS / "catboost_test_cal.npy")
    indices = [int(np.argmin(np.abs(prob - np.quantile(prob, q)))) for q in (0.05, 0.50, 0.95)]
    indices.append(int(np.argmax(test[pre.missing_].isna().sum(axis=1))))

    presets = []
    for name, idx in zip(PRESET_NAMES, indices):
        values = json.loads(test.iloc[idx].to_json(date_format="iso"))
        for k, v in values.items():
            if fields[k]["dtype"] == "date" and v:
                values[k] = str(v)[:10]
        if name == PRESET_NAMES[-1]:
            for k in ("emp_title", "emp_length", "revol_util"):
                values[k] = None
        presets.append(dict(name=name, features=values))

    out = ROOT / "artifacts/presets.json"
    out.write_text(json.dumps(presets, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Exported {len(presets)} UI presets -> {out}")
    return presets


if __name__ == "__main__":
    export_presets()
