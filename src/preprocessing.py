"""Build frozen splits from the supplied Lending Club origination cohort."""
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.transformer import LoanTransformer

DATA = ROOT / "data/processed"
MODELS = ROOT / "artifacts/models"
METRICS = ROOT / "artifacts/metrics"
SOURCE_HASH = "cbc4e1c0a0ec073c081eed347b1104f2d4e52737c4fa6855f76e1c19f8ee071f"


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run():
    for folder in (DATA, MODELS, METRICS):
        folder.mkdir(parents=True, exist_ok=True)
    source, = (ROOT / "data/raw").rglob("sample_with_member_id.csv")
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SOURCE_HASH:
        raise ValueError("Unexpected cohort. Review the feature schema and outcome provenance before fitting.")
    # Freeze source types so held-out values cannot affect type inference.
    text_fields = {
        "issue_d", "grade", "sub_grade", "emp_title", "home_ownership",
        "verification_status", "purpose", "addr_state", "earliest_cr_line",
        "initial_list_status", "application_type", "verification_status_joint",
        "sec_app_earliest_cr_line",
    }
    schema = {column: "float64" for column in pd.read_csv(source, nrows=0).columns}
    schema.update(dict.fromkeys(text_fields, "object"))
    schema.update(dict.fromkeys(("id", "member_id", "target"), "int64"))
    frame = pd.read_csv(source, dtype=schema, low_memory=False)
    original = len(frame)
    frame = frame.drop_duplicates().sort_values(["issue_d", "id"]).reset_index(drop=True)
    for key in ("id", "member_id"):
        if frame[key].isna().any() or not frame[key].is_unique:
            raise ValueError(f"Missing or repeated {key} after exact deduplication")
    if frame.issue_d.isna().any() or not frame.target.isin([0, 1]).all():
        raise ValueError("Invalid issue date or target")
    n = len(frame)
    bounds = [0, round(.70*n), round(.85*n), n]
    sets = {name: frame.iloc[start:end] for name, start, end in
            zip(("train", "val", "test"), bounds, bounds[1:])}
    features = frame.columns.drop(["id", "member_id", "issue_d", "target"])
    train = sets["train"]
    raw_count = int((train[features].nunique() > 1).sum())
    transformer = LoanTransformer().fit(train[features])
    if n < 100000 or raw_count < 50:
        raise ValueError("Course cohort requires 100,000 rows and 50 varying raw origination features")
    audit = {}
    for c in transformer.missing_:
        mask = train[c].isna()
        audit[c] = {"missing_count": int(mask.sum()), "present_count": int((~mask).sum()),
                    "default_rate_missing": float(train.target[mask].mean()),
                    "default_rate_present": float(train.target[~mask].mean()) if (~mask).any() else None}
    counts = train.target.value_counts()
    metadata = dict(source=str(source.relative_to(ROOT)), sha256=digest, input_rows=original,
                    modeling_rows=n, raw_schema_count=len(features), raw_feature_count=raw_count,
                    processed_feature_count=len(transformer.names_), course_minima_met=True,
                    duplicates_removed=original-n, feature_names=transformer.names_, splits={},
                    class_counts={str(k):int(v) for k,v in counts.items()},
                    class_weights={str(k):len(train)/(2*int(v)) for k,v in counts.items()},
                    scale_pos_weight=float(counts[0]/counts[1]))
    for name, subset in sets.items():
        X = transformer.transform(subset[features])
        if not np.isfinite(X).all():
            raise ValueError(f"Non-finite features in {name}")
        np.save(DATA / f"X_{name}.npy", X)
        np.save(DATA / f"y_{name}.npy", subset.target.to_numpy(dtype=np.int8))
        np.save(DATA / f"id_{name}.npy", subset.id.to_numpy())
        metadata["splits"][name] = dict(rows=len(subset), positives=int(subset.target.sum()),
                                        start=subset.issue_d.min(), end=subset.issue_d.max())
    joblib.dump(transformer, MODELS / "preprocessor.joblib", compress=3)
    save_json(DATA / "metadata.json", metadata)
    summary = dict(**metadata, missingness=audit, numeric=transformer.stats_,
                   all_missing_in_train=transformer.empty_, one_hot=transformer.low_,
                   frequency_encoded=list(transformer.frequency_))
    save_json(METRICS / "preprocessing_summary.json", summary)
    lines = [
        "# Lending Club dataset constraints", "",
        "Use the supplied mature-loan origination cohort. Fully Paid is 0. Charged Off and Default are 1.",
        f"The input contains {original:,} loans. Exact duplicates removed: {original-n}.",
        f"Course minima met with {n:,} modeling rows (minimum 100,000), "
        f"{raw_count} varying raw origination features (minimum 50) and {len(transformer.names_)} processed columns.",
        f"The input schema contains {len(features)} candidate predictors. The raw count excludes constant and entirely missing training columns.",
        "Loan and borrower IDs are unique after deduplication. Sort by issue month and loan ID,",
        "then split 70/15/15. A boundary month can span adjacent splits. IDs, issue date and target are excluded from predictors.",
        "This retrospective benchmark uses final labels. It does not simulate label availability at historical retraining dates.",
        "", "| Split | Rows | Defaults | First issue | Last issue |", "|---|---:|---:|---|---|"]
    for name, s in metadata["splits"].items():
        lines.append(f"| {name} | {s['rows']} | {s['positives']} | {s['start']} | {s['end']} |")
    lines += ["", f"Train negative-to-positive ratio is {counts[0]} / {counts[1]}.",
              f"The transformer emits {len(transformer.names_)} features. Training missingness creates {len(audit)} binary indicators.",
              "Entirely missing training columns retain only their indicator. Numeric columns use the training median.",
              "Categoricals use Missing, one-hot encoding up to 32 observed levels, and training frequencies above 32 (unknown frequency zero).",
              "Continuous values and frequencies share train-fitted standardization across all nine models. Indicators remain binary.",
              "Fit caps at the training 1st and 99th percentiles. Absolute pre-cap skew above 1 triggers log1p or Yeo-Johnson when the capped column varies.",
              "", "| Numeric feature | Lower cap | Upper cap | Train values capped | Transformation |",
              "|---|---:|---:|---:|---|"]
    for c, s in transformer.stats_.items():
        lines.append(f"| {c} | {s['lower']} | {s['upper']} | {s['capped']} | {s['method']} |")
    lines += ["", "Per-column missing/default counts, before/after skewness, feature order and class weights appear in "
              "[the preprocessing audit](../artifacts/metrics/preprocessing_summary.json).",
              "", "## Reproducing the benchmark", "",
              "From the repository root with Python 3.11 or later, install the requirements,",
              "place the supplied sample_with_member_id.csv under data/raw/, then run:",
              "", "```sh", "python -m pip install -r requirements.txt", "python src/preprocessing.py",
              "python src/run_all_models.py", "```", "",
              "Each training script also runs individually. Each JSON report stores probabilities in frozen test row order.",
              "Use data/processed/id_test.npy to align them with loan IDs. Threshold selection maximizes validation F1,",
              "using the smallest threshold on ties. The reported PR-AUC uses average precision. It is threshold-independent.",
              "The null leading ROC threshold represents positive infinity. Model sizes use decimal MB."]
    (ROOT / "docs/DATASET_CONSTRAINTS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(metadata["splits"], flush=True)


if __name__ == "__main__":
    run()
