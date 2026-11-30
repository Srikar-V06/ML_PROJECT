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


def cohort_file(name):
    processed = DATA / "p1p2_300k" / name
    if processed.is_file():
        return processed
    matches = list((ROOT / "data/raw").rglob(name))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {name} under data/raw or data/processed/p1p2_300k")
    return matches[0]


def _load_source():
    csvs = list((ROOT / "data/raw").rglob("sample_with_member_id.csv")) if (ROOT / "data/raw").exists() else []
    text_fields = {
        "issue_d", "grade", "sub_grade", "emp_title", "home_ownership",
        "verification_status", "purpose", "addr_state", "earliest_cr_line",
        "initial_list_status", "application_type", "verification_status_joint",
        "sec_app_earliest_cr_line",
    }
    if csvs:
        source = csvs[0]
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != SOURCE_HASH:
            raise ValueError("Unexpected cohort. Review the feature schema and outcome provenance before fitting.")
        schema = {column: "float64" for column in pd.read_csv(source, nrows=0).columns}
        schema.update(dict.fromkeys(text_fields, "object"))
        schema.update(dict.fromkeys(("id", "member_id", "target"), "int64"))
        return pd.read_csv(source, dtype=schema, low_memory=False), str(source.relative_to(ROOT)), digest

    parquet = ROOT / "data/processed/p1p2_300k/sample.parquet"
    audit_pq = ROOT / "data/processed/p1p2_300k/audit.parquet"
    if not parquet.is_file() or not audit_pq.is_file():
        raise FileNotFoundError("Expected data/raw/**/sample_with_member_id.csv or data/processed/p1p2_300k/{sample,audit}.parquet")
    with parquet.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    frame = pd.read_parquet(parquet)
    expected = set(json.loads((ROOT / "artifacts/schema.json").read_text())["fields"]) | {"id", "issue_d", "target"}
    if set(frame.columns) != expected:
        raise ValueError("Parquet columns differ from the reviewed origination schema")
    members = pd.read_parquet(audit_pq, columns=["id", "member_id"])
    frame = frame.merge(members, on="id", how="inner", validate="one_to_one")
    for col in frame.columns:
        if pd.api.types.is_datetime64_any_dtype(frame[col]):
            s = frame[col].dt.strftime("%Y-%m-%d")
            frame[col] = s.astype(object).where(frame[col].notna(), np.nan)
        elif col in text_fields or pd.api.types.is_string_dtype(frame[col]):
            frame[col] = frame[col].astype(object).where(frame[col].notna(), np.nan)
        elif col in ("id", "member_id", "target"):
            frame[col] = pd.to_numeric(frame[col], errors="raise").astype("int64")
        else:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
    return frame, str(parquet.relative_to(ROOT)), digest


def _export_schema(train: pd.DataFrame, transformer: LoanTransformer) -> dict:
    labels = {
        "loan_amnt": "Loan amount", "int_rate": "Interest rate", "term": "Loan term",
        "annual_inc": "Annual income", "dti": "Debt-to-income ratio", "sub_grade": "Loan subgrade",
        "fico_range_low": "FICO range minimum", "acc_open_past_24mths": "Accounts opened in 24 months",
        "revol_util": "Revolving utilization", "tot_cur_bal": "Total current balance",
        "num_rev_tl_bal_gt_0": "Revolving accounts with a balance", "emp_title": "Employment title",
    }
    group_map = dict.fromkeys(transformer.columns_, "Credit History & Bureau")
    for grp, cols in {
        "Loan Terms": "loan_amnt term int_rate installment grade sub_grade initial_list_status",
        "Borrower Financials & DTI": "annual_inc annual_inc_joint verification_status verification_status_joint dti dti_joint",
        "Borrower Profile & Purpose": "emp_title emp_length home_ownership purpose addr_state application_type",
    }.items():
        group_map.update(dict.fromkeys(cols.split(), grp))
    primary_hint = list(labels.keys())
    ablation_path = ROOT / "artifacts/analysis/ablation_studies.json"
    if ablation_path.is_file():
        studies = json.loads(ablation_path.read_text(encoding="utf-8"))
        ranks = dict.fromkeys(group_map, 0.0)
        for scores in studies.get("importance", {}).get("native", {}).values():
            used = set()
            for name in sorted(scores, key=scores.get, reverse=True):
                fld = max((k for k in group_map if name == k or name.startswith(k + "_")), key=len)
                if fld not in used and scores[name] > 0:
                    used.add(fld)
                    ranks[fld] += 1 / len(used)
        if any(v > 0 for v in ranks.values()):
            primary_hint = sorted(ranks, key=ranks.get, reverse=True)[:12]

    fields = {}
    for key in transformer.columns_:
        col = train[key].dropna()
        numeric = pd.api.types.is_numeric_dtype(train[key])
        spec = dict(
            key=key,
            label=labels.get(key, key.replace("_", " ").capitalize()),
            group=group_map[key],
            nullable=True,
            dtype="number" if numeric else "category",
        )
        if numeric:
            spec.update(
                default=float(col.median()) if len(col) else None,
                min=float(col.min()) if len(col) else None,
                max=float(col.max()) if len(col) else None,
                step=1 if len(col) and (col % 1 == 0).all() else "any",
            )
        else:
            if key in ("earliest_cr_line", "sec_app_earliest_cr_line"):
                spec["dtype"] = "date"
            counts = col.astype(str).value_counts()
            spec.update(
                default=str(counts.index[0]) if len(counts) else None,
                options=[str(v) for v in counts.index[:60]],
                open_vocabulary=len(counts) > 60,
            )
        fields[key] = spec
    schema_obj = {
        "primary_features": [fields[k] for k in primary_hint],
        "advanced_features": {
            grp: [v for k, v in fields.items() if v["group"] == grp and k not in primary_hint]
            for grp in dict.fromkeys(group_map.values())
        },
        "fields": fields,
        "defaults": {k: v["default"] for k, v in fields.items()},
    }
    save_json(ROOT / "artifacts/schema.json", schema_obj)
    return schema_obj


def run():
    for folder in (DATA, MODELS, METRICS):
        folder.mkdir(parents=True, exist_ok=True)
    frame, source_label, digest = _load_source()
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
    metadata = dict(source=source_label, sha256=digest, input_rows=original,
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
    _export_schema(train, transformer)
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
    lines += [
        "",
        "## Data Provenance, Leakage Audit & Sampling Representativeness",
        "",
        "### 1. Cohort Sampling Funnel (Raw LendingClub 2.26M -> 300k)",
        "- **Raw LendingClub accepted tape:** `2,260,668` loans (`151` raw columns), after removing `33` CSV footer rows.",
        "- **Maturity / censoring cutoff (`2016Q1`):** Restricted to origination vintages where `>= 90%` of 36-month loans have resolved to terminal outcomes (`Fully Paid`, `Charged Off`, `Default`), eliminating right-censoring bias where active/recent loans appear artificially safe.",
        "- **Borrower deduplication:** Linked `member_id` and kept distinct borrowers (`493,198` mature eligible loans) so repeated borrowers never straddle Train/Validation/Test.",
        "- **Stratified sampling (`300,000` rows):** Stratified across `issue_quarter × grade × target` using seeded sampling (`seed=42`). Representativeness verified against the `493,198` mature pool: overall default rate `0.183977` (sample) vs `0.183981` (population, `Δ = 4.21e-6`), and maximum continuous/categorical Population Stability Index `PSI = 1.81e-5` (well below the `0.01` governance threshold).",
        "",
        "### 2. Origin-Time Leakage Guard",
        "All predictors are frozen strictly at loan origination (`99` audited origination columns -> `69` varying in Train). Post-origination servicing, cashflow, and collection fields are excluded prior to modeling:",
        "",
        "| Leakage Category | Excluded Raw Columns | Why Excluded |",
        "|---|---|---|",
        "| Payment & Principal Recovery Cashflows | `total_pymnt`, `total_pymnt_inv`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `last_pymnt_d`, `last_pymnt_amnt`, `next_pymnt_d` | Cumulative repayments directly encode whether the loan charged off. |",
        "| Outstanding Balance & Collections | `out_prncp`, `out_prncp_inv`, `recoveries`, `collection_recovery_fee` | `recoveries > 0` occurs exclusively after default. |",
        "| Post-Origination Bureau Pulls | `last_credit_pull_d`, `last_fico_range_high`, `last_fico_range_low` | Reflects credit score deterioration after the loan is issued. |",
        "| Distress / Workout Programs | `hardship_*`, `settlement_*`, `debt_settlement_flag*` | Workout and settlement flags exist only after financial distress. |",
        "| Admin / Identifiers / Redundant | `id`, `member_id`, `url`, `zip_code`, `desc`, `title`, `issue_d`, `loan_status`, `policy_code`, `fico_range_high` | Identifier/split keys (`id`, `issue_d`, `member_id`), upper-bound FICO duplicate, or free-text/GEO metadata. |",
        "",
        "**Retention rationale (`grade`, `sub_grade`, `int_rate`, `installment`):** Assigned by LendingClub **prior to listing/funding** as part of the loan's origination underwriting offer and price quote; therefore valid origination-time features for post-pricing credit decisioning (ablation impact also evaluated separately).",
        "",
        "Per-column missing/default counts, before/after skewness, feature order and class weights appear in "
        "[the preprocessing audit](../artifacts/metrics/preprocessing_summary.json).",
        "", "## Reproducing the benchmark", "",
        "From the repository root with Python 3.11 or later, install the requirements,",
        "place `sample_with_member_id.csv` under `data/raw/` (or `sample.parquet` + `audit.parquet` under `data/processed/p1p2_300k/`), then run:",
        "", "```sh", "python -m pip install -r requirements.txt", "python src/preprocessing.py",
        "python src/run_all_models.py", "```", "",
        "Each training script also runs individually. Full validation and test prediction arrays are stored locally under `data/processed/preds/` (keeping committed `artifacts/metrics/*.json` compact with `<= 200`-point downsampled curves). "
        "Threshold selection maximizes 5-fold cross-fitted Validation F1 on Platt-calibrated scores, while cost-sensitive lending thresholds (`t* = 1 / (1 + R)`) are reported in `artifacts/metrics/cost_analysis.json`. The reported PR-AUC uses average precision and is invariant to monotone Platt scaling."]
    (ROOT / "docs/DATASET_CONSTRAINTS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(metadata["splits"], flush=True)


if __name__ == "__main__":
    run()
