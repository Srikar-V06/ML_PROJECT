For the current local dashboard and terminal commands, see [the branch 6 guide](../README.md). The notes below describe the original project stages.

# Handoff to P4 (Block 4 — Calibration & Additional Analyses A / D / F)

**Status:** Block 3 frozen (`tag: block3-freeze`). All 26 candidate models (P1 baselines, P2 classical/PCA, and P3 boosters, imbalance arms, monotone LightGBM, and ensembles) have been frozen on Validation and evaluated **once** on the 45,000-borrower held-out Test cohort under a cryptographic SHA-256 manifest lock.

> **CRITICAL GUARDRAILS FOR P4:**
> 1. **Do NOT delete `scores/artifacts/p3/test_lock.json` or re-run `models/final_benchmark.py`.** The single Test benchmark run is locked. For P4 post-hoc calibration (Step 10), fit Platt / isotonic calibrators strictly on **Validation** predictions (`*_val.parquet`), transform **Test** predictions (`*_test.parquet`) once to report pre- vs post-calibration Brier/ECE/cost savings, and write P4 outputs to `scores/artifacts/p4/`.
> 2. **Do NOT touch `scores/artifacts/p1p2_300k/predictions/`.** `models/tests/test_p1p2_handoff.py` asserts exactly 21 `*_val.parquet` and 0 `*_test.parquet` files in that folder.

---

## 1. Frozen Manifest, Champion & Key Artifacts

| Artifact | Path | Description |
|---|---|---|
| **Frozen Model Manifest** | `scores/artifacts/p3/model_manifest.json` | 26 models with file paths, SHA-256 digests, `bytes`, `fit_rows`, `subsample_label`, exact 50-column `feature_order`, Val metrics, and Val-locked `5:1 / 10:1 / 15:1` cost thresholds |
| **Single-Run Test Lock** | `scores/artifacts/p3/test_lock.json` | Timestamp, git SHA, and manifest SHA-256 from the single Test benchmark run |
| **Final Test Benchmark** | `scores/artifacts/p3/tables/benchmark.csv` (mirror: `scores/reports/tables/benchmark.csv`) | All 26 models on Test (`45,000` rows): ROC-AUC, PR-AUC, KS, Brier, log-loss, ECE, cal slope/intercept, 1,000-resample 95% CIs, precision/recall/F1/cost at Val-locked `10:1` cutoff, DR@80% approval, timing, memory & complexity |
| **Statistical Significance** | `scores/artifacts/p3/tables/significance.csv` (mirror: `scores/reports/tables/significance.csv`) | DeLong + 1,000-resample paired bootstrap with **Holm step-down** `p_holm` for Champion-vs-all (25 pairs) and 7 pre-registered pairs |
| **Efficiency (Analysis C)** | `scores/artifacts/p3/tables/efficiency.csv` (mirror: `scores/reports/tables/efficiency.csv`) | Isolated subprocess timings (`train_seconds`, 1-thread `infer_ms_per_1000`), size, `tracemalloc` + RSS, tree/leaf/depth/parameter counts |
| **Imbalance Study** | `scores/artifacts/p3/tables/imbalance_study.csv` · `scores/artifacts/p3/plots/imbalance_study.png` | `xgboost` & `catboost` across `none`, `class_weights`, `undersample`, `smote` |
| **LightGBM & Monotone** | `scores/artifacts/p3/tables/lgbm_arms_comparison.csv` · `monotone_sign_check.md` · `plots/lgbm_monotone_ice.png` | 3 missing-value arms + 7-feature monotone LightGBM audit & ICE sweep |
| **Block 3 Report & Slides** | `scores/artifacts/p3/report_block3.md` · `documentation/viva_qa.md` | Metric-backed Block 3 report sections, 3 slide outlines, and restored P1+P2+P3 Viva Q&A |

### Champion & Top Standalone Models

| Role | Model Name | Saved Pipeline (`.joblib`) | Val PR / ROC | Test PR / ROC | Test Brier / ECE | Val-Locked `10:1` Cutoff |
|---|---|---|---:|---:|---:|---:|
| **Champion (Overall)** | `stack_lr` | `scores/artifacts/p3/models/stack_lr.joblib` | 0.4410 / 0.7529 | **0.4279** / 0.7439 | **0.1386** / **0.0045** | `0.101725` |
| **Best Standalone Booster** | `catboost` | `scores/artifacts/p3/models/catboost.joblib` | 0.4400 / 0.7529 | 0.4276 / **0.7442** | 0.1395 / 0.0242 | `0.087400` |
| **Fast Pareto Booster** | `xgb_hist` | `scores/artifacts/p3/models/xgb_hist.joblib` | 0.4401 / 0.7517 | 0.4264 / 0.7429 | 0.1402 / 0.0291 | `0.095776` |
| **Best LightGBM** | `lgbm_native_flags` | `scores/artifacts/p3/models/lgbm_native_flags.joblib` | 0.4394 / 0.7512 | 0.4243 / 0.7425 | 0.1403 / 0.0279 | `0.086201` |
| **Monotone Booster** | `lgbm_monotone` | `scores/artifacts/p3/models/lgbm_monotone.joblib` | 0.4366 / 0.7502 | 0.4235 / 0.7414 | 0.1407 / 0.0323 | `0.090176` |
| **Best P1 Baseline** | `logreg_baseline` | `scores/artifacts/p1p2_300k/models/logreg_baseline.joblib` | 0.4307 / 0.7473 | 0.4157 / 0.7372 | 0.1406 / 0.0185 | `0.098881` |

---

## 2. Prediction Schemas & Model Loading for P4

Every Validation prediction file has the exact same `45,000` `loan_id`s (`preprocessing/splits/p1p2_300k/val_ids.parquet`), and every Test prediction file has the exact same `45,000` `loan_id`s (`preprocessing/splits/p1p2_300k/test_ids.parquet`).

- **Canonical schema** (`loan_id: int64, y_true: int8, y_prob: float64, split: str`):
  - **Val (P1/P2 models):** `scores/artifacts/p1p2_300k/predictions/<name>_val.parquet`
  - **Val (P3 models):** `scores/artifacts/p3/predictions/<name>_val.parquet` *(also listed in `model_manifest.json` under `models[name]["val_pred_path"]`)*
  - **Test (all 26 frozen models):** `scores/artifacts/p3/predictions/<name>_test.parquet`
- **Brief mirror schema** (`id: int64, y_true: int8, p_default: float64`):
  - `scores/reports/preds/<name>_{val,test}.parquet` (and `models/<name>.joblib` for P3 models).

### Loading Any Frozen Pipeline & Data
```python
import json
import joblib
import pandas as pd
from preprocessing.data.splits import load
from models.estimators.baselines import model_frame
from models.utils.io import config

cfg = config("preprocessing/config/base.yaml")
manifest = json.loads(open("scores/artifacts/p3/model_manifest.json").read())
cols = manifest["feature_order"]  # exact 50 keep fields

frames = load(cfg, names=("train", "val"))  # omit "test" during development
X_val = model_frame(frames["val"][cols])

# Load Champion (stack_lr) or standalone booster (catboost / xgb_hist / lgbm_native_flags)
champ = joblib.load(manifest["models"]["stack_lr"]["path"])
p_val = champ.predict_proba(X_val)[:, 1]
```

---

## 3. Specific Notes for P4 Deliverables

1. **Calibration & Cost-Sensitive Thresholding (Step 10):**
   - Compare Platt scaling (`LogisticRegression` on logits) vs isotonic regression fitted **on Validation predictions** (`*_val.parquet`) for `stack_lr`, `catboost`, `xgb_hist`, `lgbm_native_flags`, `adaboost` (`Test ECE = 0.1099`, `scores/artifacts/p3/tables/benchmark.csv`), and `catboost_imb_class_weights` (`Test ECE = 0.2390`, `scores/artifacts/p3/tables/benchmark.csv`).
   - Verify two empirical patterns from `scores/artifacts/p3/tables/benchmark.csv` and `scores/artifacts/p3/tables/imbalance_study.csv`: (a) `stack_lr` already has `Test ECE = 0.0045` (`Test Brier = 0.1386`, `calibration_slope = 1.010`) because its forward-chained OOF meta-learner absorbed upward default-rate shift (`Train 17.69% → Val 20.20% / Test 19.91%`), whereas standalone boosters (`catboost`, `xgb_hist`, `lgbm_native_flags`) have `Test ECE = 0.0242–0.0291` and positive calibration intercepts (`+0.276` to `+0.343`); and (b) recalibrating `catboost_imb_class_weights` (`Test Brier = 0.2013`, `val_threshold_10 = 0.3121`) removes the $+\ln(n_-/n_+)$ prior-odds offset and restores calibrated cost cutoffs.
   - Re-use `scores.evaluation.cost_sensitive.select` and `policies` (`cost_ratios = [5.0, 10.0, 15.0]`).
2. **Analysis A (Feature Ablation):**
   - Use `FEATURE_GROUPS` in `preprocessing/features/block2.py` (`lc_grade`, `affordability`, `application`, `bureau`, `engineered`) and `extract_keep_flags` in `models/block3.py`. Drop raw columns *before* `UnderwritingFeatures` so dependent ratios (`loan_to_income`, etc.) drop cleanly. Use `xgb_hist` (`13.44s` refit in `scores/artifacts/p3/tables/efficiency.csv`) or `lgbm_native_flags` (`14.80s` refit) for group-ablation refits on `Train` evaluated on `Val`.
3. **Analysis D (Sensitivity & Temporal Stability):**
   - `frames["val"]` and `frames["test"]` carry `issue_d` for monthly vintage slices, and `X_val` supports missingness-injection, Gaussian-noise, and rate-shock perturbations across `logreg_baseline`, `xgb_hist`, `catboost`, and `lgbm_monotone` (`scores/artifacts/p3/tables/monotone_comparison.csv`).
4. **Analysis F (Interpretability & SHAP):**
   - For `shap.TreeExplainer`, use standalone **`xgb_hist`**, **`catboost`**, **`lgbm_native_flags`**, and **`lgbm_monotone`** (unwrap `pipe.named_steps["model"]` on `pipe.named_steps["preprocess"].transform(X_sample)` with `pipe.named_steps["preprocess"].get_feature_names_out()`). Because `stack_lr` (`scores/artifacts/p3/models/stack_lr.joblib`) wraps 3 pipelines (`StackedEnsemble.members` + `meta`), report its OOF meta-weights from `scores/artifacts/p3/stack/stack_lr_meta.json` (`0.6514` `catboost`, `0.2554` `logreg_baseline`, `0.1811` `xgb_hist`, intercept `+0.2685`) alongside SHAP explanations of its standalone tree members.

---

## 4. Prior Block 1 & Block 2 Cohort Provenance (Preserved)

- **Cohort & Splits (`preprocessing/splits/p1p2_300k/`):** `210,000` Train (`2007-06` to `2015-05`), `45,000` Val (`2015-05` to `2015-09`), `45,000` Test (`2015-09` to `2015-12`), `300,000` distinct borrowers verified via `audit.parquet` (`member_id` from `lc_loan.csv.zip`) and `excluded_loan_ids.parquet`.
- **Processed Inputs:** `data/processed/p1p2_300k/sample.parquet` (`sha256: f0d05645…adbf`), `data/processed/p1p2_300k/audit.parquet`, `scores/artifacts/p1p2_300k/feature_audit.csv` (50 `keep` origination fields), `scores/artifacts/p1p2_300k/missing_value_table.csv`.
- **P1/P2 Saved Pipelines:** 4 baselines in `scores/artifacts/p1p2_300k/models/` (`constant`, `grade_only`, `logreg_baseline`, `woe_scorecard`) and 17 classical/PCA pipelines in `scores/artifacts/p1p2_300k/block2/models/`.
- **Prosper Transfer Prep (for P5):** `data/processed/p1p2_300k/prosper_common.parquet` and `scores/artifacts/p1p2_300k/tables/prosper_feature_mapping.csv` (17 mapped underwriting fields).

---

# Handoff to P5 (from P4 — Block 4: Calibration, Analyses A / D / F)

**Status:** Block 4 is complete. Every analysis was developed on Train and Validation only. The single Test read-out was locked by `scores/artifacts/p4/calibration_lock.json` (commit `a8d6532`, `2026-11-27T13:25Z`) **before** P3's saved Test probabilities were transformed once. No model re-scored Test, and `scores/artifacts/p3/**` and `scores/artifacts/p1p2_300k/predictions/` are byte-identical to the Block 3 freeze. Full write-up: `scores/artifacts/p4/report_block4.md`; viva answers: `documentation/viva_qa.md` (Block 4 section).

> **GUARDRAILS FOR P5 (in addition to P3's two above):**
> 1. **Do NOT delete `scores/artifacts/p4/calibration_lock.json` or re-run `python -m models.block4 --stage calibration --final` / `--stage temporal --final`.** Both refuse to run twice. `models/tests/test_block4.py::test_p4_lock_matches_test_predictions` checks the lock against P3's Test files on every `pytest` run.
> 2. Write P5 outputs to `scores/artifacts/p5/`. Every Block 4 stage except `--final` is safe to re-run; the ablation caches each arm in `scores/artifacts/p4/ablation/`.

## 1. Environment notes
- macOS: `brew install libomp`; otherwise LightGBM fails to import (`Library not loaded: @rpath/libomp.dylib`).
- `shap==0.51.0` and its dependencies are now pinned in `requirements.txt`.
- `preprocessing/config/base.yaml` expects `data/processed/p1p2_300k/`. If your local copy is in `data/preprocessed/`, create a local symlink (`ln -s preprocessed data/processed`); do not commit it.

## 2. Block 4 artifacts

| Deliverable | Code | Key outputs |
|---|---|---|
| **Step 10 — Calibration** | `scores/evaluation/calibration.py`, `models/block4.py` | `scores/artifacts/p4/tables/calibration_{val,test}.csv`, `scores/artifacts/p4/tables/cost_savings.csv`, `scores/artifacts/p4/calibration/<model>_<method>.joblib` (`.transform(p)`), `scores/artifacts/p4/plots/reliability_{val,test}_*.png` |
| **Analysis A — Ablation** | `scores/analysis/block4_ablation.py` | `scores/artifacts/p4/tables/ablation.csv`, `scores/artifacts/p4/plots/ablation.png`, `scores/artifacts/p4/ablation/<arm>_val.parquet` |
| **Analysis D — Stability & sensitivity** | `scores/analysis/block4_sensitivity.py` | `scores/artifacts/p4/tables/temporal_stability_{val,test}.csv`, `scores/artifacts/p4/tables/feature_psi_{val,test}.csv`, `scores/artifacts/p4/tables/score_psi_{val,test}.csv`, `scores/artifacts/p4/tables/sensitivity.csv` |
| **Analysis F — SHAP** | `scores/analysis/block4_shap.py` | `scores/artifacts/p4/tables/shap_importance.csv`, `scores/artifacts/p4/tables/shap_local.csv`, `scores/artifacts/p4/tables/shap_monotone_check.csv`, `scores/artifacts/p4/tables/shap_additivity.csv`, `scores/artifacts/p4/plots/shap_*.png` |

**Reusable functions:**
- `calibration.Platt` / `Isotonic` / `cross_fit` / `summary` / `bayes_thresholds`
- `block4_sensitivity.inject_missing` / `gaussian_noise` / `rate_shock` / `psi`
- `block4_shap.explain(pipe, X, fields)`, which returns field-level SHAP in log-odds for any P3 tree pipeline or the logistic baseline

## 3. Findings P5 should carry into the Prosper transfer study
1. **Recalibrate on the target platform before using cost cutoffs.** Ranking transfers far better than calibration: the 2–3 pp shift in Lending Club's own default rate already biased every standalone booster (Test intercept +0.28 to +0.34, ECE 0.024–0.029). A Platt map fitted on a labelled Prosper slice is cheap and fixed the Lending Club boosters (ECE −65% to −68%). Report transfer ROC-AUC and PR-AUC raw, and Brier, ECE, and cost both raw and after target-platform Platt scaling.
2. **Pricing fields carry most of the signal.** Affordability fields (`loan_amnt`, `term`, `installment`, `int_rate`, `annual_inc`, `dti`) are the most valuable group (−0.0214 ROC-AUC when dropped), and LC `grade` is redundant with `int_rate`. Platform-specific risk grades (Prosper rating vs LC grade) and rates set by different pricing policies are the main transfer risk; check how `scores/artifacts/p1p2_300k/tables/prosper_feature_mapping.csv` maps them before trusting a transferred model.
3. **Missing-value handling will not transfer as-is.** LC bureau fields were unreported before 2012, and `xgb_hist` learned NaN as a risk signal (approvals halve when 20% of values are blanked). Fields that are missing on Prosper for a different reason will be misread. Prefer models refit on the 17-field common representation (`data/processed/p1p2_300k/prosper_common.parquet`) over scoring Prosper with the 50-field LC pipelines.
4. **Avoid `logreg_baseline` as a transfer baseline when both `int_rate` and a grade are inputs.** Its `int_rate` coefficient is negative given `sub_grade` (−0.32), so its decisions move the wrong way under rate shifts.
5. **The Champion can be explained exactly.** If P5 needs explanations of transferred stacks, a logistic meta-learner on member logits makes the weighted member SHAP an exact attribution (see `scores/analysis/block4_shap.py`).


---

# Block 5 Completion Summary (P5 — Business ML, Fairness, Cross-Lender & UI)

**Status:** All Block 5 core ML, memo, UI/API, Docker, and test deliverables are complete. P3 (`scores/artifacts/p3/test_lock.json`) and P4 (`scores/artifacts/p4/calibration_lock.json`) locks remain intact and unmodified. All Block 5 analyses reproduce via `python -m models.block5 --stage all`.

## Block 5 Artifacts (`scores/artifacts/p5/`, `scores/reports/`, `frontend/`)

| Deliverable | Code | Key Outputs |
|---|---|---|
| **Cost-Sensitive Study** | `scores/analysis/block5_cost.py` | `scores/artifacts/p5/tables/cost_data_driven.{csv,json}`, `cost_policies_test.csv`, `cost_sensitivity.csv`, `plots/cost_{policies,sensitivity}.png` |
| **Analysis E & Analysis B** | `scores/analysis/block5_errors.py` | `scores/artifacts/p5/tables/error_{profiles,by_segment,fn_overlap,hardest_examples,by_confidence}.csv`, `prediction_by_{grade,vintage}.csv`, `confusion_matrices.csv`, 7 plots in `scores/artifacts/p5/plots/` |
| **Fairness Audit & Mitigation** | `scores/analysis/block5_fairness.py` | `scores/artifacts/p5/tables/fairness_{audit,mitigation}.csv`, `plots/fairness_{groups,mitigation}.png` |
| **Cross-Lender (Prosper)** | `scores/analysis/block5_cross_lender.py` | `scores/artifacts/p5/tables/cross_lender.csv`, `plots/cross_lender.png` |
| **Memo to Head of Risk** | — | `scores/reports/memo_head_of_risk.md` |
| **Streamlit UI & FastAPI** | `frontend/app.py`, `frontend/scoring.py`, `frontend/api.py`, `Dockerfile` | 5-page UI + `/predict` & `/health` REST API + container build; smoke-tested via `models/tests/test_app_smoke.py` and `models/tests/test_block5.py` |
| **Report, Slides & Viva** | `scores/artifacts/p5/report_block5.md`, `documentation/viva_qa.md` | Metric-backed report sections, 3 slide outlines, and Block 5 Viva Q&A |
