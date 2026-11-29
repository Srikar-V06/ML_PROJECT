# Loan default prediction

Score an applicant, compare models and explore three analyses of the frozen Lending Club benchmark. The cohort has 300,000 loans, 50 origination fields and chronological Train / Validation / Test splits of 210,000 / 45,000 / 45,000.

## Run locally

From the repository root in PowerShell, use Python 3.12. The models and result tables ship with the branch.

~~~powershell
git switch block6/final-testing
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/app.py
~~~

Open http://localhost:8501 or the address printed in the terminal. Press Ctrl+C to stop. For subsequent launches repeat only the last line.

1. **Score a loan.** Enter amount, income, rate and term. Expand credit details to replace the example profile's assumptions or choose a model. The app derives grade from subgrade and calculates the installment. The decision uses a 10-to-1 cost ratio and a 9.09% cutoff. Optional inputs include accounts opened in 24 months, subgrade and home ownership, informed by the saved stack's feature importance. Accuracy is assessed on labeled outcomes.
2. **Compare models.** Rank the same test cohort by ROC AUC, average precision or Brier score. Expand the full table for exact values.
3. **Explore analyses.** Compare predicted and observed defaults, scoring speed and discrimination, or errors across applicant groups.

## Repository guide

| Folder | Contents |
|---|---|
| [preprocessing](preprocessing/) | Lending Club borrower linkage and sample creation, Prosper preparation, and [preprocessing graphs](preprocessing/graphs/). |
| [src/features](src/features/) and [src/audit](src/audit/) | Fold-fitted model inputs, missingness indicators, ratios and leakage audit. Saved models use these module paths. |
| [src/models](src/models/) | Baselines, DT/RF and boosting factories, tuning and ensemble training. The [PCA experiment](src/analysis/block2_pca.py) compares three classifiers with matched controls. |
| [analyses](analyses/README.md) | The three selected rubric activities and the code that displays their results. |
| [app](app/) | Interface, scoring helpers and the reference applicant. |
| [artifacts](artifacts/) | Saved models, predictions, figures and results by stage. Model locations are recorded in the [manifest](artifacts/p3/model_manifest.json). |
| [config](config/), [splits](splits/) and [src/data](src/data/) | Dataset paths, frozen split IDs and checksum-verified loading. |
| [src/evaluation](src/evaluation/), [tests](tests/), [docs](docs/) and [reports](reports/) | Metrics, verification, viva notes and exported results. [HANDOFF.md](HANDOFF.md) records the original five project stages. |

## Test the app

~~~powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py -m pytest -q tests/test_app_smoke.py tests/test_dashboard.py
~~~

## Reproduce the training workflow

These commands write experiment outputs. Use a separate working copy for retraining. Place the two original inputs, `accepted_2007_to_2018Q4.csv.gz` and `lc_loan.csv.zip`, in `data/raw/`. For offline preparation also provide `LCDataDictionary.xlsx` and `prosperLoanData.csv`. [Input configuration](config/base.yaml)

**1. Prepare the cohort and train the P1/P2 models.** Block 1 builds `data/processed/p1p2_300k/sample.parquet`, verifies membership, runs the audit and fits baselines. Block 2 fits classical models and PCA on the shared cohort and runs searches within Train.

~~~powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py -m src.block1
& $py -m src.block2 --stage classical
& $py -m src.block2 --stage eda
& $py -m src.block2 --stage boosters
~~~

**2. Fit the final boosters and ensembles.** These are long-running training jobs.

~~~powershell
foreach ($family in 'adaboost','gradient_boosting','hgb','xgboost','lightgbm','catboost') {
    & $py -m src.models.train_boosters --family $family
    if ($LASTEXITCODE) { throw "Training failed for $family" }
}
& $py -m src.models.train_boosters --aggregate
& $py -m src.models.study_imbalance
& $py -m src.models.train_monotone
& $py -m src.models.train_ensemble --avg
foreach ($member in 'xgb_hist','catboost','logreg_baseline') {
    & $py -m src.models.train_ensemble --oof $member
    if ($LASTEXITCODE) { throw "Ensemble fitting failed for $member" }
}
& $py -m src.models.train_ensemble --meta
~~~

**3. Evaluate.** For a new experiment the sequence is `src.run_block3_f1_freeze`, `src.run_block3_f2_efficiency`, `src.final_benchmark` and `src.run_block3_f4_pareto`, each invoked with `& $py -m`. The submitted benchmark and calibration have one-shot Test locks. Use the shipped tables to reproduce the dashboard. With the full data and saved predictions present, regenerate the prediction and error analyses with `& $py -m src.block5 --stage errors`. See [the handoff](HANDOFF.md) for calibration, robustness, fairness and transfer stages.
