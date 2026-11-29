# Loan default prediction

Score an applicant, compare models and explore three analyses of the frozen Lending Club benchmark. The cohort has 300,000 loans, 50 origination fields and chronological Train / Validation / Test splits of 210,000 / 45,000 / 45,000.

## Run locally

From the repository root in PowerShell, use Python 3.12. The models and result tables ship with the branch.

~~~powershell
git switch block6/final-testing
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py
~~~

Open http://localhost:8501 or the address printed in the terminal. Press Ctrl+C to stop. For subsequent launches repeat only the last line.

1. **Score a loan.** Enter amount, income, rate and term. Expand credit details to replace the example profile's assumptions or choose a model. The app derives grade from subgrade and calculates the installment. The decision uses a 10-to-1 cost ratio and a 9.09% cutoff. Optional inputs include accounts opened in 24 months, subgrade and home ownership, informed by the saved stack's feature importance. Accuracy is assessed on labeled outcomes.
2. **Compare models.** Rank the same test cohort by ROC AUC, average precision or Brier score. Expand the full table for exact values.
3. **Explore analyses.** Compare predicted and observed defaults, scoring speed and discrimination, or errors across applicant groups.

## Repository guide

| Folder | What you will find |
|---|---|
| [models](models/) | [Estimator definitions and training scripts](models/estimators/), stacked ensemble, runners and project tests. |
| [preprocessing](preprocessing/) | Borrower linkage, cleaning, feature engineering, leakage audit, configuration, split membership and EDA graphs. |
| [scores](scores/) | [Model leaderboard](scores/artifacts/p3/tables/benchmark.csv), evaluation code, saved pipelines and predictions, reports and [the three dashboard analyses](scores/analyses/README.md). |
| [frontend](frontend/) | Local Streamlit app, scoring helpers, reference applicant and styling. |
| [documentation](documentation/) | [Stage handoff](documentation/HANDOFF.md), interfaces and viva questions. |

GitHub Actions reads its workflow from `.github/`. Streamlit reads its theme from `.streamlit/`. The small root module `src.py` resolves historical class names stored in the saved models.

## Test the app

~~~powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py -m pytest -q models/tests/test_app_smoke.py models/tests/test_dashboard.py
~~~

## Reproduce the training workflow

These commands write experiment outputs. Use a separate working copy for retraining. Place the two original inputs, `accepted_2007_to_2018Q4.csv.gz` and `lc_loan.csv.zip`, in `data/raw/`. For offline preparation also provide `LCDataDictionary.xlsx` and `prosperLoanData.csv`. [Input configuration](preprocessing/config/base.yaml)

**1. Prepare the cohort and train the P1/P2 models.** Block 1 builds `data/processed/p1p2_300k/sample.parquet`, verifies membership, runs the audit and fits baselines. Block 2 fits classical models and PCA on the shared cohort and runs searches within Train.

~~~powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py -m models.block1
& $py -m models.block2 --stage classical
& $py -m models.block2 --stage eda
& $py -m models.block2 --stage boosters
~~~

**2. Fit the final boosters and ensembles.** These are long-running training jobs.

~~~powershell
foreach ($family in 'adaboost','gradient_boosting','hgb','xgboost','lightgbm','catboost') {
    & $py -m models.estimators.train_boosters --family $family
    if ($LASTEXITCODE) { throw "Training failed for $family" }
}
& $py -m models.estimators.train_boosters --aggregate
& $py -m models.estimators.study_imbalance
& $py -m models.estimators.train_monotone
& $py -m models.estimators.train_ensemble --avg
foreach ($member in 'xgb_hist','catboost','logreg_baseline') {
    & $py -m models.estimators.train_ensemble --oof $member
    if ($LASTEXITCODE) { throw "Ensemble fitting failed for $member" }
}
& $py -m models.estimators.train_ensemble --meta
~~~

**3. Evaluate.** For a new experiment the sequence is `models.run_block3_f1_freeze`, `models.run_block3_f2_efficiency`, `models.final_benchmark` and `models.run_block3_f4_pareto`, each invoked with `& $py -m`. The submitted benchmark and calibration have one-shot Test locks. Use the shipped tables to reproduce the dashboard. With the full data and saved predictions present, regenerate the prediction and error analyses with `& $py -m models.block5 --stage errors`. See [the handoff](documentation/HANDOFF.md) for calibration, robustness, fairness and transfer stages.
