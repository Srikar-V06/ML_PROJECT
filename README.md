# Credit Atlas

Credit Atlas compares nine classifiers and a fixed training-prior baseline for LendingClub loan defaults. The playground scores an editable application with the same fitted transformer and calibrated models used for evaluation.

## Run the dashboard

Use an activated Python 3.11+ environment and Node.js 22.12+. The repository ships the trained models, transformer, input schema, presets and results. For a demo, install dependencies and start FastAPI from the repository root.

```sh
python -m pip install -r requirements.txt "scikit-learn==1.7.2"
python -m uvicorn backend.main:app --port 8000
```

In a second terminal run:

```sh
cd frontend
npm ci
npm run dev
```

Open [Credit Atlas](http://localhost:5173) or [the API documentation](http://localhost:8000/docs). To run the endpoint, preprocessing and statistical checks, install `requirements-dev.txt` and run `python -m pytest -q` from the repository root.

## Cohort and evaluation

The dataset contains 300,000 unique borrowers. Of 99 origination inputs, 69 vary in training and preprocessing produces 177 columns. Loan ID, borrower ID, issue date and outcome are excluded from predictors. Grade and pricing are available at the post-pricing decision point. Default or charge-off is the positive class.

| Chronological split | Loans | Defaults | Use |
|---|---:|---:|---|
| Training | 210,000 | 37,145 | Fit preprocessing and estimators, estimate lending economics |
| Validation | 45,000 | 9,089 | Compare configurations, select the policy model, calibrate probabilities and set decision cutoffs |
| Test | 45,000 | 8,959 | Report ranking, calibration, classifications and outcomes of fixed policies |

The nine models are logistic regression, PCA with logistic regression, decision tree, random forest, AdaBoost, gradient boosting, XGBoost, LightGBM and CatBoost. The external boosters use the latest 10% of training for early stopping, with 50 rounds of patience and a 2,000-round search limit. Final estimators fit the full training split. Platt scaling fits validation scores. F1 thresholds use five-fold cross-fitted validation scores.

The lending policy chooses the highest validation average precision, breaking ties by validation ROC-AUC and then alphabetical model key. CatBoost leads at **0.440306 validation AP**. Its test AP is **0.428703** and its test ROC-AUC is **0.743998**. To target 80% approval, the policy fixes the validation 80th-percentile probability cutoff at **0.320545**. Applying it to the later test cohort approved **82.54%**. This is a retrospective comparison on an already examined test vintage.

The feature studies compare group ablations and Top-K subsets on 30,000 validation loans after fitting on 70,000 training loans. PCA uses the full validation split and permutation importance uses 10,000 validation loans. The dashboard also shows test prediction distributions, calibration, confusion matrices and model efficiency. [Dataset and leakage audit](docs/DATASET_CONSTRAINTS.md) · [Analysis report](docs/ANALYSIS_REPORT.md) · [Head of Risk memo](docs/MEMO_HEAD_OF_RISK.md)

## Reproduce the artifacts

For retraining, download the supplied cohort once. Preserve the folder hierarchy so the sample, borrower-linked CSV and audit Parquet remain together. Raw data and per-loan prediction arrays are ignored by Git.

```sh
gdown --folder "https://drive.google.com/drive/folders/18qy57bcR6300yrAkNrp0Ky-GzeFNBQ-V?usp=drive_link" -O data/raw/
python src/eda.py
python src/preprocessing.py
python src/run_all_models.py
python src/export_ui_artifacts.py
python src/cost_analysis.py
python src/stats_tests.py
python src/analysis.py
```

A single estimator can be retrained with its script in `src/models/`. After individual runs, use `python src/run_all_models.py --aggregate-only` and rerun downstream exports and analyses. Restart FastAPI to load regenerated artifacts.

## Prediction API

Send a request to `POST /api/predict`:

```json
{"model_name":"catboost","cost_ratio":10,"features":{"loan_amnt":12000,"term":36,"int_rate":13.33}}
```

A preset fills editable fields. Omitted inputs use training defaults and explicit nulls enter the transformer as missing. The response includes raw and calibrated probabilities. By default the API applies the validation-selected F1 threshold. Supplying a cost ratio applies the cutoff `1 / (1 + cost_ratio)`. Use `"model_name":"all"` for all ten entries. The cost and significance results are available at `/api/cost` and `/api/significance`.
