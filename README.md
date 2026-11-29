# Credit Atlas

Credit Atlas is a local research dashboard for a Lending Club loan-default benchmark. It compares nine classifiers on the same chronological cohort and scores editable loan profiles through the saved training transformer.

## Dataset and model scope

The Parquet sample contains **300,000 loans** (course minimum 100,000). Of 99 raw origination inputs, **69 vary in training** (minimum 50 before encoding). Training produces 177 processed columns. Loan ID, borrower ID, issue month and outcome are excluded from predictors. The target is 1 for default or charge-off and 0 for fully paid.

| Split | Rows | Defaults | Use |
|---|---:|---:|---|
| Train | 210,000 | 37,145 | Fit preprocessing and estimators |
| Validation | 45,000 | 9,089 | Select the F1 threshold per model |
| Test | 45,000 | 8,959 | Evaluate ranking, calibration and classifications |

The nine model keys are `logistic_regression`, `pca_logistic_regression`, `decision_tree`, `random_forest`, `adaboost`, `gradient_boosting`, `xgboost`, `lightgbm` and `catboost`. XGBoost led test ROC-AUC (0.740888), while CatBoost led average precision (0.424369). [Dataset constraints](docs/DATASET_CONSTRAINTS.md) · [Full analysis](docs/ANALYSIS_REPORT.md)

## Reproduce the artifacts

Use Python 3.11+ in an activated virtual environment and Node.js 22.12+ for the dashboard. Run these commands from the repository root. Skip the download when the raw files are already present.

```sh
python -m pip install -r requirements.txt
gdown --folder "https://drive.google.com/drive/folders/18qy57bcR6300yrAkNrp0Ky-GzeFNBQ-V?usp=drive_link" -O data/raw/
python src/eda.py
python src/preprocessing.py
python src/run_all_models.py
python src/analysis.py
```

The Drive folder preserves its own hierarchy. The scripts find `sample.parquet` and its borrower-linked companion `sample_with_member_id.csv` under `data/raw/`. Both contain the same loans and shared fields. The chronological partitions are stored as aligned `X_{train,val,test}.npy`, `y_*.npy` and `id_*.npy` in `data/processed/`. The API uses those IDs to retrieve raw Parquet rows. Datasets and serialized models stay local.

To retrain one model after preprocessing, run `python src/models/train_<model>.py`, replacing `<model>` with a key above. For example:

```sh
python src/models/train_lightgbm.py
```

The sequential runner also refreshes the aggregate comparison. The analysis script runs the controlled 70,000/30,000 ablations and Top-K studies, the full-split PCA sweep, and the permutation experiments.

## Run the dashboard

From the repository root, start FastAPI after the model, analysis and EDA artifacts exist:

```sh
uvicorn backend.main:app --reload --port 8000
```

In a second terminal:

```sh
cd frontend
npm install
npm run dev
```

Open [Credit Atlas](http://localhost:5173) or the [interactive API documentation](http://localhost:8000/docs). Vite proxies `/api` and `/artifacts` to FastAPI. Run `npm run build` in `frontend/` for a production bundle. A production host must forward those same paths to FastAPI.

## Prediction behavior

`GET /api/schema` returns the 12 primary inputs and the remaining domain-grouped fields. Primary inputs use reciprocal ranks of raw fields in the nine native importance rankings. Numeric bounds describe training observations. Entirely unobserved training inputs default to null. Free-text categorical inputs accept unseen values.

```json
{"model_name":"lightgbm","features":{"loan_amnt":12000,"term":36,"int_rate":13.33,"emp_length":null}}
```

Send this body to `POST /api/predict`. Omitted inputs use training medians or modes. Explicit null and blank values enter the fitted transformer as missing. The response is keyed by model; use `"all"` for all nine. Each score uses the validation-selected threshold. The descriptive High tier starts at that threshold, Medium at half the threshold, and Low below that. Scores come from class-weighted models and the tiers are for exploring model behavior.

Top drivers measure the signed probability change when one raw input is reset to its training default, holding the others fixed. These local effects can overlap. Latency measures the single model call on the transformed row and excludes driver calculations. Presets use held-out rows near the 5th, 50th and 95th percentiles of CatBoost scores and a high-missingness row with additional explicit blanks.
