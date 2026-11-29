# Lending Club dataset constraints

Use the supplied mature-loan origination cohort. Fully Paid is 0. Charged Off and Default are 1.
The input contains 300,000 loans. Exact duplicates removed: 0.
Course minima met with 300,000 modeling rows (minimum 100,000), 69 varying raw origination features (minimum 50) and 177 processed columns.
The input schema contains 99 candidate predictors. The raw count excludes constant and entirely missing training columns.
Loan and borrower IDs are unique after deduplication. Sort by issue month and loan ID,
then split 70/15/15. A boundary month can span adjacent splits. IDs, issue date and target are excluded from predictors.
This retrospective benchmark uses final labels. It does not simulate label availability at historical retraining dates.

| Split | Rows | Defaults | First issue | Last issue |
|---|---:|---:|---|---|
| train | 210000 | 37145 | 2007-06-01 | 2015-05-01 |
| val | 45000 | 9089 | 2015-05-01 | 2015-09-01 |
| test | 45000 | 8959 | 2015-09-01 | 2015-12-01 |

Train negative-to-positive ratio is 172855 / 37145.
The transformer emits 177 features. Training missingness creates 75 binary indicators.
Entirely missing training columns retain only their indicator. Numeric columns use the training median.
Categoricals use Missing, one-hot encoding up to 32 observed levels, and training frequencies above 32 (unknown frequency zero).
Continuous values and frequencies share train-fitted standardization across all nine models. Indicators remain binary.
Fit caps at the training 1st and 99th percentiles. Absolute pre-cap skew above 1 triggers log1p or Yeo-Johnson when the capped column varies.

| Numeric feature | Lower cap | Upper cap | Train values capped | Transformation |
|---|---:|---:|---:|---|
| loan_amnt | 1800.0 | 35000.0 | 2078 | identity |
| term | 36.0 | 60.0 | 0 | log1p |
| int_rate | 6.03 | 24.89 | 3297 | identity |
| installment | 58.7 | 1190.79 | 4195 | identity |
| emp_length | 0.0 | 10.0 | 0 | identity |
| annual_inc | 18499.780000000006 | 244787.150000002 | 4200 | log1p |
| dti | 1.85 | 36.13 | 4191 | identity |
| delinq_2yrs | 0.0 | 4.0 | 1288 | log1p |
| fico_range_low | 660.0 | 795.0 | 1859 | log1p |
| inq_last_6mths | 0.0 | 4.0 | 1353 | log1p |
| mths_since_last_delinq | 1.0 | 80.0 | 1271 | identity |
| mths_since_last_record | 4.0 | 118.0 | 509 | identity |
| open_acc | 3.0 | 27.0 | 2695 | log1p |
| pub_rec | 0.0 | 2.0 | 1441 | log1p |
| revol_bal | 278.0 | 84159.24000000022 | 4196 | log1p |
| revol_util | 2.0 | 98.2 | 4065 | identity |
| total_acc | 6.0 | 60.0 | 3865 | identity |
| collections_12_mths_ex_med | 0.0 | 1.0 | 134 | log1p |
| mths_since_last_major_derog | 4.0 | 81.0 | 839 | identity |
| acc_now_delinq | 0.0 | 0.0 | 840 | identity |
| tot_coll_amt | 0.0 | 4021.359999999986 | 1855 | log1p |
| tot_cur_bal | 3575.0 | 648109.4499999998 | 3709 | log1p |
| total_rev_hi_lim | 3000.0 | 141800.0 | 3609 | log1p |
| acc_open_past_24mths | 0.0 | 13.0 | 1729 | log1p |
| avg_cur_bal | 528.3600000000001 | 71696.43999999968 | 3710 | log1p |
| bc_open_to_buy | 0.0 | 65543.84999999995 | 1910 | log1p |
| bc_util | 0.39800000000000185 | 101.1 | 3755 | identity |
| chargeoff_within_12_mths | 0.0 | 0.0 | 1427 | identity |
| delinq_amnt | 0.0 | 0.0 | 599 | identity |
| mo_sin_old_il_acct | 11.0 | 273.0 | 3425 | identity |
| mo_sin_old_rev_tl_op | 36.0 | 467.0 | 3593 | log1p |
| mo_sin_rcnt_rev_tl_op | 0.0 | 81.0 | 1764 | log1p |
| mo_sin_rcnt_tl | 0.0 | 47.0 | 1776 | log1p |
| mort_acc | 0.0 | 9.0 | 1067 | log1p |
| mths_since_recent_bc | 1.0 | 138.11999999999534 | 3150 | log1p |
| mths_since_recent_bc_dlq | 2.0 | 81.0 | 738 | identity |
| mths_since_recent_inq | 0.0 | 23.0 | 760 | log1p |
| mths_since_recent_revol_delinq | 2.0 | 81.0 | 993 | log1p |
| num_accts_ever_120_pd | 0.0 | 6.0 | 1405 | log1p |
| num_actv_bc_tl | 0.0 | 11.0 | 1147 | log1p |
| num_actv_rev_tl | 1.0 | 16.0 | 1971 | log1p |
| num_bc_sats | 1.0 | 13.0 | 3596 | log1p |
| num_bc_tl | 1.0 | 24.0 | 1937 | log1p |
| num_il_tl | 0.0 | 34.0 | 1724 | log1p |
| num_op_rev_tl | 2.0 | 22.0 | 2486 | log1p |
| num_rev_accts | 3.0 | 40.0 | 2423 | log1p |
| num_rev_tl_bal_gt_0 | 1.0 | 16.0 | 1872 | log1p |
| num_sats | 3.0 | 27.0 | 2385 | log1p |
| num_tl_120dpd_2m | 0.0 | 0.0 | 132 | identity |
| num_tl_30dpd | 0.0 | 0.0 | 549 | identity |
| num_tl_90g_dpd_24m | 0.0 | 2.0 | 947 | log1p |
| num_tl_op_past_12m | 0.0 | 7.0 | 1504 | log1p |
| pct_tl_nvr_dlq | 64.0 | 100.0 | 1812 | log1p |
| percent_bc_gt_75 | 0.0 | 100.0 | 0 | identity |
| pub_rec_bankruptcies | 0.0 | 1.0 | 1104 | log1p |
| tax_liens | 0.0 | 1.0 | 1648 | log1p |
| tot_hi_cred_lim | 8321.69 | 731297.5499999998 | 3710 | log1p |
| total_bal_ex_mort | 2891.0 | 219272.24000000022 | 3857 | log1p |
| total_bc_limit | 0.0 | 95600.0 | 1923 | log1p |
| total_il_high_credit_limit | 0.0 | 190342.48999999996 | 1855 | log1p |

## Data Provenance, Leakage Audit & Sampling Representativeness

### 1. Cohort Sampling Funnel (Raw LendingClub 2.26M -> 300k)
- **Raw LendingClub accepted tape:** `2,260,668` loans (`151` raw columns), after removing `33` CSV footer rows.
- **Maturity / censoring cutoff (`2016Q1`):** Restricted to origination vintages where `>= 90%` of 36-month loans have resolved to terminal outcomes (`Fully Paid`, `Charged Off`, `Default`), eliminating right-censoring bias where active/recent loans appear artificially safe.
- **Borrower deduplication:** Linked `member_id` and kept distinct borrowers (`493,198` mature eligible loans) so repeated borrowers never straddle Train/Validation/Test.
- **Stratified sampling (`300,000` rows):** Stratified across `issue_quarter × grade × target` using seeded sampling (`seed=42`). Representativeness verified against the `493,198` mature pool: overall default rate `0.183977` (sample) vs `0.183981` (population, `Δ = 4.21e-6`), and maximum continuous/categorical Population Stability Index `PSI = 1.81e-5` (well below the `0.01` governance threshold).

### 2. Origin-Time Leakage Guard
All predictors are frozen strictly at loan origination (`99` audited origination columns -> `69` varying in Train). Post-origination servicing, cashflow, and collection fields are excluded prior to modeling:

| Leakage Category | Excluded Raw Columns | Why Excluded |
|---|---|---|
| Payment & Principal Recovery Cashflows | `total_pymnt`, `total_pymnt_inv`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `last_pymnt_d`, `last_pymnt_amnt`, `next_pymnt_d` | Cumulative repayments directly encode whether the loan charged off. |
| Outstanding Balance & Collections | `out_prncp`, `out_prncp_inv`, `recoveries`, `collection_recovery_fee` | `recoveries > 0` occurs exclusively after default. |
| Post-Origination Bureau Pulls | `last_credit_pull_d`, `last_fico_range_high`, `last_fico_range_low` | Reflects credit score deterioration after the loan is issued. |
| Distress / Workout Programs | `hardship_*`, `settlement_*`, `debt_settlement_flag*` | Workout and settlement flags exist only after financial distress. |
| Admin / Identifiers / Redundant | `id`, `member_id`, `url`, `zip_code`, `desc`, `title`, `issue_d`, `loan_status`, `policy_code`, `fico_range_high` | Identifier/split keys (`id`, `issue_d`, `member_id`), upper-bound FICO duplicate, or free-text/GEO metadata. |

**Retention rationale (`grade`, `sub_grade`, `int_rate`, `installment`):** Assigned by LendingClub **prior to listing/funding** as part of the loan's origination underwriting offer and price quote; therefore valid origination-time features for post-pricing credit decisioning (ablation impact also evaluated separately).

Per-column missing/default counts, before/after skewness, feature order and class weights appear in [the preprocessing audit](../artifacts/metrics/preprocessing_summary.json).

## Reproducing the benchmark

From the repository root with Python 3.11 or later, install the requirements,
place `sample_with_member_id.csv` under `data/raw/` (or `sample.parquet` + `audit.parquet` under `data/processed/p1p2_300k/`), then run:

```sh
python -m pip install -r requirements.txt
python src/preprocessing.py
python src/run_all_models.py
```

Each training script also runs individually. Full validation and test prediction arrays are stored locally under `data/processed/preds/` (keeping committed `artifacts/metrics/*.json` compact with `<= 200`-point downsampled curves). Threshold selection maximizes 5-fold cross-fitted Validation F1 on Platt-calibrated scores, while cost-sensitive lending thresholds (`t* = 1 / (1 + R)`) are reported in `artifacts/metrics/cost_analysis.json`. The reported PR-AUC uses average precision and is invariant to monotone Platt scaling.
