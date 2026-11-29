# Credit default model analysis

## Cohort and evaluation

The cohort contains 300,000 loans against the 100,000-row minimum. Of 99 origination inputs, 69 vary in training, exceeding the 50-feature minimum before encoding. The fitted transformer emits 177 columns.
The borrower-linked CSV matches the Parquet sample on all shared columns. Loan ID, borrower ID, issue date and the terminal outcome are excluded from predictors. Grade and pricing are available at origination, so results apply after the lender has assigned terms.

The primary models use 210,000 chronological training loans. F1 thresholds maximize F1 on 45,000 separate validation loans. The 45,000 later test loans include 8,959 defaults. Ranking metrics use continuous predictions. PR-AUC here is average precision. Brier score is mean squared probability error and lower is better.

The controlled studies use seed 42 to stratify within the original train and validation pools. The 70,000 training loans contain 12,382 defaults and the 30,000 validation loans contain 6,059. Each subset preserves its source prevalence to the nearest feasible whole loan. All conditions share these same loans. The controlled transformer, feature ranking, class weights, and internal F1 thresholds use only the 70,000 training rows. Test rows are excluded from all ablations, Top-K curves, PCA sweeps, and permutation importance.

## Full-split leaderboard

| Model | ROC-AUC | PR-AUC | F1 | Brier | Precision | Recall | Threshold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CatBoost | 0.743998 | 0.428703 | 0.456525 | 0.138608 | 0.379722 | 0.572274 | 0.236852 |
| XGBoost | 0.743349 | 0.427194 | 0.454640 | 0.138759 | 0.380999 | 0.563567 | 0.239425 |
| LightGBM | 0.743629 | 0.425919 | 0.453801 | 0.138804 | 0.384580 | 0.553410 | 0.248495 |
| Gradient boosting | 0.741058 | 0.423829 | 0.451023 | 0.139256 | 0.385959 | 0.542471 | 0.241098 |
| Logistic regression | 0.737674 | 0.419432 | 0.450735 | 0.139796 | 0.367746 | 0.582096 | 0.230874 |
| PCA + LR | 0.737041 | 0.419352 | 0.448800 | 0.139859 | 0.368504 | 0.573836 | 0.231722 |
| AdaBoost | 0.736506 | 0.417245 | 0.447908 | 0.140006 | 0.381641 | 0.542025 | 0.240452 |
| Random forest | 0.737739 | 0.416906 | 0.451765 | 0.139874 | 0.380610 | 0.555642 | 0.238428 |
| Decision tree | 0.724594 | 0.389380 | 0.442893 | 0.142184 | 0.340409 | 0.633664 | 0.205580 |
| Baseline (Majority / Prior) | 0.500000 | 0.199089 | 0.000000 | 0.159946 | 0.000000 | 0.000000 | 0.500000 |

### Lift over the majority / prior reference

The prior is the training default fraction. At threshold 0.5 it predicts fully paid for every loan, achieving 80.09% accuracy while detecting zero defaults. Higher accuracy alone can therefore reward a model that misses every default. Positive Brier gain means lower squared probability error than the constant prior.

| ML model | Δ ROC-AUC | Δ PR-AUC | PR-AUC multiple | Δ F1 | Brier gain |
| --- | --- | --- | --- | --- | --- |
| CatBoost | 0.243998 | 0.229615 | 2.153327 | 0.456525 | 0.021338 |
| XGBoost | 0.243349 | 0.228105 | 2.145746 | 0.454640 | 0.021187 |
| LightGBM | 0.243629 | 0.226830 | 2.139340 | 0.453801 | 0.021142 |
| Gradient boosting | 0.241058 | 0.224740 | 2.128841 | 0.451023 | 0.020689 |
| Logistic regression | 0.237674 | 0.220343 | 2.106759 | 0.450735 | 0.020150 |
| PCA + LR | 0.237041 | 0.220263 | 2.106356 | 0.448800 | 0.020087 |
| AdaBoost | 0.236506 | 0.218156 | 2.095771 | 0.447908 | 0.019940 |
| Random forest | 0.237739 | 0.217817 | 2.094070 | 0.451765 | 0.020072 |
| Decision tree | 0.224594 | 0.190291 | 1.955812 | 0.442893 | 0.017761 |

CatBoost leads average precision at 0.428703, or 2.15 times the no-skill baseline of 0.199089. Its validation-selected threshold gives precision 0.3797 at recall 0.5723. CatBoost leads ROC-AUC at 0.743998. Average precision emphasizes how many flagged loans actually default as recall increases, which distinguishes the leaders when defaults are only 19.91% of loans.
Compared with XGBoost, CatBoost's largest contribution to its net average-precision advantage comes from the 25%–50% recall interval. Integrating the empirical precision steps over that interval gives a difference of +0.000440, within an overall difference of +0.000933.
CatBoost has the lowest calibrated Brier score (0.138608, beating the constant prior 0.159946). Post-hoc Platt scaling fitted strictly on Validation leaves ROC-AUC and PR-AUC unchanged while eliminating class-weight probability distortion.

## Statistical Significance & 95% Bootstrap Confidence Intervals

Computed via exact paired DeLong ROC-AUC tests and `1,000`-resample paired bootstrap on all `45,000` held-out Test rows (`p_holm` = Holm-Bonferroni adjusted across comparisons):

| Comparison | Δ ROC-AUC (95% CI) | DeLong p_holm | Δ PR-AUC (95% CI) | Bootstrap PR p_holm | Δ Brier (Cal - Peer) |
| --- | --- | --- | --- | --- | --- |
| CatBoost vs Baseline (Majority / Prior) | +0.24400 [+0.23844, +0.24956] | 0.00e+00 | +0.22961 [+0.22012, +0.23877] | 0.012 | -0.02134 |
| CatBoost vs Logistic regression | +0.00632 [+0.00458, +0.00807] | 7.32e-12 | +0.00927 [+0.00595, +0.01278] | 0.012 | -0.00119 |
| CatBoost vs PCA + LR | +0.00696 [+0.00521, +0.00870] | 4.19e-14 | +0.00935 [+0.00593, +0.01302] | 0.012 | -0.00125 |
| CatBoost vs Decision tree | +0.01940 [+0.01661, +0.02220] | 4.01e-41 | +0.03932 [+0.03434, +0.04479] | 0.012 | -0.00358 |
| CatBoost vs Random forest | +0.00626 [+0.00468, +0.00784] | 5.04e-14 | +0.01180 [+0.00821, +0.01544] | 0.012 | -0.00127 |
| CatBoost vs AdaBoost | +0.00749 [+0.00591, +0.00907] | 1.48e-19 | +0.01146 [+0.00815, +0.01458] | 0.012 | -0.00140 |
| CatBoost vs Gradient boosting | +0.00294 [+0.00185, +0.00403] | 6.72e-07 | +0.00487 [+0.00271, +0.00725] | 0.012 | -0.00065 |
| CatBoost vs XGBoost | +0.00065 [-0.00020, +0.00149] | 5.30e-01 | +0.00151 [-0.00036, +0.00326] | 0.336 | -0.00015 |
| CatBoost vs LightGBM | +0.00037 [-0.00061, +0.00134] | 1.00e+00 | +0.00278 [+0.00058, +0.00488] | 0.040 | -0.00020 |
| XGBoost vs LightGBM | -0.00028 [-0.00111, +0.00055] | 1.00e+00 | +0.00128 [-0.00045, +0.00300] | 0.336 | -0.00005 |
| Random forest vs Logistic regression | +0.00006 [-0.00201, +0.00214] | 1.00e+00 | -0.00253 [-0.00702, +0.00219] | 0.336 | +0.00008 |
| Decision tree vs Baseline (Majority / Prior) | +0.22459 [+0.21882, +0.23037] | 0.00e+00 | +0.19029 [+0.18239, +0.19895] | 0.012 | -0.01776 |

**Interpretation:** `catboost` significantly outperforms Logistic Regression, PCA+LR, Random Forest, Decision Tree, AdaBoost, and Gradient Boosting on ROC-AUC (`p_holm < 1e-6`). Differences among the top three gradient boosters (`catboost`, `lightgbm`, `xgboost`, within `0.0004–0.0007` ROC-AUC) are not statistically distinguishable on DeLong (`p_holm >= 0.53`), making post-hoc calibration and inference latency the operational tie-breakers.

## Feature contributions (Validation)

Each row lists the three highest-ranked processed inputs. LR uses absolute coefficients times training standard deviation. PCA + LR coefficients are projected back to input space first. Scikit-learn trees use impurity-based importance, XGBoost uses gain, LightGBM uses split counts, and CatBoost uses prediction-value change. Their magnitudes have different units.

| Model | First | Second | Third |
| --- | --- | --- | --- |
| Logistic regression | term | num_rev_tl_bal_gt_0 | annual_inc |
| PCA + LR | term | int_rate | annual_inc |
| Decision tree | int_rate | sub_grade_frequency | term |
| Random forest | int_rate | term | sub_grade_frequency |
| AdaBoost | int_rate | acc_open_past_24mths | annual_inc |
| Gradient boosting | int_rate | term | sub_grade_frequency |
| XGBoost | int_rate | grade_A | term |
| LightGBM | annual_inc | dti | int_rate |
| CatBoost | int_rate | term | sub_grade_frequency |

The ROC-AUC and average-precision leaders received five feature shuffles per column. Each model uses the same seeded, stratified 10,000 validation loans. Values below give mean loss of average precision and standard deviation across repeats. Correlated inputs can substitute for one another, which can reduce the measured loss.

- **CatBoost**. term (0.06408 ± 0.00358), int_rate (0.06313 ± 0.00446), sub_grade_frequency (0.01819 ± 0.00597).
- **LightGBM**. term (0.05970 ± 0.00338), int_rate (0.05961 ± 0.00369), sub_grade_frequency (0.01940 ± 0.00477).

## Matched group ablations (Validation)

Each cell gives Δ ROC-AUC / Δ PR-AUC / Δ F1, calculated as group-removed minus full-feature score on the same 30,000 validation loans. A negative value measures performance lost when that group is removed. Grouping flags separately leaves missingness information recoverable through imputed values and correlated fields.

| Model | Loan Terms | Borrower Profile & Purpose | Borrower Financials & DTI | Credit History & Bureau | Missingness Indicator Flags |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | -0.072977 / -0.110294 / -0.066854 | -0.000479 / -0.000483 / -0.000660 | -0.003559 / -0.008210 / -0.005652 | -0.009320 / -0.016685 / -0.013808 | +0.000183 / +0.000593 / -0.001139 |
| PCA + LR | -0.073809 / -0.109579 / -0.064563 | -0.000412 / -0.001443 / -0.001555 | -0.003301 / -0.007302 / -0.002497 | -0.009227 / -0.016379 / -0.010928 | +0.000046 / +0.000503 / -0.000156 |
| Decision tree | -0.081832 / -0.099619 / -0.058706 | +0.001105 / +0.001958 / +0.001104 | +0.000867 / -0.001300 / -0.002553 | +0.004846 / -0.001347 / +0.004023 | -0.001589 / -0.003113 / -0.002232 |
| Random forest | -0.074880 / -0.106069 / -0.062366 | -0.001914 / -0.003756 / -0.002811 | -0.002251 / -0.006206 / -0.000519 | -0.006732 / -0.012196 / -0.006456 | +0.000123 / +0.000960 / +0.000252 |
| AdaBoost | -0.072999 / -0.106104 / -0.061111 | -0.000737 / -0.000763 / +0.001242 | -0.002471 / -0.005439 / +0.001745 | -0.006736 / -0.013583 / -0.003281 | -0.000554 / -0.000711 / -0.000550 |
| Gradient boosting | -0.071596 / -0.104908 / -0.061927 | -0.000257 / -0.001126 / -0.000315 | -0.002532 / -0.007852 / -0.000980 | -0.008407 / -0.016440 / -0.006209 | -0.000193 / -0.000014 / -0.000779 |
| XGBoost | -0.070706 / -0.104889 / -0.058765 | -0.001360 / -0.002166 / -0.000023 | -0.003835 / -0.007849 / -0.005776 | -0.010344 / -0.020551 / -0.011432 | +0.000180 / +0.000930 / +0.001776 |
| LightGBM | -0.069804 / -0.103502 / -0.064928 | -0.000899 / -0.000370 / -0.003834 | -0.003619 / -0.007910 / -0.004285 | -0.010633 / -0.018751 / -0.014770 | -0.000296 / -0.001823 / -0.001823 |
| CatBoost | -0.069728 / -0.101284 / -0.061394 | -0.000921 / -0.000431 / -0.004408 | -0.002718 / -0.004264 / -0.001661 | -0.009057 / -0.015767 / -0.010627 | +0.000386 / +0.000890 / -0.001351 |

Removing explicit missingness flags lowered average precision for 4 of nine models. Changes ranged from -0.003113 (Decision tree) to +0.000960 (Random forest). This measures the incremental value of the flag group after refitting each estimator.

## Dimensionality reduction and feature selection

The PCA sweep fits each variance budget on all 210,000 training rows and scores the same 45,000 test rows. Single-row latency includes PCA projection. The 100% row uses original features.

| Variance budget | Dimensions | ROC-AUC | PR-AUC | F1 | Fit (s) | Single (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 50% | 8 | 0.699833 | 0.363913 | 0.423417 | 0.094897 | 0.056751 |
| 70% | 17 | 0.733233 | 0.412433 | 0.454956 | 0.103695 | 0.064106 |
| 80% | 24 | 0.742311 | 0.423655 | 0.462979 | 0.110116 | 0.069148 |
| 90% | 36 | 0.745227 | 0.429811 | 0.462717 | 0.124644 | 0.063082 |
| 95% | 47 | 0.746313 | 0.430173 | 0.460377 | 0.166587 | 0.063489 |
| 99% | 65 | 0.746432 | 0.430313 | 0.464573 | 0.231345 | 0.062875 |
| 100% | 177 | 0.746546 | 0.430817 | 0.466005 | 1.994506 | 0.020726 |

The 95% budget retains 47 dimensions and changes average precision by -0.000644 versus full LR. Explained variance measures predictor variability, so budget choice also depends on held-out discrimination.

The controlled Top-K ranking uses absolute training LR coefficients scaled by the training-column standard deviation. All nine models receive the same nested subsets. Each cell lists ROC-AUC / PR-AUC / F1. The All column is also the matched group-ablation baseline.

| Model | 10 | 20 | 35 | 50 | All |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.737673 / 0.421504 / 0.453011 | 0.741473 / 0.427759 / 0.458413 | 0.744360 / 0.432279 / 0.459337 | 0.744629 / 0.432263 / 0.462570 | 0.744432 / 0.431309 / 0.464281 |
| PCA + LR | 0.737199 / 0.420913 / 0.452237 | 0.741003 / 0.426619 / 0.458354 | 0.744109 / 0.431646 / 0.462971 | 0.744476 / 0.431946 / 0.460183 | 0.743975 / 0.429689 / 0.461369 |
| Decision tree | 0.725455 / 0.396725 / 0.444864 | 0.722989 / 0.397603 / 0.443384 | 0.724428 / 0.395064 / 0.440105 | 0.717642 / 0.390143 / 0.435833 | 0.716958 / 0.389817 / 0.436814 |
| Random forest | 0.736924 / 0.423673 / 0.452844 | 0.741478 / 0.425040 / 0.456838 | 0.743274 / 0.430595 / 0.457324 | 0.742828 / 0.427697 / 0.460059 | 0.743055 / 0.427844 / 0.457564 |
| AdaBoost | 0.737254 / 0.420240 / 0.454790 | 0.740074 / 0.424195 / 0.457140 | 0.741236 / 0.425402 / 0.458750 | 0.741934 / 0.425811 / 0.456967 | 0.741102 / 0.424493 / 0.454795 |
| Gradient boosting | 0.739214 / 0.424745 / 0.455082 | 0.742802 / 0.430351 / 0.458902 | 0.744044 / 0.431927 / 0.459913 | 0.744557 / 0.432175 / 0.460996 | 0.745052 / 0.432978 / 0.460650 |
| XGBoost | 0.737637 / 0.423753 / 0.452447 | 0.740652 / 0.427039 / 0.455689 | 0.745389 / 0.435054 / 0.461486 | 0.746080 / 0.435443 / 0.456639 | 0.746549 / 0.436537 / 0.460729 |
| LightGBM | 0.735990 / 0.423007 / 0.451473 | 0.739796 / 0.425823 / 0.454944 | 0.744143 / 0.433899 / 0.461060 | 0.744369 / 0.432830 / 0.460918 | 0.744890 / 0.433763 / 0.464312 |
| CatBoost | 0.737357 / 0.425867 / 0.452903 | 0.739155 / 0.425763 / 0.453675 | 0.743435 / 0.433151 / 0.459036 | 0.744848 / 0.432149 / 0.460457 | 0.745127 / 0.433204 / 0.463376 |

- **Logistic regression** changed by +0.010759 average precision from 10 to 50 inputs. Moving from 50 to all inputs changed it by -0.000954.
- **PCA + LR** changed by +0.011033 average precision from 10 to 50 inputs. Moving from 50 to all inputs changed it by -0.002257.
- **Random forest** changed by +0.004024 average precision from 10 to 50 inputs. Moving from 50 to all inputs changed it by +0.000147.
- **CatBoost** changed by +0.006282 average precision from 10 to 50 inputs. Moving from 50 to all inputs changed it by +0.001055.

A linear ranking can down-rank features useful through interactions. The 50-column experiment measures selected processed columns. Course compliance is assessed separately on varying raw inputs.

## Efficiency and model choice

Full-split timings are wall-clock measurements on this machine. Single-row latency averages 200 warmed predictions. Batch latency is normalized to 1,000 loans. Prediction timings and serialized model sizes exclude shared raw-input preprocessing. LightGBM uses its native booster for array inference.

| Model | Fit (s) | Single (ms) | Batch (ms/1k) | Model (MB) |
| --- | --- | --- | --- | --- |
| Logistic regression | 2.020691 | 0.020704 | 0.050742 | 0.001205 |
| PCA + LR | 0.214278 | 0.086773 | 0.148625 | 0.032740 |
| Decision tree | 3.141666 | 0.017892 | 0.047283 | 0.005191 |
| Random forest | 11.995046 | 13.338862 | 12.945363 | 23.823671 |
| AdaBoost | 113.203340 | 4.560683 | 11.686637 | 0.026929 |
| Gradient boosting | 209.457678 | 0.068125 | 2.128692 | 0.110118 |
| XGBoost | 7.473280 | 0.111910 | 1.206083 | 0.229334 |
| LightGBM | 6.674894 | 0.045585 | 8.646079 | 0.730126 |
| CatBoost | 16.951790 | 0.268083 | 1.146413 | 1.518750 |
| Baseline (Majority / Prior) | 0.004698 | 0.004199 | 0.008046 | 0.000494 |

| Cost minimized | ROC-AUC frontier | PR-AUC frontier |
| --- | --- | --- |
| train_time_sec | Logistic regression, PCA + LR, LightGBM, CatBoost | Logistic regression, PCA + LR, XGBoost, LightGBM, CatBoost |
| single_inference_ms | Logistic regression, Decision tree, LightGBM, CatBoost | Logistic regression, Decision tree, XGBoost, LightGBM, CatBoost |
| model_size_mb | Logistic regression, Gradient boosting, XGBoost, LightGBM, CatBoost | Logistic regression, Gradient boosting, XGBoost, CatBoost |

**Production candidate: LightGBM.** Among models within 0.005 average precision of the leader, it has the lowest measured single-row latency. Its average precision is 0.425919, 0.002785 below CatBoost, with ROC-AUC 0.743629. It scored a single transformed loan in 0.0456 ms, trained in 6.67 s and used 0.730 MB. This choice favors low-latency ranking. A deployment using absolute default probabilities would also need calibration checked on its intended population.

The [analysis artifacts](../artifacts/analysis/) contain all eleven figures and their UI payloads.

## Hyperparameter Tuning & Generalization Analysis

Each script evaluates four or five prespecified configurations against the same 45,000 validation loans. Average precision selects the winner, with validation ROC-AUC breaking ties. Random forest, AdaBoost and gradient boosting search on a seed-42 stratified sample of 60,000 training loans. The other six search on all 210,000. XGBoost, LightGBM and CatBoost monitor validation PR performance with 25-round patience and a 500-round ceiling. The final full-training refit uses the selected round count. Search time and final fit time are measured separately.

The final estimator selects its F1 threshold on validation. Test predictions are computed only after selection. Baseline and tuned scores below refer to the same held-out borrowers. This is a retrospective comparison on the previously reported test cohort.

| Model | Selected parameters | Trials | Search (s) | Final fit (s) |
| --- | --- | --- | --- | --- |
| Logistic regression | `C=0.01`, `solver=saga` | 4 | 3.800805 | 2.020691 |
| PCA + LR | `pca__n_components=0.99`, `lr__C=1` | 5 | 0.878675 | 0.214278 |
| Decision tree | `max_depth=8`, `min_samples_leaf=100`, `ccp_alpha=0.0001` | 4 | 15.461287 | 3.141666 |
| Random forest | `max_depth=14`, `min_samples_leaf=30`, `max_features=sqrt`, `n_estimators=200` | 4 | 15.318841 | 11.995046 |
| AdaBoost | `n_estimators=200`, `learning_rate=1`, `estimator__max_depth=1` | 4 | 77.736509 | 113.203340 |
| Gradient boosting | `n_estimators=200`, `learning_rate=0.05`, `max_depth=3`, `subsample=0.8` | 4 | 193.946237 | 209.457678 |
| XGBoost | `max_depth=4`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.9`, `min_child_weight=20`, `reg_lambda=5`, `n_estimators=529` | 4 | 22.992028 | 7.473280 |
| LightGBM | `num_leaves=31`, `learning_rate=0.03`, `min_child_samples=100`, `subsample=0.8`, `colsample_bytree=0.9`, `n_estimators=454` | 4 | 22.277754 | 6.674894 |
| CatBoost | `depth=8`, `learning_rate=0.03`, `l2_leaf_reg=15`, `iterations=584` | 4 | 29.709451 | 16.951790 |

The final boosting round counts were XGBoost 529, LightGBM 454, CatBoost 584. A count of 500 means the validation-selected iteration reached the search ceiling.

| Model | Baseline AP | Tuned AP | Δ AP | Baseline ROC | Tuned ROC | Δ ROC | Baseline F1 | Tuned F1 | Δ F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.418432 | 0.419432 | 0.001001 | 0.737229 | 0.737674 | 0.000445 | 0.448638 | 0.450735 | 0.002097 |
| PCA + LR | 0.419534 | 0.419352 | -0.000182 | 0.737212 | 0.737041 | -0.000171 | 0.448923 | 0.448800 | -0.000123 |
| Decision tree | 0.390231 | 0.389380 | -0.000850 | 0.722992 | 0.724594 | 0.001602 | 0.444040 | 0.442893 | -0.001148 |
| Random forest | 0.414523 | 0.416906 | 0.002383 | 0.736249 | 0.737739 | 0.001490 | 0.448118 | 0.451765 | 0.003648 |
| AdaBoost | 0.408377 | 0.417245 | 0.008868 | 0.730120 | 0.736506 | 0.006386 | 0.443722 | 0.447908 | 0.004187 |
| Gradient boosting | 0.416739 | 0.423829 | 0.007090 | 0.737081 | 0.741058 | 0.003977 | 0.449404 | 0.451023 | 0.001620 |
| XGBoost | 0.423510 | 0.427194 | 0.003684 | 0.740888 | 0.743349 | 0.002461 | 0.452428 | 0.454640 | 0.002212 |
| LightGBM | 0.421426 | 0.425919 | 0.004493 | 0.740667 | 0.743629 | 0.002963 | 0.452575 | 0.453801 | 0.001226 |
| CatBoost | 0.424369 | 0.428703 | 0.004334 | 0.740656 | 0.743998 | 0.003342 | 0.453973 | 0.456525 | 0.002552 |

| Model | Train ROC | Val ROC | Test ROC | ROC gap | Train AP | Val AP | Test AP | AP gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.715545 | 0.746546 | 0.737674 | -0.022128 | 0.348957 | 0.430817 | 0.419432 | -0.070475 |
| PCA + LR | 0.713607 | 0.746432 | 0.737041 | -0.023434 | 0.345869 | 0.430313 | 0.419352 | -0.073484 |
| Decision tree | 0.701048 | 0.731561 | 0.724594 | -0.023547 | 0.322216 | 0.396245 | 0.389380 | -0.067165 |
| Random forest | 0.791572 | 0.745974 | 0.737739 | 0.053833 | 0.463604 | 0.427571 | 0.416906 | 0.046698 |
| AdaBoost | 0.714809 | 0.745250 | 0.736506 | -0.021697 | 0.348523 | 0.427589 | 0.417245 | -0.068722 |
| Gradient boosting | 0.721658 | 0.749113 | 0.741058 | -0.019399 | 0.357269 | 0.435496 | 0.423829 | -0.066560 |
| XGBoost | 0.738911 | 0.751288 | 0.743349 | -0.004438 | 0.379354 | 0.438815 | 0.427194 | -0.047841 |
| LightGBM | 0.760715 | 0.751909 | 0.743629 | 0.017086 | 0.403377 | 0.439529 | 0.425919 | -0.022542 |
| CatBoost | 0.762979 | 0.752254 | 0.743998 | 0.018981 | 0.413495 | 0.440306 | 0.428703 | -0.015209 |

Random forest has the largest train-minus-test ROC-AUC gap (+0.053833). The decision tree selected depth 8, a minimum of 100 loans per leaf and pruning alpha 0.0001. These settings constrain partition size and complexity. The selected configuration reached validation AP 0.396245; the depth-16 candidate reached 0.321120. Its observed ROC-AUC gap is -0.023547, with a test ROC-AUC change of +0.001602 from baseline.
Gaps can reflect overfitting, changing vintages and differing default prevalence. Training prevalence is 17.69%, compared with 19.91% on test, so even the no-skill AP baseline shifts. The gaps alone cannot isolate the effect of pruning or prove that regularization improved stability. Validation winners can lose ground on test. All signed changes, including decreases, are retained.

## Cost-Sensitive Lending Policy Summary

Using Train economics (`LGD=55.80%`, `net_margin=15.33%`, implied cost ratio `R=3.64:1`), see [`docs/MEMO_HEAD_OF_RISK.md`](MEMO_HEAD_OF_RISK.md) and [`artifacts/metrics/cost_analysis.json`](../artifacts/metrics/cost_analysis.json).

| Policy | Approval | Approved DR | Cost / 1k (R=10) | Net Profit ($ USD) | Profit / App ($) |
| --- | --- | --- | --- | --- | --- |
| Approve All (status quo) | 100.0% | 19.91% | 1990.9 | $210,398 | $4.68 |
| LendingClub Grades A-C only | 78.6% | 14.81% | 1295.8 | $22,262,669 | $494.73 |
| catboost calibrated @ 0.50 | 95.3% | 17.94% | 1729.1 | $11,192,663 | $248.73 |
| catboost calibrated @ F1-tuned (0.237) | 70.0% | 12.17% | 1037.7 | $28,617,059 | $635.93 |
| catboost @ Bayes R=3.64 (0.216) | 65.8% | 11.52% | 976.8 | $28,732,174 | $638.49 |
| catboost @ Dollar EV rule | 65.8% | 11.52% | 976.8 | $28,732,174 | $638.49 |
| catboost @ Val-swept R=3.64 (0.230) | 68.7% | 11.96% | 1018.0 | $28,722,981 | $638.29 |
| catboost @ Bayes R=10 (0.091) | 28.7% | 5.69% | 693.6 | $20,734,601 | $460.77 |
| catboost @ Val-swept R=10 (0.080) | 24.6% | 5.09% | 692.7 | $18,704,032 | $415.65 |
| catboost @ Fixed 80% approval | 80.0% | 13.99% | 1231.7 | $26,112,687 | $580.28 |

