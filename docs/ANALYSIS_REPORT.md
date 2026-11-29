# Credit default model analysis

## Cohort and evaluation

The cohort contains 300,000 loans against the 100,000-row minimum. Of 99 origination inputs, 69 vary in training, exceeding the 50-feature minimum before encoding. The fitted transformer emits 177 columns.
The borrower-linked CSV matches the Parquet sample on all shared columns. Loan ID, borrower ID, issue date and the terminal outcome are excluded from predictors. Grade and pricing are available at origination, so results apply after the lender has assigned terms.

The primary models use 210,000 chronological training loans. F1 thresholds maximize F1 on 45,000 separate validation loans. The 45,000 later test loans include 8,959 defaults. Ranking metrics use continuous predictions. PR-AUC here is average precision. Brier score is mean squared probability error and lower is better.

The controlled studies use seed 42 to stratify within the original train and test pools. The 70,000 training loans contain 12,382 defaults and the 30,000 test loans contain 5,973. Each subset preserves its source prevalence to the nearest feasible whole loan. All conditions share these same loans. The controlled transformer, feature ranking and class weights use the 70,000 training rows. The separate original validation set supplies thresholds for each refit and is outside the 100,000 benchmark rows.

## Full-split leaderboard

| Model | ROC-AUC | PR-AUC | F1 | Brier | Precision | Recall | Threshold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CatBoost | 0.743609 | 0.427946 | 0.454685 | 0.201260 | 0.374656 | 0.578190 | 0.547155 |
| XGBoost | 0.743578 | 0.426747 | 0.456176 | 0.200371 | 0.380675 | 0.569037 | 0.550375 |
| LightGBM | 0.743588 | 0.426211 | 0.454031 | 0.199922 | 0.386381 | 0.550396 | 0.564239 |
| Gradient boosting | 0.741058 | 0.423829 | 0.450548 | 0.198453 | 0.386000 | 0.541020 | 0.549498 |
| Logistic regression | 0.737674 | 0.419432 | 0.446378 | 0.204763 | 0.379918 | 0.541020 | 0.565210 |
| PCA + LR | 0.737042 | 0.419355 | 0.447076 | 0.201485 | 0.375636 | 0.552071 | 0.550401 |
| AdaBoost | 0.736506 | 0.417245 | 0.447273 | 0.221958 | 0.382109 | 0.539234 | 0.517922 |
| Random forest | 0.737796 | 0.416877 | 0.451771 | 0.187934 | 0.381197 | 0.554415 | 0.508364 |
| Decision tree | 0.724594 | 0.389380 | 0.443653 | 0.205496 | 0.350291 | 0.604867 | 0.513887 |
| Baseline (Majority / Prior) | 0.500000 | 0.199089 | 0.000000 | 0.159946 | 0.000000 | 0.000000 | 0.500000 |

### Lift over the majority / prior reference

The prior is the training default fraction. At threshold 0.5 it predicts fully paid for every loan, achieving 80.09% accuracy while detecting zero defaults. Higher accuracy alone can therefore reward a model that misses every default. Positive Brier gain means lower squared probability error than the constant prior.

| ML model | Δ ROC-AUC | Δ PR-AUC | PR-AUC multiple | Δ F1 | Brier gain |
| --- | --- | --- | --- | --- | --- |
| CatBoost | 0.243609 | 0.228857 | 2.149520 | 0.454685 | -0.041314 |
| XGBoost | 0.243578 | 0.227658 | 2.143501 | 0.456176 | -0.040425 |
| LightGBM | 0.243588 | 0.227122 | 2.140805 | 0.454031 | -0.039976 |
| Gradient boosting | 0.241058 | 0.224740 | 2.128841 | 0.450548 | -0.038508 |
| Logistic regression | 0.237674 | 0.220343 | 2.106758 | 0.446378 | -0.044817 |
| PCA + LR | 0.237042 | 0.220267 | 2.106373 | 0.447076 | -0.041539 |
| AdaBoost | 0.236506 | 0.218156 | 2.095771 | 0.447273 | -0.062012 |
| Random forest | 0.237796 | 0.217788 | 2.093922 | 0.451771 | -0.027988 |
| Decision tree | 0.224594 | 0.190291 | 1.955812 | 0.443653 | -0.045550 |

CatBoost leads average precision at 0.427946, or 2.15 times the no-skill baseline of 0.199089. Its validation-selected threshold gives precision 0.3747 at recall 0.5782. CatBoost leads ROC-AUC at 0.743609. Average precision emphasizes how many flagged loans actually default as recall increases, which distinguishes the leaders when defaults are only 19.91% of loans.
Compared with XGBoost, CatBoost's largest contribution to its net average-precision advantage comes from the 0%–25% recall interval. Integrating the empirical precision steps over that interval gives a difference of +0.000832, within an overall difference of +0.001198.
Baseline (Majority / Prior) has the lowest Brier score (0.159946). Class weighting affects the probability scale. The reliability plot compares observed defaults with mean predictions in each occupied bin. The leaderboard describes this held-out vintage and provides no uncertainty interval for small gaps.

## Feature contributions

Each row lists the three highest-ranked processed inputs. LR uses absolute coefficients times training standard deviation. PCA + LR coefficients are projected back to input space first. Scikit-learn trees use impurity-based importance, XGBoost uses gain, LightGBM uses split counts, and CatBoost uses prediction-value change. Their magnitudes have different units.

| Model | First | Second | Third |
| --- | --- | --- | --- |
| Logistic regression | term | num_rev_tl_bal_gt_0 | annual_inc |
| PCA + LR | term | int_rate | annual_inc |
| Decision tree | int_rate | sub_grade_frequency | term |
| Random forest | int_rate | term | sub_grade_frequency |
| AdaBoost | int_rate | acc_open_past_24mths | annual_inc |
| Gradient boosting | int_rate | term | sub_grade_frequency |
| XGBoost | int_rate | grade_A | grade_B |
| LightGBM | annual_inc | dti | int_rate |
| CatBoost | int_rate | term | sub_grade_frequency |

The ROC-AUC and average-precision leaders received five feature shuffles per column. If one model leads both metrics, the average-precision runner-up is included. Each model uses the same seeded, stratified 10,000 test loans. Values below give mean loss of average precision and standard deviation across repeats. Correlated inputs can substitute for one another, which can reduce the measured loss.

- **CatBoost**. int_rate (0.06070 ± 0.00404), term (0.05893 ± 0.00479), sub_grade_frequency (0.01991 ± 0.00370).
- **XGBoost**. int_rate (0.05673 ± 0.00211), term (0.05168 ± 0.00414), sub_grade_frequency (0.01306 ± 0.00385).

## Matched group ablations

Each cell gives Δ ROC-AUC / Δ PR-AUC / Δ F1, calculated as group-removed minus full-feature score on the same 30,000 test loans. A negative value measures performance lost when that group is removed. Grouping flags separately leaves missingness information recoverable through imputed values and correlated fields.

| Model | Loan Terms | Borrower Profile & Purpose | Borrower Financials & DTI | Credit History & Bureau | Missingness Indicator Flags |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | -0.073000 / -0.101769 / -0.055798 | -0.000719 / -0.000650 / +0.001194 | -0.001904 / -0.004842 / +0.000669 | -0.008842 / -0.018281 / -0.001638 | +0.000103 / +0.000964 / +0.001731 |
| PCA + LR | -0.074051 / -0.102920 / -0.061164 | -0.000143 / -0.000106 / +0.000476 | -0.001628 / -0.004923 / -0.002978 | -0.007897 / -0.018455 / -0.002338 | +0.000131 / +0.000234 / +0.000375 |
| Decision tree | -0.081739 / -0.094595 / -0.060999 | +0.000573 / +0.001908 / -0.002052 | -0.000637 / +0.002114 / -0.000889 | +0.006965 / +0.001619 / +0.004273 | -0.000326 / -0.000365 / -0.000869 |
| Random forest | -0.074363 / -0.099329 / -0.060838 | -0.001291 / -0.004225 / -0.001380 | -0.000883 / -0.004440 / +0.000090 | -0.004396 / -0.009746 / -0.006127 | -0.000263 / +0.000063 / -0.000166 |
| AdaBoost | -0.074778 / -0.101879 / -0.059788 | -0.000802 / -0.001962 / -0.000581 | +0.000208 / -0.001760 / +0.001279 | -0.004651 / -0.014167 / -0.001335 | -0.000082 / -0.000180 / -0.000268 |
| Gradient boosting | -0.072160 / -0.098863 / -0.056035 | -0.001665 / -0.003240 / +0.000261 | -0.001426 / -0.003475 / -0.001342 | -0.006697 / -0.016070 / -0.002264 | +0.000021 / -0.000234 / +0.001496 |
| XGBoost | -0.071973 / -0.098492 / -0.058385 | -0.002434 / -0.003433 / -0.001287 | -0.001845 / -0.004125 / -0.002623 | -0.007600 / -0.016803 / -0.001088 | +0.000149 / -0.000022 / -0.000510 |
| LightGBM | -0.071013 / -0.098915 / -0.055268 | -0.003272 / -0.006969 / -0.000858 | -0.002514 / -0.008453 / -0.002541 | -0.008962 / -0.016802 / -0.004503 | -0.000314 / -0.003051 / +0.001016 |
| CatBoost | -0.071494 / -0.095345 / -0.053152 | -0.001190 / -0.001389 / -0.000177 | -0.003527 / -0.005013 / -0.001746 | -0.008391 / -0.014108 / -0.000555 | +0.000698 / +0.001485 / +0.001151 |

Removing explicit missingness flags lowered average precision for 5 of nine models. Changes ranged from -0.003051 (LightGBM) to +0.001485 (CatBoost). This measures the incremental value of the flag group after refitting each estimator.

## Dimensionality reduction and feature selection

The PCA sweep fits each variance budget on all 210,000 training rows and scores the same 45,000 test rows. Single-row latency includes PCA projection. The 100% row uses original features.

| Variance budget | Dimensions | ROC-AUC | PR-AUC | F1 | Fit (s) | Single (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 50% | 8 | 0.691104 | 0.357498 | 0.411735 | 0.510699 | 0.162338 |
| 70% | 17 | 0.722750 | 0.403215 | 0.443354 | 0.652944 | 0.232347 |
| 80% | 24 | 0.732561 | 0.415148 | 0.447052 | 0.697983 | 0.531276 |
| 90% | 36 | 0.736100 | 0.418450 | 0.449130 | 0.753938 | 0.190738 |
| 95% | 47 | 0.737212 | 0.419534 | 0.448923 | 1.001109 | 0.189350 |
| 99% | 65 | 0.737042 | 0.419355 | 0.447076 | 1.643518 | 0.173888 |
| 100% | 177 | 0.737674 | 0.419432 | 0.446378 | 6.994887 | 0.163163 |

The 95% budget retains 47 dimensions and changes average precision by +0.000102 versus full LR. Explained variance measures predictor variability, so budget choice also depends on held-out discrimination.

The controlled Top-K ranking uses absolute training LR coefficients scaled by the training-column standard deviation. All nine models receive the same nested subsets. Each cell lists ROC-AUC / PR-AUC / F1. The All column is also the matched group-ablation baseline.

| Model | 10 | 20 | 35 | 50 | All |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.732813 / 0.409196 / 0.446409 | 0.734770 / 0.412993 / 0.443131 | 0.738567 / 0.419975 / 0.451542 | 0.739914 / 0.421569 / 0.452508 | 0.740099 / 0.420960 / 0.450041 |
| PCA + LR | 0.732149 / 0.408026 / 0.445157 | 0.734019 / 0.411626 / 0.442873 | 0.738048 / 0.419227 / 0.448461 | 0.739551 / 0.420553 / 0.446186 | 0.738910 / 0.419524 / 0.449553 |
| Decision tree | 0.720765 / 0.385879 / 0.440131 | 0.717399 / 0.385980 / 0.437048 | 0.718655 / 0.386337 / 0.436514 | 0.709578 / 0.376869 / 0.431185 | 0.707445 / 0.375561 / 0.430382 |
| Random forest | 0.731992 / 0.408432 / 0.447719 | 0.736727 / 0.412534 / 0.447419 | 0.737352 / 0.415326 / 0.451381 | 0.737683 / 0.414463 / 0.450768 | 0.738329 / 0.415529 / 0.451503 |
| AdaBoost | 0.732986 / 0.407209 / 0.447663 | 0.733507 / 0.408850 / 0.442175 | 0.735585 / 0.414271 / 0.445017 | 0.737610 / 0.416236 / 0.452939 | 0.735068 / 0.414634 / 0.447561 |
| Gradient boosting | 0.734832 / 0.411176 / 0.448562 | 0.736246 / 0.412980 / 0.445081 | 0.738807 / 0.419924 / 0.450448 | 0.739327 / 0.420250 / 0.448267 | 0.739474 / 0.420992 / 0.448716 |
| XGBoost | 0.733160 / 0.408781 / 0.447413 | 0.735268 / 0.412160 / 0.447686 | 0.739011 / 0.420419 / 0.450643 | 0.741143 / 0.423711 / 0.450869 | 0.741303 / 0.422962 / 0.451942 |
| LightGBM | 0.731185 / 0.407023 / 0.443937 | 0.733493 / 0.410583 / 0.446739 | 0.738233 / 0.418913 / 0.448567 | 0.739843 / 0.419347 / 0.451286 | 0.741155 / 0.423670 / 0.450924 |
| CatBoost | 0.732783 / 0.408978 / 0.440269 | 0.734836 / 0.412062 / 0.445523 | 0.738751 / 0.419658 / 0.448656 | 0.741381 / 0.422796 / 0.454521 | 0.740258 / 0.419822 / 0.449731 |

- **Logistic regression** changed by +0.012373 average precision from 10 to 50 inputs. Moving from 50 to all inputs changed it by -0.000609.
- **PCA + LR** changed by +0.012527 average precision from 10 to 50 inputs. Moving from 50 to all inputs changed it by -0.001028.
- **Random forest** changed by +0.006032 average precision from 10 to 50 inputs. Moving from 50 to all inputs changed it by +0.001065.
- **CatBoost** changed by +0.013817 average precision from 10 to 50 inputs. Moving from 50 to all inputs changed it by -0.002974.

A linear ranking can down-rank features useful through interactions. The 50-column experiment measures selected processed columns. Course compliance is assessed separately on varying raw inputs.

## Efficiency and model choice

Full-split timings are wall-clock measurements on this machine. Single-row latency averages 200 warmed predictions. Batch latency is normalized to 1,000 loans. Prediction timings and serialized model sizes exclude shared raw-input preprocessing. LightGBM uses its native booster for array inference.

| Model | Fit (s) | Single (ms) | Batch (ms/1k) | Model (MB) |
| --- | --- | --- | --- | --- |
| Logistic regression | 6.994887 | 0.163163 | 0.381790 | 0.001122 |
| PCA + LR | 1.643518 | 0.173888 | 0.960900 | 0.033690 |
| Decision tree | 10.233947 | 0.044466 | 0.212660 | 0.005087 |
| Random forest | 33.852566 | 49.633383 | 78.173980 | 23.842146 |
| AdaBoost | 328.330481 | 11.666338 | 28.017960 | 0.026937 |
| Gradient boosting | 716.670025 | 0.217511 | 5.122410 | 0.110011 |
| XGBoost | 16.573120 | 0.536380 | 4.104260 | 0.217028 |
| LightGBM | 9.056259 | 0.153115 | 12.935270 | 0.629656 |
| CatBoost | 11.899762 | 0.878658 | 3.031210 | 0.229344 |
| Baseline (Majority / Prior) | 0.011569 | 0.014227 | 0.041890 | 0.000422 |

| Cost minimized | ROC-AUC frontier | PR-AUC frontier |
| --- | --- | --- |
| train_time_sec | Logistic regression, PCA + LR, LightGBM, CatBoost | Logistic regression, PCA + LR, LightGBM, CatBoost |
| single_inference_ms | Decision tree, LightGBM, CatBoost | Decision tree, XGBoost, LightGBM, CatBoost |
| model_size_mb | Logistic regression, Gradient boosting, XGBoost, CatBoost | Logistic regression, Gradient boosting, XGBoost, CatBoost |

**Production candidate: LightGBM.** Among models within 0.005 average precision of the leader, it has the lowest measured single-row latency. Its average precision is 0.426211, 0.001735 below CatBoost, with ROC-AUC 0.743588. It scored a single transformed loan in 0.1531 ms, trained in 9.06 s and used 0.630 MB. This choice favors low-latency ranking. A deployment using absolute default probabilities would also need calibration checked on its intended population.

The [analysis artifacts](../artifacts/analysis/) contain all eleven figures and their UI payloads.

## Hyperparameter Tuning & Generalization Analysis

Each script evaluates four or five prespecified configurations against the same 45,000 validation loans. Average precision selects the winner, with validation ROC-AUC breaking ties. Random forest, AdaBoost and gradient boosting search on a seed-42 stratified sample of 60,000 training loans. The other six search on all 210,000. XGBoost, LightGBM and CatBoost monitor validation PR performance with 25-round patience and a 500-round ceiling. The final full-training refit uses the selected round count. Search time and final fit time are measured separately.

The final estimator selects its F1 threshold on validation. Test predictions are computed only after selection. Baseline and tuned scores below refer to the same held-out borrowers. This is a retrospective comparison on the previously reported test cohort.

| Model | Selected parameters | Trials | Search (s) | Final fit (s) |
| --- | --- | --- | --- | --- |
| Logistic regression | `C=0.01`, `solver=saga` | 4 | 16.011809 | 6.994887 |
| PCA + LR | `pca__n_components=0.99`, `lr__C=1` | 5 | 6.105262 | 1.643518 |
| Decision tree | `max_depth=8`, `min_samples_leaf=100`, `ccp_alpha=0.0001` | 4 | 47.790291 | 10.233947 |
| Random forest | `max_depth=14`, `min_samples_leaf=30`, `max_features=sqrt`, `n_estimators=200` | 4 | 42.834164 | 33.852566 |
| AdaBoost | `n_estimators=200`, `learning_rate=1`, `estimator__max_depth=1` | 4 | 192.429403 | 328.330481 |
| Gradient boosting | `n_estimators=200`, `learning_rate=0.05`, `max_depth=3`, `subsample=0.8` | 4 | 477.719793 | 716.670025 |
| XGBoost | `max_depth=4`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.9`, `min_child_weight=20`, `reg_lambda=5`, `n_estimators=500` | 4 | 67.127031 | 16.573120 |
| LightGBM | `num_leaves=31`, `learning_rate=0.03`, `min_child_samples=100`, `subsample=0.8`, `colsample_bytree=0.9`, `n_estimators=391` | 4 | 29.422079 | 9.056259 |
| CatBoost | `depth=6`, `learning_rate=0.08`, `l2_leaf_reg=15`, `iterations=279` | 4 | 86.651089 | 11.899762 |

The final boosting round counts were XGBoost 500, LightGBM 391, CatBoost 279. A count of 500 means the validation-selected iteration reached the search ceiling.

| Model | Baseline AP | Tuned AP | Δ AP | Baseline ROC | Tuned ROC | Δ ROC | Baseline F1 | Tuned F1 | Δ F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.418432 | 0.419432 | 0.001000 | 0.737229 | 0.737674 | 0.000445 | 0.448638 | 0.446378 | -0.002260 |
| PCA + LR | 0.419534 | 0.419355 | -0.000179 | 0.737212 | 0.737042 | -0.000170 | 0.448923 | 0.447076 | -0.001847 |
| Decision tree | 0.390231 | 0.389380 | -0.000850 | 0.722992 | 0.724594 | 0.001602 | 0.444040 | 0.443653 | -0.000387 |
| Random forest | 0.414523 | 0.416877 | 0.002353 | 0.736249 | 0.737796 | 0.001547 | 0.448118 | 0.451771 | 0.003654 |
| AdaBoost | 0.408377 | 0.417245 | 0.008868 | 0.730120 | 0.736506 | 0.006386 | 0.443722 | 0.447273 | 0.003552 |
| Gradient boosting | 0.416739 | 0.423829 | 0.007090 | 0.737081 | 0.741058 | 0.003977 | 0.449404 | 0.450548 | 0.001145 |
| XGBoost | 0.423510 | 0.426747 | 0.003237 | 0.740888 | 0.743578 | 0.002690 | 0.452428 | 0.456176 | 0.003749 |
| LightGBM | 0.421426 | 0.426211 | 0.004784 | 0.740667 | 0.743588 | 0.002921 | 0.452575 | 0.454031 | 0.001456 |
| CatBoost | 0.424369 | 0.427946 | 0.003576 | 0.740656 | 0.743609 | 0.002953 | 0.453973 | 0.454685 | 0.000712 |

| Model | Train ROC | Val ROC | Test ROC | ROC gap | Train AP | Val AP | Test AP | AP gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.715545 | 0.746546 | 0.737674 | -0.022128 | 0.348957 | 0.430817 | 0.419432 | -0.070475 |
| PCA + LR | 0.713607 | 0.746432 | 0.737042 | -0.023435 | 0.345867 | 0.430315 | 0.419355 | -0.073488 |
| Decision tree | 0.701048 | 0.731561 | 0.724594 | -0.023547 | 0.322216 | 0.396245 | 0.389380 | -0.067165 |
| Random forest | 0.791639 | 0.745994 | 0.737796 | 0.053843 | 0.463699 | 0.427590 | 0.416877 | 0.046822 |
| AdaBoost | 0.714809 | 0.745250 | 0.736506 | -0.021697 | 0.348523 | 0.427589 | 0.417245 | -0.068722 |
| Gradient boosting | 0.721658 | 0.749113 | 0.741058 | -0.019399 | 0.357269 | 0.435496 | 0.423829 | -0.066560 |
| XGBoost | 0.737686 | 0.751365 | 0.743578 | -0.005893 | 0.377746 | 0.439586 | 0.426747 | -0.049002 |
| LightGBM | 0.755291 | 0.751972 | 0.743588 | 0.011703 | 0.396217 | 0.439682 | 0.426211 | -0.029994 |
| CatBoost | 0.742508 | 0.751830 | 0.743609 | -0.001100 | 0.382308 | 0.439727 | 0.427946 | -0.045637 |

Random forest has the largest train-minus-test ROC-AUC gap (+0.053843). The decision tree selected depth 8, a minimum of 100 loans per leaf and pruning alpha 0.0001. These settings constrain partition size and complexity. The selected configuration reached validation AP 0.396245; the depth-16 candidate reached 0.320931. Its observed ROC-AUC gap is -0.023547, with a test ROC-AUC change of +0.001602 from baseline.
Gaps can reflect overfitting, changing vintages and differing default prevalence. Training prevalence is 17.69%, compared with 19.91% on test, so even the no-skill AP baseline shifts. The gaps alone cannot isolate the effect of pruning or prove that regularization improved stability. Validation winners can lose ground on test. All signed changes, including decreases, are retained.
