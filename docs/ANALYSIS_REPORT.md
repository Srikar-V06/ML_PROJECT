# Credit default model analysis

## Cohort and evaluation

The cohort contains 300,000 loans against the 100,000-row minimum. Of 99 origination inputs, 69 vary in training, exceeding the 50-feature minimum before encoding. The fitted transformer emits 177 columns.
The borrower-linked CSV matches the Parquet sample on all shared columns. Loan ID, borrower ID, issue date and the terminal outcome are excluded from predictors. Grade and pricing are available at origination, so results apply after the lender has assigned terms.

The primary models use 210,000 chronological training loans. F1 thresholds maximize F1 on 45,000 separate validation loans. The 45,000 later test loans include 8,959 defaults. Ranking metrics use continuous predictions. PR-AUC here is average precision. Brier score is mean squared probability error and lower is better.

The controlled studies use seed 42 to stratify within the original train and test pools. The 70,000 training loans contain 12,382 defaults and the 30,000 test loans contain 5,973. Each subset preserves its source prevalence to the nearest feasible whole loan. All conditions share these same loans. The controlled transformer, feature ranking and class weights use the 70,000 training rows. The separate original validation set supplies thresholds for each refit and is outside the 100,000 benchmark rows.

## Full-split leaderboard

| Model | ROC-AUC | PR-AUC | F1 | Brier | Precision | Recall | Threshold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CatBoost | 0.740656 | 0.424369 | 0.453973 | 0.200158 | 0.378407 | 0.567251 | 0.540022 |
| XGBoost | 0.740888 | 0.423510 | 0.452428 | 0.198949 | 0.383416 | 0.551736 | 0.548313 |
| LightGBM | 0.740667 | 0.421426 | 0.452575 | 0.200022 | 0.381708 | 0.555754 | 0.550549 |
| PCA + LR | 0.737212 | 0.419534 | 0.448923 | 0.201240 | 0.367437 | 0.576850 | 0.536419 |
| Logistic regression | 0.737229 | 0.418432 | 0.448638 | 0.205253 | 0.373085 | 0.562563 | 0.555651 |
| Gradient boosting | 0.737081 | 0.416739 | 0.449404 | 0.198866 | 0.371003 | 0.569818 | 0.522494 |
| Random forest | 0.736249 | 0.414523 | 0.448118 | 0.193173 | 0.380626 | 0.544704 | 0.518433 |
| AdaBoost | 0.730120 | 0.408377 | 0.443722 | 0.201777 | 0.376301 | 0.540574 | 0.526566 |
| Decision tree | 0.722992 | 0.390231 | 0.444040 | 0.206767 | 0.352563 | 0.599620 | 0.513057 |

CatBoost leads average precision at 0.424369, or 2.13 times the no-skill baseline of 0.199089. Its validation-selected threshold gives precision 0.3784 at recall 0.5673. XGBoost leads ROC-AUC at 0.740888. Average precision emphasizes how many flagged loans actually default as recall increases, which distinguishes the leaders when defaults are only 19.91% of loans.
Compared with XGBoost, CatBoost's largest contribution to its net average-precision advantage comes from the 0%–25% recall interval. Integrating the empirical precision steps over that interval gives a difference of +0.001130, within an overall difference of +0.000860.
Random forest has the lowest Brier score (0.193173). Class weighting affects the probability scale. The reliability plot compares observed defaults with mean predictions in each occupied bin. The leaderboard describes this held-out vintage and provides no uncertainty interval for small gaps.

## Feature contributions

Each row lists the three highest-ranked processed inputs. LR uses absolute coefficients times training standard deviation. PCA + LR coefficients are projected back to input space first. Scikit-learn trees use impurity-based importance, XGBoost uses gain, LightGBM uses split counts, and CatBoost uses prediction-value change. Their magnitudes have different units.

| Model | First | Second | Third |
| --- | --- | --- | --- |
| Logistic regression | term | num_rev_tl_bal_gt_0 | tot_cur_bal |
| PCA + LR | term | int_rate | acc_open_past_24mths |
| Decision tree | int_rate | sub_grade_frequency | term |
| Random forest | int_rate | term | sub_grade_frequency |
| AdaBoost | int_rate | term | acc_open_past_24mths |
| Gradient boosting | int_rate | sub_grade_frequency | term |
| XGBoost | int_rate | grade_A | sub_grade_frequency |
| LightGBM | annual_inc | acc_open_past_24mths | dti |
| CatBoost | int_rate | term | sub_grade_frequency |

The ROC-AUC and average-precision leaders also received five independent feature shuffles per column on the same seeded, stratified 10,000 test loans. Values below give mean loss of average precision and standard deviation across repeats. Correlated inputs can substitute for one another, which can reduce the measured loss.

- **CatBoost**. int_rate (0.09206 ± 0.00440), term (0.05680 ± 0.00520), sub_grade_frequency (0.01554 ± 0.00440).
- **XGBoost**. int_rate (0.07524 ± 0.00275), term (0.04938 ± 0.00412), sub_grade_frequency (0.01586 ± 0.00381).

## Matched group ablations

Each cell gives Δ ROC-AUC / Δ PR-AUC / Δ F1, calculated as group-removed minus full-feature score on the same 30,000 test loans. A negative value measures performance lost when that group is removed. Grouping flags separately leaves missingness information recoverable through imputed values and correlated fields.

| Model | Loan Terms | Borrower Profile & Purpose | Borrower Financials & DTI | Credit History & Bureau | Missingness Indicator Flags |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | -0.072619 / -0.101802 / -0.057634 | -0.000879 / -0.001532 / +0.000640 | -0.002182 / -0.005326 / -0.000194 | -0.009831 / -0.018746 / -0.009483 | +0.000692 / +0.001984 / +0.001139 |
| PCA + LR | -0.073816 / -0.100910 / -0.058699 | -0.001997 / -0.001968 / -0.002314 | -0.001952 / -0.005571 / +0.000655 | -0.008669 / -0.017481 / -0.003595 | -0.000332 / +0.000382 / +0.000379 |
| Decision tree | -0.079537 / -0.096640 / -0.060901 | -0.000785 / -0.000711 / -0.004133 | +0.000104 / +0.000101 / -0.003701 | +0.003399 / -0.001626 / +0.006067 | -0.000305 / -0.000893 / -0.001594 |
| Random forest | -0.076687 / -0.101570 / -0.061662 | -0.002352 / -0.000195 / -0.008018 | -0.001269 / -0.001635 / -0.000187 | -0.004492 / -0.009290 / -0.005854 | -0.000001 / +0.001527 / +0.000396 |
| AdaBoost | -0.075811 / -0.100595 / -0.062436 | +0.000141 / -0.003171 / -0.002389 | +0.000821 / -0.001831 / +0.000837 | -0.005550 / -0.014766 / -0.007897 | +0.000000 / +0.000000 / +0.000000 |
| Gradient boosting | -0.075187 / -0.101759 / -0.061588 | -0.000344 / -0.001728 / -0.000364 | +0.000214 / -0.002265 / +0.001269 | -0.005575 / -0.012407 / -0.003811 | -0.000396 / +0.000810 / -0.001473 |
| XGBoost | -0.074133 / -0.098099 / -0.057843 | -0.002281 / -0.003818 / -0.000203 | -0.001860 / -0.004122 / -0.001150 | -0.007080 / -0.014678 / -0.003435 | +0.000638 / +0.000514 / +0.001029 |
| LightGBM | -0.073123 / -0.098545 / -0.057432 | -0.000847 / -0.003409 / +0.000213 | -0.001383 / -0.004965 / -0.002176 | -0.007299 / -0.012744 / -0.003247 | +0.000383 / -0.001464 / +0.000574 |
| CatBoost | -0.074663 / -0.102497 / -0.063999 | +0.000563 / +0.000960 / -0.000054 | -0.000863 / -0.002336 / -0.005332 | -0.007008 / -0.014238 / -0.005373 | +0.000954 / +0.000878 / -0.001371 |

Removing explicit missingness flags lowered average precision for 2 of nine models. Changes ranged from -0.001464 (LightGBM) to +0.001984 (Logistic regression). This measures the incremental value of the flag group after refitting each estimator.

## Dimensionality reduction and feature selection

The PCA sweep fits each variance budget on all 210,000 training rows and scores the same 45,000 test rows. Single-row latency includes PCA projection. The 100% row uses original features.

| Variance budget | Dimensions | ROC-AUC | PR-AUC | F1 | Fit (s) | Single (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 50% | 8 | 0.691104 | 0.357498 | 0.411735 | 0.812387 | 0.655298 |
| 70% | 17 | 0.722750 | 0.403215 | 0.443354 | 1.154988 | 0.996934 |
| 80% | 24 | 0.732561 | 0.415148 | 0.447052 | 1.395970 | 0.939711 |
| 90% | 36 | 0.736100 | 0.418450 | 0.449130 | 1.867617 | 1.135646 |
| 95% | 47 | 0.737212 | 0.419534 | 0.448923 | 0.917499 | 0.207783 |
| 99% | 65 | 0.737042 | 0.419355 | 0.447076 | 3.055139 | 0.782587 |
| 100% | 177 | 0.737229 | 0.418432 | 0.448638 | 12.200793 | 0.090222 |

The 95% budget retains 47 dimensions and changes average precision by +0.001103 versus full LR. Explained variance measures predictor variability, so budget choice also depends on held-out discrimination.

The controlled Top-K ranking uses absolute training LR coefficients scaled by the training-column standard deviation. All nine models receive the same nested subsets. Each cell lists ROC-AUC / PR-AUC / F1. The All column is also the matched group-ablation baseline.

| Model | 10 | 20 | 35 | 50 | All |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.718583 / 0.390675 / 0.428866 | 0.726477 / 0.405324 / 0.434881 | 0.737491 / 0.419159 / 0.447210 | 0.738993 / 0.419975 / 0.443447 | 0.739485 / 0.420003 / 0.449618 |
| PCA + LR | 0.706320 / 0.377457 / 0.425273 | 0.712302 / 0.387933 / 0.428011 | 0.734468 / 0.413628 / 0.446678 | 0.738497 / 0.418736 / 0.448815 | 0.738772 / 0.419715 / 0.448229 |
| Decision tree | 0.699534 / 0.356883 / 0.413403 | 0.701274 / 0.359741 / 0.421096 | 0.718596 / 0.387343 / 0.436648 | 0.716912 / 0.383534 / 0.433324 | 0.708192 / 0.379122 / 0.429256 |
| Random forest | 0.717344 / 0.387861 / 0.427838 | 0.723411 / 0.398572 / 0.433925 | 0.736645 / 0.414492 / 0.448737 | 0.736567 / 0.413892 / 0.449537 | 0.736758 / 0.411663 / 0.449412 |
| AdaBoost | 0.716500 / 0.384584 / 0.429021 | 0.721961 / 0.396889 / 0.430103 | 0.730969 / 0.406312 / 0.441911 | 0.731744 / 0.406768 / 0.444560 | 0.730105 / 0.407451 / 0.444136 |
| Gradient boosting | 0.720217 / 0.389877 / 0.430211 | 0.724106 / 0.399187 / 0.436342 | 0.736976 / 0.417608 / 0.448005 | 0.737411 / 0.417847 / 0.448700 | 0.736975 / 0.416978 / 0.448028 |
| XGBoost | 0.720719 / 0.391420 / 0.430166 | 0.725756 / 0.399721 / 0.433276 | 0.738319 / 0.417633 / 0.451085 | 0.739270 / 0.419282 / 0.451595 | 0.739457 / 0.419939 / 0.447984 |
| LightGBM | 0.720016 / 0.388562 / 0.429099 | 0.727267 / 0.399444 / 0.435243 | 0.737918 / 0.417413 / 0.449473 | 0.738811 / 0.418381 / 0.449072 | 0.739261 / 0.418637 / 0.449166 |
| CatBoost | 0.721773 / 0.392465 / 0.431684 | 0.726576 / 0.402939 / 0.436925 | 0.740121 / 0.420090 / 0.451450 | 0.740302 / 0.421808 / 0.451306 | 0.740432 / 0.421072 / 0.453498 |

- **Logistic regression** changed by +0.029300 average precision from 10 to 50 inputs. Moving from 50 to all inputs changed it by +0.000028.
- **PCA + LR** changed by +0.041279 average precision from 10 to 50 inputs. Moving from 50 to all inputs changed it by +0.000979.
- **Random forest** changed by +0.026032 average precision from 10 to 50 inputs. Moving from 50 to all inputs changed it by -0.002230.
- **CatBoost** changed by +0.029343 average precision from 10 to 50 inputs. Moving from 50 to all inputs changed it by -0.000736.

A linear ranking can down-rank features useful through interactions. The 50-column experiment measures selected processed columns. Course compliance is assessed separately on varying raw inputs.

## Efficiency and model choice

Full-split timings are wall-clock measurements on this machine. Single-row latency averages 200 warmed predictions. Batch latency is normalized to 1,000 loans. Prediction timings and serialized model sizes exclude shared raw-input preprocessing. LightGBM uses its native booster for array inference.

| Model | Fit (s) | Single (ms) | Batch (ms/1k) | Model (MB) |
| --- | --- | --- | --- | --- |
| Logistic regression | 12.200793 | 0.090222 | 0.837270 | 0.001597 |
| PCA + LR | 0.917499 | 0.207783 | 1.201780 | 0.024896 |
| Decision tree | 8.591705 | 0.063773 | 0.222570 | 0.011465 |
| Random forest | 18.782090 | 20.685904 | 32.517060 | 6.116098 |
| AdaBoost | 109.194432 | 4.791882 | 16.701810 | 0.007714 |
| Gradient boosting | 186.178896 | 0.161934 | 1.707980 | 0.038213 |
| XGBoost | 4.294776 | 0.494336 | 1.909570 | 0.043752 |
| LightGBM | 4.161844 | 0.054074 | 3.480530 | 0.106313 |
| CatBoost | 5.865966 | 0.805969 | 2.577880 | 0.051260 |

| Cost minimized | ROC-AUC frontier | PR-AUC frontier |
| --- | --- | --- |
| train_time_sec | PCA + LR, XGBoost, LightGBM | PCA + LR, XGBoost, LightGBM, CatBoost |
| single_inference_ms | XGBoost, LightGBM | XGBoost, LightGBM, CatBoost |
| model_size_mb | Logistic regression, XGBoost | Logistic regression, PCA + LR, XGBoost, CatBoost |

**Production candidate: LightGBM.** Its average precision is 0.421426, 0.002943 below CatBoost, with ROC-AUC 0.740667. It scored a single transformed loan in 0.0541 ms, trained in 4.16 s and used 0.106 MB. CatBoost took 14.9 times as long per single prediction. This choice favors low-latency ranking. A deployment using absolute default probabilities would also need calibration checked on its intended population.

The [analysis artifacts](../artifacts/analysis/) contain all nine figures and the full-precision UI payloads.
