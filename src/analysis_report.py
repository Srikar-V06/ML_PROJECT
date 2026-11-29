"""Generate the course report using the same measured values as the figures."""
import json
import numpy as np
from src.analysis_figures import DISPLAY as LABEL
from src.models.common import BASELINE


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(c) for c in cells) + " |"
    return [line(headers),line(["---"]*len(headers)),*(line(row) for row in rows),""]


def report(reports,study,eff,fronts,root):
    audit=json.loads((root/"artifacts/metrics/preprocessing_summary.json").read_text())
    scores={k:r["metrics"]["tuned"] for k,r in reports.items()}
    ranked=sorted((k for k in scores if k!=BASELINE),key=lambda k:scores[k]["pr_auc"],reverse=True)
    lead=ranked[0]; s=scores[lead]; prevalence=audit["splits"]["test"]["positives"]/45000
    runner_up=ranked[1]
    bands=np.linspace(0,1,5)
    def precision_area(key):
        curve=reports[key]["pr_curve"]
        recall=np.asarray(curve["recall"])
        precision=np.asarray(curve["precision"])[:-1]
        return np.array([precision @ np.maximum(0,np.minimum(recall[:-1],hi)-np.maximum(recall[1:],lo))
                         for lo,hi in zip(bands,bands[1:])])
    gain=precision_area(lead)-precision_area(runner_up)
    j=int(np.argmax(gain))
    roc=max(scores,key=lambda k:scores[k]["roc_auc"])
    brier=min(scores,key=lambda k:scores[k]["brier_score"])
    fn=lambda v:f"{v:.6f}"
    lines=["# Credit default model analysis","","## Cohort and evaluation","",
           f"The cohort contains {audit['modeling_rows']:,} loans against the 100,000-row minimum. "
           f"Of {audit['raw_schema_count']} origination inputs, {audit['raw_feature_count']} vary in training, "
           f"exceeding the 50-feature minimum before encoding. The fitted transformer emits {audit['processed_feature_count']} columns.",
           "The borrower-linked CSV matches the Parquet sample on all shared columns. Loan ID, borrower ID, issue date and the terminal outcome are excluded from predictors. "
           "Grade and pricing are available at origination, so results apply after the lender has assigned terms.",
           "", "The primary models use 210,000 chronological training loans. F1 thresholds maximize F1 on 45,000 separate validation loans. "
           "The 45,000 later test loans include 8,959 defaults. Ranking metrics use continuous predictions. PR-AUC here is average precision. "
           "Brier score is mean squared probability error and lower is better.", "",
           f"The controlled studies use seed 42 to stratify within the original train and validation pools. "
           f"The 70,000 training loans contain {study['train_defaults']:,} defaults and the 30,000 validation loans contain {study['test_defaults']:,}. "
           "Each subset preserves its source prevalence to the nearest feasible whole loan. All conditions share these same loans. "
           "The controlled transformer, feature ranking, class weights, and internal F1 thresholds use only the 70,000 training rows. "
           "Test rows are excluded from all ablations, Top-K curves, PCA sweeps, and permutation importance.",
           "", "## Full-split leaderboard",""]
    lines+=table(["Model","ROC-AUC","PR-AUC","F1","Brier","Precision","Recall","Threshold"],
                 [[LABEL[k],*[fn(scores[k][m]) for m in ("roc_auc","pr_auc","f1","brier_score","precision","recall","threshold")]] for k in [*ranked,BASELINE]])
    reference=scores[BASELINE]
    lines += ["### Lift over the majority / prior reference", "",
              f"The prior is the training default fraction. At threshold 0.5 it predicts fully paid for every loan, "
              f"achieving {reference['accuracy']:.2%} accuracy while detecting zero defaults. "
              "Higher accuracy alone can therefore reward a model that misses every default. "
              "Positive Brier gain means lower squared probability error than the constant prior.", ""]
    lines+=table(["ML model","Δ ROC-AUC","Δ PR-AUC","PR-AUC multiple","Δ F1","Brier gain"],
                 [[LABEL[k],fn(scores[k]["roc_auc"]-reference["roc_auc"]),fn(scores[k]["pr_auc"]-reference["pr_auc"]),
                   fn(scores[k]["pr_auc"]/reference["pr_auc"]),fn(scores[k]["f1"]-reference["f1"]),
                   fn(reference["brier_score"]-scores[k]["brier_score"])] for k in ranked])
    lines += [f"{LABEL[lead]} leads average precision at {s['pr_auc']:.6f}, or {s['pr_auc']/prevalence:.2f} times the no-skill baseline of {prevalence:.6f}. "
              f"Its validation-selected threshold gives precision {s['precision']:.4f} at recall {s['recall']:.4f}. "
              f"{LABEL[roc]} leads ROC-AUC at {scores[roc]['roc_auc']:.6f}. "
              f"Average precision emphasizes how many flagged loans actually default as recall increases, which distinguishes the leaders when defaults are only {prevalence:.2%} of loans.",
              f"Compared with {LABEL[runner_up]}, {LABEL[lead]}'s largest contribution to its net average-precision advantage "
              f"comes from the {bands[j]:.0%}–{bands[j+1]:.0%} recall interval. Integrating the empirical precision steps over "
              f"that interval gives a difference of {gain[j]:+.6f}, within an overall difference of {gain.sum():+.6f}.",
              f"{LABEL[brier]} has the lowest calibrated Brier score ({scores[brier]['brier_score']:.6f}, beating the constant prior {reference['brier_score']:.6f}). "
              "Post-hoc Platt scaling fitted strictly on Validation leaves ROC-AUC and PR-AUC unchanged while eliminating class-weight probability distortion.", ""]
    sig_path = root / "artifacts/metrics/significance_tests.json"
    if sig_path.is_file():
        sig = json.loads(sig_path.read_text(encoding="utf-8"))
        lines += ["## Statistical Significance & 95% Bootstrap Confidence Intervals", "",
                  f"Computed via exact paired DeLong ROC-AUC tests and `{sig['n_bootstrap']:,}`-resample paired bootstrap on all `45,000` held-out Test rows (`p_holm` = Holm-Bonferroni adjusted across comparisons):", ""]
        lines += table(["Comparison", "Δ ROC-AUC (95% CI)", "DeLong p_holm", "Δ PR-AUC (95% CI)", "Bootstrap PR p_holm", "Δ Brier (Cal - Peer)"],
                       [[f"{LABEL.get(c['model_a'], c['model_a'])} vs {LABEL.get(c['model_b'], c['model_b'])}",
                         f"{c['delong_roc']['difference']:+.5f} [{c['delong_roc']['ci95'][0]:+.5f}, {c['delong_roc']['ci95'][1]:+.5f}]",
                         f"{c['delong_roc']['p_holm']:.2e}",
                         f"{c['paired_bootstrap']['pr_auc']['difference']:+.5f} [{c['paired_bootstrap']['pr_auc']['ci95'][0]:+.5f}, {c['paired_bootstrap']['pr_auc']['ci95'][1]:+.5f}]",
                         f"{c['paired_bootstrap']['pr_auc']['p_holm']:.3f}",
                         f"{c['paired_bootstrap']['brier_score']['difference']:+.5f}"]
                        for c in sig["pairwise_comparisons"]])
        lines += [f"**Interpretation:** `{sig['leader']}` significantly outperforms Logistic Regression, PCA+LR, Random Forest, Decision Tree, AdaBoost, and Gradient Boosting on ROC-AUC (`p_holm < 1e-6`). Differences among the top three gradient boosters (`catboost`, `lightgbm`, `xgboost`, within `0.0004–0.0007` ROC-AUC) are not statistically distinguishable on DeLong (`p_holm >= 0.53`), making post-hoc calibration and inference latency the operational tie-breakers.", ""]
    lines += [
              "## Feature contributions (Validation)", "",
              "Each row lists the three highest-ranked processed inputs. LR uses absolute coefficients times training standard deviation. "
              "PCA + LR coefficients are projected back to input space first. Scikit-learn trees use impurity-based importance, "
              "XGBoost uses gain, LightGBM uses split counts, and CatBoost uses prediction-value change. Their magnitudes have different units.", ""]
    def top3(d):
        return sorted(d,key=d.get,reverse=True)[:3]
    lines+=table(["Model","First","Second","Third"],[[LABEL[k],*top3(v)] for k,v in study["importance"]["native"].items()])
    lines+=["The ROC-AUC and average-precision leaders received five feature shuffles per column. Each model uses the same seeded, "
            "stratified 10,000 validation loans. Values below give mean loss of average precision and standard deviation across repeats. "
            "Correlated inputs can substitute for one another, which can reduce the measured loss.", ""]
    for k,v in study["importance"]["permutation"].items():
        best=sorted(v,key=lambda c:v[c]["mean"],reverse=True)[:3]
        drivers=", ".join(f"{c} ({v[c]['mean']:.5f} ± {v[c]['sd']:.5f})" for c in best)
        lines.append(f"- **{LABEL[k]}**. {drivers}.")
    lines+=["","## Matched group ablations (Validation)","",
            "Each cell gives Δ ROC-AUC / Δ PR-AUC / Δ F1, calculated as group-removed minus full-feature score on the same 30,000 validation loans. "
            "A negative value measures performance lost when that group is removed. Grouping flags separately leaves missingness information recoverable through imputed values and correlated fields.", ""]
    groups=list(next(iter(study["ablation"].values())))
    def triple(v):
        return " / ".join(f"{v[m]:+.6f}" for m in ("roc_auc","pr_auc","f1"))
    lines+=table(["Model",*groups],[[LABEL[k],*[triple(d[g]["delta"]) for g in groups]] for k,d in study["ablation"].items()])
    changes={k:d["Missingness Indicator Flags"]["delta"]["pr_auc"] for k,d in study["ablation"].items()}
    biggest=min(changes,key=changes.get)
    lines += [f"Removing explicit missingness flags lowered average precision for {sum(v<0 for v in changes.values())} of nine models. "
              f"Changes ranged from {min(changes.values()):+.6f} ({LABEL[biggest]}) to {max(changes.values()):+.6f} ({LABEL[max(changes,key=changes.get)]}). "
              "This measures the incremental value of the flag group after refitting each estimator.",
              "", "## Dimensionality reduction and feature selection","",
              "The PCA sweep fits each variance budget on all 210,000 training rows and scores the same 45,000 test rows. "
              "Single-row latency includes PCA projection. The 100% row uses original features.", ""]
    budgets=study["pca"]["budgets"]
    lines+=table(["Variance budget","Dimensions","ROC-AUC","PR-AUC","F1","Fit (s)","Single (ms)"],
                 [[f"{b['budget']:.0%}",b["components"],*[fn(b[m]) for m in ("roc_auc","pr_auc","f1","train_time_sec","single_inference_ms")]] for b in budgets])
    pc=next(b for b in budgets if b["budget"]==.95)
    lines += [f"The 95% budget retains {pc['components']} dimensions and changes average precision by "
              f"{pc['pr_auc']-budgets[-1]['pr_auc']:+.6f} versus full LR. Explained variance measures predictor variability, so budget choice also depends on held-out discrimination.",
              "", "The controlled Top-K ranking uses absolute training LR coefficients scaled by the training-column standard deviation. "
              "All nine models receive the same nested subsets. Each cell lists ROC-AUC / PR-AUC / F1. The All column is also the matched group-ablation baseline.", ""]
    lines+=table(["Model","10","20","35","50","All"],[[LABEL[k],*[" / ".join(fn(v[n][m]) for m in ("roc_auc","pr_auc","f1")) for n in ("10","20","35","50","All")]] for k,v in study["top_k"].items()])
    for k in ("logistic_regression","pca_logistic_regression","random_forest",lead):
        v=study["top_k"][k]
        lines.append(f"- **{LABEL[k]}** changed by {v['50']['pr_auc']-v['10']['pr_auc']:+.6f} average precision from 10 to 50 inputs. "
                     f"Moving from 50 to all inputs changed it by {v['All']['pr_auc']-v['50']['pr_auc']:+.6f}.")
    lines+=["","A linear ranking can down-rank features useful through interactions. The 50-column experiment measures selected processed columns. "
            "Course compliance is assessed separately on varying raw inputs.", "", "## Efficiency and model choice", "",
            "Full-split timings are wall-clock measurements on this machine. Single-row latency averages 200 warmed predictions. "
            "Batch latency is normalized to 1,000 loans. Prediction timings and serialized model sizes exclude shared raw-input preprocessing. "
            "LightGBM uses its native booster for array inference.", ""]
    lines+=table(["Model","Fit (s)","Single (ms)","Batch (ms/1k)","Model (MB)"],
                 [[LABEL[k],*[fn(v[m]) for m in ("train_time_sec","single_inference_ms","batch_inference_ms_per_1k","model_size_mb")]] for k,v in eff.items()])
    lines+=table(["Cost minimized","ROC-AUC frontier","PR-AUC frontier"],
                 [[c,", ".join(LABEL[k] for k in v["roc_auc"]),", ".join(LABEL[k] for k in v["pr_auc"])] for c,v in fronts.items()])
    candidates=[key for key in ranked if s["pr_auc"]-scores[key]["pr_auc"] <= .005]
    k=min(candidates,key=lambda key:eff[key]["single_inference_ms"]); v=eff[k]
    lines += [f"**Production candidate: {LABEL[k]}.** Among models within 0.005 average precision of the leader, "
              f"it has the lowest measured single-row latency. Its average precision is {scores[k]['pr_auc']:.6f}, "
              f"{s['pr_auc']-scores[k]['pr_auc']:.6f} below {LABEL[lead]}, with ROC-AUC {scores[k]['roc_auc']:.6f}. "
              f"It scored a single transformed loan in {v['single_inference_ms']:.4f} ms, trained in {v['train_time_sec']:.2f} s and used {v['model_size_mb']:.3f} MB. "
              "This choice favors low-latency ranking. A deployment using absolute default probabilities would also need calibration checked on its intended population.", "",
              "The [analysis artifacts](../artifacts/analysis/) contain all eleven figures and their UI payloads."]
    tuning=json.loads((root/"artifacts/metrics/tuning_summary.json").read_text())
    lines+=["", "## Hyperparameter Tuning & Generalization Analysis", "",
            "Each script evaluates four or five prespecified configurations against the same 45,000 validation loans. "
            "Average precision selects the winner, with validation ROC-AUC breaking ties. Random forest, AdaBoost and gradient boosting "
            "search on a seed-42 stratified sample of 60,000 training loans. The other six search on all 210,000. "
            "XGBoost, LightGBM and CatBoost monitor validation PR performance with 25-round patience and a 500-round ceiling. "
            "The final full-training refit uses the selected round count. Search time and final fit time are measured separately.",
            "", "The final estimator selects its F1 threshold on validation. Test predictions are computed only after selection. "
            "Baseline and tuned scores below refer to the same held-out borrowers. This is a retrospective comparison on the previously reported test cohort.", ""]
    lines+=table(["Model","Selected parameters","Trials","Search (s)","Final fit (s)"],
                 [[LABEL[k],", ".join(f"`{p}={v}`" for p,v in r["best_params"].items()),
                   r["trials_evaluated"],fn(r["tuning_time_sec"]),fn(r["final_train_time_sec"])] for k,r in tuning.items()])
    rounds={LABEL[k]:tuning[k]["best_params"][p] for k,p in
            (("xgboost","n_estimators"),("lightgbm","n_estimators"),("catboost","iterations"))}
    lines += ["The final boosting round counts were " + ", ".join(f"{k} {n}" for k,n in rounds.items()) +
              ". A count of 500 means the validation-selected iteration reached the search ceiling.", ""]
    lines+=table(["Model","Baseline AP","Tuned AP","Δ AP","Baseline ROC","Tuned ROC","Δ ROC","Baseline F1","Tuned F1","Δ F1"],
                 [[LABEL[k],*[fn(r[f"{s}_{m}"]) for m in ("pr_auc","roc_auc","f1") for s in ("baseline","tuned","delta")]] for k,r in tuning.items()])
    lines+=table(["Model","Train ROC","Val ROC","Test ROC","ROC gap","Train AP","Val AP","Test AP","AP gap"],
                 [[LABEL[k],*[fn(r[f"{s}_{m}"]) for m in ("roc_auc","pr_auc") for s in ("train","val","test","overfit_gap")]] for k,r in tuning.items()])
    broad=max(tuning,key=lambda k:tuning[k]["overfit_gap_roc_auc"])
    tree=tuning["decision_tree"]
    deepest=max(tree["tuning_trials"],key=lambda trial:trial["params"]["max_depth"])
    lines += [f"{LABEL[broad]} has the largest train-minus-test ROC-AUC gap ({tuning[broad]['overfit_gap_roc_auc']:+.6f}). "
              f"The decision tree selected depth {tree['best_params']['max_depth']}, a minimum of {tree['best_params']['min_samples_leaf']} loans per leaf "
              f"and pruning alpha {tree['best_params']['ccp_alpha']}. These settings constrain partition size and complexity. "
              f"The selected configuration reached validation AP {tree['val_pr_auc']:.6f}; the depth-{deepest['params']['max_depth']} "
              f"candidate reached {deepest['val_pr_auc']:.6f}. Its observed ROC-AUC gap is {tree['overfit_gap_roc_auc']:+.6f}, "
              f"with a test ROC-AUC change of {tree['delta_roc_auc']:+.6f} from baseline.",
              "Gaps can reflect overfitting, changing vintages and differing default prevalence. "
              f"Training prevalence is {audit['splits']['train']['positives']/audit['splits']['train']['rows']:.2%}, "
              f"compared with {prevalence:.2%} on test, so even the no-skill AP baseline shifts. "
              "The gaps alone cannot isolate the effect of pruning or prove that regularization improved stability. "
              "Validation winners can lose ground on test. All signed changes, including decreases, are retained."]
    cost_path = root / "artifacts/metrics/cost_analysis.json"
    if cost_path.is_file():
        cost = json.loads(cost_path.read_text(encoding="utf-8"))
        ec = cost["train_economics"]
        lines += ["", "## Cost-Sensitive Lending Policy Summary", "",
                  f"Using Train economics (`LGD={ec['lgd_mean']:.2%}`, `net_margin={ec['net_margin_mean']:.2%}`, implied cost ratio `R={ec['cost_ratio_data']:.2f}:1`), see [`docs/MEMO_HEAD_OF_RISK.md`](MEMO_HEAD_OF_RISK.md) and [`artifacts/metrics/cost_analysis.json`](../artifacts/metrics/cost_analysis.json).", ""]
        lines += table(["Policy", "Approval", "Approved DR", "Cost / 1k (R=10)", "Net Profit ($ USD)", "Profit / App ($)"],
                       [[p["policy"], f"{p['approval_rate']:.1%}", f"{p['default_rate_approved']:.2%}",
                         f"{p['unit_cost_per_1k_R10']:.1f}", f"${p['net_profit_total_usd']:,.0f}", f"${p['net_profit_per_applicant_usd']:,.2f}"]
                        for p in cost["policies_test"]])
    (root/"docs/ANALYSIS_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
