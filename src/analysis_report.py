"""Generate the course report using the same measured values as the figures."""
import json
import numpy as np
from analysis_figures import LABEL


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(c) for c in cells) + " |"
    return [line(headers),line(["---"]*len(headers)),*(line(row) for row in rows),""]


def report(reports,study,eff,fronts,root):
    audit=json.loads((root/"artifacts/metrics/preprocessing_summary.json").read_text())
    scores={k:r["metrics"]["tuned"] for k,r in reports.items()}
    ranked=sorted(scores,key=lambda k:scores[k]["pr_auc"],reverse=True)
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
           f"The controlled studies use seed 42 to stratify within the original train and test pools. "
           f"The 70,000 training loans contain {study['train_defaults']:,} defaults and the 30,000 test loans contain {study['test_defaults']:,}. "
           "Each subset preserves its source prevalence to the nearest feasible whole loan. All conditions share these same loans. "
           "The controlled transformer, feature ranking and class weights use the 70,000 training rows. "
           "The separate original validation set supplies thresholds for each refit and is outside the 100,000 benchmark rows.",
           "", "## Full-split leaderboard",""]
    lines+=table(["Model","ROC-AUC","PR-AUC","F1","Brier","Precision","Recall","Threshold"],
                 [[LABEL[k],*[fn(scores[k][m]) for m in ("roc_auc","pr_auc","f1","brier_score","precision","recall","threshold")]] for k in ranked])
    lines += [f"{LABEL[lead]} leads average precision at {s['pr_auc']:.6f}, or {s['pr_auc']/prevalence:.2f} times the no-skill baseline of {prevalence:.6f}. "
              f"Its validation-selected threshold gives precision {s['precision']:.4f} at recall {s['recall']:.4f}. "
              f"{LABEL[roc]} leads ROC-AUC at {scores[roc]['roc_auc']:.6f}. "
              f"Average precision emphasizes how many flagged loans actually default as recall increases, which distinguishes the leaders when defaults are only {prevalence:.2%} of loans.",
              f"Compared with {LABEL[runner_up]}, {LABEL[lead]}'s largest contribution to its net average-precision advantage "
              f"comes from the {bands[j]:.0%}–{bands[j+1]:.0%} recall interval. Integrating the empirical precision steps over "
              f"that interval gives a difference of {gain[j]:+.6f}, within an overall difference of {gain.sum():+.6f}.",
              f"{LABEL[brier]} has the lowest Brier score ({scores[brier]['brier_score']:.6f}). "
              "Class weighting affects the probability scale. The reliability plot compares observed defaults with mean predictions in each occupied bin. "
              "The leaderboard describes this held-out vintage and provides no uncertainty interval for small gaps.", "",
              "## Feature contributions","",
              "Each row lists the three highest-ranked processed inputs. LR uses absolute coefficients times training standard deviation. "
              "PCA + LR coefficients are projected back to input space first. Scikit-learn trees use impurity-based importance, "
              "XGBoost uses gain, LightGBM uses split counts, and CatBoost uses prediction-value change. Their magnitudes have different units.", ""]
    def top3(d):
        return sorted(d,key=d.get,reverse=True)[:3]
    lines+=table(["Model","First","Second","Third"],[[LABEL[k],*top3(v)] for k,v in study["importance"]["native"].items()])
    lines+=["The ROC-AUC and average-precision leaders also received five independent feature shuffles per column on the same seeded, "
            "stratified 10,000 test loans. Values below give mean loss of average precision and standard deviation across repeats. "
            "Correlated inputs can substitute for one another, which can reduce the measured loss.", ""]
    for k,v in study["importance"]["permutation"].items():
        best=sorted(v,key=lambda c:v[c]["mean"],reverse=True)[:3]
        drivers=", ".join(f"{c} ({v[c]['mean']:.5f} ± {v[c]['sd']:.5f})" for c in best)
        lines.append(f"- **{LABEL[k]}**. {drivers}.")
    lines+=["","## Matched group ablations","",
            "Each cell gives Δ ROC-AUC / Δ PR-AUC / Δ F1, calculated as group-removed minus full-feature score on the same 30,000 test loans. "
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
    k="lightgbm"; v=eff[k]
    lines += [f"**Production candidate: LightGBM.** Its average precision is {scores[k]['pr_auc']:.6f}, "
              f"{s['pr_auc']-scores[k]['pr_auc']:.6f} below {LABEL[lead]}, with ROC-AUC {scores[k]['roc_auc']:.6f}. "
              f"It scored a single transformed loan in {v['single_inference_ms']:.4f} ms, trained in {v['train_time_sec']:.2f} s and used {v['model_size_mb']:.3f} MB. "
              f"{LABEL[lead]} took {eff[lead]['single_inference_ms']/v['single_inference_ms']:.1f} times as long per single prediction. "
              "This choice favors low-latency ranking. A deployment using absolute default probabilities would also need calibration checked on its intended population.", "",
              "The [analysis artifacts](../artifacts/analysis/) contain all nine figures and the full-precision UI payloads."]
    (root/"docs/ANALYSIS_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
