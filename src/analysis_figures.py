"""Figures and compact UI payloads from measured results."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

LABEL = dict(logistic_regression="Logistic regression", pca_logistic_regression="PCA + LR",
             decision_tree="Decision tree", random_forest="Random forest", adaboost="AdaBoost",
             gradient_boosting="Gradient boosting", xgboost="XGBoost", lightgbm="LightGBM", catboost="CatBoost")
from src.models.common import BASELINE, BASELINE_NAME
DISPLAY = {**LABEL, BASELINE: BASELINE_NAME}
SHORT = ["LR","PCA + LR","DT","RF","Ada","GB","XGB","LGBM","Cat"]
COLORS = dict(zip(LABEL, ["#355a88","#925b91","#ba6024","#138675","#845b3e","#6c7831","#336cac","#a04765","#202c3a"]))
COLORS[BASELINE] = "#62696e"
STYLES = ["-","--","-.",":","--","-.",":","--","-"]
GROUP_LABEL = {"Loan Terms":"Loan terms","Borrower Financials & DTI":"Financials\n& DTI",
               "Credit History & Bureau":"Bureau","Borrower Profile & Purpose":"Profile\n& purpose",
               "Missingness Indicator Flags":"Missingness"}


def publish(fig,out,name,title):
    fig.suptitle(title,fontsize=16,fontweight="semibold")
    fig.savefig(out/f"{name}.png", dpi=180, bbox_inches="tight",facecolor="white")
    plt.close(fig)


def thin_curve(curve,kind):
    axis = "fpr" if kind=="roc" else "precision"
    indices = np.unique(np.linspace(0,len(curve[axis])-1,min(200,len(curve[axis])),dtype=int))
    return {field:[values[i] for i in indices if i<len(values)] for field,values in curve.items()}


def write_payload(out,name,obj):
    (out/name).write_text(json.dumps(obj,allow_nan=False,indent=1)+"\n",encoding="utf-8")


def predictions(reports, y, out, preds_dir=None):
    payload = dict(test_rows=len(y), positives=int(y.sum()), default_rate=float(y.mean()), models={})
    edges = np.linspace(0, 1, 51)
    preds_root = preds_dir or (out.parents[1] / "data/processed/preds")
    for key, r in reports.items():
        cal_file = preds_root / f"{key}_test_cal.npy"
        prob = np.load(cal_file) if cal_file.is_file() else np.asarray(r["y_prob"])
        assert len(prob) == len(y)
        density = {name:np.histogram(prob[y==k],bins=edges,density=True)[0].tolist()
                   for k,name in enumerate(("non_default","default"))}
        cm = np.array(r["confusion_matrix"]["tuned"])
        payload["models"][key] = dict(is_baseline=r["is_baseline"],metrics=r["metrics"],roc=thin_curve(r["roc_curve"],"roc"),
                                      pr=thin_curve(r["pr_curve"],"pr"),calibration=r["calibration_curve"],
                                      density=density,confusion_counts=cm.tolist(),
                                      confusion_row_fractions=(cm/cm.sum(1,keepdims=True)).tolist())
    payload["density_bin_edges"] = edges.tolist()
    write_payload(out,"prediction_visuals.json",payload)
    for kind,x,yname,metric,filename in [
            ("roc","fpr","tpr","roc_auc","01_roc_curves_all_models"),
            ("pr","recall","precision","pr_auc","02_pr_curves_all_models")]:
        fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
        for i,(key,r) in enumerate(reports.items()):
            if key == BASELINE:
                score=r["metrics"]["tuned"][metric]
                ax.plot([0,1], [score,score] if kind=="pr" else [0,1],"--",color=COLORS[key],
                        label=f"{BASELINE_NAME}   {score:.6f}")
                continue
            curve=r[kind+"_curve"]
            ax.plot(curve[x],curve[yname],STYLES[i],color=COLORS[key],lw=1.25,
                    label=f"{LABEL[key]}   {r['metrics']['tuned'][metric]:.6f}",alpha=.9)
        if kind=="pr":
            ax.set(xlabel="Recall",ylabel="Precision")
        else:
            ax.set(xlabel="False positive rate",ylabel="True positive rate")
        ax.set(xlim=(0,1),ylim=(0,1)); ax.legend(loc="center left",bbox_to_anchor=(1,.5),frameon=False)
        publish(fig,out,filename,"Receiver operating characteristic" if kind=="roc" else "Precision–recall on the held-out loans")
    fig,axes=plt.subplots(5,2,figsize=(10,13),layout="constrained")
    for ax,(k,m) in zip(axes.flat,payload["models"].items()):
        pct=np.array(m["confusion_row_fractions"])
        ax.imshow(pct,vmin=0,vmax=1,cmap="Blues",aspect="auto")
        for (i,j),v in np.ndenumerate(pct):
            ax.text(j,i,f"{m['confusion_counts'][i][j]:,}\n{v:.1%}",ha="center",va="center",
                    color="white" if v>.6 else "#142332")
        ax.set(xticks=[0,1],yticks=[0,1],title=DISPLAY[k],xlabel="Predicted class",ylabel="Actual class")
    publish(fig,out,"03_confusion_matrices_grid","Held-out classifications · majority reference fixed at 0.5")
    fig=plt.figure(figsize=(15,8),layout="constrained")
    grid=fig.add_gridspec(4,5)
    cal=fig.add_subplot(grid[:,3:])
    for i,(k,m) in enumerate(payload["models"].items()):
        ax=fig.add_subplot(grid[i//3,i%3])
        for c,color in (("non_default","#2a7285"),("default","#c25d2d")):
            ax.stairs(m["density"][c],edges,color=color,label=c.replace("_"," "),lw=1.3)
        ax.set(title=DISPLAY[k],xlim=(0,1),xlabel="Predicted probability" if i>=6 else "",
               ylabel="Density" if i%3==0 else "")
        if i==0: ax.legend(fontsize=7,frameon=False)
        c=m["calibration"]
        cal.plot(c["prob_pred"],c["prob_true"],"D" if k==BASELINE else STYLES[i],color=COLORS[k],label="Prior" if k==BASELINE else SHORT[i],lw=1.5)
    cal.plot([0,1],[0,1],color=".5",ls=":",label="Ideal")
    cal.set(xlabel="Mean predicted probability",ylabel="Observed default fraction",title="Calibration by probability bin",
            xlim=(0,1),ylim=(0,1),aspect="equal")
    cal.legend(fontsize=8,ncol=2,frameon=False)
    publish(fig,out,"04_probability_distributions_and_calibration","Probability distributions and calibration")


def feature_figures(study,out):
    imp=study["importance"]
    fig,axes=plt.subplots(4,3,figsize=(15,13),layout="constrained")
    for ax,(key,values) in zip(axes.flat,imp["native"].items()):
        ranked=sorted(values,key=values.get,reverse=True)[:5][::-1]
        ax.barh(ranked,[values[c] for c in ranked],color=COLORS[key])
        ax.set_title(LABEL[key]); ax.tick_params(axis="y",labelsize=8)
    for ax,(key,values) in zip(axes[-1],imp["permutation"].items()):
        ranked=sorted(values,key=lambda c:values[c]["mean"],reverse=True)[:5][::-1]
        ax.barh(ranked,[values[c]["mean"] for c in ranked],xerr=[values[c]["sd"] for c in ranked],
                color=COLORS[key],capsize=2)
        ax.set(title=LABEL[key]+" · permutation",xlabel="Decrease in average precision")
        ax.tick_params(axis="y",labelsize=8)
    for ax in axes[-1,len(imp["permutation"]):]: ax.axis("off")
    publish(fig,out,"05_feature_importance","Five leading processed features by model and importance method")
    groups=list(next(iter(study["ablation"].values())))
    fig,axes=plt.subplots(1,3,figsize=(16,6),layout="constrained",sharey=True)
    for ax,metric in zip(axes,("roc_auc","pr_auc","f1")):
        values=np.array([[study["ablation"][k][g]["delta"][metric] for g in groups] for k in LABEL])
        limit=max(abs(values).max(),1e-6)
        ax.imshow(values,cmap="RdBu",vmin=-limit,vmax=limit,aspect="auto")
        for (i,j),v in np.ndenumerate(values):
            ax.text(j,i,f"{v:+.3f}",ha="center",va="center",fontsize=8,color="white" if abs(v)>.65*limit else "black")
        ax.set(xticks=range(len(groups)),xticklabels=[GROUP_LABEL[g] for g in groups],
               yticks=range(9),yticklabels=list(LABEL.values()),title="Δ "+metric.replace("_","-").upper())
        ax.tick_params(axis="x",labelsize=8)
    publish(fig,out,"06_feature_group_ablation","Change from the matched baseline after removing each group")
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout="constrained")
    pca=study["pca"]; budgets=pca["budgets"]; cov=pca["cumulative_variance"]
    axes[0,0].plot(range(1,len(cov)+1),cov,color="#25717d")
    axes[0,0].scatter([b["components"] for b in budgets[:-1]],[cov[b["components"]-1] for b in budgets[:-1]],s=18)
    axes[0,0].set(xlabel="Principal components",ylabel="Cumulative explained variance",title="Full training split")
    ax=axes[0,1]; positions=np.arange(len(budgets))
    for m,label in (("roc_auc","ROC-AUC"),("pr_auc","Average precision")):
        ax.plot(positions,[b[m] for b in budgets],marker="o",label=label)
    ax.set(xticks=positions,xticklabels=[f"{100*b['budget']:.0f}" if b['budget']<1 else "Full LR" for b in budgets],xlabel="Variance retained (%)",title="Validation linear models")
    ax.legend(frameon=False)
    for ax,metric in zip(axes[1],("roc_auc","pr_auc")):
        for i,(k,values) in enumerate(study["top_k"].items()):
            ax.plot(range(5),[values[n][metric] for n in ("10","20","35","50","All")],STYLES[i],
                    marker=".",label=SHORT[i],color=COLORS[k])
        ax.set(xticks=range(5),xticklabels=["10","20","35","50","All"],xlabel="Ranked processed features",
               ylabel="ROC-AUC" if metric=="roc_auc" else "Average precision",title="Matched 100k Validation benchmark")
        floor=.5 if metric=="roc_auc" else study["validation_defaults"]/study["validation_rows"]
        ax.axhline(floor,color=COLORS[BASELINE],ls="--",lw=1,label="Reference floor")
    axes[1,1].legend(fontsize=7,ncol=3,frameon=False)
    publish(fig,out,"07_dim_reduction_and_feature_selection","Dimensionality reduction and feature selection")


def efficiency(reports,out):
    costs=("train_time_sec","single_inference_ms","model_size_mb")
    perf=("roc_auc","pr_auc")
    models={k:{"is_baseline":r["is_baseline"],**{c:r[c] for c in (*costs,"batch_inference_ms_per_1k","complexity_summary")},
               **{p:r["metrics"]["tuned"][p] for p in perf}} for k,r in reports.items()}
    fronts={}
    for c in costs:
        fronts[c]={}
        for p in perf:
            fronts[c][p]=[k for k,a in models.items() if k!=BASELINE and not any(
                b[c]<=a[c] and b[p]>=a[p] and (b[c]<a[c] or b[p]>a[p]) for b in models.values() if not b["is_baseline"])]
    write_payload(out,"efficiency_analysis.json",dict(models=models,pareto=fronts,train_rows=210000,test_rows=45000))
    fig,axes=plt.subplots(2,2,figsize=(14,9),layout="constrained")
    pos=np.arange(len(models))
    short=SHORT+["Reference floor"]
    for ax,c,label in ((axes[0,0],costs[0],"Training time (s)"),(axes[1,0],costs[2],"Serialized size (MB)")):
        ax.barh(pos,[m[c] for m in models.values()],color=list(COLORS.values()))
        ax.set(yticks=pos,yticklabels=list(DISPLAY.values()),xlabel=label,xscale="log")
        ax.invert_yaxis()
    ax=axes[0,1]
    for c,symbol,label in ((costs[1],"o","One loan"),("batch_inference_ms_per_1k","s","1,000 loans")):
        ax.scatter([m[c] for m in models.values()],pos,marker=symbol,label=label)
    ax.set(yticks=pos,yticklabels=short,xscale="log",xlabel="Inference latency (ms)"); ax.invert_yaxis(); ax.legend(frameon=False)
    ax=axes[1,1]; ax.axis("off")
    cells=[]
    for k,m in models.items():
        v=m["complexity_summary"]
        if k==BASELINE:
            cells.append(["0","—","0","—","—"])
            continue
        cells.append([v.get(n,"—") for n in ("lr_parameters","pca_components","trees","max_depth","total_leaves")])
    table=ax.table(cellText=cells,rowLabels=short,colLabels=["LR params","PCs","Trees","Depth","Leaves"],loc="center",cellLoc="center",bbox=[.14,0,.85,.90])
    table.auto_set_font_size(False); table.set_fontsize(9); ax.set_title("Fitted model structure")
    publish(fig,out,"08_efficiency_comparisons","Efficiency on the full training and test splits")
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout="constrained")
    for j,(c,lab) in enumerate(zip(costs,("Training time (s)","Single inference (ms)","Model size (MB)"))):
        for i,p in enumerate(perf):
            ax=axes[i,j]; keys=sorted(fronts[c][p],key=lambda k:models[k][c])
            ax.plot([models[k][c] for k in keys],[models[k][p] for k in keys],lw=1,color=".45")
            for k,m in models.items():
                ax.scatter(m[c],m[p],marker="X" if k==BASELINE else "o",s=75 if k in keys else 36,color=COLORS[k],
                           edgecolors="black" if k in keys else "none",zorder=3)
            ax.set(xscale="log",xlabel=lab,ylabel="ROC-AUC" if i==0 else "Average precision")
    handles=[Line2D([],[],ls="",marker="X" if k==BASELINE else "o",color=COLORS[k],label=short[i]) for i,k in enumerate(models)]
    fig.legend(handles=handles,loc="outside lower center",ncol=9,frameon=False)
    publish(fig,out,"09_pareto_tradeoff_plots","Performance versus cost · outlined models form the Pareto frontier")
    return models, fronts


def render(reports,result,y,out,root):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.titlepad":8})
    predictions(reports,y,out)
    feature_figures(result,out)
    models,fronts=efficiency(reports,out)
    summary=json.loads((root/"artifacts/metrics/tuning_summary.json").read_text())
    from src.tuning_figures import render_tuning
    render_tuning(summary,out)
    from src.analysis_report import report
    report(reports,result,models,fronts,root)
