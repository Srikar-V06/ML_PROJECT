"""Plot matched test-set improvements and cross-split ranking scores."""
from matplotlib import pyplot as plt
import numpy as np
from analysis_figures import LABEL, publish, write_payload


def render_tuning(summary, out):
    positions = np.arange(len(summary))
    for filename, title, splits in [
        ("10_baseline_vs_tuned_comparison", "Test ranking before and after tuning", ("baseline","tuned")),
        ("11_generalization_overfitting_check", "Generalization across chronological splits", ("train","val","test")),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(13,7), layout="constrained", sharey=True)
        payload = {}
        for ax, metric, label in zip(axes, ("pr_auc","roc_auc"), ("Average precision","ROC-AUC")):
            width = .75 / len(splits)
            for i, split in enumerate(splits):
                values = [r[f"{split}_{metric}"] for r in summary.values()]
                ax.barh(positions+(i-(len(splits)-1)/2)*width, values, height=width,
                        color=("#45738a","#c58245","#458473")[i], label=split.title())
            for j,(key,row) in enumerate(summary.items()):
                field = ("delta_" if len(splits)==2 else "overfit_gap_")+metric
                payload.setdefault(key,{}).update({k:row[k] for k in [field,*[s+"_"+metric for s in splits]]})
                ax.text(max(row[s+"_"+metric] for s in splits)+.008,j,
                        f"{row[field]:+.4f}", va="center",fontsize=8)
            ax.set(xlim=(0,1.02),xlabel=label,yticks=positions,yticklabels=[LABEL[k] for k in summary])
            ax.legend(loc="lower right",frameon=False)
        axes[0].invert_yaxis()
        suffix = "tuned minus baseline" if len(splits)==2 else "train minus test"
        publish(fig,out,filename,title+" · labels show "+suffix)
        write_payload(out,filename[3:]+".json",payload)
