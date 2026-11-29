"""Generate the dashboard gallery from the chronological training loans."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/eda"
TEAL = "#147c72"
DARK = "#15484a"
GOLD = "#cf7a38"
LIGHT = "#aacfc5"
INK = "#253c43"
GRID = "#e4eeeb"
COLORMAP = LinearSegmentedColormap.from_list("presence", ["#f0f6f2", LIGHT, TEAL, DARK])


def training_rows():
    source, = (ROOT / "data/raw").rglob("sample.parquet")
    cohort = pd.read_parquet(source).drop_duplicates().sort_values(["issue_d", "id"])
    if not cohort.id.is_unique:
        raise ValueError("Cohort has duplicate loan IDs")
    train = cohort.iloc[:round(len(cohort) * .70)]
    frozen = ROOT / "data/processed/id_train.npy"
    if frozen.exists():
        np.testing.assert_array_equal(train.id, np.load(frozen))
    return train


def counts_axis(axis):
    axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:g}k" if abs(x) >= 1000 else f"{x:g}"))


def missingness(train):
    features = train.drop(columns=["id", "issue_d", "target"])
    rates = features.isna().mean()
    partial = rates[(rates > 0) & (rates < 1)].sort_values(ascending=False)
    cols = partial.head(10).index
    by_month = features[cols].isna().groupby(train.issue_d.dt.to_period("M")).mean().T
    fig, ax = plt.subplots(figsize=(10, 4.7), layout="constrained")
    image = ax.imshow(by_month, cmap=COLORMAP, vmin=0, vmax=1, aspect="auto",
                      interpolation="nearest")
    ticks = np.unique(np.linspace(0, by_month.shape[1] - 1, 6).astype(int))
    ax.set(yticks=range(len(cols)), yticklabels=cols, xticks=ticks,
           xticklabels=[str(by_month.columns[i]) for i in ticks], xlabel="Loan issue month",
           title="Missingness by issue month")
    fig.colorbar(image, ax=ax, format=PercentFormatter(1), label="Share missing", pad=.025)
    return fig, (f"{len(partial)} inputs are partly recorded and {(rates == 1).sum()} are entirely "
                 f"missing in training. Among partly recorded inputs, {partial.index[0]} has the "
                 f"highest missing rate ({partial.iloc[0]:.1%}).")


def numeric(train):
    columns = {"loan_amnt": "Loan amount ($)", "int_rate": "Interest rate (%)",
               "annual_inc": "Annual income ($)"}
    fig, axes = plt.subplots(2, 3, figsize=(10, 4.5), sharex="col", layout="constrained",
                             gridspec_kw={"height_ratios": [3, 1]})
    for (name, label), hist, box in zip(columns.items(), axes[0], axes[1]):
        values = train[name].dropna().to_numpy(dtype=float)
        upper = np.quantile(values, .99)
        hist.hist(values[values <= upper], bins=32, color=TEAL, edgecolor="white", linewidth=.35)
        hist.set_title(label)
        counts_axis(hist.yaxis)
        box.boxplot(values, vert=False, widths=.45, showfliers=False, patch_artist=True,
                    boxprops={"facecolor": LIGHT}, medianprops={"color": DARK, "linewidth": 2})
        box.set_xlim(min(values), upper)
        box.set_yticks([])
        counts_axis(box.xaxis)
    axes[0, 0].set_ylabel("Loans")
    fig.suptitle("Distributions within the first 99 percentiles")
    return fig, (f"The median loan is ${train.loan_amnt.median():,.0f} at a median interest rate "
                 f"of {train.int_rate.median():.2f}%. The 99th percentile of annual income is "
                 f"${train.annual_inc.quantile(.99):,.0f}, compared with a median of "
                 f"${train.annual_inc.median():,.0f}.")


def categorical(train):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), layout="constrained")
    for ax, (col, label) in zip(axes, [("purpose", "Loan purpose"), ("home_ownership", "Housing"),
                                       ("grade", "Assigned grade")]):
        counts = train[col].value_counts().head(7).sort_values()
        names = [str(value).replace("_", " ").title() for value in counts.index]
        ax.barh(names, counts, color=[LIGHT]*(len(names)-1) + [TEAL], height=.65)
        ax.set_title(label)
        ax.set_xlabel("Loans")
        counts_axis(ax.xaxis)
    purpose = train.purpose.value_counts()
    fig.suptitle("Most frequent categories at origination")
    return fig, (f"{purpose.index[0].replace('_', ' ').capitalize()} accounts for "
                 f"{purpose.iloc[0]:,} loans ({purpose.iloc[0]/len(train):.1%}). "
                 f"{train.grade.mode().iat[0]} is the most common assigned grade.")


def target_balance(train):
    fig, (bar, rate) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained",
                                    gridspec_kw={"width_ratios": [1, 1.7]})
    counts = train.target.value_counts().reindex([0, 1])
    bars = bar.bar(["Fully paid", "Default"], counts, color=[TEAL, GOLD], width=.58)
    bar.bar_label(bars, labels=[f"{n:,}" for n in counts], padding=4)
    bar.set(ylim=(0, counts.max()*1.16), ylabel="Training loans", title="Resolved outcomes")
    counts_axis(bar.yaxis)
    by_year = train.groupby(train.issue_d.dt.year).target.mean()
    rate.plot(by_year.index, by_year, marker="o", color=TEAL, lw=2)
    rate.axhline(train.target.mean(), color=GOLD, ls="--", label="Training average")
    rate.yaxis.set_major_formatter(PercentFormatter(1))
    rate.set(xlabel="Issue year", ylabel="Default rate", title="Observed defaults by vintage",
             ylim=(0, max(by_year.max(), train.target.mean())*1.2))
    rate.legend(frameon=False)
    return fig, (f"{counts[1]:,} of {len(train):,} training loans defaulted ({train.target.mean():.2%}). "
                 f"The training split contains {counts[0]/counts[1]:.2f} fully paid loans per default.")


def correlations(train):
    variables = train.drop(columns=["target", "id"]).select_dtypes("number")
    # Require observed variation so all-missing and constant columns cannot enter the ranking.
    variables = variables.loc[:, variables.nunique() > 1]
    signals = variables.corrwith(train.target).dropna()
    strongest = signals.abs().nlargest(7).index
    cols = [*strongest, "target"]
    corr = train[cols].corr()
    fig, ax = plt.subplots(figsize=(8.4, 6.2), layout="constrained")
    diverging = LinearSegmentedColormap.from_list("direction", [GOLD, "#fafbf8", TEAL])
    chart = ax.imshow(corr, vmin=-1, vmax=1, cmap=diverging, aspect="auto")
    for (i, j), value in np.ndenumerate(corr.to_numpy()):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                color="white" if abs(value) > .75 else INK)
    ax.set(xticks=range(len(cols)), yticks=range(len(cols)), xticklabels=cols,
           yticklabels=cols, title="Numeric variables with the strongest target correlations")
    ax.tick_params(axis="x", labelrotation=35)
    plt.setp(ax.get_xticklabels(), ha="right")
    fig.colorbar(chart, ax=ax, label="Pearson correlation", pad=.025)
    best = strongest[0]
    return fig, (f"{best} has the strongest absolute Pearson correlation with default among "
                 f"varying numeric inputs (r = {signals[best]:+.3f}). Correlations use loans "
                 "with both measurements present.")


def run():
    train = training_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#aebfba", "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "text.color": INK})
    gallery = []
    for name, title, plot in [
            ("missingness_map", "Missingness Map", missingness),
            ("numeric_distributions", "Numeric Distributions & Box Plots", numeric),
            ("categorical_counts", "Categorical Counts", categorical),
            ("target_balance", "Target Balance", target_balance),
            ("correlation_signal", "Correlation & Target Signal", correlations)]:
        fig, takeaway = plot(train)
        fig.savefig(OUT / f"{name}.png", dpi=160, facecolor="white")
        plt.close(fig)
        gallery.append(dict(id=name, title=title, image_url=f"/artifacts/eda/{name}.png",
                            takeaway=takeaway))
    summary = dict(rows=len(train), split="train", gallery=gallery)
    (OUT / "eda_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                          encoding="utf-8")


if __name__ == "__main__":
    run()
