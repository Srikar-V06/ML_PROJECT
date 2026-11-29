"""Three views of the frozen results for the 45,000-loan test cohort."""
import pandas as pd
import streamlit as st

P3 = "scores/artifacts/p3/tables"
P5 = "scores/artifacts/p5/tables"


def benchmark():
    st.title("Compare models")
    st.caption("Lending Club · 45,000 held-out loans · frozen test benchmark")
    data = pd.read_csv(f"{P3}/benchmark.csv")
    metric = st.selectbox("Rank by", ["ROC AUC", "Average precision", "Brier score"])
    key = {"ROC AUC": "roc_auc", "Average precision": "pr_auc", "Brier score": "brier"}[metric]
    ascending = key == "brier"
    ranked = data.sort_values(key, ascending=ascending)
    st.metric(f"Best {metric} · {ranked.iloc[0].model}", f"{ranked.iloc[0][key]:.4f}")
    st.caption("Lower values indicate smaller probability errors." if ascending else
               "Higher values indicate better ranking of defaults.")
    st.bar_chart(ranked.head(8).set_index("model")[key].rename(metric), horizontal=True, sort=False, color="#14776D")
    with st.expander("All model scores"):
        st.dataframe(ranked[["model", "roc_auc", "pr_auc", "brier", "fit_rows"]], hide_index=True)


def research():
    st.title("Explore analyses")
    st.caption("Lending Club · held-out evaluation")
    topic = st.selectbox("Analysis", ["B · Predicted vs observed", "C · Model efficiency", "E · Decision errors"])
    if topic.startswith("C"):
        st.subheader("What does better discrimination cost?")
        data = pd.read_csv(f"{P3}/benchmark.csv")
        st.scatter_chart(data, x="infer_ms_per_1000", y="roc_auc", color="#506CB1",
                         x_label="Inference time per 1,000 loans (ms)", y_label="ROC AUC")
        st.caption("Higher and farther left means better discrimination with faster scoring. "
                   "Timings reflect the benchmark machine.")
        st.dataframe(data[["model", "fit_rows", "train_seconds", "infer_ms_per_1000", "model_mb", "roc_auc"]],
                     hide_index=True)
        return
    errors = topic.startswith("E")
    grouping = st.radio("Compare by", ["Predicted risk band", "Applicant segment"], horizontal=True)
    by_score = grouping == "Predicted risk band"
    if by_score:
        data = pd.read_csv("scores/analyses/risk_bands.csv")
    else:
        filename = "error_by_segment" if errors else "prediction_by_grade"
        data = pd.read_csv(f"{P5}/{filename}.csv")
    model = st.selectbox("Model", data.model.unique())
    subset = data[data.model == model]
    if by_score:
        view = subset.set_index("band")
    if errors:
        st.subheader("Where does the policy make mistakes?")
        if not by_score:
            dimension = st.selectbox("Group loans by", subset.dimension.unique())
            view = subset[subset.dimension == dimension].set_index("segment")
        eligible = view.dropna(subset=["error_rate"])
        worst = eligible.error_rate.idxmax()
        st.write(f"The highest observed error rate is {eligible.loc[worst, 'error_rate']:.1%} "
                 f"for {worst} ({int(eligible.loc[worst, 'n']):,} loans).")
        st.bar_chart((100 * view.error_rate).rename("Incorrect decisions (%)"), color="#B65434")
        st.caption("At the 9.09% cutoff, errors include both approved defaults and declined repayments.")
    else:
        st.subheader("How closely does predicted risk track defaults?")
        if not by_score:
            view = subset.set_index("grade").sort_index()
        rates = view[["actual_dr", "mean_pred_p"]].rename(columns={"actual_dr": "Observed", "mean_pred_p": "Predicted"})
        st.line_chart(100 * rates, x_label="Predicted risk band" if by_score else "Loan grade", y_label="Default rate (%)")
        gap = (rates.Predicted - rates.Observed).abs()
        st.write(f"The {gap.idxmax()} group has the largest absolute gap, {100 * gap.max():.1f} percentage points.")
    with st.expander("Underlying counts and rates"):
        st.dataframe(view)
