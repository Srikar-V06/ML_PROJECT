"""Terminal entry point for the local loan review dashboard."""
import sys
from pathlib import Path

# Streamlit prepends frontend/, where this file otherwise shadows the app package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from scores.analyses.dashboard import benchmark, research
from frontend.scoring import UI_MODELS, default_applicant, explain_single, score_dataframe

st.set_page_config(page_title="Loan review", layout="centered")
st.html(Path(__file__).with_name("dashboard.css"))

MODELS = dict(zip(("Stacked ensemble", "CatBoost", "XGBoost", "LightGBM",
                   "Monotone LightGBM", "Logistic regression"), UI_MODELS, strict=True))
CUTOFF = 1 / 11


def applicant():
    st.title("Score a loan")
    st.write("Estimate default risk using the proposed loan terms and the applicant’s financial profile.")
    row = default_applicant()
    with st.form("loan"):
        a, b = st.columns(2)
        amount = a.number_input("Loan amount ($)", 1000, 40000, int(row["loan_amnt"]), 500)
        income = b.number_input("Annual income ($)", 1, 10000000, int(row["annual_inc"]), 1000)
        rate = a.number_input("Interest rate (%)", 0.1, 40.0, float(row["int_rate"]), 0.25)
        term = b.selectbox("Term (months)", [36, 60], index=int(row["term"] == 60))
        with st.expander("Add credit details or change model"):
            subgrades = [f"{g}{n}" for g in "ABCDEFG" for n in range(1, 6)]
            subgrade = st.selectbox("Loan subgrade", subgrades, index=subgrades.index(row["sub_grade"]))
            fico = st.number_input("FICO lower bound", 300, 850, int(row["fico_range_low"]), 5)
            dti = st.number_input("Debt-to-income ratio (%)", 0.0, 100.0, float(row["dti"]))
            recent = st.number_input("Accounts opened in the past 24 months", min_value=0, value=None, step=1)
            ownership = st.selectbox("Home ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"],
                                     index=["RENT", "MORTGAGE", "OWN", "OTHER"].index(row["home_ownership"]))
            model = st.selectbox("Scoring model", list(MODELS))
        st.caption("Unspecified inputs use the saved example profile. Replace its credit details when you know them.")
        submitted = st.form_submit_button("Calculate risk", type="primary")
    if submitted:
        monthly = rate / 1200
        row.update(loan_amnt=amount, annual_inc=income, int_rate=rate, term=term,
                   installment=amount * monthly / (1 - (1 + monthly) ** -term),
                   sub_grade=subgrade, grade=subgrade[0], fico_range_low=fico, dti=dti,
                   acc_open_past_24mths=recent, home_ownership=ownership)
        frame = pd.DataFrame([row])
        risk = float(score_dataframe(frame, MODELS[model])[0])
        st.session_state.loan_result = (risk, model, row)
    if "loan_result" in st.session_state:
        risk, model, row = st.session_state.loan_result
        with st.container(border=True, key="declined" if risk >= CUTOFF else "approved"):
            st.subheader("Last calculated result")
            a, b = st.columns(2)
            a.metric("Default probability", f"{risk:.2%}")
            b.metric("Policy decision", "Decline" if risk >= CUTOFF else "Approve")
            st.caption(f"{model} · ${row['loan_amnt']:,.0f} over {row['term']} months · "
                       f"Decision cutoff {CUTOFF:.2%} at a 10∶1 cost ratio.")
            if st.button("Explain this score"):
                effects, _ = explain_single(pd.DataFrame([row]), MODELS[model])
                st.bar_chart(effects.head(6).rename("Contribution to log-odds"), horizontal=True)
                st.caption("Positive contributions raise the underlying model score.")
    with st.expander("Score a CSV file"):
        st.caption("Use the template column names. The download includes one example applicant.")
        st.download_button("Download CSV template", pd.DataFrame([default_applicant()]).to_csv(index=False),
                           "applicant-template.csv", "text/csv")
        uploaded = st.file_uploader("Applicant records", type="csv")
        if uploaded:
            try:
                data = pd.read_csv(uploaded)
                data["default_probability"] = score_dataframe(data, MODELS["Stacked ensemble"])
                data["decision"] = data.default_probability.ge(CUTOFF).map({True: "Decline", False: "Approve"})
                st.dataframe(data[["default_probability", "decision"]], hide_index=True)
                st.download_button("Download scored loans", data.to_csv(index=False), "scored-loans.csv", "text/csv")
            except (ValueError, TypeError) as error:
                st.error(str(error))


page = st.radio("Workspace", ["Score a loan", "Compare models", "Explore analyses"],
                horizontal=True, label_visibility="collapsed", key="workspace")
if page == "Score a loan":
    applicant()
elif page == "Compare models":
    benchmark()
else:
    research()
