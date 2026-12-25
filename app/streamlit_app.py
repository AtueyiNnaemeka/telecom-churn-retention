"""Churn risk explorer: score a customer, see why, and decide whether a retention offer pays.

Run locally:  streamlit run app/streamlit_app.py
Hosted on Streamlit Community Cloud, which installs app/requirements.txt.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # lets the app import the churn package without installing it

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from churn.config import ASSUMPTIONS
from churn.economics import prior_correct, value_if_saved
from churn.score import score, shap_contributions

MODEL_PATH = ROOT / "artifacts" / "churn_model.joblib"
REPO_URL = "https://github.com/AtueyiNnaemeka/telecom-churn-retention"

st.set_page_config(page_title="Churn risk explorer", page_icon="📉", layout="wide")


@st.cache_resource(show_spinner="Loading the model (the first start trains it, about a minute)...")
def load_bundle():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    from churn.data import ensure_data, load_labelled
    from churn.model import train_bundle

    return train_bundle(load_labelled(ensure_data(ROOT / "data")), cv_thresholds=False)


bundle = load_bundle()
typical = bundle["typical_customer"]
model = bundle["model"]

CREDIT = ["1-Highest", "2-High", "3-Good", "4-Medium", "5-Low", "6-VeryLow", "7-Lowest"]
# (column, label, min, max, step)
NUMERIC = [
    ("MonthsInService", "Months with the company", 1, 60, 1),
    ("CurrentEquipmentDays", "Age of current handset (days)", 0, 1800, 10),
    ("MonthlyMinutes", "Minutes used per month", 0, 3000, 10),
    ("MonthlyRevenue", "Monthly bill ($)", 0, 400, 1),
    ("TotalRecurringCharge", "Plan charge ($)", 0, 400, 1),
    ("PercChangeMinutes", "Change in minutes vs earlier period", -1000, 1000, 10),
    ("OverageMinutes", "Minutes over plan", 0, 1000, 5),
    ("CustomerCareCalls", "Customer care calls per month", 0, 50, 1),
    ("DroppedCalls", "Dropped calls per month", 0, 100, 1),
]
# Invented customers, not real records (the first two match notebook section 5.2)
PRESETS = {
    "Typical customer": {},
    "Customer A: quiet, older handset": dict(MonthsInService=23, CurrentEquipmentDays=650, MonthlyMinutes=40,
                                             MonthlyRevenue=35, TotalRecurringCharge=35, PercChangeMinutes=-30,
                                             OverageMinutes=0, CustomerCareCalls=0, DroppedCalls=1),
    "Customer B: heavy user, new handset": dict(MonthsInService=30, CurrentEquipmentDays=150, MonthlyMinutes=900,
                                                MonthlyRevenue=70, TotalRecurringCharge=60, PercChangeMinutes=20,
                                                OverageMinutes=30, CustomerCareCalls=3, DroppedCalls=8),
    "Dormant payer": dict(MonthsInService=21, CurrentEquipmentDays=530, MonthlyMinutes=5, MonthlyRevenue=24,
                          TotalRecurringCharge=26, PercChangeMinutes=0, OverageMinutes=0, CustomerCareCalls=0,
                          DroppedCalls=0),
}


def typical_values():
    vals = {c: float(np.clip(round(float(typical[c].iloc[0])), lo, hi)) for c, _, lo, hi, _ in NUMERIC}
    credit = str(typical["CreditRating"].iloc[0])
    vals["CreditRating"] = credit if credit in CREDIT else CREDIT[1]
    vals["HandsetRefurbished"] = str(typical["HandsetRefurbished"].iloc[0]) == "Yes"
    return vals


NUMERIC_COLS = [c for c, *_ in NUMERIC]


def apply_preset():
    for k, v in {**typical_values(), **PRESETS[st.session_state["preset"]]}.items():
        st.session_state[k] = float(v) if k in NUMERIC_COLS else v


if "MonthsInService" not in st.session_state:
    st.session_state["preset"] = "Typical customer"
    apply_preset()

# ---------- Sidebar: the customer ----------
with st.sidebar:
    st.header("Customer")
    st.selectbox("Start from", list(PRESETS), key="preset", on_change=apply_preset)
    for col, label, lo, hi, step in NUMERIC:
        st.slider(label, float(lo), float(hi), step=float(step), key=col)
    st.selectbox("Credit rating", CREDIT, key="CreditRating")
    st.checkbox("Refurbished handset", key="HandsetRefurbished")
    st.caption("All other details are set to a typical customer's values.")


def build_customer(overrides=None):
    """One raw customer row: typical values, with the sidebar inputs (and any overrides) applied."""
    c = typical.copy()
    values = {col: st.session_state[col] for col in NUMERIC_COLS}
    values.update(overrides or {})
    for col, v in values.items():
        c[col] = np.array([v]).astype(typical.dtypes[col])
    c["CreditRating"] = st.session_state["CreditRating"]
    c["HandsetRefurbished"] = "Yes" if st.session_state["HandsetRefurbished"] else "No"
    return c


customer = build_customer()
result = score(bundle, customer).iloc[0]
p = float(result["churn_probability"])

# ---------- Header ----------
st.title("Churn risk explorer")
st.markdown(
    "An XGBoost model trained on 51,047 telecom customers (Cell2Cell). Change the customer on the left to see "
    f"their risk, the reasons behind it, and whether a retention offer pays. [Code and full analysis]({REPO_URL})"
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Churn risk", f"{p:.0%}", f"{p - bundle['sample_rate']:+.0%} vs average", delta_color="inverse")
m2.metric("Riskier than", f"{result['risk_percentile']:.0%} of customers")
m3.metric("Risk band", result["risk_band"])
m4.metric("Segment", result["segment"])

if result["anomaly"]:
    st.warning("This customer looks unusual compared with the rest (Isolation Forest, top 2%). "
               "Send to a person for review before any automatic offer.")
st.info(f"**Suggested action:** {result['action']}")

left, right = st.columns([1.15, 1])

# ---------- Why: SHAP reasons ----------
with left:
    st.subheader("Why this score")
    contrib, _ = shap_contributions(model, customer[bundle["input_columns"]])
    readable = model[:2].transform(customer[bundle["input_columns"]]).iloc[0]   # cleaned, not scaled
    sv = contrib.iloc[0]
    top = sv.reindex(sv.abs().sort_values(ascending=False).index[:8])
    chart_df = pd.DataFrame({
        "reason": [f"{f} = {readable[f]:.3g}" for f in top.index],
        "effect": top.values,
        "direction": np.where(top.values > 0, "Raises risk", "Lowers risk"),
    })
    chart = (alt.Chart(chart_df).mark_bar().encode(
        x=alt.X("effect:Q", title="Effect on churn risk (SHAP, log-odds)"),
        y=alt.Y("reason:N", sort=None, title=None),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                       range=["#ec4647", "#257de0"]), legend=alt.Legend(title=None)),
        tooltip=["reason", alt.Tooltip("effect:Q", format="+.3f")],
    ).properties(height=300))
    st.altair_chart(chart, use_container_width=True)
    st.caption("SHAP shows what the model uses, not what causes churn.")

# ---------- Is it worth calling? ----------
with right:
    st.subheader("Is it worth calling?")
    a1, a2 = st.columns(2)
    cost = a1.number_input("Offer cost ($)", 0.0, 500.0, ASSUMPTIONS["offer_cost"], 5.0)
    success = a2.slider("Share of leavers the offer saves", 0.0, 1.0, ASSUMPTIONS["success_rate"], 0.05)
    months = a1.number_input("Months of revenue kept", 1, 60, ASSUMPTIONS["months_retained"])
    margin = a2.slider("Profit margin", 0.0, 1.0, ASSUMPTIONS["margin"], 0.05)
    true_rate = st.slider(
        "Your real churn rate", 0.01, 0.40, round(bundle["sample_rate"], 3), 0.01,
        help="The training data was built with extra leavers (28.8%). Set your real rate to correct the probability.")
    p_real = float(prior_correct(p, true_rate, bundle["sample_rate"]))
    revenue = max(float(customer["MonthlyRevenue"].iloc[0]), 0.0)
    value = float(value_if_saved(revenue, success, months, margin))
    ev = p_real * value - cost
    st.markdown(
        f"Probability at your churn rate: **{p_real:.1%}**  \n"
        f"Value kept if they would have left and stay: **${value:,.0f}**  \n"
        f"Expected value of contacting: **${ev:,.2f}**"
    )
    if ev > 0:
        st.success("Contact: the expected value is positive.")
    else:
        st.error("Don't spend the offer here: it costs more than it is expected to save.")

# ---------- What if ----------
st.subheader("What if one thing changed?")
labels = {label: (col, lo, hi) for col, label, lo, hi, _ in NUMERIC}
choice = st.selectbox("Vary", list(labels), index=1)
col, lo, hi = labels[choice]
grid = np.linspace(lo, hi, 41)
rows = pd.concat([build_customer({col: v}) for v in grid], ignore_index=True)
curve = pd.DataFrame({choice: grid, "Churn risk": model.predict_proba(rows[bundle["input_columns"]])[:, 1]})
line = alt.Chart(curve).mark_line(strokeWidth=3, color="#257de0").encode(
    x=alt.X(f"{choice}:Q"), y=alt.Y("Churn risk:Q", axis=alt.Axis(format="%")),
    tooltip=[alt.Tooltip(f"{choice}:Q"), alt.Tooltip("Churn risk:Q", format=".1%")])
now = alt.Chart(pd.DataFrame({choice: [st.session_state[col]], "Churn risk": [p]})).mark_point(
    size=120, filled=True, color="#f47230").encode(x=f"{choice}:Q", y="Churn risk:Q")
st.altair_chart((line + now).properties(height=260), use_container_width=True)

# ---------- About ----------
with st.expander("About the model"):
    m = bundle["metrics"]
    st.markdown(
        f"- Test PR-AUC **{m['test_pr_auc']:.3f}** (random: {m['test_base_rate']:.3f}), "
        f"ROC-AUC **{m['test_roc_auc']:.3f}**, Brier {m['test_brier']:.3f}\n"
        f"- The riskiest 10% of test customers hold {m['test_lift'][0]['share_of_churners']:.0%} of leavers "
        f"(lift {m['test_lift'][0]['lift']:.2f})\n"
        f"- Risk bands: High at {bundle['thresholds']['robust']:.2f} or more, "
        f"Medium from {bundle['thresholds']['profit']:.2f} ({bundle['thresholds']['source']})\n"
        "- The preset customers are invented, not real records.\n"
        f"- Full analysis, model card and fairness check: [{REPO_URL}]({REPO_URL})"
    )
