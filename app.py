"""
Renaissance lead-conversion scorer — internal Streamlit app.
Run:  streamlit run app/app.py
Trains on the repo dataset at startup (fast at 500 rows); in production this
would load a serialised model instead (joblib.load).
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Renaissance Lead Scorer", page_icon="🏢", layout="centered")

@st.cache_resource
def train():
    df = pd.read_csv("data/renaissance_leads_raw.csv")
    df = df.drop_duplicates(subset="lead_id", keep="first")
    df["source_channel"] = (df.source_channel.str.strip().str.title()
        .str.replace("Magicbricks", "MagicBricks").str.replace("99Acres", "99acres")
        .str.replace("Housing.Com", "Housing.com").str.replace("Walk-In", "Walk-in"))
    df["first_response_hrs"] = df.groupby("source_channel")["first_response_hrs"].transform(
        lambda s: s.fillna(s.median()))
    df["customer_age"] = df["customer_age"].fillna(df["customer_age"].median())
    df["occupation"] = df["occupation"].fillna("Undisclosed")
    for c in ["first_response_hrs", "followup_calls"]:
        df[c] = df[c].clip(upper=df[c].quantile(0.99))
    seg = {"Renaissance Reserva": "premium", "Renaissance Nature Walk": "mid",
           "Renaissance Halcyon": "luxury", "Renaissance Jagruti": "mid",
           "Renaissance Grandeur": "premium"}
    fit = {"mid": ["Below 80 L", "80 L - 1.2 Cr"],
           "premium": ["80 L - 1.2 Cr", "1.2 Cr - 1.8 Cr"],
           "luxury": ["1.2 Cr - 1.8 Cr", "Above 1.8 Cr"]}
    df["budget_project_match"] = df.apply(
        lambda r: int(r.budget_band in fit[seg[r.project]]), axis=1)
    df["is_digital_channel"] = df.source_channel.isin(
        ["Instagram", "Facebook", "Google Ads", "MagicBricks", "99acres", "Housing.com"]).astype(int)
    df = df.drop(columns=["lead_id", "enquiry_date", "micro_market", "site_visit_done"])
    X = pd.get_dummies(df.drop(columns="converted"), drop_first=True)
    m = RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=3,
                               class_weight="balanced", random_state=42).fit(X, df["converted"])
    return m, X.columns, seg, fit

model, cols, seg, fit = train()

st.title("Renaissance Lead Scorer")
st.caption("Tuned Random Forest · trained on Jan–Jun 2026 CRM leads · internal use only")

c1, c2 = st.columns(2)
channel = c1.selectbox("Source channel", ["Instagram", "Facebook", "Google Ads", "MagicBricks",
                                          "99acres", "Housing.com", "Walk-in", "Referral", "Channel Partner"])
project = c2.selectbox("Project", list(seg))
budget = c1.selectbox("Budget band", ["Below 80 L", "80 L - 1.2 Cr", "1.2 Cr - 1.8 Cr", "Above 1.8 Cr"])
config = c2.selectbox("Configuration", ["2 BHK", "3 BHK", "3.5 BHK", "4 BHK"])
occ = c1.selectbox("Occupation", ["IT / Software", "Business Owner", "Doctor", "Government",
                                  "Finance / Banking", "NRI", "Other Salaried", "Undisclosed"])
intent = c2.selectbox("Purchase intent", ["End Use", "Investment"])
age = c1.slider("Customer age", 24, 68, 38)
resp = c2.slider("First response (hours)", 0.5, 72.0, 6.0)
fup = c1.slider("Follow-up calls so far", 0, 12, 3)
broch = c2.checkbox("Brochure downloaded", value=True)

row = pd.DataFrame([{
    "customer_age": age, "first_response_hrs": resp, "followup_calls": fup,
    "brochure_downloaded": int(broch),
    "budget_project_match": int(budget in fit[seg[project]]),
    "enquiry_month": 6,
    "is_digital_channel": int(channel in ["Instagram", "Facebook", "Google Ads",
                                          "MagicBricks", "99acres", "Housing.com"]),
    "source_channel": channel, "project": project, "configuration": config,
    "budget_band": budget, "occupation": occ, "purchase_intent": intent,
}])
row = pd.get_dummies(row).reindex(columns=cols, fill_value=0)
prob = model.predict_proba(row)[0, 1]

st.metric("Conversion probability", f"{prob:.0%}")
if prob >= 0.5:
    st.success("HOT — schedule a site visit this week.")
elif prob >= 0.25:
    st.warning("WARM — keep in active follow-up rotation.")
else:
    st.info("COLD — nurture via WhatsApp broadcast; do not burn call time.")

st.divider()
st.caption("Top global drivers: source channel, first-response speed, follow-up count, budget–project fit. "
           "Retrain monthly as new leads mature.")
