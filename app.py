"""Streamlit app for the salary model.

Run with:  streamlit run app.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import salary_model as sm

BLUE = "#3b6ea5"
GREY = "#c9ced6"

st.set_page_config(page_title="Developer salary model", layout="wide")


@st.cache_resource
def load():
    return sm.train()


model, clean, languages, lang_cols, error_band = load()


def tidy(ax, title, xlabel=""):
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    return ax


def sorted_options(col):
    return sorted(clean[col].dropna().unique())


# ---------------------------------------------------------------- sidebar form
st.sidebar.header("The developer")

answers = {
    "Country": st.sidebar.selectbox("Country", sorted_options("Country"),
                                    index=sorted_options("Country").index("Germany")),
    "Age": st.sidebar.selectbox("Age", list(sm.AGE_MAP), index=1),
    "EdLevel": st.sidebar.selectbox("Education", sorted_options("EdLevel")),
    "Employment": st.sidebar.selectbox("Employment", sorted_options("Employment")),
    "DevType": st.sidebar.selectbox("Role", sorted_options("DevType")),
    "Industry": st.sidebar.selectbox("Industry", sorted_options("Industry")),
    "OrgSize": st.sidebar.selectbox("Company size", sorted_options("OrgSize")),
    "ICorPM": st.sidebar.selectbox("IC or manager", sorted_options("ICorPM")),
    "RemoteWork": st.sidebar.selectbox("Remote work", sorted_options("RemoteWork")),
    "WorkExp": st.sidebar.slider("Years working professionally", 0, 50, 8),
    "YearsCode": st.sidebar.slider("Years coding in total", 0, 55, 12),
    "languages": st.sidebar.multiselect("Languages", languages,
                                        default=["Python", "SQL"]),
}

row = sm.row_from_inputs(answers, clean, languages, lang_cols)
pred_log = float(model.predict(row)[0])
pred = 10 ** pred_log
low, high = 10 ** (pred_log + error_band[0]), 10 ** (pred_log + error_band[1])

# ---------------------------------------------------------------- header
st.title("Developer salary model")
st.caption(
    f"Trained on {len(clean):,} Stack Overflow 2025 survey responses. "
    "Predicts the log of annual salary in USD, then converts back to dollars."
)

predict_tab, data_tab = st.tabs(["Prediction", "The data"])

with predict_tab:
    left, right = st.columns([1, 1.4], gap="large")

    with left:
        st.metric("Predicted salary", f"${pred:,.0f}")
        st.write(f"Typical range **${low:,.0f} to ${high:,.0f}**")
        st.caption(
            "Half of the model's predictions on data it never saw during training landed "
            "within a band this wide. Not a confidence interval, just how far off this "
            "model usually is. A quarter of the time it is worse than the low end, and a "
            "quarter of the time better than the high end."
        )

        country_rows = clean[clean["Country"] == answers["Country"]]
        if len(country_rows) >= 5:
            pct = (country_rows["annual_salary_usd"] < pred).mean() * 100
            st.write(
                f"That is higher than **{pct:.0f}%** of the {len(country_rows)} "
                f"{answers['Country']} respondents in the survey."
            )
        else:
            st.write(
                f"Only {len(country_rows)} respondents from {answers['Country']} are in the "
                "survey, so this prediction leans on the wider 'Other' group and should be "
                "treated as rough."
            )

    with right:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.hist(np.log10(clean["annual_salary_usd"]), bins=60, color=GREY)
        ax.axvline(pred_log, color=BLUE, linewidth=2)
        tidy(ax, "Where this prediction sits in the whole survey", "log10(USD)")
        st.pyplot(fig, width="stretch")

        by_exp = clean.groupby(pd.cut(clean["WorkExp"], [0, 2, 5, 8, 12, 16, 20, 25, 30, 40, 60]),
                               observed=True)["annual_salary_usd"].median()
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(range(len(by_exp)), by_exp.values, marker="o", color=GREY, linewidth=2)
        ax.set_xticks(range(len(by_exp)))
        ax.set_xticklabels([str(i) for i in by_exp.index], rotation=45, ha="right")
        ax.axhline(pred, color=BLUE, linewidth=2, linestyle="--")
        tidy(ax, "Median salary by years of experience (dashed line is this prediction)")
        st.pyplot(fig, width="stretch")

with data_tab:
    st.subheader("What the model learned from")

    col1, col2 = st.columns(2)

    with col1:
        country = clean.groupby("Country")["annual_salary_usd"].agg(["median", "count"])
        top = country[country["count"] >= 20].sort_values("median").tail(25)
        colours = [BLUE if c == answers["Country"] else GREY for c in top.index]

        fig, ax = plt.subplots(figsize=(6, 7))
        ax.barh(range(len(top)), top["median"], color=colours)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top.index, fontsize=8)
        tidy(ax, "Median salary by country (20+ respondents)", "USD")
        st.pyplot(fig, width="stretch")

    with col2:
        dev = clean.groupby("DevType")["annual_salary_usd"].agg(["median", "count"])
        dev = dev[dev["count"] >= 20].sort_values("median")
        colours = [BLUE if d == answers["DevType"] else GREY for d in dev.index]

        fig, ax = plt.subplots(figsize=(6, 7))
        ax.barh(range(len(dev)), dev["median"], color=colours)
        ax.set_yticks(range(len(dev)))
        ax.set_yticklabels(dev.index, fontsize=8)
        tidy(ax, "Median salary by role (20+ respondents)", "USD")
        st.pyplot(fig, width="stretch")

    st.subheader("The cleaned data")
    st.dataframe(
        clean[["Country", "DevType", "EdLevel", "WorkExp", "YearsCode",
               "RemoteWork", "annual_salary_usd"]].head(200),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        f"{len(clean):,} rows kept out of 5,000. Dropped: 84 with no salary, 124 under "
        "$1,000, and 8 individually implausible rows. The reasoning is in "
        "data_exploration.ipynb."
    )
