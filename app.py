"""
app.py — the Cash Countdown website (Streamlit).

Run locally with:   streamlit run app.py
"""

import json
import os

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Cash Countdown", page_icon="⏳", layout="wide")

# ---------------------------------------------------------------- design

def add_html(code: str):
    """Add custom HTML/CSS to the page (st.html where available, else markdown)."""
    if hasattr(st, "html"):
        st.html(code)
    else:
        st.markdown(code, unsafe_allow_html=True)

NAVY, BLUE, LIGHT_BLUE = "#0B2F6B", "#1F5FBF", "#6FA8DC"
PURPLE, LIGHT_PURPLE = "#6A3FB5", "#B79CE8"
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = [BLUE, PURPLE, LIGHT_BLUE, LIGHT_PURPLE, NAVY]

add_html(f"""
<style>
/* overall spacing */
.block-container {{padding-top: 3.6rem; max-width: 1350px;}}
/* header banner */
.hero {{background: linear-gradient(120deg, {NAVY} 0%, {BLUE} 55%, {PURPLE} 100%); color: #FFFFFF;
        padding: 28px 34px; border-radius: 16px; margin-bottom: 18px;}}
.hero .eyebrow {{font-size: 0.8rem; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase;
                 color: #BFD7F5; margin-bottom: 6px;}}
.hero h1 {{color: #FFFFFF; font-size: 2.6rem; font-weight: 800; margin: 0 0 6px 0; padding: 0;}}
.hero .lead {{font-size: 1.15rem; font-weight: 500; color: #E8F0FB; margin: 0 0 12px 0;}}
.hero .meta {{font-size: 0.85rem; color: #BFD7F5;}}
/* headings */
h2, h3 {{color: {NAVY} !important; font-weight: 750 !important;}}
/* key-number cards */
[data-testid="stMetric"] {{background: #FFFFFF; border: 1px solid #D6E2F2; border-radius: 14px;
                           padding: 16px 18px; box-shadow: 0 1px 3px rgba(11,47,107,0.08);}}
[data-testid="stMetricLabel"] p {{font-size: 0.85rem; font-weight: 600; color: #4A5D7E;}}
[data-testid="stMetricValue"] {{font-weight: 800; color: {NAVY};}}
/* tabs */
.stTabs [data-baseweb="tab-list"] {{gap: 6px;}}
.stTabs [data-baseweb="tab"] {{font-weight: 600; padding: 8px 16px; border-radius: 10px 10px 0 0;}}
.stTabs [aria-selected="true"] {{color: {PURPLE}; font-weight: 800;}}
/* tables and charts as white cards */
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {{background: #FFFFFF; border-radius: 14px;
                           border: 1px solid #D6E2F2; padding: 6px;}}
/* sidebar */
[data-testid="stSidebar"] h2 {{font-size: 1.1rem;}}
</style>
""")


DATA_FILES = ["data/runway_scored.csv", "data/cash_history.csv", "data/predictions.csv",
              "results/model_results.json", "results/importance.csv", "results/lasso_coefficients.csv"]


def files_version():
    """Last-modified time of each data file: changes as soon as new data arrives."""
    return tuple(os.path.getmtime(f) if os.path.exists(f) else 0 for f in DATA_FILES)


@st.cache_data(ttl=3600)  # reloads when the data files change (version below), and at least hourly
def load(version):
    df = pd.read_csv("data/runway_scored.csv")
    hist = pd.read_csv("data/cash_history.csv", parse_dates=["date"])
    pred = pd.read_csv("data/predictions.csv", dtype={"cik": str}) if os.path.exists("data/predictions.csv") else None
    res = json.load(open("results/model_results.json")) if os.path.exists("results/model_results.json") else None
    imp = pd.read_csv("results/importance.csv") if os.path.exists("results/importance.csv") else None
    coef = pd.read_csv("results/lasso_coefficients.csv") if os.path.exists("results/lasso_coefficients.csv") else None
    return df, hist, pred, res, imp, coef


df, hist, pred, res, imp, coef = load(files_version())

# Model probability (random forest) for the companies on the dashboard
if pred is not None:
    df = df.merge(pred[["ticker", "prob_forest"]].drop_duplicates("ticker"), on="ticker", how="left")
    df["prob_pct"] = (df["prob_forest"] * 100).round(0)
else:
    df["prob_pct"] = float("nan")

SIGNAL_NAMES = {
    "runway": "Months of cash left", "cash_size": "Cash size", "burn_size": "Monthly burn size",
    "burn_change": "Change in burn vs last year", "rnd_share": "R&D share of spending",
    "dilution_1y": "Share count change (1 year)", "data_age": "Age of latest report",
    "cash_flow_positive": "Cash-flow positive", "burn_change_missing": "Burn history missing",
    "rnd_share_missing": "R&D data missing", "dilution_missing": "Share history missing",
}

add_html(f"""
<div class="hero">
  <div class="eyebrow">Biotech funding-risk monitor</div>
  <h1>⏳ Cash Countdown</h1>
  <div class="lead">Which US biotechs are about to run out of cash and need to raise money?</div>
  <div class="meta">Data: SEC EDGAR filings + Yahoo Finance · last update {df['updated_utc'].iloc[0]} UTC ·
  Updated weekly · Educational project, not investment advice</div>
</div>
""")

tab_watch, tab_all, tab_model, tab_method = st.tabs(
    ["📋 Watchlist", "🔎 All US biotechs", "🤖 Model results", "📖 Method"]
)

# =====================================================================  WATCHLIST
with tab_watch:
    st.sidebar.header("Watchlist filters")
    max_runway = st.sidebar.slider("Max runway (months)", 0, 60, 60)
    risk_levels = st.sidebar.multiselect("Risk level", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    clusters = st.sidebar.multiselect("Cluster", sorted(df["cluster"].unique()), default=sorted(df["cluster"].unique()))
    view = df[(df["runway_capped"] <= max_runway) & (df["risk_level"].isin(risk_levels))
              & (df["cluster"].isin(clusters))]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Companies shown", len(view))
    c2.metric("Median runway", f"{view['runway_capped'].median():.0f} months")
    c3.metric("Under 12 months of cash", int((view["runway_months"] < 12).sum()))
    c4.metric("Model: >50% chance of raising", int((view["prob_pct"] > 50).sum()))

    st.subheader("Runway vs company size")
    fig = px.scatter(
        view, x="market_cap_usd", y="runway_capped", color="cluster", size="cash_total_usd",
        hover_name="ticker",
        hover_data={"company": True, "prob_pct": True, "runway_months": ":.1f"},
        log_x=True,
        labels={"market_cap_usd": "Market cap (USD, log scale)", "runway_capped": "Runway (months, capped at 60)",
                "prob_pct": "Chance of raising (%)", "cluster": "Group"},
        # Groups are numbered from 1 = riskiest: purples for the riskier groups, blues for the safer ones.
        color_discrete_map=dict(zip(sorted(df["cluster"].unique()), [PURPLE, LIGHT_PURPLE, LIGHT_BLUE, BLUE])),
        category_orders={"cluster": sorted(df["cluster"].unique())},
    )
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.add_hline(y=12, line_dash="dash", annotation_text="12 months")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Who is most likely to raise money in the next 6 months?")
    table = view[["ticker", "company", "prob_pct", "risk_score", "runway_label", "cash_total_usd",
                  "monthly_burn_usd", "share_growth_1y", "return_6m", "cluster"]].copy()
    table = table.sort_values("prob_pct", ascending=False)
    table["cash_total_usd"] = table["cash_total_usd"] / 1e6
    table["monthly_burn_usd"] = table["monthly_burn_usd"] / 1e6
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "prob_pct": st.column_config.ProgressColumn("Chance of raising (model)", min_value=0, max_value=100, format="%d%%"),
            "risk_score": st.column_config.NumberColumn("Simple risk score", format="%d"),
            "runway_label": "Runway",
            "cash_total_usd": st.column_config.NumberColumn("Cash ($M)", format="%.0f"),
            "monthly_burn_usd": st.column_config.NumberColumn("Burn / month ($M)", format="%.1f"),
            "share_growth_1y": st.column_config.NumberColumn("Share count change 1y", format="percent"),
            "return_6m": st.column_config.NumberColumn("6-month share price change", format="percent"),
        },
    )
    st.caption("Chance of raising = random forest probability that shares outstanding rise more than 10% "
               "in the next 6 months. Blank = company outside the model's SEC universe.")

    st.subheader("Company detail")
    pick = st.selectbox("Choose a company", view["ticker"].sort_values())
    if pick:
        row = view[view["ticker"] == pick].iloc[0]
        a, b, c, d = st.columns(4)
        a.metric("Cash + investments", f"${row['cash_total_usd'] / 1e6:,.0f}M")
        b.metric("Monthly burn", f"${row['monthly_burn_usd'] / 1e6:,.1f}M")
        c.metric("Runway", row["runway_label"])
        d.metric("Chance of raising (6 months)", "n/a" if pd.isna(row["prob_pct"]) else f"{row['prob_pct']:.0f}%")
        h = hist[hist["ticker"] == pick]
        st.plotly_chart(
            px.line(h, x="date", y="cash_usd", markers=True, labels={"cash_usd": "Cash (USD)", "date": ""},
                    title=f"{pick}: cash over the last 5 years"),
            width="stretch",
        )

# =====================================================================  ALL BIOTECHS
with tab_all:
    if pred is None:
        st.info("Model predictions are not available yet.")
    else:
        st.subheader(f"Model predictions for {len(pred)} US-listed pharma & biotech companies")
        st.write("Every company filing with the SEC under SIC codes 2834 / 2836 with a recent report, "
                 "ranked by the random forest's probability of raising money in the next 6 months.")
        search = st.text_input("Search by company name or ticker")
        p = pred.copy()
        if search:
            s = search.lower()
            p = p[p["name"].str.lower().str.contains(s, na=False) | p["ticker"].fillna("").str.lower().str.contains(s)]
        p["prob_pct"] = (p["prob_forest"] * 100).round(0)
        p["runway"] = p["runway_months"].apply(
            lambda r: "Cash-flow positive" if r >= 999 else ("60+ months" if r > 60 else f"{r:.1f} months"))
        st.dataframe(
            p[["ticker", "name", "prob_pct", "runway", "date"]], hide_index=True, width="stretch",
            column_config={
                "prob_pct": st.column_config.ProgressColumn("Chance of raising", min_value=0, max_value=100, format="%d%%"),
                "name": "Company", "date": "Data as of",
            },
        )

# =====================================================================  MODEL RESULTS
with tab_model:
    if res is None:
        st.info("Model results are not available yet.")
    else:
        sp = res["split"]
        st.subheader("How well does the model predict fundraises?")
        st.write(
            f"Trained on **{sp['train']}**, tuned on **{sp['validation']}**, and tested once on "
            f"**{sp['test']}** ({sp['rows']['test']:,} company-quarters the model had never seen). "
            f"In the test period, **{res['split']['raise_rate_test']:.0%}** of company-quarters were followed "
            "by a fundraise within 6 months."
        )
        perf = pd.DataFrame([
            {"Model": "Baseline: runway only", "ROC-AUC": res["baseline"]["test"]["roc_auc"],
             "Balanced accuracy": res["baseline"]["test"]["balanced_accuracy"]},
            {"Model": "LASSO logistic regression", "ROC-AUC": res["lasso"]["test"]["roc_auc"],
             "Balanced accuracy": res["lasso"]["test"]["balanced_accuracy"]},
            {"Model": "Random forest", "ROC-AUC": res["random_forest"]["test"]["roc_auc"],
             "Balanced accuracy": res["random_forest"]["test"]["balanced_accuracy"]},
        ])
        st.dataframe(perf.round(3), hide_index=True, width="stretch")
        st.caption("ROC-AUC: 0.5 = coin flip, 1 = perfect. Balanced accuracy averages the hit rate on "
                   "companies that raised and on those that did not, so it is not fooled by class imbalance.")

        by = pd.DataFrame(res["test_auc_by_year"]).T.reset_index().rename(columns={"index": "Year"})
        by = by.melt(id_vars="Year", var_name="Model", value_name="ROC-AUC")
        by["Model"] = by["Model"].map({"baseline": "Baseline", "lasso": "LASSO", "random_forest": "Random forest"})
        fig_y = px.line(by, x="Year", y="ROC-AUC", color="Model", markers=True,
                        title="Test ROC-AUC by year: the random forest is best every year",
                        color_discrete_map={"Baseline": "#9AA5B8", "LASSO": LIGHT_BLUE, "Random forest": PURPLE})
        fig_y.update_traces(line=dict(width=3))
        fig_y.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None))
        st.plotly_chart(fig_y, width="stretch")

        col1, col2 = st.columns(2)
        if imp is not None:
            f = imp[imp["model"] == "random_forest"].copy()
            f["Signal"] = f["signal"].map(SIGNAL_NAMES)
            f = f.sort_values("auc_drop").tail(8)
            col1.plotly_chart(px.bar(f, x="auc_drop", y="Signal", orientation="h",
                                     labels={"auc_drop": "Drop in AUC when shuffled"},
                                     title="What drives the random forest (permutation importance)",
                                     color_discrete_sequence=[PURPLE]),
                              width="stretch")
        if coef is not None:
            c = coef.copy()
            c["Signal"] = c["signal"].map(SIGNAL_NAMES)
            c = c[c["coefficient"] != 0].sort_values("coefficient")
            col2.plotly_chart(px.bar(c, x="coefficient", y="Signal", orientation="h",
                                     labels={"coefficient": "LASSO coefficient (+ = more likely to raise)"},
                                     title="LASSO: direction of each signal",
                                     color_discrete_sequence=[BLUE]),
                              width="stretch")

# =====================================================================  METHOD
with tab_method:
    st.markdown(
        """
### Data
- **Source:** company filings from the SEC (XBRL company facts API) and share prices from Yahoo Finance. The website refreshes automatically every week (GitHub Actions).
- **Universe for the model:** every company filing under SIC codes 2834 (pharmaceutical preparations) and 2836 (biological products) since 2015, **including companies that were later delisted, acquired or went bankrupt** (no survivorship bias).
- **No look-ahead bias:** at each date, the model only uses filings that had already been published.

### Measures
- **Cash** = cash & equivalents + short-term and long-term marketable securities.
- **Monthly burn** = operating cash flow over the last 12 months ÷ 12.
- **Runway** = cash ÷ monthly burn.
- **Watchlist groups** = K-Means (k = 4) on each company's rank for runway, cash size, past dilution, 6-month share price change, volatility and cash ÷ market cap. Each group is named after its typical (median) profile and numbered from 1 = highest average risk score.

### Prediction
- **Label:** a company "raises money" if its share count rises more than 10% within the next 6 months (stock splits excluded).
- **Signals:** runway, cash size, burn size and its change, R&D share, past dilution, data age, cash-flow positive. Ranked across companies at each date.
- **Models:** a runway-only baseline, a LASSO logistic regression and a random forest, trained 2015–mid-2021, tuned on H1 2022, tested on 2023–2026.

### Limitations
- Share issues for mergers are counted as fundraises.
- Partner payments (upfronts, milestones) can make burn look artificially low.
- Runway ignores debt.
- The watchlist's simple risk score and clusters use current market data; the model uses SEC data only.
"""
    )
