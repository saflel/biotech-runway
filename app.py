"""
app.py — Step 5: the website (Streamlit dashboard).

Run locally with:   streamlit run app.py
"""

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Biotech Cash Runway Monitor", page_icon="🧪", layout="wide")


@st.cache_data(ttl=3600)  # re-read the data files at most every hour, so weekly updates show up
def load():
    df = pd.read_csv("data/runway_scored.csv")
    hist = pd.read_csv("data/cash_history.csv", parse_dates=["date"])
    return df, hist


df, hist = load()

st.title("🧪 Biotech Cash Runway Monitor")
st.caption(
    "How many months of cash does each biotech have left, and who is likely to raise money soon? "
    f"Data: SEC EDGAR filings + Yahoo Finance · last update {df['updated_utc'].iloc[0]} UTC · "
    "Educational project, not investment advice."
)

# ---------------- sidebar filters
st.sidebar.header("Filters")
max_runway = st.sidebar.slider("Max runway (months)", 0, 60, 60)
risk_levels = st.sidebar.multiselect("Risk level", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
clusters = st.sidebar.multiselect("Cluster", sorted(df["cluster"].unique()), default=sorted(df["cluster"].unique()))

view = df[
    (df["runway_capped"] <= max_runway)
    & (df["risk_level"].isin(risk_levels))
    & (df["cluster"].isin(clusters))
]

# ---------------- headline numbers
c1, c2, c3, c4 = st.columns(4)
c1.metric("Companies shown", len(view))
c2.metric("Median runway", f"{view['runway_capped'].median():.0f} months")
c3.metric("Under 12 months of cash", int((view["runway_months"] < 12).sum()))
c4.metric("High risk", int((view["risk_level"] == "High").sum()))

# ---------------- main chart
st.subheader("Runway vs company size")
fig = px.scatter(
    view,
    x="market_cap_usd",
    y="runway_capped",
    color="cluster",
    size="cash_total_usd",
    hover_name="ticker",
    hover_data={"company": True, "risk_score": True, "runway_months": ":.1f"},
    log_x=True,
    labels={"market_cap_usd": "Market cap (USD, log scale)", "runway_capped": "Runway (months, capped at 60)"},
)
fig.add_hline(y=12, line_dash="dash", annotation_text="12 months")
st.plotly_chart(fig, use_container_width=True)

# ---------------- ranking table
st.subheader("Who is most likely to raise money soon?")
table = view[["ticker", "company", "risk_score", "risk_level", "runway_label", "cash_total_usd",
              "monthly_burn_usd", "share_growth_1y", "return_6m", "cluster"]].copy()
if view.get("stale_data", pd.Series(dtype=bool)).any():
    old = ", ".join(view.loc[view["stale_data"], "ticker"])
    st.warning(f"Latest SEC report is more than 6 months old for: {old}. Their numbers may be out of date.")
table["cash_total_usd"] = table["cash_total_usd"] / 1e6
table["monthly_burn_usd"] = table["monthly_burn_usd"] / 1e6
st.dataframe(
    table,
    hide_index=True,
    use_container_width=True,
    column_config={
        "risk_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%d"),
        "runway_label": "Runway",
        "cash_total_usd": st.column_config.NumberColumn("Cash ($M)", format="%.0f"),
        "monthly_burn_usd": st.column_config.NumberColumn("Burn / month ($M)", format="%.1f"),
        "share_growth_1y": st.column_config.NumberColumn("Share count change 1y", format="percent"),
        "return_6m": st.column_config.NumberColumn("6-month return", format="percent"),
    },
)

# ---------------- company detail
st.subheader("Company detail")
pick = st.selectbox("Choose a company", view["ticker"].sort_values())
if pick:
    row = view[view["ticker"] == pick].iloc[0]
    a, b, c = st.columns(3)
    a.metric("Cash + short-term investments", f"${row['cash_total_usd'] / 1e6:,.0f}M")
    b.metric("Monthly burn", f"${row['monthly_burn_usd'] / 1e6:,.1f}M")
    c.metric("Runway", row["runway_label"])
    h = hist[hist["ticker"] == pick]
    st.plotly_chart(
        px.line(h, x="date", y="cash_usd", markers=True, labels={"cash_usd": "Cash (USD)", "date": ""},
                title=f"{pick}: cash over the last 5 years"),
        use_container_width=True,
    )

with st.expander("How is this calculated?"):
    st.markdown(
        """
- **Cash** = cash & equivalents + short-term and long-term marketable securities, from the latest 10-Q / 10-K (SEC XBRL API).
- **Monthly burn** = operating cash flow over the last 12 months ÷ 12 (last annual report + this year-to-date − same period last year).
- **Runway** = cash ÷ monthly burn.
- **Clusters** = K-Means (k = 4) on runway, cash size, past dilution, 6-month return, volatility and cash / market cap.
- **Risk score** = weighted percentile ranks: runway 50%, past dilution 20%, 6-month return 15%, cash / market cap 15%.
- Limits: burn changes over time, companies can get cash from partnerships, and filings are up to 3 months old.
"""
    )
