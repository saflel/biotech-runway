"""
app.py — the Cash Countdown website (Streamlit).

Run locally with:   streamlit run app.py
"""

import json
import os

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Cash Countdown", page_icon="⏳", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------------------------------------------------------- design
NAVY, BLUE, LIGHT_BLUE = "#0B2F6B", "#1F5FBF", "#6FA8DC"
PURPLE, LIGHT_PURPLE = "#6A3FB5", "#B79CE8"
GREY = "#9AA5B8"
import plotly.graph_objects as go
import plotly.io as pio
_tpl = go.layout.Template(pio.templates["plotly_white"])
_tpl.layout.font = dict(size=15, color="#1B2A4A")
_tpl.layout.title = dict(font=dict(size=20, color="#0B2F6B", weight=800), yref="container", y=0.97, yanchor="top", x=0.01, xanchor="left")
_tpl.layout.margin = dict(t=110, l=60, r=20, b=60)
_tpl.layout.xaxis.title = dict(font=dict(size=16))
_tpl.layout.yaxis.title = dict(font=dict(size=16))
_tpl.layout.legend = dict(font=dict(size=15))
_tpl.layout.hoverlabel = dict(font=dict(size=15))
pio.templates["cashcountdown"] = _tpl
px.defaults.template = "cashcountdown"
px.defaults.color_discrete_sequence = [BLUE, PURPLE, LIGHT_BLUE, LIGHT_PURPLE, NAVY]


def add_html(code: str):
    """Add custom HTML/CSS to the page (st.html where available, else markdown)."""
    if hasattr(st, "html"):
        st.html(code)
    else:
        st.markdown(code, unsafe_allow_html=True)


add_html(f"""
<style>
/* use the full width of the screen, with comfortable margins */
.block-container {{padding: 3.6rem 5rem 3rem 5rem; max-width: 1700px;}}
/* larger, stronger body text everywhere */
html, body, [data-testid="stAppViewContainer"] {{font-size: 18px;}}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {{font-size: 1.12rem; line-height: 1.6; color: #1B2A4A;}}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{font-size: 1.0rem !important; font-weight: 500; color: #4A5D7E !important;}}
[data-testid="stWidgetLabel"] p {{font-size: 1.05rem !important; font-weight: 700 !important; color: {NAVY} !important;}}
[data-testid="stExpander"] summary p {{font-size: 1.2rem !important; font-weight: 800 !important; color: {NAVY} !important;}}
/* header banner */
.hero {{background: {NAVY}; color: #FFFFFF;
        padding: 38px 46px; border-radius: 18px; margin-bottom: 10px;}}
.hero .eyebrow {{font-size: 0.95rem; font-weight: 800; letter-spacing: 0.16em; text-transform: uppercase;
                 color: #C9D9F5; margin-bottom: 8px;}}
.hero h1 {{color: #FFFFFF; font-size: 3.6rem; font-weight: 900; margin: 0 0 8px 0; padding: 0; line-height: 1.1;}}
.hero .lead {{font-size: 1.55rem; font-weight: 600; color: #FFFFFF; margin: 0 0 16px 0;}}
.hero .meta {{font-size: 1.0rem; font-weight: 500; color: #D6E2F8;}}
/* headings */
h2 {{color: {NAVY} !important; font-weight: 850 !important; font-size: 2.1rem !important;}}
h3 {{color: {NAVY} !important; font-weight: 800 !important; font-size: 1.7rem !important;}}
h4 {{color: {NAVY} !important; font-weight: 800 !important; font-size: 1.35rem !important;}}
/* key-number cards */
[data-testid="stMetric"] {{background: #FFFFFF; border: 1px solid #D9E1F0; border-radius: 14px;
                           padding: 20px 24px; box-shadow: 0 1px 3px rgba(11,47,107,0.07);}}
[data-testid="stMetricLabel"] p {{font-size: 1.05rem !important; font-weight: 700 !important; color: #4A5D7E !important;}}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div, [data-testid="stMetricValue"] p {{font-weight: 900 !important; color: {NAVY} !important; font-size: 2.6rem !important; line-height: 1.2;}}
/* tabs */
.stTabs [data-baseweb="tab-list"] {{gap: 10px; border-bottom: 1px solid #D9E1F0;}}
.stTabs [data-baseweb="tab"] {{padding: 12px 22px;}}
.stTabs [data-baseweb="tab"] p {{font-weight: 700; font-size: 1.25rem !important;}}
.stTabs [aria-selected="true"] p {{color: {PURPLE}; font-weight: 900;}}
/* tables and charts as white cards */
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {{background: #FFFFFF; border-radius: 14px;
                           border: 1px solid #D9E1F0; padding: 6px; box-sizing: border-box; max-width: 100%;}}
/* explanation boxes */
.note {{background: #FFFFFF; border: 1px solid #D9E1F0; border-radius: 14px; padding: 22px 26px;
        color: #1B2A4A; line-height: 1.6; font-size: 1.15rem;}}
.note b {{color: {NAVY}; font-weight: 800;}}
[class*="st-key-detail_metrics"] [data-testid="stMetricValue"] p {{font-size: 1.9rem !important;}}
.pill {{display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: 0.95rem; font-weight: 800;
        background: #EEE8FA; color: {PURPLE}; margin: 4px 6px 0 0;}}
.section-gap {{height: 10px;}}
</style>
""")


# ---------------------------------------------------------------- data
DATA_FILES = ["data/runway_scored.csv", "data/cash_history.csv", "data/predictions.csv", "data/history.csv",
              "data/history_extra.csv", "data/predictions_extra.csv",
              "results/model_results.json", "results/importance.csv", "results/lasso_coefficients.csv"]


def files_version():
    """Last-modified time of each data file: changes as soon as new data arrives."""
    return tuple(os.path.getmtime(f) if os.path.exists(f) else 0 for f in DATA_FILES)


@st.cache_data(ttl=3600)  # reloads when the data files change (version below), and at least hourly
def load(version):
    def opt(path, reader):
        return reader(path) if os.path.exists(path) else None

    df = pd.read_csv("data/runway_scored.csv")
    cash_hist = pd.read_csv("data/cash_history.csv", parse_dates=["date"])
    pred = opt("data/predictions.csv", lambda p: pd.read_csv(p, dtype={"cik": str}))
    hist = opt("data/history.csv", lambda p: pd.read_csv(p, dtype={"cik": str}, parse_dates=["date", "cash_date"]))
    res = opt("results/model_results.json", lambda p: json.load(open(p)))
    imp = opt("results/importance.csv", pd.read_csv)
    coef = opt("results/lasso_coefficients.csv", pd.read_csv)
    # Watchlist companies outside the model's SEC universe (extend_history.py)
    hist_x = opt("data/history_extra.csv", lambda p: pd.read_csv(p, dtype={"cik": str}, parse_dates=["date", "cash_date"]))
    pred_x = opt("data/predictions_extra.csv", lambda p: pd.read_csv(p, dtype={"cik": str}))
    return df, cash_hist, pred, hist, res, imp, coef, hist_x, pred_x


df, cash_hist, pred, hist, res, imp, coef, hist_x, pred_x = load(files_version())
EXTRA_CIKS = set(hist_x["cik"]) if hist_x is not None else set()
if hist_x is not None:
    hist = pd.concat([hist, hist_x], ignore_index=True) if hist is not None else hist_x
# pred (US biotech page) stays the model's universe; the watchlist also gets the extras
pred_watch = pd.concat([p for p in (pred, pred_x) if p is not None], ignore_index=True) if (pred is not None or pred_x is not None) else None

# Model probability (random forest) and SEC id for the watchlist companies
if pred_watch is not None and "prob_forest" in pred_watch:
    df = df.merge(pred_watch[["ticker", "cik", "prob_forest"]].drop_duplicates("ticker"), on="ticker", how="left")
    df["prob_pct"] = (df["prob_forest"] * 100).round(0)
else:
    df["prob_pct"], df["cik"] = float("nan"), None

SIGNAL_NAMES = {
    "runway": "Months of cash left", "cash_size": "Cash size", "burn_size": "Monthly burn size",
    "burn_change": "Change in burn vs last year", "rnd_share": "R&D share of spending",
    "dilution_1y": "Share count change (1 year)", "data_age": "Age of latest report",
    "cash_flow_positive": "Cash-flow positive", "burn_change_missing": "Burn history missing",
    "rnd_share_missing": "R&D data missing", "dilution_missing": "Share history missing",
}


def runway_text(r):
    if pd.isna(r):
        return "n/a"
    if r >= 999:
        return "Cash-flow positive"
    if r > 60:
        return "60+ months"
    return f"{r:.1f} months"


def money(x):
    if pd.isna(x):
        return "n/a"
    return f"${x / 1e9:,.2f}B" if abs(x) >= 1e9 else f"${x / 1e6:,.0f}M"


def group_meaning(name: str) -> str:
    if "Burning cash" in name and "falling" in name:
        return "Spending cash with a falling share price: raising money is both likely and costly."
    if "Burning cash" in name:
        return "Spending cash, but investors are positive: a good moment to raise, so a raise is likely."
    if "Well funded" in name:
        return "Years of cash in the bank: little need to raise soon, despite a weaker share price."
    if "Self-funding" in name:
        return "Cash-flow positive (sells products): funds itself and rarely needs new money."
    return ""


# ---------------------------------------------------------------- company detail panel
_DETAIL_N = 0
def company_detail(cik, name, ticker, prob=None, market=None):
    """Detail panel for one company, from the quarterly SEC history (all ~645 companies)."""
    st.markdown(f"#### {name}" + (f"  ·  {ticker}" if isinstance(ticker, str) and ticker else ""))
    h = hist[hist["cik"] == cik].sort_values("date") if (hist is not None and cik) else pd.DataFrame()
    last = h.iloc[-1] if not h.empty else None

    global _DETAIL_N
    _DETAIL_N += 1
    cols = st.container(key=f"detail_metrics_{_DETAIL_N}").columns(5)
    if last is not None:
        cols[0].metric("Cash + investments", money(last["cash_total_usd"]))
        cash_pos = last["monthly_burn_usd"] <= 0
        cols[1].metric("Monthly burn", "None" if cash_pos else money(last["monthly_burn_usd"]),
                       help="None = the company brings in more cash than it spends (cash-flow positive)." if cash_pos else None)
        cols[2].metric("Months of cash left", "No limit" if last["runway_months"] >= 999 else runway_text(last["runway_months"]),
                       help="Cash-flow positive: its cash is not running down." if last["runway_months"] >= 999 else None)
        cols[3].metric("Shares change (1y)",
                       "n/a" if pd.isna(last["share_growth_1y"]) else f"{last['share_growth_1y']:+.0%}")
    elif market is not None:
        cols[0].metric("Cash + investments", money(market["cash_total_usd"]))
        cols[1].metric("Monthly burn", money(market["monthly_burn_usd"]))
        cols[2].metric("Months of cash left", market["runway_label"])
        cols[3].metric("Shares change (1y)",
                       "n/a" if pd.isna(market["share_growth_1y"]) else f"{market['share_growth_1y']:+.0%}")
    cols[4].metric("Chance of raising (6m)", "n/a" if prob is None or pd.isna(prob) else f"{prob:.0f}%")

    if h.empty:
        ch = cash_hist[cash_hist["ticker"] == ticker]
        if not ch.empty:
            st.plotly_chart(px.line(ch, x="date", y="cash_usd", markers=True,
                                    labels={"cash_usd": "Cash + investments (USD)", "date": ""},
                                    title="Cash over the last 5 years"), width="stretch", theme=None)
        st.caption("No quarterly SEC history is available for this company yet "
                   "(it is filed under a different industry code and is added by the weekly update).")
        return

    q = h.drop_duplicates("cash_date", keep="last").copy()
    q["runway_plot"] = q["runway_months"].clip(upper=60)
    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(px.area(q, x="cash_date", y="cash_total_usd", title="Cash + investments",
                            labels={"cash_total_usd": "USD", "cash_date": ""},
                            color_discrete_sequence=[BLUE]).update_layout(margin=dict(t=60)), width="stretch", theme=None)
    f = px.line(q, x="cash_date", y="runway_plot", markers=True, title="Months of cash left (capped at 60)",
                labels={"runway_plot": "Months", "cash_date": ""}, color_discrete_sequence=[PURPLE])
    f.add_hline(y=12, line_dash="dash", line_color=GREY, annotation_text="12 months")
    c2.plotly_chart(f.update_layout(margin=dict(t=60)), width="stretch", theme=None)
    c3.plotly_chart(px.line(q, x="cash_date", y="shares_outstanding", markers=True,
                            title="Shares outstanding",
                            labels={"shares_outstanding": "Shares", "cash_date": ""},
                            color_discrete_sequence=[NAVY]).update_layout(margin=dict(t=60)), width="stretch", theme=None)
    raises = h[h["raised_6m"] == 1]
    text = (f"Quarterly SEC data from {q['cash_date'].min():%b %Y} to {q['cash_date'].max():%b %Y}. "
            f"In {len(raises)} of {h['raised_6m'].notna().sum()} past quarters, the share count rose more "
            "than 10% within the following 6 months. Months of cash are capped at 60; a company that is "
            "cash-flow positive (e.g. after a big partner payment) is shown at 60. "
            "A jump up in shares = new shares issued.")
    sh = q["shares_outstanding"].dropna()
    drops = sh[(sh / sh.shift(1)) < 0.5]
    if not drops.empty:
        text += (f" The sharp fall in shares around {q.loc[drops.index, 'cash_date'].min():%b %Y} "
                 "is a reverse stock split (many old shares merged into one new share), not a buyback. Big "
                 "changes in the charts can also come from a merger: when a private company merges into a listed "
                 "one, the SEC history before the merger belongs to the old listed company.")
    if cik in EXTRA_CIKS:
        text += (" This company is filed under a different SEC industry code, so it was not used to train "
                 "or test the model; its chance of raising comes from the same trained model.")
    st.caption(text)


def selected_row(event):
    """Index of the row the user clicked in a table (or None)."""
    try:
        rows = event.selection.rows
        return rows[0] if rows else None
    except AttributeError:
        return None


# ---------------------------------------------------------------- header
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
    ["📋 Watchlist (XBI index)", "🔎 All US biotechs", "🤖 Model results", "📖 Method"]
)

# =====================================================================  WATCHLIST
with tab_watch:
    with st.expander("ℹ️  What's on the watchlist, and how to read it", expanded=False):
        left, right = st.columns([1, 1.5])
        left.markdown(
            f"""<div class="note">
<b>Which companies?</b> The {len(df)} companies held by the <b>SPDR S&P Biotech ETF (XBI)</b>, the main
index of US-listed biotechs. It covers everything from small clinical-stage companies to large, profitable
drug makers, so it gives a broad and standard definition of "US biotech".<br><br>
<b>What is measured?</b> For each company: how many <b>months of cash</b> it has left (cash and investments
÷ monthly cash burn), how much it has <b>diluted</b> shareholders over the past year, its <b>share price</b>
moves, and the model's <b>chance of raising money</b> in the next 6 months.<br><br>
<b>How to read the chart:</b> each dot is a company; higher = more months of cash, further right = larger
company, bigger dot = more cash. Dots below the dashed line have under a year of cash left.
</div>""", unsafe_allow_html=True)
        with right:
            st.markdown("#### The four groups\nK-Means clustering, numbered from 1 = highest average risk")
            prof = df.groupby("cluster").agg(n=("ticker", "size"), months=("runway_capped", "median"),
                                             dil=("share_growth_1y", "median"), ret=("return_6m", "median"))
            colours = dict(zip(sorted(df["cluster"].unique()), [PURPLE, LIGHT_PURPLE, LIGHT_BLUE, BLUE]))
            gcols = st.columns(2)
            for k, (g, r) in enumerate(prof.iterrows()):
                months = "60+" if r["months"] >= 60 else f"{r['months']:.0f}"
                ret = "n/a" if pd.isna(r["ret"]) else f"{r['ret']:+.0%}"
                gcols[k % 2].markdown(f"""<div class="note" style="border-top: 5px solid {colours[g]}; margin-bottom: 12px;">
<div style="font-size:1.3rem;font-weight:850;color:#0B2F6B;line-height:1.3">{g}</div>
<div style="font-size:1rem;font-weight:700;color:#6A3FB5;margin:2px 0 8px 0">{int(r['n'])} companies</div>
<span style="color:#4A5D7E">{group_meaning(g)}</span><br>
<span class="pill">{months} months of cash</span><span class="pill">shares {r['dil']:+.0%} (1y)</span><span class="pill">price {ret} (6m)</span>
</div>""", unsafe_allow_html=True)

    # filters in a row (instead of a sidebar)
    f1, f2, f3 = st.columns([1, 1, 2])
    max_runway = f1.slider("Max months of cash", 0, 60, 60)
    risk_levels = f2.multiselect("Simple risk level", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    clusters = f3.multiselect("Groups", sorted(df["cluster"].unique()), default=sorted(df["cluster"].unique()))
    view = df[(df["runway_capped"] <= max_runway) & (df["risk_level"].isin(risk_levels))
              & (df["cluster"].isin(clusters))]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Companies shown", len(view))
    c2.metric("Median months of cash", f"{view['runway_capped'].median():.0f}")
    c3.metric("Under 12 months of cash", int((view["runway_months"] < 12).sum()))
    c4.metric("Model: >50% chance of raising", int((view["prob_pct"] > 50).sum()))

    chart_col, top_col = st.columns([2.3, 1])
    with chart_col:
        fig = px.scatter(
            view, x="market_cap_usd", y="runway_capped", color="cluster", size="cash_total_usd",
            hover_name="ticker", hover_data={"company": True, "prob_pct": True, "runway_months": ":.1f"},
            log_x=True, height=540,
            labels={"market_cap_usd": "Market cap (USD, log scale)", "runway_capped": "Months of cash (capped at 60)",
                    "prob_pct": "Chance of raising (%)", "cluster": "Group"},
            # Groups are numbered from 1 = riskiest: purples for the riskier groups, blues for the safer ones.
            color_discrete_map=dict(zip(sorted(df["cluster"].unique()), [PURPLE, LIGHT_PURPLE, LIGHT_BLUE, BLUE])),
            category_orders={"cluster": sorted(df["cluster"].unique())},
            title="Months of cash vs company size",
        )
        fig.add_hline(y=12, line_dash="dash", line_color=GREY, annotation_text="12 months")
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
                          margin=dict(t=90))
        st.plotly_chart(fig, width="stretch", theme=None)
    with top_col:
        top = view.dropna(subset=["prob_pct"]).sort_values("prob_pct", ascending=False).head(10)
        st.markdown("**Top 10: most likely to raise in 6 months**")
        st.dataframe(top[["ticker", "company", "prob_pct"]], hide_index=True, width="stretch", height=480,
                     column_config={"ticker": st.column_config.TextColumn("Ticker", width="small"),
                                    "company": st.column_config.TextColumn("Company", width="medium"),
                                    "prob_pct": st.column_config.ProgressColumn("Chance", min_value=0, width="small",
                                                                                max_value=100, format="%d%%")})

    st.markdown("### All watchlist companies")
    st.caption("Click a row to see the company's details below.")
    table = view[["ticker", "company", "prob_pct", "risk_score", "runway_label", "cash_total_usd",
                  "monthly_burn_usd", "share_growth_1y", "return_6m", "cluster"]].copy()
    table = table.sort_values("prob_pct", ascending=False).reset_index(drop=True)
    table["cash_total_usd"] = table["cash_total_usd"] / 1e6
    table["monthly_burn_usd"] = table["monthly_burn_usd"] / 1e6
    ev = st.dataframe(
        table, hide_index=True, width="stretch", height=420, on_select="rerun", selection_mode="single-row",
        key="watch_table",
        column_config={
            "ticker": "Ticker", "company": "Company", "cluster": "Group",
            "prob_pct": st.column_config.ProgressColumn("Chance of raising (model)", min_value=0, max_value=100, format="%d%%"),
            "risk_score": st.column_config.NumberColumn("Simple risk score", format="%d"),
            "runway_label": "Months of cash",
            "cash_total_usd": st.column_config.NumberColumn("Cash ($M)", format="%.0f"),
            "monthly_burn_usd": st.column_config.NumberColumn("Burn / month ($M)", format="%.1f"),
            "share_growth_1y": st.column_config.NumberColumn("Share count change 1y", format="percent"),
            "return_6m": st.column_config.NumberColumn("Share price change 6m", format="percent"),
        },
    )
    st.caption("Chance of raising = random forest probability that shares outstanding rise more than 10% in the "
               "next 6 months. Blank = not enough SEC data to score the company.")

    i = selected_row(ev)
    if i is not None and i < len(table):
        r = view[view["ticker"] == table.loc[i, "ticker"]].iloc[0]
        st.markdown("### Company detail")
        company_detail(r["cik"] if isinstance(r["cik"], str) else None, r["company"], r["ticker"],
                       prob=r["prob_pct"], market=r)

# =====================================================================  ALL BIOTECHS
with tab_all:
    if pred is None:
        st.info("Model predictions are not available yet.")
    else:
        p = pred.copy()
        p["prob_pct"] = (p["prob_forest"] * 100).round(0)
        p["runway_label"] = p["runway_months"].apply(runway_text)

        st.markdown(f"### Every US-listed pharma & biotech company: {len(p)} companies")
        st.caption("All companies filing with the SEC under SIC codes 2834 (pharmaceutical preparations) and 2836 "
                   "(biological products) with a report in the last quarter, ranked by the random forest's "
                   "probability of raising money in the next 6 months.")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Companies covered", len(p))
        k2.metric("Median months of cash", f"{p['runway_months'].clip(upper=60).median():.0f}")
        k3.metric("Under 12 months of cash", int((p["runway_months"] < 12).sum()))
        k4.metric("Model: >50% chance of raising", int((p["prob_pct"] > 50).sum()))

        g1, g2 = st.columns(2)
        g1.plotly_chart(px.histogram(p, x="prob_pct", nbins=20, title="How likely are companies to raise money?",
                                     labels={"prob_pct": "Chance of raising in 6 months (%)"},
                                     color_discrete_sequence=[PURPLE], height=330).update_layout(yaxis_title="Companies"),
                    width="stretch", theme=None)
        g2.plotly_chart(px.histogram(p.assign(rw=p["runway_months"].clip(upper=60)), x="rw", nbins=20,
                                     title="Months of cash left (60 = 5 years or more)",
                                     labels={"rw": "Months of cash"}, color_discrete_sequence=[BLUE], height=330).update_layout(yaxis_title="Companies"),
                        width="stretch", theme=None)

        s1, s2, s3 = st.columns([2, 1, 1])
        search = s1.text_input("Search by company name or ticker")
        min_prob = s2.slider("Minimum chance of raising (%)", 0, 100, 0)
        max_rw = s3.slider("Max months of cash ", 0, 60, 60)
        q = p[(p["prob_pct"] >= min_prob) & (p["runway_months"].clip(upper=60) <= max_rw)]
        if search:
            s = search.lower()
            q = q[q["name"].str.lower().str.contains(s, na=False) | q["ticker"].fillna("").str.lower().str.contains(s)]
        q = q.sort_values("prob_pct", ascending=False).reset_index(drop=True)

        st.caption(f"{len(q)} companies match. Click a row to see the company's details below.")
        ev2 = st.dataframe(
            q[["ticker", "name", "prob_pct", "runway_label", "date"]], hide_index=True, width="stretch",
            height=420, on_select="rerun", selection_mode="single-row", key="all_table",
            column_config={
                "ticker": "Ticker", "name": "Company",
                "prob_pct": st.column_config.ProgressColumn("Chance of raising", min_value=0, max_value=100, format="%d%%"),
                "runway_label": "Months of cash", "date": "Data as of",
            },
        )
        j = selected_row(ev2)
        if j is not None and j < len(q):
            r = q.loc[j]
            st.markdown("### Company detail")
            company_detail(r["cik"], r["name"], r["ticker"], prob=r["prob_pct"])

# =====================================================================  MODEL RESULTS
with tab_model:
    if res is None:
        st.info("Model results are not available yet.")
    else:
        sp = res["split"]
        st.markdown("### How well does the model predict fundraises?")
        intro, table_col = st.columns([1, 1.2])
        intro.markdown(
            f"""<div class="note">
The models were <b>trained</b> on {sp['train']}, <b>tuned</b> on {sp['validation']}, and <b>tested once</b> on
{sp['test']}: <b>{sp['rows']['test']:,} company-quarters</b> they had never seen.<br><br>
In the test period, <b>{sp['raise_rate_test']:.0%}</b> of company-quarters were followed by a fundraise
(share count up more than 10%) within 6 months.<br><br>
<span class="pill">ROC-AUC</span> 0.5 = coin flip, 1 = perfect.<br>
<span class="pill">Balanced accuracy</span> average hit rate on companies that raised and those that did not.
</div>""", unsafe_allow_html=True)
        perf = pd.DataFrame([
            {"Model": "Baseline: months of cash only", "ROC-AUC": res["baseline"]["test"]["roc_auc"],
             "Balanced accuracy": res["baseline"]["test"]["balanced_accuracy"]},
            {"Model": "LASSO logistic regression", "ROC-AUC": res["lasso"]["test"]["roc_auc"],
             "Balanced accuracy": res["lasso"]["test"]["balanced_accuracy"]},
            {"Model": "Random forest", "ROC-AUC": res["random_forest"]["test"]["roc_auc"],
             "Balanced accuracy": res["random_forest"]["test"]["balanced_accuracy"]},
        ])
        table_col.dataframe(perf.round(3), hide_index=True, width="stretch")
        auc = {m: res[m]["test"]["roc_auc"] for m in ("baseline", "lasso", "random_forest")}
        beat = [name for m, name in (("lasso", "the LASSO"), ("random_forest", "the random forest"))
                if auc[m] > auc["baseline"] + 0.005]
        if len(beat) == 2:
            verdict = "both the LASSO and the random forest beat the simple months-of-cash rule"
        elif beat:
            verdict = f"{beat[0]} beats the simple months-of-cash rule"
        else:
            verdict = "neither model clearly beats the simple months-of-cash rule"
        best = "random forest" if auc["random_forest"] >= auc["lasso"] else "LASSO"
        table_col.markdown(
            f"**Reading:** {verdict}, so the other signals add information beyond months of cash. "
            f"The best model is the **{best}** (ROC-AUC {max(auc['lasso'], auc['random_forest']):.3f} vs "
            f"{auc['baseline']:.3f} for the simple rule). The random forest can also use **combinations** "
            "(e.g. little cash *and* recent dilution), which a straight-line model cannot capture.")

        yearly = pd.DataFrame(res["test_auc_by_year"]).T
        rf_wins = int((yearly["random_forest"] >= yearly[["baseline", "lasso"]].max(axis=1) - 0.001).sum())
        by_year_title = ("Test ROC-AUC by year: the random forest is best (or level) every year"
                         if rf_wins == len(yearly) else
                         f"Test ROC-AUC by year: the random forest is best in {rf_wins} of {len(yearly)} years")
        by = pd.DataFrame(res["test_auc_by_year"]).T.reset_index().rename(columns={"index": "Year"})
        by = by.melt(id_vars="Year", var_name="Model", value_name="ROC-AUC")
        by["Model"] = by["Model"].map({"baseline": "Baseline", "lasso": "LASSO", "random_forest": "Random forest"})
        fig_y = px.line(by, x="Year", y="ROC-AUC", color="Model", markers=True, height=360,
                        title=by_year_title,
                        color_discrete_map={"Baseline": GREY, "LASSO": LIGHT_BLUE, "Random forest": PURPLE})
        fig_y.update_traces(line=dict(width=3))
        fig_y.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None))
        st.plotly_chart(fig_y, width="stretch", theme=None)

        col1, col2 = st.columns(2)
        if imp is not None:
            f = imp[imp["model"] == "random_forest"].copy()
            f["Signal"] = f["signal"].map(SIGNAL_NAMES)
            f = f.sort_values("auc_drop").tail(8)
            col1.plotly_chart(px.bar(f, x="auc_drop", y="Signal", orientation="h", height=380,
                                     labels={"auc_drop": "Drop in AUC when shuffled"},
                                     title="What drives the random forest (permutation importance)",
                                     color_discrete_sequence=[PURPLE]), width="stretch", theme=None)
        if coef is not None:
            c = coef.copy()
            c["Signal"] = c["signal"].map(SIGNAL_NAMES)
            c = c[c["coefficient"] != 0].sort_values("coefficient")
            col2.plotly_chart(px.bar(c, x="coefficient", y="Signal", orientation="h", height=380,
                                     labels={"coefficient": "LASSO coefficient (+ = more likely to raise)"},
                                     title="LASSO: direction of each signal",
                                     color_discrete_sequence=[BLUE]).update_layout(margin=dict(t=60)), width="stretch", theme=None)

# =====================================================================  METHOD
with tab_method:
    m1, m2 = st.columns(2)
    m1.markdown(
        """
### Data
- **Source:** company filings from the SEC (XBRL company facts API) and share prices from Yahoo Finance. The website refreshes automatically every week (GitHub Actions).
- **Watchlist:** the holdings of the SPDR S&P Biotech ETF (XBI).
- **Model universe:** every company filing under SIC codes 2834 (pharmaceutical preparations) and 2836 (biological products) since 2015, **including companies that were later delisted, acquired or went bankrupt** (no survivorship bias).
- **No look-ahead bias:** at each date, the model only uses filings that had already been published.

### Measures
- **Cash** = cash & equivalents + short-term and long-term marketable securities.
- **Monthly burn** = operating cash flow over the last 12 months ÷ 12.
- **Months of cash left (runway)** = cash ÷ monthly burn.
- **Watchlist groups** = K-Means (k = 4) on each company's rank for runway, cash size, past dilution, 6-month share price change, volatility and cash ÷ market cap, named after each group's typical (median) profile.
"""
    )
    m2.markdown(
        """
### Prediction
- **Label:** a company "raises money" if its share count rises more than 10% within the next 6 months (stock splits excluded).
- **Signals:** months of cash, cash size, burn size and its change, R&D share, past dilution, data age, cash-flow positive, ranked across companies at each date.
- **Models:** a months-of-cash-only baseline, a LASSO logistic regression and a random forest, trained 2015 to mid-2021, tuned on H1 2022, tested on 2023–2026.

### Limitations
- Share issues for mergers are counted as fundraises.
- Partner payments (upfronts, milestones) can make burn look artificially low.
- Months of cash ignores debt.
- The watchlist's simple risk score and groups use current market data; the model uses SEC data only.
"""
    )
