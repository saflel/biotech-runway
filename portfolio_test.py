"""
portfolio_test.py — Step 7: does the model's warning show up in share prices?

Idea: a company that has to sell new shares usually sees its share price fall
(new shares dilute existing owners, and are often sold at a discount). So if
the model is useful, the companies it flags as most likely to raise money
should do worse on the stock market than the ones it rates safest.

Test (on the model's TEST period only, 2023-2026, never used for training):
  * every quarter-end, sort the companies by the random forest's probability
    of raising money, using only information known on that date;
  * split them into 5 equal groups (quintiles): Q1 = safest ... Q5 = riskiest;
  * hold each group, equally weighted, for the next 3 months, then re-sort
    (non-overlapping periods; 6 months as a robustness check);
  * compare Q5 with Q1, with the months-of-cash-only baseline, and with XBI.

Run it in two steps:
  python portfolio_test.py download   # share prices from Yahoo Finance (GitHub Actions)
  python portfolio_test.py            # the test itself -> results/portfolio_*.csv / .json
"""

import json
import sys

import numpy as np
import pandas as pd

PRED_FILE = "results/test_predictions.csv"
PRICE_FILE = "data/prices_quarterly.csv"
BENCHMARK = "XBI"
CLIP = 3.0   # cap a single stock's return at +300% so one micro-cap can't dominate a group mean


def quarter_ends(start, end):
    return pd.date_range(start, end, freq="QE")


# ---------------------------------------------------------------- 1. download
def download():
    import yfinance as yf
    t = pd.read_csv(PRED_FILE)
    tickers = sorted(set(t["ticker"].dropna().str.upper()) | {BENCHMARK})
    start = pd.Timestamp(t["date"].min()) - pd.Timedelta(days=10)
    dates = quarter_ends(start, pd.Timestamp.today())
    rows = []
    for i in range(0, len(tickers), 80):
        chunk = tickers[i:i + 80]
        px = yf.download(chunk, start=start.date().isoformat(), interval="1d",
                         auto_adjust=True, progress=False, group_by="column", threads=True)
        close = px["Close"] if isinstance(px.columns, pd.MultiIndex) else px[["Close"]].rename(columns={"Close": chunk[0]})
        close = close.sort_index()
        for d in dates:
            # last trading day on or before the quarter-end (not older than 10 days)
            c = close[(close.index <= d) & (close.index > d - pd.Timedelta(days=10))]
            if c.empty:
                continue
            last = c.ffill().iloc[-1]
            for tk, v in last.dropna().items():
                rows.append({"date": d.date(), "ticker": tk, "close": float(v)})
        print(f"prices: {min(i + 80, len(tickers))}/{len(tickers)} tickers")
    out = pd.DataFrame(rows)
    out.to_csv(PRICE_FILE, index=False)
    print(f"Saved {len(out)} quarter-end prices for {out['ticker'].nunique()} tickers to {PRICE_FILE}")


# ---------------------------------------------------------------- 2. the test
def forward_returns(prices: pd.DataFrame, quarters: int) -> pd.DataFrame:
    p = prices.pivot(index="date", columns="ticker", values="close").sort_index()
    fwd = p.shift(-quarters) / p - 1
    return fwd.stack().rename("ret").reset_index()


def group_returns(pred, rets, score, ascending_risk=True, n_groups=5):
    """Mean return of each quintile at each date. score: higher = riskier."""
    d = pred.merge(rets, on=["date", "ticker"], how="inner").dropna(subset=["ret", score])
    d["ret_c"] = d["ret"].clip(upper=CLIP)
    out = []
    for date, g in d.groupby("date"):
        if len(g) < n_groups * 5:
            continue
        g = g.assign(q=pd.qcut(g[score].rank(method="first"), n_groups, labels=range(1, n_groups + 1)))
        for q, gg in g.groupby("q", observed=True):
            out.append({"date": date, "group": int(q), "n": len(gg),
                        "mean_ret": gg["ret_c"].mean(), "median_ret": gg["ret"].median(),
                        "raise_rate": gg["raised_6m"].mean()})
    return pd.DataFrame(out)


def summarise(g: pd.DataFrame, bench: pd.Series, periods_per_year: float) -> dict:
    wide = g.pivot(index="date", columns="group", values="mean_ret").sort_index()
    top, bottom = wide.columns.max(), wide.columns.min()
    ls = wide[bottom] - wide[top]      # long the safest, short the riskiest
    s = {
        "periods": int(len(wide)),
        "avg_companies_per_group": round(float(g["n"].mean()), 1),
        "mean_return_per_period": {f"Q{c}": round(float(wide[c].mean()), 4) for c in wide.columns},
        "median_stock_return_per_period": {f"Q{c}": round(float(g[g.group == c]["median_ret"].mean()), 4) for c in wide.columns},
        "raise_rate": {f"Q{c}": round(float(g[g.group == c]["raise_rate"].mean()), 4) for c in wide.columns},
        "cumulative_return": {f"Q{c}": round(float((1 + wide[c]).prod() - 1), 4) for c in wide.columns},
        "safest_minus_riskiest": {
            "mean_per_period": round(float(ls.mean()), 4),
            "annualised": round(float((1 + ls.mean()) ** periods_per_year - 1), 4),
            "t_stat": round(float(ls.mean() / (ls.std(ddof=1) / np.sqrt(len(ls)))), 2) if len(ls) > 1 else None,
            "hit_rate": round(float((ls > 0).mean()), 4),
        },
    }
    if bench is not None and not bench.empty:
        b = bench.reindex(wide.index)
        s["benchmark_XBI"] = {"mean_return_per_period": round(float(b.mean()), 4),
                              "cumulative_return": round(float((1 + b).prod() - 1), 4)}
        s["riskiest_minus_XBI_per_period"] = round(float((wide[top] - b).mean()), 4)
        s["safest_minus_XBI_per_period"] = round(float((wide[bottom] - b).mean()), 4)
    return s


def run():
    pred = pd.read_csv(PRED_FILE)
    pred["date"] = pd.to_datetime(pred["date"])
    pred["ticker"] = pred["ticker"].str.upper()
    pred["short_runway"] = -pred["runway_months"].clip(upper=60).fillna(60)   # baseline: less cash = riskier
    prices = pd.read_csv(PRICE_FILE, parse_dates=["date"])
    prices["ticker"] = prices["ticker"].str.upper()

    results, tables = {"coverage": {}}, []
    for horizon, label, ppy in [(1, "3m", 4), (2, "6m", 2)]:
        rets = forward_returns(prices, horizon)
        bench = rets[rets["ticker"] == BENCHMARK].set_index("date")["ret"]
        if horizon == 2:   # 6-month holding: use every other quarter so periods don't overlap
            keep = sorted(pred["date"].unique())[::2]
            p = pred[pred["date"].isin(keep)]
        else:
            p = pred
        for score, name in [("prob_forest", "random_forest"), ("prob_lasso", "lasso"), ("short_runway", "baseline_runway")]:
            g = group_returns(p, rets, score)
            if g.empty:
                continue
            results[f"{name}_{label}"] = summarise(g, bench, ppy)
            tables.append(g.assign(model=name, horizon=label))
        m = p.merge(rets, on=["date", "ticker"], how="left")
        results["coverage"][label] = {"company_quarters": int(len(p)),
                                      "with_ticker": int(p["ticker"].notna().sum()),
                                      "with_price_return": int(m["ret"].notna().sum())}

    # Sanity check: did companies that actually raised money do worse?
    rets3 = forward_returns(prices, 2)
    m = pred.merge(rets3, on=["date", "ticker"]).dropna(subset=["ret", "raised_6m"])
    results["actual_raisers_vs_not_6m"] = {
        "raised_mean": round(float(m[m.raised_6m == 1]["ret"].clip(upper=CLIP).mean()), 4),
        "not_raised_mean": round(float(m[m.raised_6m == 0]["ret"].clip(upper=CLIP).mean()), 4),
        "raised_median": round(float(m[m.raised_6m == 1]["ret"].median()), 4),
        "not_raised_median": round(float(m[m.raised_6m == 0]["ret"].median()), 4),
        "n_raised": int((m.raised_6m == 1).sum()), "n_not": int((m.raised_6m == 0).sum())}

    pd.concat(tables).to_csv("results/portfolio_groups.csv", index=False)
    with open("results/portfolio_summary.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    r = results.get("random_forest_3m", {})
    print(json.dumps(r, indent=2))
    print("Saved results/portfolio_groups.csv and results/portfolio_summary.json")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "download":
        download()
    run()
