"""
fetch_data.py — Step 1: today's numbers for the watchlist companies.

For every ticker in tickers.csv it:
  1. finds the company's CIK number (the SEC's ID for each company),
  2. downloads its financial facts from the free SEC XBRL API,
  3. computes cash, monthly cash burn and runway (months of cash left),
  4. adds market data from Yahoo Finance (price, 6-month return, volatility).

Output: data/runway.csv (one row per company) and data/cash_history.csv.

Run it with:   python fetch_data.py
"""

import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

# The SEC asks every script to identify itself with a name + email.
#  - On your laptop: put "Your Name your@email.com" in a file called
#    sec_user_agent.txt next to this script (it is NOT uploaded to GitHub,
#    so your email stays private, and it survives when you replace this file).
#  - On GitHub Actions: it comes from the SEC_USER_AGENT secret.
def _user_agent() -> str:
    if os.environ.get("SEC_USER_AGENT"):
        return os.environ["SEC_USER_AGENT"].strip()
    if os.path.exists("sec_user_agent.txt"):
        return open("sec_user_agent.txt", encoding="utf-8").read().strip()
    raise SystemExit("Create a file called sec_user_agent.txt containing: Your Name your@email.com")


USER_AGENT = _user_agent()
HEADERS = {"User-Agent": USER_AGENT}


# One shared connection, with automatic retries when the connection drops
# (SSL "EOF" errors, timeouts) or the SEC says "too many requests".
_session = requests.Session()


def sec_get(url: str, tries: int = 6):
    """GET a URL politely: identifies itself, waits between calls, retries on errors."""
    for attempt in range(tries):
        try:
            r = _session.get(url, headers=HEADERS, timeout=60)
            time.sleep(0.12)  # max ~8 requests per second (SEC limit is 10)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.exceptions.HTTPError(f"SEC busy ({r.status_code})")
            return r
        except requests.exceptions.RequestException as e:
            wait = 2 ** attempt
            print(f"    connection problem ({type(e).__name__}), retrying in {wait}s...")
            time.sleep(wait)
    raise SystemExit(f"Could not reach {url} after {tries} tries. Check your internet connection and run again.")

DATA_DIR = "data"
FORMS_OK = {"10-Q", "10-K", "10-Q/A", "10-K/A"}

# XBRL "tags" = the names companies use for each number in their filings.
# Companies don't all use the same tag, so we try several, in order.
CASH_TAGS = [
    "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    "Cash",
]
INVESTMENT_TAGS = [
    "ShortTermInvestments",
    "MarketableSecuritiesCurrent",
    "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
    "DebtSecuritiesAvailableForSaleExcludingAccruedInterestCurrent",
    "AvailableForSaleSecuritiesCurrent",
    "HeldToMaturitySecuritiesCurrent",
    "DebtSecuritiesHeldToMaturityExcludingAccruedInterestCurrent",
    "DebtSecuritiesCurrent",  # used by Xencor
]
# Bonds maturing in more than a year. They can be sold quickly, so analysts
# count them in runway. (We don't use "LongTermInvestments": it can include
# stakes in other companies that are hard to sell.)
LONG_TERM_INVESTMENT_TAGS = [
    "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent",
    "MarketableSecuritiesNoncurrent",
    "DebtSecuritiesAvailableForSaleExcludingAccruedInterestNoncurrent",
    "AvailableForSaleSecuritiesNoncurrent",
    "HeldToMaturitySecuritiesNoncurrent",
    "DebtSecuritiesHeldToMaturityExcludingAccruedInterestNoncurrent",
    "DebtSecuritiesNoncurrent",  # used by Xencor
]
# Some companies don't split their securities into current / non-current:
# they only report one TOTAL. We read those totals too (e.g. Relay, Monte Rosa,
# Aura, uniQure), and a combined "cash + short-term investments" line as a check.
TOTAL_SECURITIES_TAGS = ["MarketableSecurities"]
AFS_TOTAL_TAGS = ["AvailableForSaleSecuritiesDebtSecurities",
                  "DebtSecuritiesAvailableForSaleExcludingAccruedInterest"]
HTM_TOTAL_TAGS = ["HeldToMaturitySecurities",
                  "DebtSecuritiesHeldToMaturityAmortizedCostAfterAllowanceForCreditLoss",
                  "DebtSecuritiesHeldToMaturityExcludingAccruedInterestAfterAllowanceForCreditLoss"]
CASH_PLUS_SHORT_TERM_TAGS = ["CashCashEquivalentsAndShortTermInvestments"]
TAG_GROUPS = {"current": INVESTMENT_TAGS, "noncurrent": LONG_TERM_INVESTMENT_TAGS,
              "total": TOTAL_SECURITIES_TAGS, "afs": AFS_TOTAL_TAGS, "htm": HTM_TOTAL_TAGS,
              "cash_sti": CASH_PLUS_SHORT_TERM_TAGS, "assets": ["Assets"],
              "assets_current": ["AssetsCurrent"], "lti": ["LongTermInvestments"]}


def share_rows(facts: dict) -> pd.DataFrame:
    """Every share count ever filed: columns end, val, filed, prio.
    1. the cover-page count (dei) - the main source;
    2. the balance-sheet count (us-gaap CommonStockSharesOutstanding, mostly yearly);
    3. the average share count of the quarter (WeightedAverageNumberOfSharesOutstandingBasic).
    Some companies stop filling in the cover-page count (e.g. Annexon after 2022,
    Regeneron), so a lower source is used wherever no higher one has a value
    within 120 days."""
    sources = [("dei", "EntityCommonStockSharesOutstanding"),
               ("us-gaap", "CommonStockSharesOutstanding"),
               ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic")]
    out = None
    for prio, (tax, tag) in enumerate(sources):
        try:
            d = pd.DataFrame(facts["facts"][tax][tag]["units"]["shares"])
        except (KeyError, TypeError):
            continue
        d = d[d["form"].isin(FORMS_OK) & (d["val"] > 0)]
        if "start" in d.columns:   # the average: keep quarters only (about 3 months long)
            days = (pd.to_datetime(d["end"]) - pd.to_datetime(d["start"])).dt.days
            d = d[days.between(80, 100)] if prio == 2 else d
        if d.empty:
            continue
        d = d.assign(end=pd.to_datetime(d["end"]), filed=pd.to_datetime(d["filed"]), prio=prio)
        d = d[["end", "val", "filed", "prio"]]
        if out is not None:   # only fill the gaps of the better sources
            have = np.sort(out["end"].drop_duplicates().values)
            idx = np.searchsorted(have, d["end"].values)
            prev = have[np.clip(idx - 1, 0, len(have) - 1)]
            nxt = have[np.clip(idx, 0, len(have) - 1)]
            gap = np.minimum(abs(d["end"].values - prev), abs(nxt - d["end"].values))
            d = d[gap > np.timedelta64(120, "D")]
        out = d if out is None else pd.concat([out, d], ignore_index=True)
    if out is None:
        return pd.DataFrame(columns=["end", "val", "filed", "prio"])
    out["val"] = out["val"].astype(float)
    out = out.sort_values(["end", "filed"])
    # The sources do not count exactly the same thing (the average count also includes
    # pre-funded warrants). A dip of 5-40% exactly where the source changes is such a
    # mismatch, not a real fall (e.g. Annexon 130M -> 109M in 2024), so drop that point.
    first = out.drop_duplicates("end")
    drop, last_val, last_prio = set(), None, None
    for end, val, prio in zip(first["end"], first["val"], first["prio"]):
        if last_val and prio != last_prio and 0.6 <= val / last_val < 0.95:
            drop.add(end)
            continue
        last_val, last_prio = val, prio
    # A units mistake on one filing (e.g. Corvus, May 2024: 62,551 instead of 62,551,281
    # shares) is 20x+ off both neighbours: drop it.
    v = first[~first["end"].isin(drop)]
    vals, ends = v["val"].tolist(), v["end"].tolist()
    for i in range(1, len(vals) - 1):
        lo, hi = min(vals[i - 1], vals[i + 1]), max(vals[i - 1], vals[i + 1])
        if vals[i] < 0.05 * lo or vals[i] > 20 * hi:
            drop.add(ends[i])
    return out[~out["end"].isin(drop)]


def is_split_step(ratio: float) -> bool:
    """A jump in the share count between two filings that is really a stock split:
    - a fall of more than 40% = a reverse split (biotechs almost never buy back that much)
    - exactly x2, x3, x4... = a forward split."""
    return ratio < 0.6 or (ratio >= 1.9 and abs(ratio - round(ratio)) < 0.02)


def split_adjusted_path(values) -> list:
    """Cumulative growth along a series of share counts, ignoring split steps.
    Returns one value per point: 1.0 at the start, e.g. 1.5 = +50% new shares."""
    path, g = [1.0], 1.0
    for a, b in zip(values[:-1], values[1:]):
        if a > 0 and b > 0 and not is_split_step(b / a):
            g *= b / a
        path.append(g)
    return path


def totals_include_cash(cash_tab: pd.DataFrame, tabs: dict) -> bool:
    """Does this company's securities TOTAL also contain its cash equivalents?
    Checked on the dates where the company reports both the total and the
    current / non-current split (e.g. BioMarin: total = cash + all investments)."""
    def series(df):
        if df is None or df.empty:
            return pd.Series(dtype=float)
        order = "filed" if "filed" in df.columns else "end"
        return df.sort_values(order).drop_duplicates("end", keep="last").set_index("end")["val"].astype(float)
    t = pd.DataFrame({"cash": series(cash_tab), "cur": series(tabs.get("current")),
                      "nc": series(tabs.get("noncurrent")), "tot": series(tabs.get("total")),
                      "afs": series(tabs.get("afs")), "htm": series(tabs.get("htm"))}).fillna(0)
    if t.empty:
        return False
    t["totals"] = t[["tot"]].max(axis=1).combine(t["afs"] + t["htm"], max)
    t = t[(t["cur"] + t["nc"] > 0) & (t["totals"] > 0) & (t["cash"] > 0)]
    inc = (t["totals"] - (t["cash"] + t["cur"] + t["nc"])).abs() <= 0.02 * t["totals"]
    exc = (t["totals"] - (t["cur"] + t["nc"])).abs() <= 0.02 * t["totals"]
    return bool(inc.sum() > exc.sum())


def investments_missing(prev: tuple, cur: tuple) -> bool:
    """(total, investments, current assets) at the previous good quarter and now.
    True when the investments seem to have vanished from the SEC data only: the company
    used its own custom labels that quarter (e.g. Fate, Neurocrine, Omeros). Then the
    total drops a lot while current assets hardly do (real spending lowers both)."""
    p_tot, p_inv, p_ac = prev
    c_tot, c_inv, c_ac = cur
    if p_ac <= 0 or c_ac <= 0 or p_tot <= 0:
        return False
    fall = p_tot - c_tot
    if fall <= 0.3 * p_tot or fall <= 2 * max(p_ac - c_ac, 0):
        return False
    return p_inv > 0.25 * p_tot and c_inv < 0.3 * p_inv


def combine_cash(cash: float, get, totals_include_cash: bool = False) -> tuple:
    """Cash + investments at one balance-sheet date, robust to how a company tags them.
    get(group) returns that tag group's value at the date (0 if not reported).
    Returns (current investments, non-current investments, total cash + investments)."""
    current, noncurrent = get("current"), get("noncurrent")
    ac = get("assets_current")
    # "LongTermInvestments" can hold anything (e.g. stakes in other companies), so it only
    # counts when the company's bond holdings in total cover it (e.g. MapLight 2026).
    lti = get("lti")
    if noncurrent == 0 and lti > 0 and get("afs") + get("htm") >= 0.95 * (current + lti):
        noncurrent = lti
    total = cash + current + noncurrent
    cash_sti = get("cash_sti")
    if cash_sti > 0:
        # The company reports "cash + short-term investments" itself: use it.
        # Some companies (e.g. Precigen, Cytokinetics) put their long-term investments
        # in this figure too: if it already covers cash + all investments, or is larger
        # than all current assets, don't add the long-term investments twice.
        already_all = noncurrent > 0 and (cash_sti >= 0.97 * total or (ac > 0 and cash_sti > 1.02 * ac))
        total = max(total, cash_sti) if already_all else max(total, cash_sti + noncurrent)
    elif current + noncurrent == 0:
        # No current / non-current split at all: the company may only report a TOTAL
        # of its securities (e.g. Relay, Aura, uniQure). We only use such totals here,
        # because they often also include cash equivalents (money-market funds), which
        # would otherwise be counted twice.
        totals = max(get("total"), get("afs") + get("htm"))
        if totals > 0 and (totals_include_cash or abs(totals - cash) <= 0.01 * totals):
            # the total already contains the cash (e.g. BioMarin 2026): don't add it twice
            total = max(cash, totals)
        elif totals > 0:
            total = cash + totals
            assets = get("assets")
            if assets > 0 and total > assets:   # impossible: the total includes the cash
                total = max(cash, totals)
    elif not totals_include_cash:
        # The split covers only part of the securities (e.g. Ginkgo 2025: $13M current,
        # $205M in total): use the total when it still fits within current assets.
        totals = max(get("total"), get("afs") + get("htm"))
        if totals > 3 * (current + noncurrent) and ac > 0 and cash + totals <= 1.02 * ac + noncurrent:
            total = cash + totals
    # Safety net 1: the short-term part can't be far above ALL current assets
    # (e.g. PMGC tags $113M of cash with $17M of current assets).
    if ac > 0 and total - noncurrent > 1.5 * ac:
        total = ac + noncurrent
    # Safety net: cash + investments can never exceed the company's total assets
    # (this also catches filings with a units mistake).
    assets = get("assets")
    if assets > 0:
        total = min(total, assets)
    return max(total - cash - noncurrent, 0.0), noncurrent, total


OPERATING_CF_TAGS = ["NetCashProvidedByUsedInOperatingActivities",
                     # older filings (e.g. Histogenics, now Ocugen) used this name
                     "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]
RND_TAGS = ["ResearchAndDevelopmentExpense"]


# ---------------------------------------------------------------- SEC helpers
def load_cik_map() -> dict:
    """Ticker -> 10-digit CIK, from the SEC's public list of all companies."""
    url = "https://www.sec.gov/files/company_tickers.json"
    data = sec_get(url).json()
    return {row["ticker"].upper(): str(row["cik_str"]).zfill(10) for row in data.values()}


def get_company_facts(cik: str):
    """All XBRL facts a company has ever reported (one big JSON)."""
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    r = sec_get(url)
    if r.status_code != 200:
        return None
    return r.json()


def facts_table(facts: dict, tag: str, taxonomy: str = "us-gaap", unit: str = "USD") -> pd.DataFrame:
    """Turn one tag of the JSON into a clean table: start, end, val, filed."""
    try:
        rows = facts["facts"][taxonomy][tag]["units"][unit]
    except KeyError:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df = df[df["form"].isin(FORMS_OK)].copy()
    if df.empty:
        return df
    df["end"] = pd.to_datetime(df["end"])
    df["filed"] = pd.to_datetime(df["filed"])
    if "start" in df.columns:
        df["start"] = pd.to_datetime(df["start"])
    # The same period is often repeated in later filings: keep the latest filing.
    key = ["start", "end"] if "start" in df.columns else ["end"]
    df = df.sort_values("filed").drop_duplicates(subset=key, keep="last")
    return df.sort_values("end")


def first_available(facts: dict, tags: list, positive: bool = False, **kw) -> pd.DataFrame:
    """Try each tag; return the one with the most recent data.
    positive=True ignores zero values (some companies tag 0 under one cash name
    and the real amount under another, e.g. MAIA, Apimeds)."""
    best = pd.DataFrame()
    for tag in tags:
        df = facts_table(facts, tag, **kw)
        if positive and not df.empty:
            df = df[df["val"] > 0]
        if not df.empty and (best.empty or df["end"].max() > best["end"].max()):
            best = df
    return best


def value_at(df: pd.DataFrame, date) -> float:
    """Value of an 'instant' fact (e.g. a balance) at an exact date, else 0."""
    if df.empty:
        return 0.0
    match = df[df["end"] == date]
    return float(match["val"].iloc[-1]) if not match.empty else 0.0


def latest_flow_per_month(df: pd.DataFrame):
    """
    Cash-flow numbers in 10-Qs are 'year to date' (3, 6 or 9 months),
    so we take the most recent period and divide by its length in months.
    Returns (value per month, period end date).
    """
    if df.empty or "start" not in df.columns:
        return np.nan, pd.NaT
    df = df.dropna(subset=["start"]).copy()
    df["months"] = (df["end"] - df["start"]).dt.days / 30.44
    df = df[(df["months"] > 2) & (df["months"] < 13)]
    if df.empty:
        return np.nan, pd.NaT
    last_end = df["end"].max()
    latest = df[df["end"] == last_end].sort_values("months").iloc[-1]  # longest period
    return float(latest["val"]) / latest["months"], last_end


def trailing_12m_per_month(df: pd.DataFrame):
    """
    Better version: the LAST 12 MONTHS of cash flow, divided by 12.
    This smooths out one-off payments (e.g. a big upfront from a partner).

        last 12 months = last annual report
                       + this year's year-to-date
                       - the same year-to-date period last year

    Falls back to latest_flow_per_month() when a piece is missing.
    """
    if df.empty or "start" not in df.columns:
        return np.nan, pd.NaT
    d = df.dropna(subset=["start"]).copy()
    d["months"] = (d["end"] - d["start"]).dt.days / 30.44
    d = d[(d["months"] > 2) & (d["months"] < 13)]
    if d.empty:
        return np.nan, pd.NaT
    last_end = d["end"].max()
    latest = d[d["end"] == last_end].sort_values("months").iloc[-1]
    if latest["months"] > 11:  # latest report is already a full year (10-K)
        return float(latest["val"]) / 12, last_end

    annual = d[(d["months"] > 11) & ((d["end"] - latest["start"]).dt.days.abs() <= 7)]
    prior = d[
        ((d["end"] - (latest["end"] - pd.Timedelta(days=365))).dt.days.abs() <= 10)
        & ((d["months"] - latest["months"]).abs() < 0.5)
    ]
    if annual.empty or prior.empty:
        return latest_flow_per_month(df)
    ttm = float(annual["val"].iloc[-1]) + float(latest["val"]) - float(prior["val"].iloc[-1])
    return ttm / 12, last_end


def summarise_company(facts: dict) -> dict:
    """The core finance logic: cash, burn, runway, dilution for one company."""
    cash_df = first_available(facts, CASH_TAGS, positive=True)
    if cash_df.empty:
        return {}
    cash_date = cash_df["end"].max()
    cash = value_at(cash_df, cash_date)
    tabs = {g: first_available(facts, tags) for g, tags in TAG_GROUPS.items()}
    investments, long_term_inv, cash_total = combine_cash(
        cash, lambda g: value_at(tabs[g], cash_date), totals_include_cash(cash_df, tabs))

    ocf_per_month, ocf_end = trailing_12m_per_month(first_available(facts, OPERATING_CF_TAGS))
    rnd_per_month, _ = trailing_12m_per_month(first_available(facts, RND_TAGS))
    monthly_burn = -ocf_per_month if not np.isnan(ocf_per_month) else np.nan

    if np.isnan(monthly_burn):
        runway = np.nan
    elif monthly_burn <= 0:
        runway = 999.0  # cash-flow positive: not burning cash
    else:
        runway = cash_total / monthly_burn

    # Shares outstanding now vs ~1 year ago = how much the company has diluted.
    shares = share_rows(facts)
    if not shares.empty:   # ignore pre-IPO share counts (before the first balance sheet)
        shares = shares[shares["end"] >= cash_df["end"].min() - pd.Timedelta(days=31)]
    shares = shares.sort_values("filed").drop_duplicates("end", keep="last").sort_values("end")
    # a share count older than ~6.5 months before the balance sheet is too stale to use
    if not shares.empty and cash_date is not None and shares["end"].max() < cash_date - pd.Timedelta(days=200):
        shares = shares.iloc[0:0]
    shares_now, share_growth = np.nan, np.nan
    if not shares.empty:
        shares_now = float(shares["val"].iloc[-1])
        year_ago = shares[shares["end"] <= shares["end"].max() - pd.Timedelta(days=330)]
        if not year_ago.empty and year_ago["val"].iloc[-1] > 0:
            # growth since a year ago, step by step, ignoring stock splits
            last_year = shares[shares["end"] >= year_ago["end"].iloc[-1]]["val"].astype(float).tolist()
            share_growth = split_adjusted_path(last_year)[-1] - 1

    return {
        "company": facts.get("entityName", ""),
        "cash_date": cash_date.date(),
        "cash_usd": cash,
        "investments_usd": investments,
        "long_term_investments_usd": long_term_inv,
        "cash_total_usd": cash_total,
        "monthly_burn_usd": monthly_burn,
        "monthly_rnd_usd": rnd_per_month,
        "runway_months": round(runway, 1) if not np.isnan(runway) else runway,
        # Reports older than ~6 months may mean the company stopped filing
        # (acquired, delisted, bankrupt) - we flag them in the app.
        "data_age_days": (pd.Timestamp.now().normalize() - cash_date).days,
        "shares_outstanding": shares_now,
        "share_growth_1y": share_growth,
    }


def cash_history(facts: dict) -> pd.DataFrame:
    """Cash + all marketable investments at every reporting date (for the app's chart)."""
    cash_df = first_available(facts, CASH_TAGS, positive=True)
    if cash_df.empty:
        return pd.DataFrame()
    out = cash_df[["end", "val"]].rename(columns={"end": "date", "val": "cash_usd"})
    tables = {g: first_available(facts, tags) for g, tags in TAG_GROUPS.items()}
    inc = totals_include_cash(cash_df, tables)
    out["cash_usd"] = [combine_cash(c, lambda g: value_at(tables[g], d), inc)[2]
                       for d, c in zip(out["date"], out["cash_usd"])]
    return out[out["date"] >= out["date"].max() - pd.Timedelta(days=5 * 365)]


# ---------------------------------------------------------------- market data
def market_data(ticker: str) -> dict:
    """Price, 6-month return and 1-year volatility from Yahoo Finance."""
    import yfinance as yf

    try:
        hist = yf.Ticker(ticker).history(period="1y")["Close"].dropna()
    except Exception:
        return {}
    if len(hist) < 130:
        return {}
    daily = hist.pct_change().dropna()
    return {
        "price": float(hist.iloc[-1]),
        "return_6m": float(hist.iloc[-1] / hist.iloc[-126] - 1),
        "volatility_1y": float(daily.std() * np.sqrt(252)),
    }


# ---------------------------------------------------------------- main
def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    tickers = pd.read_csv("tickers.csv")["ticker"].str.upper().str.strip().tolist()
    cik_map = load_cik_map()

    rows, histories = [], []
    for i, t in enumerate(tickers, 1):
        cik = cik_map.get(t)
        if cik is None:
            print(f"[{i}/{len(tickers)}] {t}: not found at the SEC (foreign filer?) — skipped")
            continue
        facts = get_company_facts(cik)
        time.sleep(0.15)  # the SEC allows max 10 requests per second
        if not facts:
            print(f"[{i}/{len(tickers)}] {t}: no XBRL data — skipped")
            continue
        summary = summarise_company(facts)
        if not summary:
            print(f"[{i}/{len(tickers)}] {t}: no cash data — skipped")
            continue
        summary.update(market_data(t))
        summary["ticker"] = t
        rows.append(summary)
        h = cash_history(facts)
        h["ticker"] = t
        histories.append(h)
        print(f"[{i}/{len(tickers)}] {t}: runway {summary['runway_months']:.1f} months")

    df = pd.DataFrame(rows)
    # If Yahoo Finance failed for every company, these columns are missing: add them empty.
    for col in ("price", "return_6m", "volatility_1y"):
        if col not in df.columns:
            df[col] = np.nan
    if df["price"].isna().all():
        print("WARNING: no share prices from Yahoo Finance. Try: pip install --upgrade yfinance")
    df["market_cap_usd"] = df["price"] * df["shares_outstanding"]
    df["cash_to_mcap"] = df["cash_total_usd"] / df["market_cap_usd"]
    df["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    df.to_csv(f"{DATA_DIR}/runway.csv", index=False)
    pd.concat(histories).to_csv(f"{DATA_DIR}/cash_history.csv", index=False)
    print(f"Saved {len(df)} companies to {DATA_DIR}/runway.csv")


if __name__ == "__main__":
    main()
