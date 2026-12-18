"""
build_history.py — Step 3b: the historical dataset the models learn from.

For every company in data/universe.csv and every quarter-end since 2015, it
computes the signals AS THEY WERE KNOWN ON THAT DATE, and the label:
did the company raise money in the following 6 months?

Course rules it follows (Sessions 2 and 3):
  * No look-ahead bias: at each date, only filings already FILED are used
    (a September balance sheet published in November is unknown in October).
    Later corrections (restatements) are ignored until they were filed.
  * No survivorship bias: companies that later disappeared stay in the data.
  * The label uses the future (that is the point), but features never do.

Label: raised_6m = 1 if shares outstanding rise by more than 10% within the
next 6 months (a new share issue), 0 if not, empty if unknown (the company
stopped reporting). Obvious stock splits (x2, x3, ...) are not counted.

Output: data/history.csv  (one row per company per quarter)
SEC downloads are cached in data/raw/ so a second run is fast.

Run it with:   python build_history.py      (first run: about 15-30 minutes)
"""

import datetime as dt
import gzip
import json
import os
import time

import numpy as np
import pandas as pd
import requests

import fetch_data as fd

RAW_DIR = "data/raw"
FIRST_DATE = "2015-03-31"
LABEL_MONTHS = 6
RAISE_THRESHOLD = 0.10      # +10% shares = a fundraise
MAX_DATA_AGE_DAYS = 200     # older than this: the company has stopped reporting


# ---------------------------------------------------------------- download
def company_facts(cik: str) -> dict:
    """Company facts from the SEC, cached on disk (compressed)."""
    os.makedirs(RAW_DIR, exist_ok=True)
    path = f"{RAW_DIR}/{cik}.json.gz"
    if os.path.exists(path):
        with gzip.open(path, "rt") as f:
            return json.load(f)
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    r = fd.sec_get(url)  # retries automatically if the connection drops
    facts = r.json() if r.status_code == 200 else {}
    with gzip.open(path, "wt") as f:
        json.dump(facts, f)
    return facts


# ---------------------------------------------------------------- tables
def raw_table(facts: dict, tags: list, taxonomy: str = "us-gaap", unit: str = "USD"):
    """Every value ever filed for these tags (no de-duplication yet), with the
    tag's priority (0 = preferred) and the date it was filed."""
    parts = []
    for prio, tag in enumerate(tags):
        try:
            rows = facts["facts"][taxonomy][tag]["units"][unit]
        except (KeyError, TypeError):
            continue
        d = pd.DataFrame(rows)
        d = d[d["form"].isin(fd.FORMS_OK)]
        if d.empty:
            continue
        d = d.assign(prio=prio)
        parts.append(d)
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    d["end"] = pd.to_datetime(d["end"])
    d["filed"] = pd.to_datetime(d["filed"])
    if "start" in d.columns:
        d["start"] = pd.to_datetime(d["start"])
    return d[[c for c in ("start", "end", "val", "filed", "prio") if c in d.columns]]


def as_of(d: pd.DataFrame, t) -> pd.DataFrame:
    """What was known at date t: filings up to t only; for each period keep the
    preferred tag, then the most recent filing (a restatement filed before t)."""
    if d.empty:
        return d
    d = d[d["filed"] <= t]
    if d.empty:
        return d
    key = ["start", "end"] if "start" in d.columns else ["end"]
    d = d.sort_values(["prio", "filed"], ascending=[True, False]).drop_duplicates(key)
    return d.sort_values("end")


def value_on(d: pd.DataFrame, date) -> float:
    if d.empty:
        return 0.0
    m = d[d["end"] == date]
    return float(m["val"].iloc[0]) if not m.empty else 0.0


def is_split(ratio: float) -> bool:
    """Share count exactly x2, x3, x4... is almost certainly a stock split."""
    return ratio >= 1.9 and abs(ratio - round(ratio)) < 0.02


# ---------------------------------------------------------------- one company
def company_rows(facts: dict, dates) -> list:
    cash = raw_table(facts, fd.CASH_TAGS)
    if not cash.empty:   # ignore zeros: some companies tag 0 under one cash name and the real amount under another
        cash = cash[cash["val"] > 0]
    if cash.empty:
        return []
    inv_tables = {g: raw_table(facts, tags) for g, tags in fd.TAG_GROUPS.items()}
    # how this company tags its securities total (a tagging habit, not future information)
    inc_cash = fd.totals_include_cash(cash, inv_tables)
    ocf = raw_table(facts, fd.OPERATING_CF_TAGS)
    rnd = raw_table(facts, fd.RND_TAGS)
    shares = fd.share_rows(facts)   # cover-page count, with balance-sheet count as a fallback
    # Share counts from before the company's first balance sheet are pre-IPO figures
    # (e.g. Hemab: 0.9M common shares before its 2026 IPO, 46.7M after): ignore them.
    if not shares.empty:
        shares = shares[shares["end"] >= cash["end"].min() - pd.Timedelta(days=31)]
    # For the LABEL (hindsight is allowed): one share count per date, latest filing.
    shares_all = (shares.sort_values("filed").drop_duplicates("end", keep="last").sort_values("end")
                  if not shares.empty else shares)

    rows, good = [], {}   # good: cash_date -> (total, investments, current assets) of usable quarters
    for t in dates:
        c = as_of(cash, t)
        if c.empty:
            continue
        cash_date = c["end"].max()
        age = (t - cash_date).days
        if age > MAX_DATA_AGE_DAYS:
            continue
        cash_now = value_on(c, cash_date)
        get = lambda g: value_on(as_of(inv_tables[g], t), cash_date)
        _, _, cash_total = fd.combine_cash(cash_now, get, inc_cash)

        o = as_of(ocf, t)
        ocf_pm, _ = fd.trailing_12m_per_month(o) if not o.empty else (np.nan, None)
        burn = -ocf_pm if pd.notna(ocf_pm) else np.nan

        # Investments missing from the SEC data this quarter (custom labels): skip it.
        # Only for companies burning cash: profitable ones can really spend it on a
        # takeover (e.g. Neurocrine, BioMarin 2026), which looks the same in the data.
        cur = (cash_total, cash_total - cash_now, get("assets_current"))
        earlier = [d for d in good if cash_date - pd.Timedelta(days=400) <= d < cash_date]
        if earlier and pd.notna(burn) and burn > 0 and fd.investments_missing(good[max(earlier)], cur):
            # use the last good balance sheet instead (older, but complete)
            cash_date = max(earlier)
            cash_total = good[cash_date][0]
            age = (t - cash_date).days
            if age > MAX_DATA_AGE_DAYS:
                continue
        else:
            good[cash_date] = cur
        o_prev = as_of(ocf, t - pd.Timedelta(days=365))
        prev_pm, _ = fd.trailing_12m_per_month(o_prev) if not o_prev.empty else (np.nan, None)
        burn_prev = -prev_pm if pd.notna(prev_pm) else np.nan
        r = as_of(rnd, t)
        rnd_pm, _ = fd.trailing_12m_per_month(r) if not r.empty else (np.nan, None)

        if pd.isna(burn):
            runway = np.nan
        elif burn <= 0:
            runway = 999.0
        else:
            runway = cash_total / burn

        # Shares known at t, and one year earlier.
        s = as_of(shares, t)
        if not s.empty and s["end"].max() < t - pd.Timedelta(days=MAX_DATA_AGE_DAYS):
            s = s.iloc[0:0]   # last known share count is too old: don't carry it forward
        shares_now = growth_1y = np.nan
        if not s.empty:
            shares_now = float(s["val"].iloc[-1])
            old = s[s["end"] <= s["end"].max() - pd.Timedelta(days=330)]
            if not old.empty and old["val"].iloc[-1] > 0:
                # step by step since a year ago, ignoring stock splits (reverse splits!)
                steps = s[s["end"] >= old["end"].iloc[-1]]["val"].astype(float).tolist()
                growth_1y = fd.split_adjusted_path(steps)[-1] - 1

        # Label: share count in the next 6 months (uses the future on purpose).
        raised = future_growth = np.nan
        window_complete = t + pd.DateOffset(months=LABEL_MONTHS) <= pd.Timestamp(dt.date.today())
        if window_complete and pd.notna(shares_now) and shares_now > 0 and not shares_all.empty:
            window = shares_all[(shares_all["end"] > t)
                                & (shares_all["end"] <= t + pd.DateOffset(months=LABEL_MONTHS))]
            if not window.empty:
                # highest split-adjusted share count in the next 6 months
                path = fd.split_adjusted_path([shares_now] + window["val"].astype(float).tolist())
                future_growth = max(path) - 1
                raised = int(future_growth > RAISE_THRESHOLD)

        rows.append({
            "date": t.date(),
            "cash_date": cash_date.date(),
            "data_age_days": age,
            "cash_total_usd": cash_total,
            "monthly_burn_usd": burn,
            "runway_months": runway,
            "cash_flow_positive": int(pd.notna(burn) and burn <= 0),
            "burn_change_1y": ((burn - burn_prev) / abs(burn_prev)
                               if pd.notna(burn) and pd.notna(burn_prev) and burn_prev > 0 else np.nan),
            "rnd_share_of_burn": rnd_pm / burn if pd.notna(rnd_pm) and pd.notna(burn) and burn > 0 else np.nan,
            "shares_outstanding": shares_now,
            "share_growth_1y": growth_1y,
            "future_share_growth_6m": future_growth,
            "raised_6m": raised,
        })
    # A filing with a units mistake (e.g. Dyadic: $17 billion instead of $17 million):
    # a quarter 20x above both neighbouring quarters is dropped.
    q = {}
    for r in rows:
        q[r["cash_date"]] = r["cash_total_usd"]
    ds = sorted(q)
    bad = {ds[i] for i in range(1, len(ds) - 1)
           if q[ds[i]] > 20 * max(q[ds[i - 1]], q[ds[i + 1]], 1.0)}
    return [r for r in rows if r["cash_date"] not in bad]


# ---------------------------------------------------------------- main
def main():
    universe = pd.read_csv("data/universe.csv", dtype={"cik": str, "sic": str})
    universe["cik"] = universe["cik"].str.zfill(10)
    today = pd.Timestamp(dt.date.today())
    dates = pd.date_range(FIRST_DATE, today, freq="QE")
    # plus TODAY, so the current view uses the newest filings (e.g. Q3 reports filed in November)
    if today not in dates:
        dates = dates.append(pd.DatetimeIndex([today]))

    # Current tickers (for joining share prices later; delisted firms have none).
    try:
        tickers = {}
        for t, cik in fd.load_cik_map().items():  # keep the shortest ticker (not warrants like ABCDW)
            if cik not in tickers or len(t) < len(tickers[cik]):
                tickers[cik] = t
    except Exception:
        tickers = {}

    out = []
    for i, row in enumerate(universe.itertuples(), 1):
        facts = company_facts(row.cik)
        rows = company_rows(facts, dates) if facts else []
        for r in rows:
            r.update({"cik": row.cik, "name": row.name, "sic": row.sic, "ticker": tickers.get(row.cik, "")})
        out += rows
        if i % 25 == 0 or i == len(universe):
            print(f"[{i}/{len(universe)}] companies done, {len(out)} company-quarters so far")

    hist = pd.DataFrame(out)
    first = ["cik", "name", "ticker", "sic", "date"]
    hist = hist[first + [c for c in hist.columns if c not in first]]
    hist.to_csv("data/history.csv", index=False)

    lab = hist["raised_6m"].dropna()
    print(f"\nSaved {len(hist)} rows for {hist['cik'].nunique()} companies to data/history.csv")
    print(f"Rows with a label: {len(lab)}, of which {lab.mean():.1%} raised money within 6 months")


if __name__ == "__main__":
    main()
