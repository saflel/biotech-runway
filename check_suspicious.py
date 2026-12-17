"""
check_suspicious.py — finds the companies whose numbers need checking by hand.

It reads data/runway.csv, flags anything that looks odd, explains why,
and gives you the SEC link to verify it.

Run it with:   python check_suspicious.py

Output: suspicious_companies.csv — open it, check each company on the SEC
website, and fill in the empty columns. Keep this file for your report!
"""

import pandas as pd

df = pd.read_csv("data/runway.csv")
rows = []


def flag(r, reason):
    rows.append({
        "ticker": r["ticker"],
        "company": r.get("company", ""),
        "reason": reason,
        "runway_months": r["runway_months"],
        "cash_total_$M": round(r["cash_total_usd"] / 1e6, 1),
        "long_term_inv_$M": round(r.get("long_term_investments_usd", 0) / 1e6, 1),
        "burn_per_month_$M": round(r["monthly_burn_usd"] / 1e6, 1) if pd.notna(r["monthly_burn_usd"]) else None,
        "cash_date": r["cash_date"],
        "sec_link": f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={r['ticker']}&type=10-&dateb=&owner=include&count=40",
        # Fill these in yourself after checking the 10-Q / 10-K:
        "cash_from_SEC_$M": "",
        "burn_from_SEC_$M_per_month": "",
        "matches (yes/no)": "",
        "notes": "",
    })


for _, r in df.iterrows():
    runway = r["runway_months"]
    mcap = r.get("market_cap_usd")

    if pd.isna(runway):
        flag(r, "No runway calculated (missing cash-flow data)")
        continue
    if runway < 6:
        flag(r, "Very short runway (< 6 months): real distress or missing cash?")
    elif 60 < runway < 999:
        flag(r, "Very long runway (> 60 months): near break-even, or burn too low?")
    if runway >= 999 and pd.notna(mcap) and mcap < 5e9:
        flag(r, "Small company shown as cash-flow positive: one-off payment?")
    if r.get("investments_usd", 0) == 0 and r.get("long_term_investments_usd", 0) == 0 and runway < 999:
        flag(r, "No investments found at all: company may use a different tag")
    if r.get("data_age_days", 0) > 180:
        flag(r, "Latest report older than 6 months: acquired, delisted or late filer?")
    if pd.notna(r.get("share_growth_1y")) and r["share_growth_1y"] > 0.5:
        flag(r, "Share count up > 50% in a year: big fundraise or merger")
    if pd.isna(r.get("price")):
        flag(r, "No price from Yahoo Finance: ticker changed or delisted?")

out = pd.DataFrame(rows)
if out.empty:
    print("Nothing suspicious found. Still check 2-3 normal companies by hand!")
else:
    out = out.sort_values("ticker")
    out.to_csv("suspicious_companies.csv", index=False)
    print(f"{out['ticker'].nunique()} companies to check ({len(out)} flags):\n")
    for _, r in out.iterrows():
        print(f"  {r['ticker']:<6} runway {r['runway_months']:>6}  ->  {r['reason']}")
    print("\nSaved to suspicious_companies.csv (open it in Excel or Numbers).")
