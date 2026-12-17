"""
get_universe.py — Step 3a: which companies go into the historical dataset?

The universe is every company the SEC classifies as
  SIC 2834 (pharmaceutical preparations) or SIC 2836 (biological products)
that reported a cash balance in XBRL at some point from 2014 to today,
INCLUDING companies that were later acquired, delisted or went bankrupt.
Using today's list only would create survivorship bias (course, Session 3):
the companies that ran out of cash would be missing.

Output: data/universe.csv  (cik, name, sic)

Run it with:   python get_universe.py      (takes about 2-5 minutes)
"""

import datetime as dt
import re
import time

import pandas as pd
import requests

import fetch_data as fd

SICS = {"2834": "Pharmaceutical preparations", "2836": "Biological products"}
CASH_FRAME_TAGS = [
    "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
]


def get(url):
    return fd.sec_get(url)  # retries automatically if the connection drops


def companies_with_sic(sic: str) -> list:
    """All companies EDGAR lists under one SIC code (active and inactive)."""
    found, start = [], 0
    while True:
        url = ("https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany"
               f"&SIC={sic}&type=&dateb=&owner=include&start={start}&count=100&hidefilings=0")
        html = get(url).text
        rows = re.findall(
            r'CIK=(\d{10})[^"]*"\s*>\s*\d{10}\s*</a>\s*</td>\s*<td[^>]*>(.*?)</td>', html, flags=re.S
        )
        if not rows:
            break
        for cik, name in rows:
            found.append({"cik": cik, "name": re.sub(r"<[^>]+>", "", name.split("<br")[0]).strip(), "sic": sic})
        print(f"  SIC {sic}: {len(found)} companies so far")
        if len(rows) < 100:
            break
        start += 100
    return found


def ciks_with_xbrl_cash() -> set:
    """CIKs of every company that reported a cash balance in XBRL since 2014.
    Uses the SEC 'frames' API: one call returns all companies for one date."""
    ciks = set()
    for year in range(2014, dt.date.today().year + 1):
        for quarter in ("Q2", "Q4"):
            for tag in CASH_FRAME_TAGS:
                url = f"https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/CY{year}{quarter}I.json"
                r = get(url)
                if r.status_code != 200:
                    continue
                ciks |= {str(row["cik"]).zfill(10) for row in r.json().get("data", [])}
        print(f"  {year}: {len(ciks)} companies with XBRL cash data so far")
    return ciks


def main():
    print("1/2  Listing pharma/biotech companies by SIC code...")
    companies = []
    for sic in SICS:
        companies += companies_with_sic(sic)
    if not companies:
        raise SystemExit("EDGAR returned no companies: check sec_user_agent.txt and your connection.")
    df = pd.DataFrame(companies).drop_duplicates("cik")

    print("2/2  Keeping those that reported financial data (XBRL) since 2014...")
    with_data = ciks_with_xbrl_cash()
    df = df[df["cik"].isin(with_data)]

    df.to_csv("data/universe.csv", index=False)
    print(f"Saved {len(df)} companies to data/universe.csv "
          f"({(df['sic'] == '2834').sum()} in SIC 2834, {(df['sic'] == '2836').sum()} in SIC 2836)")


if __name__ == "__main__":
    main()
