"""
find_tag.py — finds which XBRL label (tag) a company uses for a number.

Use it when a balance-sheet number is missing from runway.csv:

    python find_tag.py XNCR 318487

  XNCR   = the ticker
  318487 = the number exactly as printed in the 10-Q (in thousands)

It also lists every investment/securities tag the company reported at its
latest date, so you can see what the code might be missing.
"""

import sys

import fetch_data as fd

if len(sys.argv) < 2:
    raise SystemExit("Usage: python find_tag.py TICKER [number_in_thousands ...]")

ticker = sys.argv[1].upper()
targets = [float(x.replace(",", "")) * 1000 for x in sys.argv[2:]]

cik = fd.load_cik_map().get(ticker)
if cik is None:
    raise SystemExit(f"{ticker} not found at the SEC")
facts = fd.get_company_facts(cik)
if not facts:
    raise SystemExit("Could not download the company's data")

print(f"\n{facts.get('entityName', ticker)} (CIK {cik})")

# 1. Which version of fetch_data.py is running?
known = fd.INVESTMENT_TAGS + fd.LONG_TERM_INVESTMENT_TAGS
print(f"fetch_data.py knows {len(known)} investment tags "
      f"({'NEW version' if len(known) >= 15 else 'OLD version - replace the file!'})")

# 2. Search every reported number for the target values.
latest_end, found = None, []
for taxonomy, tags in facts["facts"].items():
    for tag, body in tags.items():
        for unit, items in body.get("units", {}).items():
            for it in items:
                if taxonomy == "us-gaap" and "start" not in it and (latest_end is None or it["end"] > latest_end):
                    latest_end = it["end"]  # latest balance-sheet date
                for t in targets:
                    if abs(it["val"] - t) <= 1000:
                        found.append((taxonomy, tag, it["end"], it["val"], it.get("form")))

if targets:
    print("\nTags holding the number(s) you gave:")
    if found:
        for tax, tag, end, val, form in sorted(set(found)):
            mark = "  <- already in the code" if tag in known else "  <- NOT in the code yet"
            print(f"  {tax}:{tag}   {end}   {val:,.0f}  ({form}){mark}")
    else:
        print("  None found. The company probably uses its own custom tag,")
        print("  which the SEC's free API does not publish (see the list below).")

# 3. All securities / investment tags at the latest balance-sheet date.
print(f"\nAll 'securities' / 'investments' tags reported for {latest_end}:")
for taxonomy, tags in facts["facts"].items():
    for tag, body in tags.items():
        if not any(w in tag for w in ("Securities", "Investments", "Marketable")):
            continue
        for unit, items in body.get("units", {}).items():
            for it in items:
                if it["end"] == latest_end and "start" not in it:
                    mark = "  (in code)" if tag in known else ""
                    print(f"  {taxonomy}:{tag}   {it['val']:,.0f}{mark}")
                    break
