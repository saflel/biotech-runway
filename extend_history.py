"""
extend_history.py — Step 6: full history and a probability for the watchlist
companies that are OUTSIDE the model's SEC universe (other industry codes,
e.g. Myriad Genetics, Natera, Intellia, Incyte).

It runs after fetch_data.py in the weekly GitHub update and:
  1. builds the same quarterly rows as build_history.py for those companies,
     on the same dates as data/history.csv;
  2. scores their latest row with the SAME models (refit on the labelled
     history with the settings chosen in train_model.py).
They are NOT used for training or for the test results: those stay exactly
as in results/model_results.json.

Each signal is ranked against the original universe on the same date, so
adding these companies does not change anyone else's numbers.

Output: data/history_extra.csv and data/predictions_extra.csv
"""

import json

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import build_history as bh
import fetch_data as fd
import train_model as tm


def rank_against(h_extra: pd.DataFrame, h: pd.DataFrame) -> pd.DataFrame:
    """Model features for the extra rows, each row ranked as if it were added
    on its own to the original universe on that date."""
    out = []
    for i in h_extra.index:
        row = h_extra.loc[[i]].set_axis([-1])          # an index the universe never uses
        same_date = h[h["date"] == row["date"].iloc[0]]
        both = pd.concat([same_date, row])
        out.append(tm.build_features(both).loc[[-1]].set_axis([i]))
    return pd.concat(out)


def main():
    h = pd.read_csv("data/history.csv", dtype={"cik": str})
    h["cik"] = h["cik"].str.zfill(10)
    h["date"] = pd.to_datetime(h["date"])
    dates = pd.DatetimeIndex(sorted(h["date"].unique()))

    watch = pd.read_csv("data/runway.csv")["ticker"].dropna().str.upper().unique()
    cik_map = fd.load_cik_map()
    known = set(h["cik"])
    extra = {t: cik_map[t] for t in watch if t in cik_map and cik_map[t] not in known}
    print(f"{len(extra)} watchlist companies outside the model's universe: {', '.join(extra)}")

    rows = []
    for t, cik in extra.items():
        facts = bh.company_facts(cik)
        r = bh.company_rows(facts, dates) if facts else []
        for x in r:
            x.update({"cik": cik, "name": facts.get("entityName", t), "sic": "", "ticker": t})
        rows += r
        print(f"  {t}: {len(r)} quarters")
    if not rows:
        print("Nothing to add.")
        return

    he = pd.DataFrame(rows)
    first = ["cik", "name", "ticker", "sic", "date"]
    he = he[first + [c for c in he.columns if c not in first]]
    he.to_csv("data/history_extra.csv", index=False)
    he["date"] = pd.to_datetime(he["date"])

    # Refit the two models exactly like the last step of train_model.py
    res = json.load(open("results/model_results.json"))
    X_all = tm.build_features(h)
    last_full = pd.Timestamp.today().normalize() - pd.DateOffset(months=6)
    lab = h["raised_6m"].notna() & (h["date"] <= last_full)
    y = h.loc[lab, "raised_6m"].astype(int)
    lasso = LogisticRegression(penalty="l1", C=res["lasso"]["chosen_C"], solver="liblinear",
                               class_weight="balanced", max_iter=2000).fit(X_all[lab], y)
    forest = RandomForestClassifier(n_estimators=300, max_depth=res["random_forest"]["chosen_depth"],
                                    min_samples_leaf=res["random_forest"]["chosen_min_leaf"],
                                    class_weight="balanced", n_jobs=-1,
                                    random_state=tm.SEED).fit(X_all[lab], y)

    latest = he.sort_values("date").groupby("cik").tail(1)
    latest = latest[latest["date"] >= h["date"].max() - pd.Timedelta(days=100)]
    pred = latest[["cik", "name", "ticker", "date", "runway_months"]].copy()
    if not latest.empty:
        Xn = rank_against(latest, h)[tm.FEATURES]
        pred["prob_lasso"] = lasso.predict_proba(Xn)[:, 1]
        pred["prob_forest"] = forest.predict_proba(Xn)[:, 1]
    pred.to_csv("data/predictions_extra.csv", index=False)
    print(f"Saved {len(he)} rows to data/history_extra.csv and {len(pred)} predictions to data/predictions_extra.csv")


if __name__ == "__main__":
    main()
