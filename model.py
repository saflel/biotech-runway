"""
model.py — Step 2: groups and a simple risk score for the watchlist.

Reads data/runway.csv and adds:
  * cluster      : K-Means groups of companies with similar financial profiles
  * risk_score   : 0-100, how likely the company is to need new money soon
  * risk_level   : High / Medium / Low

Output: data/runway_scored.csv (what the website reads).

Run it with:   python model.py
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

FEATURES = ["runway_capped", "log_cash", "share_growth_1y", "return_6m", "volatility_1y", "cash_to_mcap"]
N_CLUSTERS = 4


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Cap runway at 60 months: 5 years vs 80 years makes no practical difference,
    # and huge numbers would dominate the clustering.
    df["runway_capped"] = df["runway_months"].clip(upper=60)
    df["log_cash"] = np.log10(df["cash_total_usd"].clip(lower=1))
    df["cash_to_mcap"] = df["cash_to_mcap"].clip(upper=3)
    return df


def pct_rank(s: pd.Series, high_is_risky: bool) -> pd.Series:
    """Rank 0..1 within the universe (1 = riskiest)."""
    r = s.rank(pct=True)
    return r if high_is_risky else 1 - r


def risk_score(df: pd.DataFrame) -> pd.Series:
    """
    A transparent score. Weights are a starting point — justify or tune them
    in your report (e.g. by checking which companies actually raised money).
    """
    score = (
        0.50 * pct_rank(df["runway_capped"], high_is_risky=False)   # short runway
        + 0.20 * pct_rank(df["share_growth_1y"], high_is_risky=True)  # history of dilution
        + 0.15 * pct_rank(df["return_6m"], high_is_risky=False)       # falling share price
        + 0.15 * pct_rank(df["cash_to_mcap"], high_is_risky=False)    # little cash vs value
    )
    return (100 * score).round(0)


def run_clustering(df: pd.DataFrame) -> pd.DataFrame:
    feats = [f for f in FEATURES if df[f].notna().any()]  # e.g. no prices -> skip market features
    if len(feats) < len(FEATURES):
        print("Skipping empty features:", sorted(set(FEATURES) - set(feats)))
    # Rank each signal across companies (0 = lowest, 1 = highest) instead of using raw values.
    # Raw values let a few extreme companies (giant market caps, huge runways) pull K-Means
    # around and create tiny one-company groups; ranks give every company equal weight
    # (cross-sectional uniformisation, course Session 3).
    X = df[feats].rank(pct=True).fillna(0.5)
    X_scaled = X.values

    # Print silhouette scores for k = 2..6 — a good table for your report.
    for k in range(2, 7):
        labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X_scaled)
        print(f"k={k}: silhouette = {silhouette_score(X_scaled, labels):.3f}")

    km = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=42)
    df["cluster_id"] = km.fit_predict(X_scaled)

    # Name each group by what makes it different (its median profile), and number the
    # groups from 1 = highest average risk score to 4 = lowest.
    prof = df.groupby("cluster_id").agg(runway=("runway_months", "median"),
                                        runway_capped=("runway_capped", "median"),
                                        ret=("return_6m", "median"),
                                        risk=("risk_score", "mean"))
    names = {}
    for cid, r in prof.iterrows():
        if r["runway"] >= 999:
            funding = "Self-funding"
        elif r["runway_capped"] >= 48:
            funding = "Well funded"
        else:
            funding = "Burning cash"
        price = "" if pd.isna(r["ret"]) else (", shares rising" if r["ret"] > 0 else ", shares falling")
        names[cid] = funding + price
    order = prof["risk"].sort_values(ascending=False).index
    df["cluster"] = df["cluster_id"].map({cid: f"{i + 1} - {names[cid]}" for i, cid in enumerate(order)})
    return df


def main():
    df = pd.read_csv("data/runway.csv")
    df = df.dropna(subset=["runway_months", "cash_total_usd"])
    df = build_features(df)
    df["risk_score"] = risk_score(df)
    df = run_clustering(df)
    df["risk_level"] = pd.cut(
        df["risk_score"], bins=[-1, 40, 70, 100], labels=["Low", "Medium", "High"]
    )
    # Hard rule on top of the score: under 12 months of cash is always High.
    df.loc[df["runway_months"] < 12, "risk_level"] = "High"

    # Readable runway for the website instead of 999 or 830.67...
    def label(r):
        if r >= 999:
            return "Cash-flow positive"
        if r > 60:
            return "60+ months"
        return f"{r:.1f} months"

    df["runway_label"] = df["runway_months"].apply(label)
    if "data_age_days" in df.columns:
        df["stale_data"] = df["data_age_days"] > 180
    df.sort_values("risk_score", ascending=False).to_csv("data/runway_scored.csv", index=False)
    print(df.groupby("cluster")[["runway_months", "risk_score"]].median().round(1))
    print(f"Saved {len(df)} scored companies to data/runway_scored.csv")


if __name__ == "__main__":
    main()
