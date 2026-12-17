"""
model.py — Step 4: the machine-learning part.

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
from sklearn.preprocessing import StandardScaler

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
    X = df[feats].fillna(df[feats].median())
    X_scaled = StandardScaler().fit_transform(X)

    # Print silhouette scores for k = 2..6 — a good table for your report.
    for k in range(2, 7):
        labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X_scaled)
        print(f"k={k}: silhouette = {silhouette_score(X_scaled, labels):.3f}")

    km = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=42)
    df["cluster_id"] = km.fit_predict(X_scaled)

    # Give clusters readable names, ordered by their median runway.
    order = df.groupby("cluster_id")["runway_capped"].median().sort_values().index
    names = ["1 - Shortest runway", "2 - Short runway", "3 - Long runway", "4 - Longest runway"]
    df["cluster"] = df["cluster_id"].map({cid: names[i] for i, cid in enumerate(order)})
    return df


def main():
    df = pd.read_csv("data/runway.csv")
    df = df.dropna(subset=["runway_months", "cash_total_usd"])
    df = build_features(df)
    df = run_clustering(df)
    df["risk_score"] = risk_score(df)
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
