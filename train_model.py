"""
train_model.py — Step 5: train and compare the three models.

Question: will this biotech raise money (shares +10%) in the next 6 months?

Models (course Sessions 2, 4, 5):
  1. Baseline      : rank companies by runway alone (shorter = riskier)
  2. LASSO logistic: L1-penalised logistic regression (drops useless signals)
  3. Random forest : many decision trees voting (catches combinations)

Chronological validation with purging (Sessions 2-3): the label looks 6 months
ahead, so each period ends 6 months before the next one starts.
  train      : 2015 - mid-2021   (fit the models)
  validation : H1 2022           (choose the settings: LASSO penalty, tree depth)
  test       : 2023 - mid-2026   (judged ONCE, on years never seen)

Preprocessing is done date by date across companies (cross-sectional ranks,
Session 3), so no information from the future leaks into the features.

Outputs (folder results/):
  model_results.json    scores of each model (ROC-AUC, balanced accuracy)
  importance.csv        permutation importance of each signal
  lasso_coefficients.csv
  test_predictions.csv  predicted probabilities on the test years
and data/predictions.csv: today's predicted probability for every company.

Run it with:   python train_model.py      (about 1-3 minutes)
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

TRAIN_END = "2021-06-30"
VAL_START, VAL_END = "2022-01-01", "2022-06-30"
TEST_START = "2023-01-01"
SEED = 42

CONTINUOUS = {
    # name in model           : how it is built from history.csv
    "runway": "months of cash left (capped at 60)",
    "cash_size": "log of cash and investments",
    "burn_size": "log of monthly cash burn",
    "burn_change": "change in burn vs a year earlier",
    "rnd_share": "R&D as a share of burn",
    "dilution_1y": "share count change over the past year",
    "data_age": "days since the latest report",
}
FLAGS = ["cash_flow_positive", "burn_change_missing", "rnd_share_missing", "dilution_missing"]
FEATURES = list(CONTINUOUS) + FLAGS


def build_features(h: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=h.index)
    X["runway"] = h["runway_months"].clip(upper=60).fillna(60)
    X["cash_size"] = np.log10(h["cash_total_usd"].clip(lower=1e5))
    X["burn_size"] = np.log10(h["monthly_burn_usd"].clip(lower=1e4)).fillna(4)
    X["burn_change"] = h["burn_change_1y"].clip(-2, 5)
    X["rnd_share"] = h["rnd_share_of_burn"].clip(0, 3)
    X["dilution_1y"] = h["share_growth_1y"].clip(-0.9, 5)
    X["data_age"] = h["data_age_days"]
    X["cash_flow_positive"] = h["cash_flow_positive"]
    X["burn_change_missing"] = X["burn_change"].isna().astype(int)
    X["rnd_share_missing"] = X["rnd_share"].isna().astype(int)
    X["dilution_missing"] = X["dilution_1y"].isna().astype(int)
    # Cross-sectional uniformisation: at each date, rank each signal across companies
    # (0 = lowest, 1 = highest). Missing values sit in the middle (0.5) + their flag.
    for c in CONTINUOUS:
        X[c] = X[c].groupby(h["date"]).rank(pct=True).fillna(0.5)
    return X


def split(h):
    d = h["date"]
    return (d <= TRAIN_END), (d >= VAL_START) & (d <= VAL_END), (d >= TEST_START)


def scores(y, p):
    return {"roc_auc": round(roc_auc_score(y, p), 4),
            "balanced_accuracy": round(balanced_accuracy_score(y, p >= 0.5), 4)}


def main():
    os.makedirs("results", exist_ok=True)
    h = pd.read_csv("data/history.csv", dtype={"cik": str})
    h["date"] = pd.to_datetime(h["date"])
    X_all = build_features(h)

    # A label needs 6 full months of future: drop the most recent quarters.
    last_full = pd.Timestamp.today().normalize() - pd.DateOffset(months=6)
    lab = h["raised_6m"].notna() & (h["date"] <= last_full)
    hl, Xl = h[lab], X_all[lab]
    y = hl["raised_6m"].astype(int)
    tr, va, te = split(hl)
    print(f"Rows   train {tr.sum():>6}   validation {va.sum():>5}   test {te.sum():>6}")
    print(f"Raise rate   train {y[tr].mean():.1%}   validation {y[va].mean():.1%}   test {y[te].mean():.1%}")

    results = {"split": {"train": f"2015-03 to {TRAIN_END}", "validation": f"{VAL_START} to {VAL_END}",
                         "test": f"{TEST_START} to {hl['date'].max().date()}",
                         "rows": {"train": int(tr.sum()), "validation": int(va.sum()), "test": int(te.sum())},
                         "raise_rate_test": round(float(y[te].mean()), 4)}}

    # ---- 1. Baseline: shorter runway = riskier (no learning)
    base = lambda X: 1 - X["runway"]
    results["baseline"] = {"validation": scores(y[va], base(Xl[va])), "test": scores(y[te], base(Xl[te]))}
    # Rule version: flag runway under 12 months
    rule = (hl["runway_months"] < 12).astype(int)
    results["baseline"]["test"]["balanced_accuracy"] = round(balanced_accuracy_score(y[te], rule[te]), 4)

    # ---- 2. LASSO logistic regression: choose the penalty on validation
    best = None
    for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
        m = LogisticRegression(penalty="l1", C=C, solver="liblinear", class_weight="balanced", max_iter=2000)
        m.fit(Xl[tr], y[tr])
        auc = roc_auc_score(y[va], m.predict_proba(Xl[va])[:, 1])
        print(f"  LASSO C={C:<6} validation AUC {auc:.4f}  ({(m.coef_ != 0).sum()} signals kept)")
        if best is None or auc > best[0]:
            best = (auc, C)
    lasso = LogisticRegression(penalty="l1", C=best[1], solver="liblinear", class_weight="balanced", max_iter=2000)
    lasso.fit(Xl[tr | va], y[tr | va])
    p_lasso = lasso.predict_proba(Xl[te])[:, 1]
    results["lasso"] = {"chosen_C": best[1], "validation_auc": round(best[0], 4), "test": scores(y[te], p_lasso)}
    coefs = pd.DataFrame({"signal": FEATURES, "coefficient": lasso.coef_[0]}).sort_values("coefficient")
    coefs.to_csv("results/lasso_coefficients.csv", index=False)

    # ---- 3. Random forest: choose depth / leaf size on validation
    best = None
    for depth in [3, 5, 8]:
        for leaf in [20, 100]:
            m = RandomForestClassifier(n_estimators=300, max_depth=depth, min_samples_leaf=leaf,
                                       class_weight="balanced", n_jobs=-1, random_state=SEED)
            m.fit(Xl[tr], y[tr])
            auc = roc_auc_score(y[va], m.predict_proba(Xl[va])[:, 1])
            print(f"  Forest depth={depth} leaf={leaf:<3} validation AUC {auc:.4f}")
            if best is None or auc > best[0]:
                best = (auc, depth, leaf)
    forest = RandomForestClassifier(n_estimators=300, max_depth=best[1], min_samples_leaf=best[2],
                                    class_weight="balanced", n_jobs=-1, random_state=SEED)
    forest.fit(Xl[tr | va], y[tr | va])
    p_forest = forest.predict_proba(Xl[te])[:, 1]
    results["random_forest"] = {"chosen_depth": best[1], "chosen_min_leaf": best[2],
                                "validation_auc": round(best[0], 4), "test": scores(y[te], p_forest)}

    # ---- Results by test year (is it stable?)
    yr = hl.loc[te, "date"].dt.year
    by_year = {}
    for year in sorted(yr.unique()):
        k = (yr == year).values
        by_year[int(year)] = {"baseline": round(roc_auc_score(y[te][k], base(Xl[te])[k]), 4),
                              "lasso": round(roc_auc_score(y[te][k], p_lasso[k]), 4),
                              "random_forest": round(roc_auc_score(y[te][k], p_forest[k]), 4)}
    results["test_auc_by_year"] = by_year

    # ---- Permutation importance on the test set (Session 5)
    imp = []
    for name, model in [("lasso", lasso), ("random_forest", forest)]:
        pi = permutation_importance(model, Xl[te], y[te], scoring="roc_auc", n_repeats=5,
                                    random_state=SEED, n_jobs=-1)
        imp.append(pd.DataFrame({"model": name, "signal": FEATURES,
                                 "auc_drop": pi.importances_mean, "std": pi.importances_std}))
    pd.concat(imp).sort_values(["model", "auc_drop"], ascending=[True, False]).to_csv(
        "results/importance.csv", index=False)

    # ---- Save test predictions (for the backtest / portfolio test)
    out = hl.loc[te, ["cik", "name", "ticker", "date", "runway_months", "raised_6m"]].copy()
    out["prob_lasso"], out["prob_forest"] = p_lasso, p_forest
    out.to_csv("results/test_predictions.csv", index=False)

    # ---- Today's predictions: refit on ALL labelled data, score each company's latest row
    lasso.fit(Xl, y)
    forest.fit(Xl, y)
    latest = h.sort_values("date").groupby("cik").tail(1)
    latest = latest[latest["date"] >= h["date"].max() - pd.Timedelta(days=100)]
    Xn = X_all.loc[latest.index]
    pred = latest[["cik", "name", "ticker", "date", "runway_months"]].copy()
    pred["prob_lasso"] = lasso.predict_proba(Xn)[:, 1]
    pred["prob_forest"] = forest.predict_proba(Xn)[:, 1]
    pred.sort_values("prob_forest", ascending=False).to_csv("data/predictions.csv", index=False)

    with open("results/model_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n=== TEST RESULTS (", results["split"]["test"], ") ===")
    for k in ["baseline", "lasso", "random_forest"]:
        print(f"{k:<14} ROC-AUC {results[k]['test']['roc_auc']:.3f}   balanced accuracy {results[k]['test']['balanced_accuracy']:.3f}")
    print("\nLASSO coefficients:\n", coefs.to_string(index=False))
    print("\nSaved results/ and data/predictions.csv")


if __name__ == "__main__":
    main()
