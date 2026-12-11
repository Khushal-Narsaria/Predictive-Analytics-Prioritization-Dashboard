"""Churn and expansion propensity models, and the account prioritization built on them."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATS = ["arr_log", "tenure_months", "seat_utilisation", "usage_trend_90d", "tickets_90d", "sev1_tickets_90d", "nps",
         "exec_sponsor", "renewal_within_90d", "late_payments_12m", "products_used", "champion_left", "seg_mid", "seg_ent"]


def features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["arr_log"] = np.log(df["arr"])
    for c in ["tenure_months", "seat_utilisation", "usage_trend_90d", "tickets_90d", "sev1_tickets_90d", "nps",
              "late_payments_12m", "products_used"]:
        X[c] = df[c]
    X["exec_sponsor"] = df["exec_sponsor"].astype(int)
    X["champion_left"] = df["champion_left"].astype(int)
    X["renewal_within_90d"] = (df["days_to_renewal"] < 90).astype(int)
    X["seg_mid"] = (df["segment"] == "Mid-market").astype(int)
    X["seg_ent"] = (df["segment"] == "Enterprise").astype(int)
    return X[FEATS]


def candidates():
    return {"Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5)),
            "Gradient boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0)}


def fit_best(X, y) -> tuple[str, object, dict]:
    cv = {k: round(float(cross_val_score(m, X, y, cv=5, scoring="roc_auc").mean()), 3) for k, m in candidates().items()}
    best = max(cv, key=cv.get)
    return best, candidates()[best].fit(X, y), cv


def evaluate(y, p) -> dict:
    order = np.argsort(-p)
    k = max(1, len(p) // 10)
    return {"auc": round(float(roc_auc_score(y, p)), 3), "brier": round(float(brier_score_loss(y, p)), 4),
            "base_rate": round(float(np.mean(y)), 3), "top_decile_rate": round(float(np.mean(y[order[:k]])), 3)}


def train_models(acc: pd.DataFrame, seed: int = 0):
    tr, te = train_test_split(acc, test_size=0.3, random_state=seed, stratify=acc["churned_next_q"])
    out = {}
    for target in ("churned_next_q", "expanded_next_q"):
        name, m, cv = fit_best(features(tr), tr[target])
        p = m.predict_proba(features(te))[:, 1]
        out[target] = {"model_name": name, "model": m, "cv_auc": cv, "test": evaluate(te[target].to_numpy(), p)}
    return tr, te, out


def reasons(r: pd.Series) -> list[str]:
    f = []
    if r["seat_utilisation"] < 0.4:
        f.append(f"only {r['seat_utilisation']:.0%} of seats used")
    if r["usage_trend_90d"] < -0.1:
        f.append(f"usage down {-r['usage_trend_90d']:.0%} in 90 days")
    if r["sev1_tickets_90d"] > 0:
        f.append(f"{int(r['sev1_tickets_90d'])} sev-1 ticket(s)")
    if r["champion_left"]:
        f.append("champion left")
    if r["late_payments_12m"] >= 2:
        f.append(f"{int(r['late_payments_12m'])} late payments")
    if r["days_to_renewal"] < 90:
        f.append(f"renews in {int(r['days_to_renewal'])} days")
    if r["nps"] < 0:
        f.append(f"NPS {int(r['nps'])}")
    if r["seat_utilisation"] > 0.95:
        f.append(f"{r['seat_utilisation']:.0%} seat utilisation")
    if r["usage_trend_90d"] > 0.1:
        f.append(f"usage up {r['usage_trend_90d']:.0%}")
    return f


ACTIONS = {
    "Save": "Executive save plan: health review, fix open sev-1s, re-establish a sponsor",
    "Fix then grow": "Resolve the risk first, then open the expansion conversation",
    "Grow": "Expansion conversation: more seats or the next product",
    "Maintain": "Business as usual: quarterly check-in",
}


def prioritize(acc: pd.DataFrame, churn_model, expand_model) -> pd.DataFrame:
    df = acc.copy()
    X = features(df)
    df["p_churn"] = np.round(churn_model.predict_proba(X)[:, 1], 3)
    df["p_expand"] = np.round(expand_model.predict_proba(X)[:, 1], 3)
    df["arr_at_risk"] = np.round(df["p_churn"] * df["arr"], -2)
    df["expansion_value"] = np.round(df["p_expand"] * df["expansion_potential"], -2)
    urgent = np.where(df["days_to_renewal"] < 90, 1.3, 1.0)
    df["priority_value"] = np.round((df["arr_at_risk"] + df["expansion_value"]) * urgent, -2)
    df["priority"] = np.round(df["priority_value"].rank(pct=True) * 100).astype(int)
    risk, grow = df["p_churn"] >= 0.35, df["p_expand"] >= 0.35
    df["play"] = np.select([risk & grow, risk, grow], ["Fix then grow", "Save", "Grow"], "Maintain")
    df["action"] = df["play"].map(ACTIONS)
    df["reasons"] = [", ".join(reasons(r)) for _, r in df.iterrows()]
    return df.sort_values("priority_value", ascending=False).reset_index(drop=True)


def coverage(te: pd.DataFrame, p_churn: np.ndarray, capacity: float = 0.15, seed: int = 0) -> dict:
    """Account managers can run a proper save play on `capacity` of accounts. How much of the ARR
    that actually churned is in the accounts each ranking picks?"""
    lost = (te["arr"] * te["churned_next_q"]).to_numpy()
    k = int(len(te) * capacity)
    orders = {"Model: ARR at risk": np.argsort(-(p_churn * te["arr"].to_numpy())),
              "Largest ARR first": np.argsort(-te["arr"].to_numpy()),
              "Lowest NPS first": np.argsort(te["nps"].to_numpy()),
              "Random": np.random.default_rng(seed).permutation(len(te))}
    return {k_: round(float(lost[o[:k]].sum() / lost.sum()), 3) for k_, o in orders.items()}
