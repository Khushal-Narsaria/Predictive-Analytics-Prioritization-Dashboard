"""Forecast revenue, predict churn and expansion, prioritise accounts, build the dashboard.

    python run.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from predprio import accounts as A  # noqa: E402
from predprio import forecast as F  # noqa: E402
from predprio.data import accounts, revenue_series  # noqa: E402


def lakh(x):
    return round(float(x) / 1e5, 1)


def main():
    (ROOT / "data").mkdir(exist_ok=True); (ROOT / "results").mkdir(exist_ok=True)
    rev = revenue_series()
    acc = accounts()
    rev.to_csv(ROOT / "data" / "monthly_revenue.csv", index=False)
    acc.to_csv(ROOT / "data" / "accounts.csv", index=False)

    # ---- forecasting
    bt, fsum = F.backtest(rev)
    bt.to_csv(ROOT / "results" / "forecast_backtest.csv", index=False)
    best = min(fsum, key=lambda k: fsum[k]["wape"])
    b = bt[bt["method"] == best].groupby(["origin", "step"])[["actual", "forecast"]].sum()
    rel = (b["actual"] / b["forecast"] - 1).to_numpy()
    fc = F.forecast_total(rev, best, h=6, rel_errors=rel)
    fc.to_csv(ROOT / "results" / "revenue_forecast.csv", index=False)

    # ---- accounts
    tr, te, models = A.train_models(acc)
    cm, em = models["churned_next_q"]["model"], models["expanded_next_q"]["model"]
    cov = A.coverage(te, cm.predict_proba(A.features(te))[:, 1])
    # refit on everything for the live list
    cm_all = A.candidates()[models["churned_next_q"]["model_name"]].fit(A.features(acc), acc["churned_next_q"])
    em_all = A.candidates()[models["expanded_next_q"]["model_name"]].fit(A.features(acc), acc["expanded_next_q"])
    pr = A.prioritize(acc.drop(columns=["churned_next_q", "expanded_next_q"]), cm_all, em_all)
    pr.to_csv(ROOT / "results" / "account_priorities.csv", index=False)

    from sklearn.inspection import permutation_importance
    imp = permutation_importance(cm, A.features(te), te["churned_next_q"], scoring="roc_auc", n_repeats=5, random_state=0)
    imp = pd.Series(imp.importances_mean, index=A.FEATS).sort_values(ascending=False)

    total_hist = rev.groupby("month")["revenue"].sum()
    metrics = {
        "forecast": {"selected": best, "backtest": fsum, "horizon_months": 3, "origins": 6,
                     "next_quarter_forecast_inr": float(fc["forecast"].iloc[:3].sum()),
                     "next_quarter_range_inr": [float(fc["lower"].iloc[:3].sum()), float(fc["upper"].iloc[:3].sum())],
                     "last_quarter_actual_inr": float(total_hist.iloc[-3:].sum())},
        "churn": {k: v for k, v in models["churned_next_q"].items() if k != "model"},
        "expansion": {k: v for k, v in models["expanded_next_q"].items() if k != "model"},
        "save_coverage_top15pct": cov,
        "portfolio": {"accounts": len(pr), "arr_inr": float(pr["arr"].sum()), "arr_at_risk_inr": float(pr["arr_at_risk"].sum()),
                      "expansion_value_inr": float(pr["expansion_value"].sum()), "plays": pr["play"].value_counts().to_dict()},
        "churn_drivers_auc_drop": imp.round(4).to_dict(),
    }
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    build_page(metrics, rev, fc, pr, imp, bt, best)
    print(json.dumps({"forecast": metrics["forecast"]["backtest"], "selected": best, "churn": metrics["churn"]["test"], "churn_cv": metrics["churn"]["cv_auc"],
                      "exp": metrics["expansion"]["test"], "cov": cov, "plays": metrics["portfolio"]["plays"]}, indent=1))


NICE = {"seat_utilisation": "Seat utilisation", "usage_trend_90d": "Usage trend (90d)", "champion_left": "Champion left", "sev1_tickets_90d": "Sev-1 tickets",
        "late_payments_12m": "Late payments", "tickets_90d": "Support tickets", "nps": "NPS", "exec_sponsor": "Exec sponsor",
        "renewal_within_90d": "Renewal < 90 days", "products_used": "Products used", "tenure_months": "Tenure", "arr_log": "ARR",
        "seg_mid": "Mid-market", "seg_ent": "Enterprise"}


def build_page(m, rev, fc, pr, imp, bt, best):
    total = rev.groupby("month")["revenue"].sum()
    hist_labels = [d.strftime("%b %y") for d in total.index[-18:]]
    fc_labels = [d.strftime("%b %y") for d in fc["month"]]
    labels = hist_labels + fc_labels
    hist_vals = [lakh(v) for v in total.values[-18:]]
    nh, nf = len(hist_labels), len(fc_labels)
    f = m["forecast"]
    ch, ex, port = m["churn"]["test"], m["expansion"]["test"], m["portfolio"]
    by_region = pr.groupby("region")[["arr_at_risk", "expansion_value"]].sum()
    top = pr.head(12)
    pts = [{"x": float(r.p_churn), "y": float(r.p_expand), "g": r.play, "r": 2 + 6 * min(1, (r.arr / 2.5e7) ** 0.5)} for r in pr.itertuples()]
    cov = m["save_coverage_top15pct"]
    data = {
        "title": "Predictive Analytics & Prioritization Dashboard",
        "subtitle": "Revenue forecasting (three methods, rolling backtest), churn and expansion prediction for every account, and a prioritised "
                    "play list for account managers: save, fix-then-grow, grow or maintain. Synthetic B2B subscription business, INR.",
        "kpis": [
            {"label": "Next-quarter forecast", "value": f"₹{f['next_quarter_forecast_inr'] / 1e7:.2f} Cr", "note": f"80% range ₹{f['next_quarter_range_inr'][0] / 1e7:.2f}-{f['next_quarter_range_inr'][1] / 1e7:.2f} Cr"},
            {"label": "Forecast error (WAPE)", "value": f"{f['backtest'][best]['wape']:.1%}", "note": f"{best}, 3-month horizon"},
            {"label": "ARR at risk", "value": f"₹{port['arr_at_risk_inr'] / 1e7:.2f} Cr", "note": f"of ₹{port['arr_inr'] / 1e7:.1f} Cr across {port['accounts']} accounts"},
            {"label": "Churn model AUC", "value": f"{ch['auc']:.3f}", "note": f"top decile churns {ch['top_decile_rate']:.0%} vs {ch['base_rate']:.0%}"},
            {"label": "Expansion pipeline", "value": f"₹{port['expansion_value_inr'] / 1e7:.2f} Cr", "note": f"expansion AUC {ex['auc']:.3f}"},
            {"label": "Churned ARR covered", "value": f"{cov['Model: ARR at risk']:.0%}", "note": f"by top 15% accounts vs {cov['Largest ARR first']:.0%} by size"},
        ],
        "sections": [
            {"id": "forecast", "type": "line", "span": 2, "title": "Monthly revenue and 6-month forecast (₹ lakh)", "sub": "Shaded band: 10th-90th percentile of backtest error",
             "labels": labels, "height": 280,
             "series": [{"name": "Actual", "values": hist_vals + [None] * nf},
                        {"name": f"Forecast ({best})", "values": [None] * (nh - 1) + [hist_vals[-1]] + [lakh(v) for v in fc["forecast"]], "dash": True}],
             "band": {"lower": [None] * nh + [lakh(v) for v in fc["lower"]], "upper": [None] * nh + [lakh(v) for v in fc["upper"]]}},
            {"id": "backtest", "type": "bar", "title": "Forecast backtest (6 origins × 12 series)", "sub": "Lower is better", "format": "pct",
             "labels": ["WAPE", "MAPE", "|Bias|"],
             "series": [{"name": k, "values": [v["wape"], v["mape"], abs(v["bias"])]} for k, v in f["backtest"].items()]},
            {"id": "coverage", "type": "hbar", "title": "Churned ARR caught by the top 15% of accounts", "sub": "Held-out accounts", "format": "pct",
             "labels": list(cov.keys()), "values": list(cov.values()), "labelWidth": 150, "colors": ["#12a594", "#98a2b3", "#98a2b3", "#98a2b3"]},
            {"id": "matrix", "type": "scatter", "title": "Account matrix: churn risk vs expansion propensity", "sub": "Dot size = ARR",
             "points": pts, "xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1, "xformat": "pct", "yformat": "pct", "xlabel": "p(churn next quarter)",
             "quadrants": {"x": 0.35, "y": 0.35, "names": ["Grow", "Fix then grow", "Maintain", "Save"]}},
            {"id": "drivers", "type": "hbar", "title": "What predicts churn", "sub": "Drop in AUC when the feature is shuffled",
             "labels": [NICE[k] for k in imp.index[:9]], "values": [round(float(v), 3) for v in imp.values[:9]], "labelWidth": 150},
            {"id": "accounts", "type": "table", "span": 2, "title": "This week's priority accounts", "sub": "Ranked by ARR at risk + expansion value, renewals in 90 days weighted up",
             "columns": [{"key": "account", "label": "Account"}, {"key": "segment", "label": "Segment"}, {"key": "region", "label": "Region"},
                         {"key": "arr", "label": "ARR", "num": True, "format": "inr"}, {"key": "p_churn", "label": "Churn", "num": True, "format": "pct"},
                         {"key": "p_expand", "label": "Expand", "num": True, "format": "pct"}, {"key": "play", "label": "Play"},
                         {"key": "reasons", "label": "Why"}, {"key": "action", "label": "Action"}],
             "rows": top[["account", "segment", "region", "arr", "p_churn", "p_expand", "play", "reasons", "action"]].to_dict("records")},
            {"id": "regions", "type": "bar", "title": "ARR at risk vs expansion value by region (₹ lakh)", "labels": by_region.index.tolist(),
             "series": [{"name": "ARR at risk", "values": [lakh(v) for v in by_region["arr_at_risk"]]},
                        {"name": "Expansion value", "values": [lakh(v) for v in by_region["expansion_value"]]}]},
            {"id": "plays", "type": "hbar", "title": "Accounts per play", "labels": list(port["plays"].keys()), "values": list(port["plays"].values()), "labelWidth": 120},
        ],
        "footer": "Generated by run.py · Khushal Narsaria",
    }
    (ROOT / "docs" / "data.js").write_text("window.DATA = " + json.dumps(data, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + ";\n")


if __name__ == "__main__":
    main()
