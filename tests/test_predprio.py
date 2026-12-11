import numpy as np
import pandas as pd

from predprio import accounts as A
from predprio import forecast as F
from predprio.data import accounts, revenue_series


def test_seasonal_naive_repeats_season_with_growth():
    y = np.array([10, 20, 30, 40] * 2, dtype=float)
    f = F.seasonal_naive(y, 4, m=4)
    assert np.allclose(f, [10, 20, 30, 40])


def test_holt_winters_tracks_trend_and_season():
    t = np.arange(48)
    y = 100 + 2 * t + 10 * np.sin(2 * np.pi * t / 12)
    f = F.holt_winters(y, 12)
    truth = 100 + 2 * np.arange(48, 60) + 10 * np.sin(2 * np.pi * np.arange(48, 60) / 12)
    assert np.mean(np.abs(f - truth) / truth) < 0.03


def test_backtest_has_no_future_leakage():
    rev = revenue_series(months=30)
    bt, summary = F.backtest(rev, h=3, origins=2)
    assert set(summary) == {"Seasonal naive", "Holt-Winters", "Gradient boosting (lags)"}
    assert all(0 < v["wape"] < 0.3 for v in summary.values())
    assert bt["step"].max() == 3


def test_forecast_total_shape_and_band():
    rev = revenue_series(months=30)
    fc = F.forecast_total(rev, "Holt-Winters", h=6, rel_errors=np.array([-0.04, 0.0, 0.05]))
    assert len(fc) == 6 and (fc["lower"] <= fc["forecast"]).all() and (fc["upper"] >= fc["forecast"]).all()
    assert fc["month"].iloc[0] > pd.Timestamp(rev["month"].max())


def test_churn_model_and_prioritisation():
    acc = accounts(n=900)
    tr, te, models = A.train_models(acc)
    assert models["churned_next_q"]["test"]["auc"] > 0.7
    pr = A.prioritize(acc.drop(columns=["churned_next_q", "expanded_next_q"]),
                      models["churned_next_q"]["model"], models["expanded_next_q"]["model"])
    assert pr["priority_value"].is_monotonic_decreasing
    assert set(pr["play"]) <= {"Save", "Fix then grow", "Grow", "Maintain"}
    assert (pr.loc[pr["play"] == "Save", "p_churn"] >= 0.35).all()
    cov = A.coverage(te, models["churned_next_q"]["model"].predict_proba(A.features(te))[:, 1])
    assert cov["Model: ARR at risk"] > cov["Random"]


def test_reasons_are_human_readable():
    r = pd.Series({"seat_utilisation": 0.3, "usage_trend_90d": -0.2, "sev1_tickets_90d": 1, "champion_left": True,
                   "late_payments_12m": 0, "days_to_renewal": 30, "nps": -10})
    out = A.reasons(r)
    assert "only 30% of seats used" in out and "champion left" in out and "renews in 30 days" in out
