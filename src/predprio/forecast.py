"""Revenue forecasting: seasonal naive, Holt-Winters (own implementation), and a global
gradient-boosting model on lag features; rolling-origin backtest picks the method."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def seasonal_naive(y: np.ndarray, h: int, m: int = 12) -> np.ndarray:
    last = y[-m:]
    growth = (y[-m:].sum() / y[-2 * m:-m].sum()) if len(y) >= 2 * m else 1.0
    return np.array([last[i % m] * growth for i in range(h)])


def _hw_fit(y, m, a, b, g):
    trend = (y[m:2 * m].mean() - y[:m].mean()) / m
    centre = y[:m].mean()
    # seasonal start values with the first year's trend removed, level placed at the end of that year
    season = list(y[:m] - (centre + (np.arange(m) - (m - 1) / 2) * trend))
    level = centre + (m - 1) / 2 * trend
    sse = 0.0
    for t in range(m, len(y)):
        s = season[t - m]
        pred = level + trend + s
        sse += (y[t] - pred) ** 2
        new_level = a * (y[t] - s) + (1 - a) * (level + trend)
        trend = b * (new_level - level) + (1 - b) * trend
        level = new_level
        season.append(g * (y[t] - level) + (1 - g) * s)
    return sse, level, trend, season


def holt_winters(y: np.ndarray, h: int, m: int = 12) -> np.ndarray:
    grid = [0.1, 0.3, 0.5, 0.8]
    best = min(itertools.product(grid, [0.01, 0.05, 0.15], [0.05, 0.2, 0.4]), key=lambda p: _hw_fit(y, m, *p)[0])
    _, level, trend, season = _hw_fit(y, m, *best)
    n = len(y)
    return np.array([level + (i + 1) * trend + season[n - m + (i % m)] for i in range(h)])


def _lag_frame(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values(["series", "month"]).copy()
    g = d.groupby("series")["y"]
    d["scale"] = g.transform(lambda s: s.expanding().mean().shift(1))
    for k in (1, 2, 3, 12):
        d[f"lag{k}"] = g.shift(k) / d["scale"]
    d["roll3"] = g.transform(lambda s: s.shift(1).rolling(3).mean()) / d["scale"]
    d["month_num"] = d["month"].dt.month
    d["target"] = d["y"] / d["scale"]
    return d


FEATS = ["lag1", "lag2", "lag3", "lag12", "roll3", "month_num"]


def gbm_forecast(panel: pd.DataFrame, h: int) -> dict[str, np.ndarray]:
    """Recursive multi-step forecast with one model shared by all series."""
    d = _lag_frame(panel).dropna(subset=FEATS + ["target"])
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(d[FEATS], d["target"])
    out = {}
    for s, grp in panel.groupby("series"):
        hist = grp.sort_values("month")[["month", "y"]].copy()
        preds = []
        for i in range(h):
            nxt = hist["month"].iloc[-1] + pd.offsets.MonthBegin(1)
            tmp = pd.concat([hist, pd.DataFrame({"month": [nxt], "y": [np.nan]})]).assign(series=s)
            row = _lag_frame(tmp).iloc[[-1]]
            p = float(model.predict(row[FEATS])[0] * row["scale"].iloc[0])
            preds.append(p)
            hist = pd.concat([hist, pd.DataFrame({"month": [nxt], "y": [p]})])
        out[s] = np.array(preds)
    return out


def to_panel(rev: pd.DataFrame) -> pd.DataFrame:
    p = rev.assign(series=rev["region"] + " / " + rev["product"]).rename(columns={"revenue": "y"})
    return p[["series", "month", "y"]]


def backtest(rev: pd.DataFrame, h: int = 3, origins: int = 6) -> tuple[pd.DataFrame, dict]:
    panel = to_panel(rev)
    months = sorted(panel["month"].unique())
    rows = []
    for o in range(origins):
        cut = months[-(h + o)]
        train = panel[panel["month"] < cut]
        test = panel[(panel["month"] >= cut) & (panel["month"] < cut + pd.offsets.MonthBegin(h))]
        gbm = gbm_forecast(train, h)
        for s, grp in train.groupby("series"):
            y = grp.sort_values("month")["y"].to_numpy()
            actual = test[test["series"] == s].sort_values("month")["y"].to_numpy()
            for name, f in (("Seasonal naive", seasonal_naive(y, h)), ("Holt-Winters", holt_winters(y, h)), ("Gradient boosting (lags)", gbm[s])):
                for k in range(len(actual)):
                    rows.append({"origin": str(pd.Timestamp(cut).date()), "series": s, "method": name, "step": k + 1, "actual": actual[k], "forecast": f[k]})
    bt = pd.DataFrame(rows)
    bt["abs_err"] = (bt["actual"] - bt["forecast"]).abs()
    summary = {}
    for name, g in bt.groupby("method"):
        summary[name] = {"wape": round(float(g["abs_err"].sum() / g["actual"].sum()), 4),
                         "mape": round(float((g["abs_err"] / g["actual"]).mean()), 4),
                         "bias": round(float((g["forecast"] - g["actual"]).sum() / g["actual"].sum()), 4)}
    return bt, summary


def forecast_total(rev: pd.DataFrame, method: str, h: int = 6, rel_errors: np.ndarray | None = None) -> pd.DataFrame:
    panel = to_panel(rev)
    if method == "Gradient boosting (lags)":
        per = gbm_forecast(panel, h)
    else:
        fn = holt_winters if method == "Holt-Winters" else seasonal_naive
        per = {s: fn(g.sort_values("month")["y"].to_numpy(), h) for s, g in panel.groupby("series")}
    total = np.sum(list(per.values()), axis=0)
    last = panel["month"].max()
    idx = pd.date_range(last + pd.offsets.MonthBegin(1), periods=h, freq="MS")
    lo, hi = (np.quantile(rel_errors, [0.1, 0.9]) if rel_errors is not None and len(rel_errors) else (-0.05, 0.05))
    return pd.DataFrame({"month": idx, "forecast": total, "lower": total * (1 + lo), "upper": total * (1 + hi)})
