# Revenue forecasts and account priorities

[**Explore the forecast ↗**](https://khushal-narsaria.github.io/forecast.html) · [Run it](#run-it) · [Results](#results) · [Portfolio](https://khushal-narsaria.github.io/)

Compare the forecast with past results, then explore the account matrix. The demo separates accounts at risk of churn from accounts with room to expand.

![tests](https://github.com/Khushal-Narsaria/Predictive-Analytics-Prioritization-Dashboard/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Three questions every B2B revenue team asks each week, answered with models that are tested before they are trusted:

1. **How much revenue will we book next quarter?** Three forecasting methods are compared in a rolling backtest across 4 regions × 3 products, and the best one produces the forecast with an error band taken from its own backtest misses.
2. **Which customers are about to churn, and which are ready to buy more?** Churn and expansion models score all 1,400 accounts from usage, support, payment and relationship signals.
3. **Who should account managers call this week?** ARR at risk plus expansion value, weighted up for renewals within 90 days, becomes a ranked list. Each account gets a play (Save, Fix then grow, Grow, Maintain), the reasons behind it, and an action.

[![Revenue forecasts and account priorities dashboard](docs/img/dashboard.png)](https://khushal-narsaria.github.io/forecast.html)

## What's inside

| Path | What it does |
| --- | --- |
| `src/predprio/data.py` | Synthetic subscription business: 42 months of revenue by region and product (growth, Indian fiscal-year seasonality, a product launch), 1,400 accounts with next-quarter outcomes |
| `src/predprio/forecast.py` | Seasonal naive, Holt-Winters (implemented from scratch with a parameter grid), a global gradient-boosting model on lag features, rolling-origin backtest |
| `src/predprio/accounts.py` | Churn and expansion models (chosen by 5-fold CV AUC), account prioritization, plays, reasons, save-coverage backtest |
| `run.py` | Runs everything and writes `results/` and the dashboard data |

## Results

**Forecasting:** rolling backtest, 6 forecast origins, 3-month horizon, 12 series.

| Method | WAPE | MAPE | Bias |
| --- | --- | --- | --- |
| Gradient boosting (lags) | 4.9% | 5.1% | +2.5% |
| Holt-Winters (selected) | 3.2% | 3.0% | -0.8% |
| Seasonal naive | 4.4% | 4.1% | +0.7% |

Holt-Winters wins: it adapts its level and trend to recent months, while seasonal naive copies last year's shape and the lag-based gradient-boosting model has little history per series (42 months) to learn from. The pipeline always picks whichever method wins the backtest.

Next-quarter forecast: **₹68.05 Cr** (80% range ₹67.30 Cr to ₹70.00 Cr); last quarter actual ₹68.21 Cr.

**Account models:** 30% of accounts held out.

| Model | Chosen by CV | Test AUC | Brier | Base rate | Rate in top decile |
| --- | --- | --- | --- | --- | --- |
| Churn next quarter | Logistic regression (0.811) | 0.81 | 0.0947 | 13.3% | 47.6% |
| Expansion next quarter | Logistic regression (0.732) | 0.729 | 0.0912 | 11.0% | 28.6% |

**Does the prioritization help?** If account managers can run a proper save play on only 15% of accounts, this is how much of the ARR that actually churned sits in the accounts each method picks:

| Ranking | Churned ARR covered |
| --- | --- |
| Model: ARR at risk | 59.4% |
| Largest ARR first | 38.8% |
| Lowest NPS first | 37.9% |
| Random | 11.4% |

**Portfolio today:** 1400 accounts, ₹144.64 Cr ARR, ₹16.14 Cr probability-weighted ARR at risk, ₹6.65 Cr probability-weighted expansion. Plays: Maintain 1200, Save 133, Grow 67.

## Screenshots

**Revenue forecast with backtest-based band**

![Forecast](docs/img/forecast.png)

**Account matrix:** churn risk vs expansion propensity

![Matrix](docs/img/matrix.png)

**This week's priority accounts** with reasons and actions

![Accounts](docs/img/accounts.png)

## Run it

```bash
pip install -r requirements.txt
python run.py
pytest -q
```

Open `docs/index.html` for the dashboard. Outputs: [`results/account_priorities.csv`](results/account_priorities.csv), [`results/revenue_forecast.csv`](results/revenue_forecast.csv), [`results/forecast_backtest.csv`](results/forecast_backtest.csv), [`results/metrics.json`](results/metrics.json).

## Notes

- The data is synthetic, built so the true drivers are known: low seat utilisation, falling usage, sev-1 tickets, a departed champion and late payments raise churn; high utilisation and rising usage drive expansion.
- Forecast intervals come from the method's own backtest errors, not from a distribution assumption.
- To use real data, replace `data.revenue_series` and `data.accounts` with loaders that return the same columns.

## Tech

Python · pandas · scikit-learn · NumPy · vanilla JS + SVG dashboard
