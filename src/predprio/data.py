"""Synthetic B2B subscription business: accounts with usage and support history, monthly
revenue by region and product (trend + seasonality + noise), and next-quarter outcomes
(churned / expanded) driven by hidden rules, so predictions can be checked."""
from __future__ import annotations

import numpy as np
import pandas as pd

REGIONS = ["North", "South", "West", "East"]
PRODUCTS = ["Core", "Analytics", "Automation"]
SEGMENTS = ["SMB", "Mid-market", "Enterprise"]
INDUSTRIES = ["Retail", "BFSI", "Manufacturing", "Healthcare", "IT Services", "Logistics", "Education"]


def revenue_series(seed: int = 3, months: int = 42, start: str = "2023-06-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=months, freq="MS")
    rows = []
    for r_i, region in enumerate(REGIONS):
        for p_i, product in enumerate(PRODUCTS):
            base = rng.uniform(40, 160) * 1e5
            growth = rng.uniform(0.006, 0.022)
            amp = rng.uniform(0.04, 0.12)
            t = np.arange(months)
            # Indian B2B budgets: strong March (fiscal year end), soft April-May, festive bump Oct-Nov
            month = idx.month.to_numpy()
            season = np.select([month == 3, np.isin(month, [4, 5]), np.isin(month, [10, 11])], [1.6, -0.9, 0.7], 0.0) * amp
            y = base * (1 + growth) ** t * (1 + season) * (1 + rng.normal(0, 0.03, months))
            if r_i == 2 and p_i == 2:  # a product launch steps one series up
                y[24:] *= 1.18
            rows += [{"month": m, "region": region, "product": product, "revenue": round(v, -2)} for m, v in zip(idx, y)]
    return pd.DataFrame(rows)


def accounts(seed: int = 9, n: int = 1400) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    seg = rng.choice(SEGMENTS, n, p=[0.55, 0.32, 0.13])
    arr = np.round(np.where(seg == "SMB", rng.lognormal(12.6, 0.5, n), np.where(seg == "Mid-market", rng.lognormal(13.8, 0.5, n), rng.lognormal(15.1, 0.5, n))), -3)
    tenure = rng.integers(2, 72, n)
    seats_bought = np.round(arr / rng.uniform(9000, 14000, n)).astype(int) + 3
    utilisation = np.clip(rng.beta(4, 2.2, n) + rng.normal(0, 0.05, n), 0.05, 1.3)
    usage_trend = np.round(rng.normal(0, 0.12, n), 3)               # change in weekly active users over 90 days
    tickets_90d = rng.poisson(2 + 3 * (utilisation < 0.4))
    sev1 = rng.binomial(tickets_90d, 0.08)
    nps = np.clip(np.round(rng.normal(30 + 40 * (utilisation - 0.6) + 60 * usage_trend, 25)), -100, 100)
    exec_sponsor = rng.random(n) < np.where(seg == "Enterprise", 0.7, 0.35)
    days_to_renewal = rng.integers(5, 365, n)
    late_payments = rng.poisson(0.3, n)
    products_used = rng.choice([1, 2, 3], n, p=[0.5, 0.35, 0.15])
    champion_left = rng.random(n) < 0.07
    df = pd.DataFrame({
        "account_id": [f"AC{i:04d}" for i in range(1, n + 1)],
        "account": [f"{a} {b}" for a, b in zip(rng.choice(["Sarvam", "Tejas", "Navya", "Kaveri", "Ganga", "Aravali", "Nilgiri", "Sahyadri",
                                                            "Vindhya", "Konark", "Ajanta", "Hampi", "Sanchi", "Dhauli", "Lothal"], n),
                                               rng.choice(["Retail", "Finance", "Motors", "Pharma", "Foods", "Infotech", "Textiles", "Logistics"], n))],
        "segment": seg, "industry": rng.choice(INDUSTRIES, n), "region": rng.choice(REGIONS, n), "arr": arr,
        "tenure_months": tenure, "seats_bought": seats_bought, "seat_utilisation": np.round(utilisation, 3),
        "usage_trend_90d": usage_trend, "tickets_90d": tickets_90d, "sev1_tickets_90d": sev1, "nps": nps,
        "exec_sponsor": exec_sponsor, "days_to_renewal": days_to_renewal, "late_payments_12m": late_payments,
        "products_used": products_used, "champion_left": champion_left,
    })
    zc = (-2.2 - 3.2 * (utilisation - 0.6) - 5 * usage_trend + 0.18 * tickets_90d + 0.6 * sev1 - 0.012 * nps
          - 0.6 * exec_sponsor + 0.45 * late_payments + 1.4 * champion_left - 0.35 * (products_used - 1)
          - 0.012 * tenure + 0.8 * (days_to_renewal < 90) + rng.normal(0, 0.6, n))
    ze = (-2.4 + 3.0 * (utilisation - 0.8) + 4 * usage_trend + 0.009 * nps + 0.5 * exec_sponsor - 0.3 * (products_used - 1)
          + 0.4 * (seg == "Mid-market") - 0.5 * champion_left + rng.normal(0, 0.6, n))
    churn = rng.random(n) < 1 / (1 + np.exp(-zc))
    expand = (~churn) & (rng.random(n) < 1 / (1 + np.exp(-ze)))
    df["churned_next_q"] = churn.astype(int)
    df["expanded_next_q"] = expand.astype(int)
    df["expansion_potential"] = np.round(arr * np.clip(0.15 + 0.5 * np.maximum(utilisation - 0.75, 0) + 0.15 * (3 - products_used), 0.1, 0.9), -3)
    return df
