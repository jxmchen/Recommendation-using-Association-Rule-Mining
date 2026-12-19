"""Sizing an A/B test of suggestions (docs/analysis_plan.md, section 8).

Customers are randomised, so orders from one customer are correlated. The
variance of mean revenue per order is inflated by the design effect
1 + (m - 1) * ICC, with m = sum(m_i^2) / sum(m_i) for unequal cluster sizes and
the ICC from a one-way ANOVA. Inputs come from final-train orders with a
customer ID only, so the test period stays untouched.

As pre-registered, the inputs span all of final train (21 months), so the
cluster sizes are those of a 21-month experiment. A post-hoc variant (deviation
3) uses only the last `window_days` of final train, closer to a real test.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import norm

from . import config


def icc(values: np.ndarray, groups: np.ndarray) -> float:
    """One-way ANOVA intraclass correlation for unequal group sizes (floored at 0)."""
    _, g = np.unique(groups, return_inverse=True)
    k = int(g.max()) + 1
    n = len(values)
    if k < 2 or n == k:  # one cluster, or no cluster with two orders: nothing to estimate
        return 0.0
    sizes = np.bincount(g, minlength=k).astype(float)
    means = np.bincount(g, weights=values, minlength=k) / sizes
    grand = values.mean()
    ssb = float((sizes * (means - grand) ** 2).sum())
    ssw = float(((values - means[g]) ** 2).sum())
    msb, msw = ssb / (k - 1), ssw / (n - k)
    n0 = (n - (sizes**2).sum() / n) / (k - 1)
    rho = (msb - msw) / (msb + (n0 - 1) * msw)
    return max(0.0, float(rho))


def size(revenue: np.ndarray, customers: np.ndarray, cfg: config.Config) -> dict[str, Any]:
    v = cfg.value
    _, g = np.unique(customers, return_inverse=True)
    m_i = np.bincount(g).astype(float)
    m = float((m_i**2).sum() / m_i.sum())
    rho = icc(revenue, customers)
    deff = 1 + (m - 1) * rho
    mu, sigma = float(revenue.mean()), float(revenue.std(ddof=1))
    z = norm.ppf(1 - v.alpha / 2) + norm.ppf(v.power)
    orders = {
        f"{e:g}": float(np.ceil(2 * z**2 * sigma**2 * deff / (e * mu) ** 2)) for e in v.effects
    }
    return {
        "orders_used": len(revenue),
        "customers": len(m_i),
        "mean_revenue": mu,
        "sd_revenue": sigma,
        "orders_per_customer": float(m_i.mean()),
        "cluster_size_m": m,
        "icc": rho,
        "design_effect": deff,
        "orders_per_arm": orders,
        "customers_per_arm": {k: float(np.ceil(o / m_i.mean())) for k, o in orders.items()},
    }


def _both(t: pl.DataFrame, cfg: config.Config) -> dict[str, Any]:
    revenue = t["revenue"].to_numpy().astype(float)
    customers = t["customer"].to_numpy()
    cap = float(np.quantile(revenue, 0.99))
    return {
        "first_day": str(t["day"].min()),
        "last_day": str(t["day"].max()),
        "raw": size(revenue, customers, cfg),
        "winsorised_p99": {"cap": cap, **size(np.minimum(revenue, cap), customers, cfg)},
    }


def run(train: pl.DataFrame, cfg: config.Config) -> dict[str, Any]:
    t = train.filter(pl.col("customer").is_not_null())
    last = t["day"].max()
    if not isinstance(last, date):
        raise ValueError("no final-train orders with a customer ID to size the A/B test from")
    window = t.filter(pl.col("day") > last - timedelta(days=cfg.value.window_days))
    return {"final_train": _both(t, cfg), "post_hoc_window": _both(window, cfg)}
