"""Weighted Interval Score (WIS) and submission-constraint checks.

WIS (Bracher et al. 2021) for a median ``m`` and K central intervals at coverages
``1-alpha_k``:

    IS_alpha(l,u,y) = (u-l) + (2/alpha)(l-y)1{y<l} + (2/alpha)(y-u)1{y>u}
    WIS = ( 0.5|y-m| + sum_k (alpha_k/2) IS_alpha_k ) / (K + 0.5)

Lower is better. ``validate_constraints`` enforces the challenge format: Sunday dates,
non-negative values, and nested intervals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import INTERVALS, PREDICTION_COLUMNS, QUANTILE_TO_COLUMN


def wis(y: np.ndarray, quantiles: pd.DataFrame) -> np.ndarray:
    """Per-row WIS. ``quantiles`` has the nine :data:`PREDICTION_COLUMNS`."""
    y = np.asarray(y, dtype=float)
    med = quantiles["pred"].to_numpy(float)
    total = 0.5 * np.abs(y - med)
    for cov, (lo_q, hi_q) in INTERVALS.items():
        alpha = round(1.0 - cov, 6)
        lo = quantiles[QUANTILE_TO_COLUMN[lo_q]].to_numpy(float)
        hi = quantiles[QUANTILE_TO_COLUMN[hi_q]].to_numpy(float)
        is_alpha = (hi - lo) + (2.0 / alpha) * (lo - y) * (y < lo) + (2.0 / alpha) * (y - hi) * (y > hi)
        total = total + (alpha / 2.0) * is_alpha
    return total / (len(INTERVALS) + 0.5)


def score(predictions: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    """Join predictions to observed cases on (uf, date) and attach WIS + coverage per week.

    ``predictions``: uf, date, + PREDICTION_COLUMNS. ``actuals``: uf, date, y. Only
    weeks with an observed ``y`` are scored (so it works on the partial open season).
    """
    m = predictions.merge(actuals[["uf", "date", "y"]], on=["uf", "date"], how="inner").dropna(subset=["y"])
    if m.empty:
        return m.assign(wis=pd.Series(dtype=float))
    y = m["y"].to_numpy(float)
    m = m.copy()
    m["wis"] = wis(y, m)
    m["ae"] = np.abs(y - m["pred"].to_numpy(float))
    for cov, (lo_q, hi_q) in INTERVALS.items():
        lo = m[QUANTILE_TO_COLUMN[lo_q]].to_numpy(float)
        hi = m[QUANTILE_TO_COLUMN[hi_q]].to_numpy(float)
        m[f"cov{int(cov*100)}"] = ((y >= lo) & (y <= hi)).astype(float)
    return m


def summarise(scored: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    cov_cols = [c for c in scored.columns if c.startswith("cov")]
    agg = {"wis": "mean", "ae": "mean", **{c: "mean" for c in cov_cols}}
    if by:
        return scored.groupby(by, as_index=False).agg(agg)
    return scored.agg(agg).to_frame().T


def validate_constraints(predictions: pd.DataFrame) -> list[str]:
    """Return a list of constraint violations (empty = valid submission)."""
    problems: list[str] = []
    dates = pd.to_datetime(predictions["date"])
    if not (dates.dt.dayofweek == 6).all():           # 6 = Sunday
        problems.append("not all dates are Sundays")
    q = predictions[PREDICTION_COLUMNS].to_numpy(float)
    if not np.isfinite(q).all():
        problems.append("non-finite quantile values")
    if (q < 0).any():
        problems.append("negative quantile values")
    if not (q[:, :-1] <= q[:, 1:] + 1e-6).all():
        problems.append("intervals not nested (quantile crossing)")
    return problems
