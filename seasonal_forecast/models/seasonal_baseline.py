"""Seasonal baseline: per-epiweek historical distribution of cases.

For each state and each target week, it takes the historical cases observed in that
**week-of-year** (pooled over neighbouring weeks to stabilise small samples, and over
a configurable number of recent years), uses their **median** as the point forecast,
and builds the prediction intervals from the **historical quantiles** of that pool
(or a log-normal fit). Strictly leakage-safe: only weeks ≤ EW25 of the season year
feed the distribution. All knobs live in :data:`seasonal_forecast.config.BASELINE`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, t as tdist

from ..config import BASELINE, QUANTILE_LEVELS, winsor_std
from .base import ForecastModel, quantile_frame


class SeasonalBaseline(ForecastModel):
    name = "seasonal_baseline"

    def __init__(self, **overrides):
        self.cfg = {**BASELINE, **overrides}

    def _pool(self, by_woy: dict[int, np.ndarray], woy: int, window: int) -> np.ndarray:
        """Historical cases for ``woy`` pooled over ±``window`` weeks (circular in 1..53)."""
        vals = []
        for d in range(-window, window + 1):
            w = ((woy - 1 + d) % 53) + 1
            if w in by_woy:
                vals.append(by_woy[w])
        return np.concatenate(vals) if vals else np.array([])

    def _quantiles_for_pool(self, pool: np.ndarray) -> dict[float, float]:
        """The 9 quantiles for one week from its pooled historical cases."""
        cfg = self.cfg
        if cfg["quantile_method"] == "empirical":
            q = {ql: float(np.quantile(pool, ql)) for ql in QUANTILE_LEVELS}
            if cfg["sigma_scale"] != 1.0:                       # widen around the median
                med = q[0.5]
                q = {ql: med + cfg["sigma_scale"] * (q[ql] - med) for ql in QUANTILE_LEVELS}
            return q
        # log-space parametric: centre = log1p(median), scale = historical log-spread.
        # The spread uses an upper-winsorised std when robust_sigma is on (post-outbreak
        # hangover guard) — otherwise plain std. The centre is the median (already robust).
        lg = np.log1p(np.clip(pool, 0, None))
        center = np.log1p(np.median(pool)) if cfg["center"] == "median" else float(np.mean(lg))
        raw_sigma = winsor_std(lg, cfg.get("robust_trim", 0.10), robust=cfg.get("robust_sigma", False))
        sigma = max(raw_sigma * cfg["sigma_scale"], cfg["sigma_floor_log"])
        if cfg["quantile_method"] == "student_t":
            # body-matched Student-t: the 50% interval matches a Gaussian, the far tail fattens,
            # so the upper bound reaches a rare +~3σ event without widening the body.
            df = float(cfg["tail_df"])
            scale = norm.ppf(0.75) / tdist.ppf(0.75, df)
            return {ql: float(np.expm1(center + tdist.ppf(ql, df) * sigma * scale)) for ql in QUANTILE_LEVELS}
        # lognormal (Gaussian in log space)
        return {ql: float(np.expm1(center + norm.ppf(ql) * sigma)) for ql in QUANTILE_LEVELS}

    def forecast_one(self, panel, season, uf: str) -> pd.DataFrame:
        cfg = self.cfg
        hist = panel.history(uf, season)
        if cfg["history_years"]:                       # keep only the most recent N years
            min_ew = (season.start_year - int(cfg["history_years"])) * 100 + 1
            hist = hist[hist["epiweek"] >= min_ew]
        tgt = panel.target(uf, season)

        cases = hist["casos"].to_numpy(float)
        woy_h = (hist["epiweek"].to_numpy() % 100).astype(int)
        by_woy = {int(w): cases[woy_h == w] for w in np.unique(woy_h)}
        all_cases = cases if len(cases) else np.array([0.0])

        q: dict[float, list[float]] = {ql: [] for ql in QUANTILE_LEVELS}
        for woy in (tgt["epiweek"].to_numpy() % 100).astype(int):
            window = cfg["smooth_window"]
            pool = self._pool(by_woy, woy, window)
            while len(pool) < cfg["min_obs_per_week"] and window < 8:
                window += 1
                pool = self._pool(by_woy, woy, window)
            if len(pool) == 0:
                pool = all_cases
            qw = self._quantiles_for_pool(pool)
            for ql in QUANTILE_LEVELS:
                q[ql].append(qw[ql])

        return quantile_frame(tgt["date"], {ql: np.array(q[ql], float) for ql in QUANTILE_LEVELS})
