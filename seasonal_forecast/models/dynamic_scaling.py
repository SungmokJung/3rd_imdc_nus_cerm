"""Dynamic-scaling seasonal model: historical seasonal quantiles x a current-year intensity.

The flat seasonal baseline ignores how severe the *current* year already looks. This
model fixes that with an **Intensity Factor**: it compares the issue year's cases up to
EW25 against the historical median of that same EW1-25 window, and scales the entire
seasonal forecast up (severe early year) or down (mild early year), clamped to
[0.4, 4.0]. The seasonal *shape and spread* come from the historical per-week quantiles
(0.025 … 0.975); multiplying every quantile by the Intensity Factor gives the prediction
intervals. Strictly leakage-safe — the factor uses only EW1-25 of the issue year, known
at the cutoff.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import QUANTILE_LEVELS
from .base import ForecastModel, quantile_frame


class DynamicScaling(ForecastModel):
    name = "dynamic_scaling"

    def __init__(self, clamp=(0.4, 4.0), early_weeks=(1, 25), smooth_window=2,
                 min_obs=5, tail_widen=1.0):
        self.clamp = clamp
        self.early_weeks = early_weeks
        self.smooth_window = smooth_window
        self.min_obs = min_obs
        self.tail_widen = tail_widen      # extra multiplier on the outer upper quantiles (honest tail)

    def _intensity(self, hist: pd.DataFrame, issue_year: int) -> float:
        """current EW1-25 total vs the historical median of EW1-25 totals (clamped)."""
        lo, hi = self.early_weeks
        h = hist.copy()
        h["woy"] = h["epiweek"] % 100
        h["year"] = h["epiweek"] // 100
        early = h[(h["woy"] >= lo) & (h["woy"] <= hi)]
        by_year = early.groupby("year")["casos"].sum()
        cur = by_year.get(issue_year, np.nan)
        past = by_year[by_year.index < issue_year]
        med = float(past.median()) if len(past) else np.nan
        if not (np.isfinite(cur) and np.isfinite(med) and med > 0):
            return 1.0
        return float(np.clip(cur / med, self.clamp[0], self.clamp[1]))

    def _pool(self, by_woy: dict[int, np.ndarray], woy: int, window: int) -> np.ndarray:
        vals = [by_woy[w] for d in range(-window, window + 1)
                if (w := ((woy - 1 + d) % 53) + 1) in by_woy]
        return np.concatenate(vals) if vals else np.array([])

    def forecast_one(self, panel, season, uf: str) -> pd.DataFrame:
        hist = panel.history(uf, season)
        tgt = panel.target(uf, season)
        intensity = self._intensity(hist, season.start_year)

        # seasonal pattern = historical per-week-of-year case quantiles (past years for the season weeks)
        cases = hist["casos"].to_numpy(float)
        woy_h = (hist["epiweek"].to_numpy() % 100).astype(int)
        by_woy = {int(w): cases[woy_h == w] for w in np.unique(woy_h)}
        allc = cases if len(cases) else np.array([0.0])

        q = {ql: [] for ql in QUANTILE_LEVELS}
        for woy in (tgt["epiweek"].to_numpy() % 100).astype(int):
            window = self.smooth_window
            pool = self._pool(by_woy, woy, window)
            while len(pool) < self.min_obs and window < 8:
                window += 1
                pool = self._pool(by_woy, woy, window)
            if len(pool) == 0:
                pool = allc
            for ql in QUANTILE_LEVELS:
                val = float(np.quantile(pool, ql)) * intensity
                if self.tail_widen != 1.0 and ql >= 0.9:    # optional honest extra upper hedge
                    med = float(np.quantile(pool, 0.5)) * intensity
                    val = med + self.tail_widen * (val - med)
                q[ql].append(val)
        return quantile_frame(tgt["date"], {ql: np.array(q[ql], float) for ql in QUANTILE_LEVELS})
