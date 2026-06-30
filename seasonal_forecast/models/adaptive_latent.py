"""Time-Varying Adaptive Latent Scaling — a structural-epi forecaster.

A mechanistic alternative to pure statistical scaling, built exactly to spec:

1. **Latent profile.** Historical weekly cases are normalised by that year's susceptibility
   ``St`` to remove immunity variation, giving the disease's "true potential" per week-of-year.
2. **Susceptibility scaling.** The forecast multiplies that latent profile by the forecast
   year's ``St`` (leakage-safe: persistence of the latest year ≤ issue, ≤2024).
3. **Relative R0.** Each week is adjusted by ``relR0[w] / relR0_hist_avg[woy]`` to capture
   weather-driven transmission (leakage-safe: observed ≤ cutoff, climatology beyond → ≈1 deep
   in the horizon).
4. **Momentum decay.** A momentum factor from the last ``MOM_WEEKS`` observed weeks, decayed
   back toward the historical average by ``MOM_DECAY`` per week into the future, so short-term
   spikes don't dominate long-horizon weeks.
5. **Mixed median/mean.** The point forecast is ``0.70*median + 0.35*mean`` of the scaled
   latent distribution — a deliberate slight upward bias for dengue's fat right tail.
6. **Horizon uncertainty.** Intervals widen as ``1 + 0.015 * weeks_out``.

Leakage-safe throughout. HONEST NOTE: St is backward-looking and relR0 tested neutral/harmful
in this pipeline; this is a fair, exact test of whether the structural framing changes that.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, t as tdist

from ..config import QUANTILE_LEVELS
from ..features.extra import _ST_LAST_YEAR, _load_relr0, _load_st
from .base import ForecastModel, quantile_frame


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _expit(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


class AdaptiveLatentScaling(ForecastModel):
    name = "adaptive_latent"

    # all hyperparameters (per the spec)
    MOM_WEEKS = 12          # weeks of recent data for the momentum factor
    MOM_DECAY = 0.95        # momentum decays toward the historical average per week into the future
    MEDIAN_W = 0.70         # blend weight on the median
    MEAN_W = 0.35           # blend weight on the mean (0.70+0.35=1.05 -> slight upward bias)
    HORIZON_UNC = 0.015     # interval widening per week out: 1 + 0.015*weeks_out
    MOM_CLIP = (0.5, 2.0)   # clip the momentum multiplier
    SMOOTH = 1              # +/- weeks-of-year pooled for the latent profile
    ST_METHOD = "persist"   # "persist" (last known St held flat) | "project" (damped logit drift)
    ST_PHI = 0.85           # damping for the St projection drift
    TAIL_DF = None          # None = spec'd intervals; float = Student-t heavy UPPER tail (hedge the outbreak)

    def __init__(self, **overrides):
        for k, v in overrides.items():
            setattr(self, k.upper() if not k.isupper() else k, v)

    # -- susceptibility (St) ------------------------------------------------
    def _st_series(self, uf: str) -> dict[int, float]:
        st = _load_st()
        g = st[st.uf == uf]
        return dict(zip(g.year.astype(int), g.S.astype(float)))

    def _st_forecast(self, st_by_year: dict[int, float], issue_year: int) -> float:
        """St entering the peak year (issue_year+1), leakage-safe.

        ``persist`` holds the latest known St (≤ min(issue, 2024)) flat; ``project``
        extrapolates it to the peak year with a damped random-walk drift in logit space
        (St moves slowly, so a damped drift avoids runaway multi-year extrapolation).
        """
        peak_year = issue_year + 1
        known = {y: s for y, s in st_by_year.items() if y <= min(issue_year, _ST_LAST_YEAR)}
        if not known:
            return float(np.mean(list(st_by_year.values()) or [0.5]))
        last_year = max(known)
        if self.ST_METHOD == "persist" or last_year >= peak_year:
            return float(known.get(peak_year, known[last_year]))
        yrs = sorted(known)
        x = _logit(np.array([known[y] for y in yrs]))
        drift = float(np.mean(np.diff(x))) if len(x) > 1 else 0.0
        h = peak_year - last_year
        decay = sum(self.ST_PHI ** k for k in range(1, h + 1))
        return float(_expit(x[-1] + drift * decay))

    def _pool(self, by_woy, woy, window):
        vals = [by_woy[w] for d in range(-window, window + 1)
                if (w := ((woy - 1 + d) % 53) + 1) in by_woy]
        return np.concatenate(vals) if vals else np.array([])

    def forecast_one(self, panel, season, uf: str) -> pd.DataFrame:
        hist = panel.history(uf, season).copy()
        tgt = panel.target(uf, season).sort_values("epiweek")
        st_by_year = self._st_series(uf)
        st_fc = self._st_forecast(st_by_year, season.start_year)

        # 1. latent profile: cases / St(year)
        hist["year"] = hist["epiweek"] // 100
        hist["woy"] = hist["epiweek"] % 100
        hist["st"] = hist["year"].map(st_by_year).fillna(np.mean(list(st_by_year.values()) or [0.5]))
        hist["latent"] = hist["casos"] / hist["st"].clip(lower=1e-3)
        by_woy = {int(w): hist.loc[hist.woy == w, "latent"].to_numpy() for w in hist.woy.unique()}
        allc = hist["latent"].to_numpy() if len(hist) else np.array([0.0])

        # 3. relR0 climatology (leakage-safe) + observed near the cutoff
        r = _load_relr0(); rg = r[r.uf == uf]
        robs = dict(zip(rg.epiweek, rg.relR0))
        rpre = rg[rg.epiweek <= season.cutoff]
        rclim = rpre.assign(woy=rpre.epiweek % 100).groupby("woy")["relR0"].mean().to_dict()

        # 4. momentum from the last MOM_WEEKS observed weeks: actual vs latent-profile expectation
        recent = hist.sort_values("epiweek").tail(self.MOM_WEEKS)
        exp, act = [], []
        for _, rr in recent.iterrows():
            pool = self._pool(by_woy, int(rr.woy), self.SMOOTH)
            if len(pool):
                exp.append(np.median(pool) * rr.st); act.append(rr.casos)
        momentum = float(np.clip(np.sum(act) / max(np.sum(exp), 1e-6), *self.MOM_CLIP)) if exp else 1.0

        # build the 9 quantiles per target week
        q = {ql: [] for ql in QUANTILE_LEVELS}
        cutoff_idx = season.cutoff
        for _, row in tgt.iterrows():
            ew = int(row.epiweek); woy = ew % 100
            weeks_out = max(1, (np.searchsorted(sorted(tgt.epiweek), ew) + 1))  # 1-based horizon
            pool = self._pool(by_woy, woy, self.SMOOTH)
            if len(pool) == 0:
                pool = allc
            # 2. scale latent by forecast susceptibility
            scale = st_fc
            # 3. R0 adjustment (observed before cutoff else climatology -> ~1 in the future)
            rv = robs.get(ew) if ew <= cutoff_idx else rclim.get(woy)
            r_ratio = (rv / rclim.get(woy, rv)) if (rv and rclim.get(woy)) else 1.0
            # 4. momentum decayed toward 1 (historical average) with horizon
            mom = 1.0 + (momentum - 1.0) * (self.MOM_DECAY ** weeks_out)
            mult = scale * r_ratio * mom
            base = {ql: float(np.quantile(pool, ql)) * mult for ql in QUANTILE_LEVELS}
            base_med = base[0.5]
            base_mean = float(np.mean(pool)) * mult
            # 5. mixed median/mean point forecast (slight upward bias)
            pred = self.MEDIAN_W * base_med + self.MEAN_W * base_mean
            # 6. horizon-widened intervals re-centred on the blended point forecast
            width = 1.0 + self.HORIZON_UNC * weeks_out
            for ql in QUANTILE_LEVELS:
                q[ql].append(pred + width * (base[ql] - base_med) if ql != 0.5 else pred)

        qmat = {ql: np.array(q[ql], float) for ql in QUANTILE_LEVELS}
        if self.TAIL_DF:
            # body-matched Student-t heavy UPPER tail (hedge the unforecastable outbreak):
            # keep the median + 50% interval, refit the outer upper quantiles from a fat tail.
            med = qmat[0.5]; u50 = qmat[0.75]
            sig = np.clip(np.where(med > 0,
                          np.log(np.maximum(u50, med * 1.0001) / np.maximum(med, 1e-6)) / norm.ppf(0.75),
                          0.0), 1e-4, None)
            scale = norm.ppf(0.75) / tdist.ppf(0.75, self.TAIL_DF)
            for ql in (0.90, 0.95, 0.975):
                qmat[ql] = med * np.exp(sig * tdist.ppf(ql, self.TAIL_DF) * scale)
        return quantile_frame(tgt["date"], qmat)
