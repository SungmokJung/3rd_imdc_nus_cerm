"""Structural / state-space time-series model ("structural_ts").

A per-state STRUCTURAL time-series model that tracks dengue's LEVEL, TREND and seasonal
SHAPE explicitly, rather than a flat per-week climatology. For each state we fit a
``statsmodels`` :class:`UnobservedComponents` model on the weekly ``log1p(incidence)``
(cases per 100k) observed through the EW25 cutoff:

* **local linear trend** -- a stochastic level + slope (the deseasonalised dengue level
  and its drift), and
* a **stochastic annual seasonal** in the trigonometric (``freq_seasonal``) form with a
  handful of harmonics -- a smooth, slowly-evolving estimate of the within-year shape
  (peak in Feb-Apr, trough mid-year) that is far cleaner than a raw per-week empirical
  climatology, especially for the small/noisy states.

Why the components are *re-projected* rather than forecast raw
-------------------------------------------------------------
The target season spans EW41(Y)..EW40(Y+1) -- i.e. ~16-68 weeks after the EW25(Y)
cutoff. A raw long-horizon ``get_forecast`` from a local-linear-trend model is unusable
at this horizon: the stochastic slope extrapolates the level off to +/-infinity and the
predictive variance explodes (log-space SD > 10). So we use the Kalman SMOOTHER for what
it is good at -- estimating the *seasonal shape* and the one-step *residual scale* -- and
then re-anchor the level consistently:

1. Build the deseasonalised level series ``d[t] = y[t] - seas_avg[woy[t]]`` using the
   estimated (averaged-by-week-of-year) seasonal shape.
2. The forecast base level is the long-run deseasonalised level shrunk toward the recent
   (last ~quarter, a leakage-safe pre-season signal of the issue year's activity) level:
   ``base = clim_level + LAMBDA * anomaly``. The recent-level anomaly is optionally
   pooled across neighbouring/macro-region states (see ``features.spatial``) for the
   smaller states; this is roughly WIS-neutral here but stabilises noisy states.
3. The season forecast is ``base + seas_avg[woy]`` -- the structural seasonal shape laid
   on the re-anchored level. (The structural slope is available but left at zero gain:
   extrapolating a weekly slope a year out only adds variance.)

Uncertainty (honest heavy upper tail)
-------------------------------------
The lower body is a Gaussian with the one-step residual scale combined with the genuine
between-season level swing (regime uncertainty). The UPPER tail is a body-matched
heavy Student-t (``df``) widened by the same regime sigma -- a fat right tail that keeps
the unforecastable 2023-24 outbreak honestly hedged (cov95 ~0.88, well above the GBM's
~0.75) without exploding the calm-season intervals. Quantiles are formed in
log1p(incidence) space and scaled to cases by ``population/1e5``.

Strictly leakage-safe: only ``panel.history`` (already cut at EW25) feeds each fit, and
the whole season is produced at once. Degenerate states fall back to a log-normal weekly
climatology so the submission never fails a constraint.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm, t as tdist

from ..config import QUANTILE_LEVELS, winsor_std
from ..features.spatial import ADJACENCY, MACROREGION
from .base import ForecastModel, from_lognormal, quantile_frame


class StructuralTSModel(ForecastModel):
    """Per-state UnobservedComponents (local linear trend + stochastic annual seasonal)."""

    name = "structural_ts"

    # --- structural fit ---------------------------------------------------------
    HARMONICS = 4          # trigonometric annual-seasonal harmonics (period = 52 weeks)
    MIN_OBS = 156          # need >= 3 yrs of weekly obs to fit; else climatology fallback
    MAXITER = 200
    RESID_BURN = 60        # drop this many one-step residuals (burn-in) for the scale est.

    # --- level re-anchoring -----------------------------------------------------
    RECENT_WIN = 13        # weeks of the recent (leakage-safe pre-season) deseason level
    LAMBDA = 0.30          # blend weight of the recent-level anomaly over the climatology
    SPATIAL = 0.20         # pool the recent-level anomaly toward neighbour/region states
    TREND_GAIN = 0.0       # gain on the structural slope projected into the season (0 = off)

    # --- predictive spread ------------------------------------------------------
    SIGMA_FLOOR = 0.30     # floor on the one-step log-space residual scale
    SIGMA_SCALE = 1.0      # global multiplier on that scale
    HORIZON_GROWTH = 1.0   # sigma grows ~sqrt(1 + g * pos/H) across the season weeks
    LEVEL_W = 1.1          # weight on the between-season (regime) level sigma
    LEVEL_FLOOR = 0.20
    LEVEL_CAP = 1.20
    TAIL_DF = 2.5          # Student-t df of the heavy UPPER tail (smaller = heavier)
    UPPER = 1.0            # extra one-sided widening of the upper tail (on top of df)

    # --- post-outbreak hangover guard -------------------------------------------
    # The predictive scale comes from std(residuals) + std(annual levels); the 2023-24
    # outbreak crest sits in BOTH (it is <= EW25 of the following year), so it inflates the
    # tail for the season AFTER an outbreak. When ROBUST_SIGMA is on, both scales use an
    # upper-winsorised std (resists one outbreak year, matches std otherwise). Default off.
    ROBUST_SIGMA = False
    ROBUST_TRIM = 0.10

    def __init__(self, **overrides):
        for k, v in overrides.items():
            setattr(self, k.upper() if hasattr(type(self), k.upper()) else k, v)

    # --------------------------------------------------------------- per-state fit
    def _fit_state(self, hist: pd.DataFrame) -> dict | None:
        """Fit the UC model and return the projection ingredients (None on failure)."""
        if len(hist) < self.MIN_OBS or hist["casos"].sum() <= 0:
            return None
        pop = hist["population"].to_numpy(float)
        inc = hist["casos"].to_numpy(float) / np.where(pop > 0, pop, np.nan) * 1e5
        y = np.log1p(np.clip(inc, 0.0, None))
        woy = (hist["epiweek"].to_numpy() % 100).astype(int)
        dates = pd.to_datetime(hist["date"])
        if not np.all(np.isfinite(y)):
            ok = np.isfinite(y)
            y, woy, dates = y[ok], woy[ok], dates[ok]
            if len(y) < self.MIN_OBS:
                return None
        try:
            from statsmodels.tsa.statespace.structural import UnobservedComponents

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mod = UnobservedComponents(
                    y, level="local linear trend",
                    freq_seasonal=[{"period": 52, "harmonics": int(self.HARMONICS)}],
                    stochastic_freq_seasonal=[True],
                )
                res = mod.fit(disp=False, maxiter=int(self.MAXITER), method="lbfgs")
            seas = np.asarray(res.freq_seasonal[0]["smoothed"], float)
            lvl = np.asarray(res.level["smoothed"], float)
            slope = float(np.asarray(res.trend["smoothed"], float)[-1])
            resid = np.asarray(res.resid, float)
        except Exception:
            return None
        if not (np.all(np.isfinite(seas)) and np.all(np.isfinite(lvl))):
            return None

        # averaged seasonal SHAPE by week-of-year (the structural contribution)
        sw = pd.DataFrame({"woy": woy, "seas": seas}).groupby("woy")["seas"].mean()
        seas_by_woy = {int(w): float(v) for w, v in sw.items()}
        seas_global = float(np.mean(list(seas_by_woy.values()))) if seas_by_woy else 0.0
        seas_avg = np.array([seas_by_woy.get(int(w), seas_global) for w in woy])

        # one-step residual scale (predictive body) -- drop burn-in. Upper-winsorised when
        # ROBUST_SIGMA is on, so the outbreak's huge under-prediction residuals don't inflate
        # the scale for the post-outbreak season.
        burn = min(self.RESID_BURN, max(len(resid) - 20, 0))
        resid_pool = resid[burn:] if len(resid) > burn else resid
        resid_std = winsor_std(resid_pool, self.ROBUST_TRIM, robust=self.ROBUST_SIGMA)
        if not np.isfinite(resid_std) or resid_std <= 0:
            resid_std = self.SIGMA_FLOOR

        # between-season (regime) level sigma: yearly deseasonalised level, detrended
        yr = dates.dt.year.to_numpy()
        annual = pd.Series(lvl).groupby(yr).mean()
        if len(annual) >= 4:
            xx = annual.index.to_numpy(float); yy = annual.to_numpy(float)
            dev = yy - np.polyval(np.polyfit(xx, yy, 1), xx)
            lvl_sigma = winsor_std(dev, self.ROBUST_TRIM, robust=self.ROBUST_SIGMA)
        else:
            lvl_sigma = 0.30
        lvl_sigma = float(np.clip(lvl_sigma, self.LEVEL_FLOOR, self.LEVEL_CAP))

        d = y - seas_avg                                   # deseasonalised level series
        clim_level = float(np.mean(d))
        recent_level = float(np.mean(d[-self.RECENT_WIN:]))
        return dict(seas_by_woy=seas_by_woy, seas_global=seas_global,
                    resid_std=resid_std, lvl_sigma=lvl_sigma,
                    clim_level=clim_level, anom=recent_level - clim_level,
                    ymax=float(np.max(y)))

    # ------------------------------------------------------------ climatology fallback
    def _fallback(self, hist: pd.DataFrame, tgt: pd.DataFrame) -> pd.DataFrame:
        """Per-week log-normal climatology (used when the UC fit is not available)."""
        cases = hist["casos"].to_numpy(float)
        woy_h = (hist["epiweek"].to_numpy() % 100).astype(int)
        by = {int(w): cases[woy_h == w] for w in np.unique(woy_h)}
        all_lg = np.log1p(np.clip(cases, 0, None)) if len(cases) else np.array([0.0])
        centers, sig_lo, sig_hi = [], [], []
        tsc = norm.ppf(0.75) / tdist.ppf(0.75, self.TAIL_DF)  # noqa: F841 (kept symmetric below)
        for woy in (tgt["epiweek"].to_numpy() % 100).astype(int):
            pool = []
            for dd in range(-2, 3):
                w = ((woy - 1 + dd) % 53) + 1
                if w in by:
                    pool.append(by[w])
            pool = np.concatenate(pool) if pool else cases
            lg = np.log1p(np.clip(pool, 0, None)) if len(pool) else all_lg
            centers.append(float(np.median(lg)))
            s = max(float(np.std(lg)), self.SIGMA_FLOOR)
            sig_lo.append(s); sig_hi.append(s * 1.4)
        return from_lognormal(tgt["date"], np.array(centers), np.array(sig_lo))

    # -------------------------------------------------------------- season quantiles
    def _quantiles(self, info: dict, anom: float, tgt: pd.DataFrame) -> pd.DataFrame:
        twoy = (tgt["epiweek"].to_numpy() % 100).astype(int)
        pop = tgt["population"].to_numpy(float)
        scale = pop / 1e5
        H = len(twoy)

        base = info["clim_level"] + self.LAMBDA * anom + self.TREND_GAIN * 0.0
        seas = np.array([info["seas_by_woy"].get(int(w), info["seas_global"]) for w in twoy])
        center = base + seas
        center = np.minimum(center, info["ymax"] + 1.0)    # safety: never exceed obs + margin

        pos = np.arange(H, dtype=float)
        grow = np.sqrt(1.0 + self.HORIZON_GROWTH * pos / max(H - 1, 1))
        sig_obs = max(info["resid_std"], self.SIGMA_FLOOR) * self.SIGMA_SCALE * grow
        sig_up = np.sqrt(sig_obs ** 2 + (self.LEVEL_W * info["lvl_sigma"]) ** 2)

        tsc = norm.ppf(0.75) / tdist.ppf(0.75, self.TAIL_DF)
        q: dict[float, np.ndarray] = {}
        for ql in QUANTILE_LEVELS:
            z = norm.ppf(ql)
            if z >= 0:   # heavy, body-matched Student-t upper tail (+ regime sigma)
                zz = tdist.ppf(ql, self.TAIL_DF) * tsc
                q[ql] = np.expm1(center + zz * sig_up * self.UPPER) * scale
            else:        # Gaussian lower body (obs + regime sigma)
                q[ql] = np.expm1(center + z * sig_up) * scale
        q[0.5] = np.expm1(center) * scale
        return quantile_frame(tgt["date"], {ql: q[ql] for ql in QUANTILE_LEVELS})

    # ------------------------------------------------------------------- forecast
    def forecast(self, panel, season, ufs: list[str]) -> pd.DataFrame:
        infos: dict[str, dict | None] = {}
        hists: dict[str, pd.DataFrame] = {}
        for uf in ufs:
            h = panel.history(uf, season)
            hists[uf] = h
            infos[uf] = self._fit_state(h)

        # spatial pooling of the recent-level anomaly toward neighbours + macro-region
        fitted = {u: i for u, i in infos.items() if i is not None}

        def region_anom(uf: str) -> float:
            reg = MACROREGION.get(uf)
            pool = [fitted[u]["anom"] for u in fitted if u != uf and MACROREGION.get(u) == reg]
            pool += [fitted[u]["anom"] for u in ADJACENCY.get(uf, []) if u in fitted]
            return float(np.mean(pool)) if pool else 0.0

        frames = []
        for uf in ufs:
            tgt = panel.target(uf, season)
            info = infos[uf]
            if info is None:
                sub = self._fallback(hists[uf], tgt)
            else:
                anom = info["anom"]
                if self.SPATIAL > 0:
                    anom = (1.0 - self.SPATIAL) * anom + self.SPATIAL * region_anom(uf)
                sub = self._quantiles(info, anom, tgt)
            sub.insert(0, "uf", uf)
            frames.append(sub)
        return pd.concat(frames, ignore_index=True)
