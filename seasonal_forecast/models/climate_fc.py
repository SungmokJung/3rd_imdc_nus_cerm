"""Climate-*forecast* seasonal regression (per-state) — the A/B on forecasted climate.

Like the ``climate`` model this regresses ``log1p(incidence)`` (cases per 100k) on

* **Fourier harmonics** of the week-of-year (the dominant annual seasonality),
* **climate covariates at entomological lags** (~4/8/12 weeks): ``temp_med``,
  ``precip_med`` and ``rel_humid_med`` taken ``L`` weeks earlier (mosquito
  development / transmission delay), and
* a **linear time trend** (slow secular drift in reporting / susceptibility),

with an honest **heavy upper tail** (a body-matched Student-t in log space, additionally
widened on the upper side because dengue risk is right-skewed) so the upper intervals
reach a rare outbreak at ~nominal rate without predicting it.

The POINT of this model (vs ``climate``): the covariates come from
``seasonal_forecast.features.climate.climate_features(season, use_forecast=True)``, so the
**future** target weeks use the *bias-corrected seasonal climate FORECAST* (≤ ~6 months
ahead) instead of plain climatology. The forecast horizon only reaches the **Oct–Dec
shoulder** of the season (the Feb–Apr peak is 8–10 months out → still climatology), so the
A/B effect — if any — must show up there. The sibling model ``climate_fc_clim``
(``use_forecast=False``) is the identical regression on *climatology-only* covariates; the
WIS gap between the two is the answer to "does the forecasted climate actually help?".

Leakage safety is delegated to ``climate_features`` (observed ≤ EW25 cutoff, corrected
forecast / climatology beyond) and to the target series (``panel.history``, already cut).
Training rows are all ≤ cutoff; the whole season is predicted at once. Lagged inputs that
fall in the post-cutoff gap (EW26–EW40, not exposed by ``climate_features``) are filled
from each state's per-week-of-year climatology computed on history ≤ cutoff.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, t as tdist
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ..calendar_utils import week_start
from ..config import QUANTILE_LEVELS
from ..features.climate import climate_features
from .base import ForecastModel, quantile_frame

_CLIM_COLS = ("temp_med", "precip_med", "rel_humid_med")
_EPOCH = pd.Timestamp("1995-01-01")  # a Sunday -> (date-epoch).days // 7 is a continuous week index
_WIDX_CACHE: dict[int, int] = {}


def _widx(epiweek: np.ndarray) -> np.ndarray:
    """Continuous integer week index from the MMWR Sunday date (handles 52/53-week years)."""
    out = np.empty(len(epiweek), dtype=int)
    for i, e in enumerate(epiweek):
        e = int(e)
        wi = _WIDX_CACHE.get(e)
        if wi is None:
            wi = (week_start(e) - _EPOCH).days // 7
            _WIDX_CACHE[e] = wi
        out[i] = wi
    return out


class ClimateForecastModel(ForecastModel):
    name = "climate_fc"
    USE_FORECAST = True            # True -> future weeks use the bias-corrected seasonal climate forecast

    # --- tunable hyperparameters -------------------------------------------------
    HARMONICS = 3                  # number of annual Fourier harmonics on week-of-year
    LAGS = (2, 4, 8, 12)           # entomological lags (weeks) for the climate covariates
    CLIM_FEATURES = _CLIM_COLS
    USE_CLIMATE = True
    USE_TREND = True
    RIDGE_ALPHA = 3.0              # on standardised features (climate covariates are collinear)
    PERIOD = 365.25 / 7.0          # weeks per year
    SIGMA_SCALE = 1.00             # overall multiplier on the residual log-sd
    SIGMA_UP_EXTRA = 1.25          # extra widening of the UPPER tail scale (right-skew of risk)
    SIGMA_FLOOR = 0.50             # floor on the log-space spread
    TAIL_DF = 6.0                  # Student-t d.o.f. for the heavy UPPER tail (smaller = heavier)
    HORIZON_GROWTH = 1.00          # sigma grows ~ sqrt(1 + g * h/H) with weeks-ahead h
    MIN_TRAIN = 80                 # below this many usable training rows, drop climate/trend
    ANCHOR_WEEKS = 6               # weeks before the cutoff used to estimate the current-level offset
    ANCHOR_DAMP = 0.22             # damped shift of the whole season by the recent fit residual (0 = off)

    def __init__(self, **overrides):
        for k, v in overrides.items():
            setattr(self, k.upper() if hasattr(type(self), k.upper()) else k, v)
        self._clim_cache: dict[tuple, dict[str, pd.DataFrame]] = {}

    # --- climate panel access (memoised per season+toggle, computed once for all UFs) ----
    def _climate_by_uf(self, season) -> dict[str, pd.DataFrame]:
        key = (int(season.cutoff), bool(self.USE_FORECAST))
        cached = self._clim_cache.get(key)
        if cached is None:
            full = climate_features(season, use_forecast=self.USE_FORECAST).copy()
            full["woy"] = (full["epiweek"] % 100).astype(int)
            full["widx"] = _widx(full["epiweek"].to_numpy())
            cached = {uf: g.reset_index(drop=True) for uf, g in full.groupby("uf")}
            self._clim_cache[key] = cached
        return cached

    # --- Fourier design ----------------------------------------------------------
    def _fourier(self, woy: np.ndarray) -> np.ndarray:
        ang = 2.0 * np.pi * (woy.astype(float)) / self.PERIOD
        cols = []
        for k in range(1, self.HARMONICS + 1):
            cols.append(np.sin(k * ang))
            cols.append(np.cos(k * ang))
        return np.column_stack(cols)

    def forecast_one(self, panel, season, uf: str) -> pd.DataFrame:
        hist = panel.history(uf, season)
        tgt = panel.target(uf, season)
        clim = self._climate_by_uf(season).get(uf)

        n_use = int(hist["casos"].notna().sum())
        use_climate = self.USE_CLIMATE and clim is not None and n_use >= self.MIN_TRAIN
        use_trend = self.USE_TREND and n_use >= self.MIN_TRAIN

        # ---- leakage-safe climate lookup keyed by continuous week index ----
        if use_climate:
            cutoff = int(season.cutoff)
            cols = list(self.CLIM_FEATURES)
            le = clim[clim["epiweek"] <= cutoff]                       # observed history portion
            climo = {int(w): le.loc[le["woy"] == w, cols].mean().to_numpy(float)
                     for w in le["woy"].unique()}                      # per-woy climatology (≤ cutoff)
            glob = le[cols].mean().to_numpy(float)
            # exposed climate (observed ≤ cutoff + the forecast/climatology-filled target weeks)
            exposed = {int(r.widx): np.array([getattr(r, c) for c in cols], float)
                       for r in clim.itertuples()}
            # woy for ANY needed week index (incl. the post-cutoff gap reached by lags)
            woy_of: dict[int, int] = {int(r.widx): int(r.woy) for r in clim.itertuples()}
            s_all = panel.series(uf)
            for ew, wi in zip(s_all["epiweek"].to_numpy(), _widx(s_all["epiweek"].to_numpy())):
                woy_of[int(wi)] = int(ew % 100)

            def fill(wi: int) -> np.ndarray:
                v = exposed.get(wi)
                if v is not None:
                    return v
                w = woy_of.get(wi)
                return climo.get(w, glob) if w is not None else glob
        else:
            def fill(wi: int) -> np.ndarray:  # noqa: ARG001
                return np.empty(0)

        def features(epiweek: np.ndarray) -> np.ndarray:
            woy = (epiweek % 100).astype(int)
            wi = _widx(epiweek)
            blocks = [self._fourier(woy)]
            if use_trend:
                blocks.append(wi.astype(float).reshape(-1, 1))
            if use_climate:
                for L in self.LAGS:
                    blocks.append(np.array([fill(int(w) - L) for w in wi]))
            return np.column_stack(blocks)

        # ---- training matrix (all rows ≤ cutoff) -----------------------------------
        pop_h = hist["population"].to_numpy(float)
        inc = hist["casos"].to_numpy(float) / np.where(pop_h > 0, pop_h, np.nan) * 1e5
        y = np.log1p(np.clip(inc, 0, None))
        ok = np.isfinite(y)
        Xtr = features(hist["epiweek"].to_numpy())[ok]
        ytr = y[ok]

        if len(ytr) < 12:  # degenerate state: flat log-normal climatology fallback
            mu = np.full(len(tgt), np.log1p(np.nanmedian(inc) if np.isfinite(inc).any() else 0.0))
            sig = max(float(np.nanstd(y)) if np.isfinite(y).any() else 1.0, self.SIGMA_FLOOR)
            return self._quantiles(tgt, mu, np.full(len(tgt), sig), np.full(len(tgt), sig))

        scaler = StandardScaler().fit(Xtr)
        model = Ridge(alpha=self.RIDGE_ALPHA).fit(scaler.transform(Xtr), ytr)
        resid = ytr - model.predict(scaler.transform(Xtr))
        sigma_res = max(float(np.std(resid)), self.SIGMA_FLOOR)

        # ---- predict the whole season at once --------------------------------------
        mu = model.predict(scaler.transform(features(tgt["epiweek"].to_numpy())))
        # leakage-safe current-level anchor: damped shift by the mean fit residual over the
        # last ANCHOR_WEEKS observed weeks (all ≤ cutoff) — captures a persistent over/under-level.
        if self.ANCHOR_DAMP > 0 and len(resid) >= self.ANCHOR_WEEKS:
            mu = mu + self.ANCHOR_DAMP * float(np.mean(resid[-self.ANCHOR_WEEKS:]))
        mu = np.clip(mu, None, float(np.nanmax(y)) + 1.0)          # guard trend extrapolation blow-ups

        h = np.arange(len(tgt), dtype=float)
        grow = np.sqrt(1.0 + self.HORIZON_GROWTH * h / max(len(tgt) - 1, 1))
        sig_lo = sigma_res * self.SIGMA_SCALE * grow
        sig_hi = sig_lo * self.SIGMA_UP_EXTRA
        return self._quantiles(tgt, mu, sig_lo, sig_hi)

    def _quantiles(self, tgt, mu, sig_lo, sig_hi) -> pd.DataFrame:
        """Two-piece log-space distribution: Gaussian lower tail, heavy Student-t upper tail.

        The Student-t is *body-matched* to a Gaussian at the 50% interval (so the body width
        is unchanged) and only fattens the far upper quantiles — an honest heavy outbreak tail.
        Mapped back to cases by population (incidence per 100k -> cases).
        """
        pop = tgt["population"].to_numpy(float)
        scale = pop / 1e5
        df = float(self.TAIL_DF)
        t_scale = norm.ppf(0.75) / tdist.ppf(0.75, df)            # match the t body to the Gaussian body
        q: dict[float, np.ndarray] = {}
        for ql in QUANTILE_LEVELS:
            z = norm.ppf(ql)
            if z >= 0:
                q[ql] = np.expm1(mu + tdist.ppf(ql, df) * sig_hi * t_scale) * scale
            else:
                q[ql] = np.expm1(mu + z * sig_lo) * scale
        q[0.5] = np.expm1(mu) * scale
        return quantile_frame(tgt["date"], {ql: q[ql] for ql in QUANTILE_LEVELS})


class ClimateClimatologyModel(ClimateForecastModel):
    """A/B control: the identical regression on *climatology-only* covariates (no forecast)."""

    name = "climate_fc_clim"
    USE_FORECAST = False
