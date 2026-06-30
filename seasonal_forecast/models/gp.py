"""Per-state Gaussian-process seasonal forecaster.

For each state we fit a Gaussian process on ``log1p(cases)`` against a continuous
weekly time axis, using a *seasonal* kernel — a periodic ``ExpSineSquared`` (period
~52.18 weeks) multiplied by an ``RBF`` (so the seasonal shape can drift slowly across
years) plus a long-scale ``RBF`` trend and a ``WhiteKernel`` observation noise term.
The fit only ever sees ``panel.history(...)`` (already cut at EW25 of the season year),
so it is leakage-safe. We then predict the whole season at once from the GP posterior
and turn the posterior (mean, std) in log space into the nine challenge quantiles with
:func:`from_lognormal`.

Far past the last observation the periodic component keeps reproducing the average
seasonal cycle while the posterior variance grows toward the prior — which is exactly
what we want for a long (16–67 week ahead) seasonal forecast: a climatology-shaped
mean with honest, horizon-growing uncertainty. Because the worst WIS comes from the
2023-24 outbreak crest (an upper-tail under-coverage problem), the log-space std is
inflated by a tunable factor with a floor so the upper interval is wide enough to keep
the crest covered, while the multiplicative log-space widening keeps off-peak weeks tight.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import ForecastModel, from_lognormal

# Imported at module top so a missing scikit-learn cleanly disables just this model
# (recorded in models.LOAD_ERRORS) rather than breaking the registry.
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel,
    ExpSineSquared,
    WhiteKernel,
)

# Calendar constant: average MMWR weeks per year (52 or 53 -> 365.25/7).
_WEEKS_PER_YEAR = 365.25 / 7.0  # ~= 52.18


class GPModel(ForecastModel):
    """Seasonal (periodic x RBF) Gaussian process, fit per state in log1p space."""

    name = "gp"

    # --- tunables --------------------------------------------------------
    history_years = 9          # most-recent N years per state fed to the GP (speed + relevance)
    n_restarts = 1             # optimiser restarts for the marginal-likelihood fit
    sigma_scale = 1.30         # global multiplier on the log-space posterior std
    sigma_floor = 0.45         # minimum log-space std (avoid over-narrow intervals)
    sigma_cap = 1.50           # maximum log-space std (guard against GP variance blow-up)
    horizon_sigma = 0.018      # extra log-space std added per week of forecast horizon
    min_obs = 40               # below this many history rows, fall back to a log-normal climatology

    def __init__(self, **overrides):
        for k, v in overrides.items():
            setattr(self, k, v)

    # --- kernel ----------------------------------------------------------
    def _kernel(self):
        """Seasonal periodic*RBF + smooth-trend RBF + white noise.

        ``normalize_y=True`` standardises the target to ~unit variance, so the kernel
        amplitudes live in O(1) units and are tightly bounded — this is what keeps the
        far-ahead posterior variance from exploding.
        """
        seasonal = (
            ConstantKernel(0.6, (1e-2, 5.0))
            * ExpSineSquared(
                length_scale=1.5,
                periodicity=_WEEKS_PER_YEAR,
                length_scale_bounds=(0.3, 10.0),
                periodicity_bounds=(51.5, 52.9),  # keep the phase locked near 1 year
            )
            * RBF(length_scale=260.0, length_scale_bounds=(120.0, 4000.0))  # slow year-to-year drift
        )
        trend = ConstantKernel(0.2, (1e-3, 3.0)) * RBF(
            length_scale=160.0, length_scale_bounds=(40.0, 4000.0)
        )
        noise = WhiteKernel(noise_level=0.2, noise_level_bounds=(1e-3, 2.0))
        return seasonal + trend + noise

    # --- fallback (degenerate / tiny histories) --------------------------
    def _climatology(self, hist: pd.DataFrame, tgt: pd.DataFrame) -> pd.DataFrame:
        cases = hist["casos"].to_numpy(float)
        woy_h = (hist["epiweek"].to_numpy() % 100).astype(int)
        by_woy = {int(w): np.log1p(cases[woy_h == w]) for w in np.unique(woy_h)}
        all_lg = np.log1p(cases) if len(cases) else np.array([0.0])
        centers, sigmas = [], []
        for woy in (tgt["epiweek"].to_numpy() % 100).astype(int):
            vals = []
            for d in (-2, -1, 0, 1, 2):
                w = ((woy - 1 + d) % 53) + 1
                if w in by_woy:
                    vals.append(by_woy[w])
            pool = np.concatenate(vals) if vals else all_lg
            centers.append(float(np.median(pool)))
            sigmas.append(max(float(np.std(pool)) * self.sigma_scale, self.sigma_floor))
        return from_lognormal(tgt["date"], np.array(centers), np.array(sigmas))

    # --- per-state forecast ---------------------------------------------
    def forecast_one(self, panel, season, uf: str) -> pd.DataFrame:
        hist = panel.history(uf, season)
        tgt = panel.target(uf, season)

        # keep only the most recent `history_years` years (speed + recency)
        if self.history_years and len(hist):
            cutoff_date = hist["date"].max()
            keep = hist["date"] >= (cutoff_date - pd.Timedelta(days=365 * self.history_years + 7))
            hist = hist[keep].reset_index(drop=True)

        if len(hist) < self.min_obs:
            return self._climatology(hist, tgt)

        # continuous weekly time axis (weeks since the first observed Sunday)
        origin = hist["date"].iloc[0]
        t = ((hist["date"] - origin).dt.days.to_numpy(float) / 7.0).reshape(-1, 1)
        y = np.log1p(hist["casos"].to_numpy(float))
        y_log_max = float(y.max())

        t_pred = ((tgt["date"] - origin).dt.days.to_numpy(float) / 7.0).reshape(-1, 1)

        try:
            gp = GaussianProcessRegressor(
                kernel=self._kernel(),
                alpha=1e-6,                  # WhiteKernel carries the observation noise
                normalize_y=True,            # model deviations from the mean log level
                n_restarts_optimizer=self.n_restarts,
            )
            gp.fit(t, y)
            mean_log, std_log = gp.predict(t_pred, return_std=True)
        except Exception:
            return self._climatology(hist, tgt)

        if not np.isfinite(mean_log).all() or not np.isfinite(std_log).all():
            return self._climatology(hist, tgt)

        # keep the seasonal mean within a sane band around the observed log range
        mean_log = np.clip(mean_log, 0.0, y_log_max + 1.5)

        # horizon (weeks ahead of the cutoff) -> extra spread far into the future
        horizon = np.clip(t_pred.ravel() - float(t.max()), 0.0, None)
        sigma = np.sqrt((std_log * self.sigma_scale) ** 2 + (self.horizon_sigma * horizon) ** 2)
        sigma = np.clip(sigma, self.sigma_floor, self.sigma_cap)

        return from_lognormal(tgt["date"], mean_log, sigma)
