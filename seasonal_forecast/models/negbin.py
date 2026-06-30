"""Harmonic Negative-Binomial GLM (classical statistical model).

For each state we fit a log-link Negative-Binomial (NB2) GLM of weekly cases on a
Fourier seasonal basis of the within-year position plus a linear calendar trend, with
``offset = log(population)`` so the linear term captures the multi-year growth in the
*incidence rate* (recent seasons carry more dengue than a flat historical median
implies). The whole season is forecast at once from a leakage-safe fit (only weeks
<= EW25 of the season-start year feed the model).

The predictive distribution combines two honest sources of uncertainty:

* **parameter** uncertainty -- coefficient draws from the fitted NB covariance, and
* **observation** overdispersion -- NB2 sampling with the estimated dispersion alpha
  (``Var = mu + alpha*mu^2``), which makes the spread grow with the level and so keeps
  the upper tail wide where it matters (outbreak crests).

alpha is estimated by the standard Cameron-Trivedi NB2 auxiliary regression on a
stable Poisson IRLS fit, then the GLM is refit at that alpha to get NB coefficient
covariance -- everything is IRLS, so it converges where a raw NB MLE may not. The nine
challenge quantiles are the empirical quantiles of the simulated predictive draws.
Trend extrapolation into the open season is damped (regularised) to avoid runaway
growth right after a record year. Degenerate states fall back to a log-normal
climatology so the model never fails a constraint.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .base import ForecastModel, from_lognormal, from_samples

NEGBIN = {
    "n_harmonics": 3,        # Fourier pairs of the annual cycle (period = 1 year)
    "use_trend": True,       # include the linear calendar-year trend term
    "trend_anchor": 0.55,    # held trend level: 0 = long-run mean, 1 = cutoff (recent) level
    "trend_damp": 0.0,       # extra linear extrapolation beyond the anchor into the open season
    "history_years": None,   # None = all history through the cutoff; else most-recent N years
    "n_draws": 6000,         # predictive Monte-Carlo draws per week
    "alpha_floor": 0.03,     # floor on NB2 dispersion (keep some overdispersion)
    "alpha_cap": 1.5,        # cap on NB2 dispersion (avoid absurd widths)
    "level_sigma": "auto",   # between-season log-level uncertainty: "auto" (per-state, from
                             #   the detrended year-to-year variation) or a fixed float
    "level_scale": 1.0,      # global multiplier on the auto per-state level sigma
    "level_floor": 0.4,      # bounds on the per-state level sigma
    "level_cap": 1.4,
    "tail_scale": 1.0,       # >1 extra one-sided stretch of the upper tail (off by default)
    "min_obs": 80,           # need at least this many observed weeks to fit the GLM
    "sigma_floor_log": 0.25, # log-space spread floor for the climatology fallback
    "seed": 12345,
}

_YEAR_DAYS = 365.25


class NegBinHarmonicGLM(ForecastModel):
    """Per-state harmonic Negative-Binomial GLM with an NB2 predictive distribution."""

    name = "negbin"

    def __init__(self, **overrides):
        self.cfg = {**NEGBIN, **overrides}

    # -- design matrix -----------------------------------------------------
    def _design(self, t_lin: np.ndarray, t_seas: np.ndarray) -> np.ndarray:
        """Columns: intercept, (linear trend), sin/cos harmonics of the annual cycle.

        ``t_lin`` drives the linear trend, ``t_seas`` drives the seasonal phase; they are
        identical in-sample and differ out-of-sample only when the trend is damped.
        """
        cols = [np.ones_like(t_seas)]
        if self.cfg["use_trend"]:
            cols.append(t_lin)
        for k in range(1, int(self.cfg["n_harmonics"]) + 1):
            ang = 2.0 * np.pi * k * t_seas
            cols.append(np.sin(ang))
            cols.append(np.cos(ang))
        return np.column_stack(cols)

    def _level_sigma(self, hist: pd.DataFrame, season) -> float:
        """Per-state between-season log-level sd (regime uncertainty), leakage-safe.

        Sum cases per *complete* season (whole EW41->EW40 span <= the cutoff), take
        log1p, remove a linear trend, and use the residual sd. This is the genuine
        year-to-year swing of the dengue level that the NB observation noise does not
        capture, and is what gives the predictive its honest fat upper tail.
        """
        cfg = self.cfg
        if cfg["level_sigma"] != "auto":
            return float(cfg["level_sigma"])
        last_complete = season.start_year - 2          # last season fully observed by cutoff
        g = (hist[hist["season_year"] <= last_complete]
             .groupby("season_year")["casos"].sum())
        g = g[g.index >= 2010]
        if len(g) < 5:
            return cfg["level_floor"]
        x = g.index.to_numpy(float)
        y = np.log1p(g.to_numpy(float))
        b = np.polyfit(x, y, 1)
        sd = float(np.std(y - np.polyval(b, x)))
        return float(np.clip(sd * cfg["level_scale"], cfg["level_floor"], cfg["level_cap"]))

    @staticmethod
    def _alpha_nb2(y: np.ndarray, mu: np.ndarray) -> float:
        """Cameron-Trivedi NB2 dispersion: slope of ((y-mu)^2 - y)/mu on mu (origin)."""
        mu = np.clip(mu, 1e-6, None)
        z = ((y - mu) ** 2 - y) / mu
        denom = float(np.sum(mu * mu))
        return float(np.sum(z * mu) / denom) if denom > 0 else 0.0

    def _fallback(self, hist: pd.DataFrame, tgt: pd.DataFrame) -> pd.DataFrame:
        """Log-normal weekly climatology (used when the GLM cannot be fit)."""
        cases = hist["casos"].to_numpy(float)
        woy_h = (hist["epiweek"].to_numpy() % 100).astype(int)
        by = {int(w): cases[woy_h == w] for w in np.unique(woy_h)}
        all_lg = np.log1p(np.clip(cases, 0, None)) if len(cases) else np.array([0.0])
        centers, sigmas = [], []
        for woy in (tgt["epiweek"].to_numpy() % 100).astype(int):
            pool = []
            for d in range(-2, 3):
                w = ((woy - 1 + d) % 53) + 1
                if w in by:
                    pool.append(by[w])
            pool = np.concatenate(pool) if pool else cases
            lg = np.log1p(np.clip(pool, 0, None)) if len(pool) else all_lg
            centers.append(float(np.median(lg)))
            sigmas.append(max(float(np.std(lg)), self.cfg["sigma_floor_log"]))
        return from_lognormal(tgt["date"], np.array(centers), np.array(sigmas))

    def forecast_one(self, panel, season, uf: str) -> pd.DataFrame:
        cfg = self.cfg
        hist = panel.history(uf, season)
        if cfg["history_years"]:
            min_ew = (season.start_year - int(cfg["history_years"])) * 100 + 1
            hist = hist[hist["epiweek"] >= min_ew].reset_index(drop=True)
        tgt = panel.target(uf, season)

        if len(hist) < int(cfg["min_obs"]) or hist["casos"].sum() <= 0:
            return self._fallback(hist, tgt)

        # continuous calendar time in years (origin = first observed week)
        origin = hist["date"].min()
        t_h = (hist["date"] - origin).dt.days.to_numpy(float) / _YEAR_DAYS
        t_f = (tgt["date"] - origin).dt.days.to_numpy(float) / _YEAR_DAYS
        t_mean = float(t_h.mean())
        t_cut = float(t_h.max())                       # centred at 0 below

        th_c = t_h - t_mean
        tf_c = t_f - t_mean
        tcut_c = t_cut - t_mean
        # Regularise the *future* linear trend: hold it at a blend of the long-run mean
        # (centred 0) and the recent cutoff level, plus a damped linear extrapolation.
        anchor_c = cfg["trend_anchor"] * tcut_c
        tf_lin = anchor_c + cfg["trend_damp"] * (tf_c - tcut_c)

        X = self._design(th_c, th_c)
        Xf = self._design(tf_lin, tf_c)               # phase from true time, trend damped

        y = hist["casos"].to_numpy(float)
        off_h = np.log(np.clip(hist["population"].to_numpy(float), 1.0, None))
        off_f = np.log(np.clip(tgt["population"].to_numpy(float), 1.0, None))

        try:
            import statsmodels.api as sm

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pois = sm.GLM(y, X, family=sm.families.Poisson(), offset=off_h).fit()
                mu_p = pois.predict(X, offset=off_h)
                alpha = float(np.clip(self._alpha_nb2(y, mu_p), cfg["alpha_floor"], cfg["alpha_cap"]))
                nb = sm.GLM(
                    y, X, family=sm.families.NegativeBinomial(alpha=alpha), offset=off_h
                ).fit()
                beta = np.asarray(nb.params, float)
                cov = np.asarray(nb.cov_params(), float)
        except Exception:
            return self._fallback(hist, tgt)

        if not (np.all(np.isfinite(beta)) and np.all(np.isfinite(cov))):
            return self._fallback(hist, tgt)

        # predictive Monte-Carlo: parameter draws x NB2 observation noise
        rng = np.random.default_rng(cfg["seed"] + abs(hash(uf)) % 100000)
        cov = 0.5 * (cov + cov.T)
        cov += 1e-10 * np.eye(cov.shape[0])
        try:
            betas = rng.multivariate_normal(beta, cov, size=int(cfg["n_draws"]))
        except np.linalg.LinAlgError:
            betas = beta[None, :] + np.zeros((int(cfg["n_draws"]), beta.shape[0]))

        eta = Xf @ betas.T + off_f[:, None]            # (n_weeks, n_draws)
        # Between-season regime uncertainty: a log-normal multiplier on the level
        # (median-preserving, two-sided in log -> a fat right tail in counts). This is
        # the honest mechanism for dengue's large year-to-year swings that the NB
        # observation noise alone under-represents, and is what widens the outbreak tail.
        lvl = self._level_sigma(hist, season)
        if lvl > 0:
            eta = eta + rng.normal(0.0, lvl, size=eta.shape)
        eta = np.clip(eta, None, 40.0)                 # guard exp overflow
        mu = np.exp(eta)
        size = 1.0 / alpha
        prob = size / (size + mu)                      # scipy nbinom (n, p)
        draws = rng.negative_binomial(size, prob).astype(float)  # (n_weeks, n_draws)

        if cfg["tail_scale"] != 1.0:                   # optional asymmetric upper widening
            med = np.median(draws, axis=1, keepdims=True)
            hi = draws > med
            draws = np.where(hi, med + cfg["tail_scale"] * (draws - med), draws)

        # the nine challenge quantiles are the empirical quantiles of the predictive draws
        # (pred = predictive median); base helpers enforce non-negativity + nesting.
        samples = [draws[j] for j in range(draws.shape[0])]
        return from_samples(tgt["date"], samples)
