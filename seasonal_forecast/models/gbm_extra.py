"""``gbm_extra`` — the spatial GBM design PLUS the five extra leakage-safe covariates.

This model is a thin extension of :class:`SpatialGBMQuantile` (``spatial_gbm``): the same
global LightGBM/XGBoost quantile boosters on ``log1p(incidence)`` with the Fourier +
seasonal-lag + pre-season + spatial feature block and the same MED_PULL / structural
upper-tail post-processing. The ONLY change is that the design matrix is augmented with
every covariate exposed by :mod:`seasonal_forecast.features.extra`:

* **susceptibility** (``S_level, S_z, Sk_max, Sk_spread``) — per uf, per season,
* **relR0** lagged 8/10/12 weeks (relR0 leads cases ~10 wk) + ``relr0_preseason``,
* **ocean** ENSO/IOD/PDO at the EW25 cutoff plus an 8- and 16-week pre-cutoff lag,
* **afya** pre-season doctor-access level (``afya_preseason``, 2021+),
* **episcanner** prior-completed-epidemic parameters (``epi_r0_mean, epi_size_total,
  epi_peak_week``).

Why this is the *fair* test of whether the extras carry signal: a gradient booster can
freely down-weight a useless feature, so dropping all five in (with per-season variation,
so they are not collinear with the uf one-hot) and seeing whether calm-season WIS moves
beyond run-to-run booster noise is an honest verdict. Toggle each source with
``USE_SUSC / USE_RELR0 / USE_OCEAN / USE_AFYA / USE_EPI`` for the per-source ablation,
and ``SEED`` to estimate booster noise.

Leakage safety
--------------
Every extra covariate is taken from the leakage-safe providers, and — critically —
computed **as of each row's own season**: for a row whose ``season_year`` is ``sy`` the
covariate is ``provider(Season(sy))`` (the value known at EW25 of ``sy``). This makes the
training feature distribution match the test one (a past training row sees the same
"observed ≤ its own cutoff, climatology after" structure that a target row sees), and
lets the booster learn a relationship that is valid at forecast time. relR0 lags reach
back through that per-season leakage-safe series (observed before the cutoff, woy-
climatology after), so a target week's lagged relR0 never peeks past EW25.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from epiweeks import Week

from ..calendar_utils import week_start
from ..features import extra as _extra
from ..splits import Season
from .spatial_gbm import SpatialGBMQuantile

_EPOCH = pd.Timestamp("1995-01-01")  # a Sunday -> (date - epoch).days // 7 is a week index
_RELR0_LAGS = (8, 10, 12)
_EPI_COLS = ("epi_r0_mean", "epi_size_total", "epi_peak_week")
_SUSC_COLS = ("S_level", "S_z", "Sk_max", "Sk_spread")
_OCEAN_VARS = ("enso", "iod", "pdo")


# --------------------------------------------------------------------- calendar helpers
@lru_cache(maxsize=None)
def _widx_of_ew(ew: int) -> int | None:
    try:
        return int((week_start(int(ew)) - _EPOCH).days // 7)
    except Exception:
        return None


@lru_cache(maxsize=None)
def _woy_of_widx(w: int) -> int:
    d = _EPOCH + pd.Timedelta(weeks=int(w))
    return int(Week.fromdate(d.date(), system="CDC").week)


# --------------------------------------------------------------- per-season providers
@lru_cache(maxsize=None)
def _susc_year(y: int) -> pd.DataFrame:
    return _extra.susceptibility_features(Season(int(y))).set_index("uf")


@lru_cache(maxsize=None)
def _afya_year(y: int) -> pd.DataFrame:
    return _extra.afya_features(Season(int(y))).set_index("uf")


@lru_cache(maxsize=None)
def _epi_year(y: int) -> pd.DataFrame:
    return _extra.episcanner_features(Season(int(y))).set_index("uf")


@lru_cache(maxsize=None)
def _ocean_year(y: int) -> dict[str, float]:
    """National ENSO/IOD/PDO at the EW25 cutoff and 8/16 wk earlier (all <= cutoff)."""
    cutoff = Season(int(y)).cutoff
    o = _extra.ocean_features(Season(int(y)))
    o = o[(o["epiweek"] <= cutoff) & (o["epiweek"] % 100 >= 1) & (o["epiweek"] % 100 <= 53)]
    o = o.sort_values("epiweek")
    out: dict[str, float] = {}
    for c in _OCEAN_VARS:
        s = o[c].to_numpy(float)
        out[f"{c}_cutoff"] = float(s[-1]) if len(s) else np.nan
        out[f"{c}_lag8"] = float(s[-9]) if len(s) >= 9 else np.nan
        out[f"{c}_lag16"] = float(s[-17]) if len(s) >= 17 else np.nan
    return out


@lru_cache(maxsize=None)
def _relr0_year(y: int):
    """Leakage-safe relR0 lookup for issue season ``y``.

    Returns ``(dense, woyclim, preseason)`` where ``dense[(uf, widx)] -> relR0`` over the
    observed (<= cutoff) and climatology-filled target weeks, ``woyclim[uf][woy] -> relR0``
    is the pre-cutoff week-of-year climatology (gap fallback), and ``preseason[uf]`` is the
    leakage-safe pre-season relR0 level.
    """
    cutoff = Season(int(y)).cutoff
    r = _extra.relr0_features(Season(int(y)))
    r = r[(r["epiweek"] % 100 >= 1) & (r["epiweek"] % 100 <= 53)]
    preseason = r.groupby("uf")["relr0_preseason"].first().to_dict()
    dense: dict[tuple[str, int], float] = {}
    woyclim: dict[str, dict[int, float]] = {}
    for uf, g in r.groupby("uf"):
        pre = g[g["epiweek"] <= cutoff]
        woyclim[uf] = (pre.assign(woy=pre["epiweek"] % 100)
                          .groupby("woy")["relr0"].mean().to_dict())
        for ew, val in zip(g["epiweek"].to_numpy(int), g["relr0"].to_numpy(float)):
            w = _widx_of_ew(int(ew))
            if w is not None and np.isfinite(val):
                dense[(uf, w)] = float(val)
    return dense, woyclim, preseason


class GBMExtra(SpatialGBMQuantile):
    name = "gbm_extra"

    # per-source ablation switches
    USE_SUSC = True
    USE_RELR0 = True
    USE_OCEAN = True
    USE_AFYA = True
    USE_EPI = True
    SEED = 0  # booster random_state (run-to-run noise lever)

    def __init__(self, **overrides):
        super().__init__(**overrides)  # sets USE_*/SEED/etc.
        seed = int(self.SEED)
        # instance-local copies so we never mutate the shared class param dicts
        self.XGB_PARAMS = {**SpatialGBMQuantile.XGB_PARAMS, "random_state": seed}
        self.LGB_PARAMS = {**SpatialGBMQuantile.LGB_PARAMS, "random_state": seed,
                           "bagging_seed": seed, "feature_fraction_seed": seed}

    # ------------------------------------------------------------------ extra features
    def _extra_features(self, rows: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=rows.index)
        ufs = rows["uf"].to_numpy()
        sy = rows["season_year"].to_numpy(int)
        ew = rows["epiweek"].to_numpy(int)
        n = len(rows)
        years = np.unique(sy)
        base = rows[["uf", "season_year"]].copy()

        # ---- per-(uf, season) tables: susceptibility / afya / episcanner via merge ----
        def _merge_year_table(loader, cols):
            recs = []
            for yy in years:
                t = loader(int(yy)).reset_index()[["uf", *cols]]
                t["season_year"] = int(yy)
                recs.append(t)
            tab = pd.concat(recs, ignore_index=True)
            merged = base.merge(tab, on=["uf", "season_year"], how="left")
            return {c: merged[c].to_numpy(float) for c in cols}

        if self.USE_SUSC:
            for c, v in _merge_year_table(_susc_year, _SUSC_COLS).items():
                out[c] = v
        if self.USE_AFYA:
            for c, v in _merge_year_table(_afya_year, ("afya_preseason",)).items():
                out[c] = v
        if self.USE_EPI:
            for c, v in _merge_year_table(_epi_year, _EPI_COLS).items():
                out[c] = v

        # ---- national ocean teleconnections (constant within a season_year) ----
        if self.USE_OCEAN:
            ocols = [f"{c}_{suf}" for c in _OCEAN_VARS for suf in ("cutoff", "lag8", "lag16")]
            oc = {c: np.full(n, np.nan) for c in ocols}
            for yy in years:
                d = _ocean_year(int(yy))
                m = sy == yy
                for c in ocols:
                    oc[c][m] = d.get(c, np.nan)
            for c in ocols:
                out[c] = oc[c]

        # ---- relR0 lagged 8/10/12 wk + pre-season level (per-season leakage-safe) ----
        if self.USE_RELR0:
            lagcols = {L: np.full(n, np.nan) for L in _RELR0_LAGS}
            pres = np.full(n, np.nan)
            cache: dict[int, tuple] = {}
            for i in range(n):
                yy = int(sy[i])
                if yy not in cache:
                    cache[yy] = _relr0_year(yy)
                dense, woyclim, preseason = cache[yy]
                u = ufs[i]
                pres[i] = preseason.get(u, np.nan)
                we = _widx_of_ew(int(ew[i]))
                if we is None:
                    continue
                wc = woyclim.get(u, {})
                for L in _RELR0_LAGS:
                    w = we - L
                    val = dense.get((u, w))
                    if val is None or not np.isfinite(val):
                        val = wc.get(_woy_of_widx(w), np.nan)
                    lagcols[L][i] = val
            for L in _RELR0_LAGS:
                out[f"relr0_lag{L}"] = lagcols[L]
            out["relr0_preseason"] = pres
        return out

    def _feature_rows(self, rows, states, pre_by_uy, reg_pre_by_ry):
        X = super()._feature_rows(rows, states, pre_by_uy, reg_pre_by_ry)
        extra = self._extra_features(rows).reindex(X.index)
        for c in extra.columns:
            X[c] = extra[c].to_numpy(float)
        return X
