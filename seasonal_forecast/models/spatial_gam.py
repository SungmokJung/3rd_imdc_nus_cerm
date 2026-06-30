"""Spatial smooth additive (GAM-style) model ("spatial_gam").

A single ridge-penalised additive regression on ``log1p(incidence)`` (cases per 100k),
pooled across all states, that aims for an *accurate, smooth median shape* on the calm
seasons by borrowing spatial structure, while keeping an honest heavy upper tail so the
unforecastable 2023/24 outbreak stays covered.

Additive structure (all leakage-safe, fit on rows with ``epiweek <= EW25`` of the
season-start year only):

* **Smooth annual cycle** — a *periodic* cubic-spline basis on the week-of-year
  (``sklearn.SplineTransformer(extrapolation="periodic")``). A shared base shape plus
  per-**macroregion** spline *deviations* (ridge shrinks the deviations toward the shared
  shape -> partial pooling of the seasonal curve across the 5 regions, which differ in
  peak phase: the South peaks later than the Northeast).
* **Smooth secular trend** — a linear calendar-year term (slow drift in
  reporting/susceptibility); only one step is extrapolated into the open season.
* **State intercepts** — one dummy per UF (ridge-shrunk = partial pooling of levels).
* **Pre-season spatial covariate** — each state's own EW10-25 log-incidence of the issue
  year, plus its land-border-**neighbour** mean and its macroregion mean (all known at the
  EW25 cutoff via ``features.spatial``). This anchors *this* season's level using spatial
  early-season activity, the key signal for a good calm-season fit.

Predictive distribution: a two-piece law in ``log1p(incidence)`` centred on the smooth
fit. The lower half is Gaussian with a per-state residual scale (grown with the
within-season position so the crest is wider than the trough). The upper half is a
*body-matched Student-t*: the 50% interval matches the Gaussian width (so calm sharpness
is preserved) but the far upper tail fattens (small ``TAIL_DF``) and is stretched
(``UPPER_SCALE``) so the 90/95% bounds reach a rare multi-fold outbreak without being
told one is coming. Quantiles are scaled back to counts by population.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, t as tdist
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler

from ..config import QUANTILE_LEVELS
from ..features.spatial import ADJACENCY, MACROREGION, neighbour_mean, region_mean
from .base import ForecastModel, quantile_frame

_REGIONS = ("N", "NE", "SE", "S", "CO")
_YEAR0 = 2010


class SpatialGAM(ForecastModel):
    name = "spatial_gam"

    # ---- structure -----------------------------------------------------------
    N_KNOTS = 8            # periodic spline knots on week-of-year (-> N_KNOTS-1 basis cols)
    SPLINE_DEGREE = 3
    USE_REGION_SPLINE = True   # add per-macroregion seasonal-shape deviations
    USE_TREND = True
    RIDGE_ALPHA = 4.0      # penalty on standardised features (region devs/state levels shrunk)

    # ---- pre-season spatial covariate ---------------------------------------
    PRE_WEEKS = (10, 25)   # EW window (issue-year, <= cutoff) for the pre-season level

    # ---- mean reversion ------------------------------------------------------
    # The pre-season window (spring of the issue year) can sit on the tail of a huge
    # previous season (e.g. spring 2024 = the 2023/24 outbreak crest), which would
    # over-extrapolate the upcoming season. MED_PULL pulls the season-specific centre back
    # toward a *climatology centre* (same model with the pre-season covariate held at each
    # state's long-run mean) -> only a fraction of the pre-season anomaly is propagated.
    MED_PULL = 0.85        # 0 = full pre-season signal, 1 = climatology only

    # ---- predictive spread ---------------------------------------------------
    SIGMA_SCALE = 0.90     # global multiplier on the per-state residual log-sd
    SIGMA_FLOOR = 0.30     # floor on the log-space spread (per state)
    SIGMA_CAP = 0.45       # cap on the per-state body spread (sharpness on calm seasons)
    SIGMA_REGION_BLEND = 0.35  # blend per-state sd toward its region's pooled sd (stability)
    POS_GROWTH = 0.45      # extra width at the season crest vs the shoulders (heteroscedastic)
    UPPER_SCALE = 1.85     # one-sided stretch of the upper tail (right-skew of dengue risk)
    TAIL_DF = 3.0          # Student-t dof on the UPPER tail (smaller = heavier outbreak tail)
    UPPER_CAP_LOG = 4.2    # hard cap on how far (log units) the upper tail may exceed the centre
    ANCHOR_DAMP = 0.38     # damped shift by the recent (last weeks) fit residual (nowcast)
    ANCHOR_WEEKS = 4

    def __init__(self, **overrides):
        for k, v in overrides.items():
            key = k.upper() if hasattr(type(self), k.upper()) else k
            setattr(self, key, v)

    # ----------------------------------------------------------------- pre-season
    def _preseason_by_year(self, panel, cutoff: int) -> dict[int, dict[str, dict[str, float]]]:
        """{season_year: {uf: {"own","nbr","reg"}}} of leakage-safe EW10-25 log-incidence."""
        lo, hi = self.PRE_WEEKS
        df = panel.df
        woy = df["epiweek"].to_numpy() % 100
        cal_year = df["epiweek"].to_numpy() // 100
        mask = (woy >= lo) & (woy <= hi) & (df["epiweek"].to_numpy() <= cutoff) & df["casos"].notna().to_numpy()
        sub = df.loc[mask, ["uf", "casos", "population"]].copy()
        sub["year"] = cal_year[mask]
        out: dict[int, dict[str, dict[str, float]]] = {}
        for yr, g in sub.groupby("year"):
            agg = g.groupby("uf").apply(
                lambda d: np.log1p(d["casos"].sum() / max(float(d["population"].mean()), 1.0) * 1e5),
                include_groups=False,
            )
            level = {uf: float(v) for uf, v in agg.items()}
            yr_map: dict[str, dict[str, float]] = {}
            for uf in level:
                yr_map[uf] = {
                    "own": level[uf],
                    "nbr": neighbour_mean(level, uf),
                    "reg": region_mean(level, uf),
                }
            out[int(yr)] = yr_map
        return out

    def _pre_features(self, rows: pd.DataFrame, pre: dict, fallback: dict[str, float]) -> np.ndarray:
        own = np.empty(len(rows)); nbr = np.empty(len(rows)); reg = np.empty(len(rows))
        ufs = rows["uf"].to_numpy()
        yrs = rows["season_year"].to_numpy(int)
        for i in range(len(rows)):
            ym = pre.get(int(yrs[i]), {})
            d = ym.get(ufs[i])
            if d is None:
                fb = fallback.get(ufs[i], 0.0)
                own[i] = nbr[i] = reg[i] = fb
            else:
                own[i] = d["own"] if np.isfinite(d["own"]) else fallback.get(ufs[i], 0.0)
                nbr[i] = d["nbr"] if np.isfinite(d["nbr"]) else own[i]
                reg[i] = d["reg"] if np.isfinite(d["reg"]) else own[i]
        return np.column_stack([own, nbr, reg])

    # ----------------------------------------------------------------- design
    def _continuous(self, rows: pd.DataFrame, spline: SplineTransformer,
                    pre: dict, fallback: dict[str, float]) -> np.ndarray:
        woy = rows["woy"].to_numpy(float).reshape(-1, 1)
        S = spline.transform(woy)                       # (n, p) shared seasonal basis
        blocks = [S]
        if self.USE_REGION_SPLINE:
            regs = rows["uf"].map(MACROREGION).to_numpy()
            for r in _REGIONS:
                blocks.append(S * (regs == r).astype(float)[:, None])
        if self.USE_TREND:
            trend = (rows["season_year"].to_numpy(float) - _YEAR0).reshape(-1, 1)
            blocks.append(trend)
        blocks.append(self._pre_features(rows, pre, fallback))
        return np.column_stack(blocks)

    @staticmethod
    def _state_dummies(rows: pd.DataFrame, ufs: list[str]) -> np.ndarray:
        u = rows["uf"].to_numpy()
        return np.column_stack([(u == s).astype(float) for s in ufs])

    # ----------------------------------------------------------------- forecast
    def forecast(self, panel, season, ufs: list[str]) -> pd.DataFrame:
        cutoff = season.cutoff
        df = panel.df
        obs = df[(df["casos"].notna()) & (df["epiweek"] <= cutoff) & (df["uf"].isin(ufs))].copy()
        obs["woy"] = (obs["epiweek"] % 100).astype(int)
        pop = obs["population"].to_numpy(float)
        obs["y"] = np.log1p(np.clip(obs["casos"].to_numpy(float) / np.where(pop > 0, pop, np.nan) * 1e5, 0, None))
        obs = obs[np.isfinite(obs["y"].to_numpy())].reset_index(drop=True)

        pre = self._preseason_by_year(panel, cutoff)
        # per-uf fallback pre-season level = mean over years (for any missing year)
        fb: dict[str, float] = {}
        for uf in ufs:
            vals = [ym[uf]["own"] for ym in pre.values() if uf in ym and np.isfinite(ym[uf]["own"])]
            fb[uf] = float(np.mean(vals)) if vals else 0.0

        spline = SplineTransformer(
            n_knots=self.N_KNOTS, degree=self.SPLINE_DEGREE, extrapolation="periodic",
        ).fit(np.arange(1, 54).reshape(-1, 1).astype(float))

        Xc_tr = self._continuous(obs, spline, pre, fb)
        scaler = StandardScaler().fit(Xc_tr)
        Xtr = np.column_stack([scaler.transform(Xc_tr), self._state_dummies(obs, ufs)])
        ytr = obs["y"].to_numpy(float)

        model = Ridge(alpha=self.RIDGE_ALPHA).fit(Xtr, ytr)
        pred_tr = model.predict(Xtr)
        resid = ytr - pred_tr

        # per-state residual sd, blended toward the macroregion pooled sd for stability
        obs_uf = obs["uf"].to_numpy()
        state_sd: dict[str, float] = {}
        reg_resid: dict[str, list[float]] = {r: [] for r in _REGIONS}
        for uf in ufs:
            r = resid[obs_uf == uf]
            sd = float(np.std(r)) if len(r) >= 8 else np.nan
            state_sd[uf] = sd
            reg_resid[MACROREGION[uf]].extend(r.tolist())
        reg_sd = {r: (float(np.std(v)) if len(v) >= 8 else 0.6) for r, v in reg_resid.items()}
        for uf in ufs:
            rs = reg_sd[MACROREGION[uf]]
            sd = state_sd[uf]
            if not np.isfinite(sd):
                sd = rs
            sd = (1.0 - self.SIGMA_REGION_BLEND) * sd + self.SIGMA_REGION_BLEND * rs
            state_sd[uf] = float(np.clip(sd * self.SIGMA_SCALE, self.SIGMA_FLOOR, self.SIGMA_CAP))

        # leakage-safe nowcast anchor: mean fit residual over each state's last observed weeks
        anchor: dict[str, float] = {}
        if self.ANCHOR_DAMP > 0:
            for uf in ufs:
                m = obs_uf == uf
                if m.sum() >= self.ANCHOR_WEEKS:
                    ew = obs.loc[m, "epiweek"].to_numpy()
                    order = np.argsort(ew)[-self.ANCHOR_WEEKS:]
                    anchor[uf] = float(np.mean(resid[m][order]))
                else:
                    anchor[uf] = 0.0

        # ---- predict the whole season ----
        tgt = pd.concat([panel.target(u, season).assign(uf=u) for u in ufs], ignore_index=True)
        tgt["woy"] = (tgt["epiweek"] % 100).astype(int)
        dummies_te = self._state_dummies(tgt, ufs)
        Xc_te = self._continuous(tgt, spline, pre, fb)
        center_full = model.predict(np.column_stack([scaler.transform(Xc_te), dummies_te]))
        # climatology centre: pre-season covariate held at each state's long-run mean
        Xc_clim = self._continuous(tgt, spline, {}, fb)
        center_clim = model.predict(np.column_stack([scaler.transform(Xc_clim), dummies_te]))
        center = center_clim + (1.0 - self.MED_PULL) * (center_full - center_clim)
        # cap runaway extrapolation at a margin over each state's observed log-incidence
        ymax = {uf: float(obs.loc[obs_uf == uf, "y"].max()) if (obs_uf == uf).any() else 8.0 for uf in ufs}

        # within-season position 0..1 (crest wider than shoulders)
        z75 = norm.ppf(0.75)
        t75 = tdist.ppf(0.75, self.TAIL_DF)
        scale_t = z75 / t75
        frames = []
        for uf in ufs:
            m = (tgt["uf"] == uf).to_numpy()
            sub = tgt.loc[m]
            pos = self._season_pos(sub["woy"].to_numpy())
            grow = np.sqrt(1.0 + self.POS_GROWTH * pos)
            c = center[m] + (self.ANCHOR_DAMP * anchor.get(uf, 0.0))
            c = np.minimum(c, ymax[uf] + 1.0)
            sig = state_sd[uf] * grow
            popw = sub["population"].to_numpy(float) / 1e5
            q: dict[float, np.ndarray] = {}
            for ql in QUANTILE_LEVELS:
                if ql < 0.5:
                    val = c + norm.ppf(ql) * sig
                elif ql > 0.5:
                    up = tdist.ppf(ql, self.TAIL_DF) * scale_t * sig * self.UPPER_SCALE
                    val = c + np.minimum(up, self.UPPER_CAP_LOG)
                else:
                    val = c
                q[ql] = np.expm1(val) * popw
            f = quantile_frame(sub["date"], q)
            f.insert(0, "uf", uf)
            frames.append(f)
        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def _season_pos(woy: np.ndarray) -> np.ndarray:
        """Within-season position in [0,1]: EW41->0 ... peak season (~EW10-16) near the middle."""
        woy = np.asarray(woy, int)
        p = np.where(woy >= 41, woy - 41, woy + 12).astype(float)  # 0..52
        return p / 52.0
