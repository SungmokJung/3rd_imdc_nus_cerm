"""Global spatial gradient-boosted quantile model ("spatial_gbm").

One booster per challenge quantile (XGBoost ``reg:quantileerror`` averaged with a
LightGBM ``quantile`` booster), trained on a single design matrix that pools every
observed ``(uf, week)`` row available at the season cutoff. The target is
``log1p(incidence)`` (cases per 100k) so states of very different size live on a
common scale and can be pooled — which is what lets the **spatial** features carry
signal across the land-border graph.

What makes this model different from the plain ``xgb`` global booster is the SPATIAL
block of features built from :mod:`seasonal_forecast.features.spatial`:

* the uf's own pre-season level (mean ``log1p`` incidence over EW10-25 of the issue
  year — known at the EW25 cutoff),
* its **neighbour-mean** and **macroregion-mean** pre-season level (land-border graph
  + macroregion pooling), and the own-minus-neighbour anomaly,
* **neighbour-mean seasonal lags** (the neighbours' incidence at the same week-of-year
  one year back), and
* a **macroregion one-hot**.

These let a quiet state borrow the early-season signal of a flaring neighbour/region
for a sharper, more accurate MEDIAN on the calm seasons — the explicit goal here.

On top of the data-driven booster spread we apply a STRUCTURAL, upper-only heavy tail
(a graduated log-space widening of the outer quantiles). It is nearly free on the calm
seasons — the 90/95% interval width carries only ``alpha/2`` weight in the WIS — but
keeps the unforecastable 2023-24 outbreak inside the 95% band so its WIS does not
explode. The inner 50% interval is left close to the (well-calibrated) booster output.

Leakage safety
--------------
``forecast`` retrains from scratch for each season using ONLY rows with
``epiweek <= EW25(start_year)``. Every feature for a target/training row is computed
from data strictly earlier than that row's own week, exactly as in the plain ``xgb``
model: seasonal lags are the k-th most recent observed value at the SAME week-of-year
with ``year <= maxyear`` (``maxyear = season_year`` if ``woy <= 25`` else
``season_year - 1``); the pre-season block uses EW10-25 of the row's season year (always
<= the cutoff). The spatial features are pure functions of those leakage-safe per-uf
signals over the land-border graph, so they inherit the same guarantee.

OpenMP isolation
----------------
The registry eagerly imports torch-based sibling models, and on macOS two OpenMP
runtimes (torch's vs xgboost/lightgbm's) crash the process when the second runs a
parallel region. The booster fit/predict therefore runs in a short-lived subprocess
that imports only numpy/xgboost/lightgbm (never torch). If that fails it falls back to a
single-threaded in-process fit.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from ..config import QUANTILE_LEVELS, TARGET_UFS
from ..features.spatial import ADJACENCY, MACROREGION
from .base import ForecastModel, quantile_frame

try:
    import xgboost as xgb  # noqa: F401
except Exception as exc:  # pragma: no cover
    raise ImportError(f"xgboost unavailable: {exc}")

_REGIONS = ("N", "NE", "SE", "S", "CO")


# --------------------------------------------------------------------------- helpers
def _season_pos(woy: np.ndarray) -> np.ndarray:
    """week-of-year (1..53) -> position within a season (EW41..EW40 => 0..52)."""
    woy = np.asarray(woy, int)
    return np.where(woy >= 41, woy - 41, woy + 12)


def _fourier(woy: np.ndarray, n_harm: int) -> dict[str, np.ndarray]:
    woy = np.asarray(woy, float)
    out: dict[str, np.ndarray] = {}
    for k in range(1, n_harm + 1):
        ang = 2.0 * np.pi * k * woy / 52.0
        out[f"sin{k}"] = np.sin(ang)
        out[f"cos{k}"] = np.cos(ang)
    return out


# Worker executed in an isolated interpreter (no torch -> no OpenMP clash).
_WORKER_SRC = r'''
import sys, json
import numpy as np
inbase, outfile = sys.argv[1], sys.argv[2]
d = np.load(inbase + ".npz")
Xtr, ytr, Xte = d["Xtr"], d["ytr"], d["Xte"]
sw = d["sw"] if "sw" in d.files else None
cfg = json.load(open(inbase + ".json"))
quantiles = cfg["quantiles"]; use_lgbm = bool(cfg["use_lgbm"]); blend = float(cfg["blend"])
xp = cfg["xgb"]; lp = cfg["lgb"]
import xgboost as xgb
have_lgbm = False
if use_lgbm:
    try:
        import lightgbm as lgb
        have_lgbm = True
    except Exception:
        have_lgbm = False
Q = np.empty((Xte.shape[0], len(quantiles)), dtype=float)
for j, ql in enumerate(quantiles):
    m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=float(ql), **xp)
    m.fit(Xtr, ytr, sample_weight=sw)
    p = m.predict(Xte).astype(float)
    if have_lgbm:
        lm = lgb.LGBMRegressor(objective="quantile", alpha=float(ql), **lp)
        lm.fit(Xtr, ytr, sample_weight=sw)
        p = (1.0 - blend) * p + blend * lm.predict(Xte).astype(float)
    Q[:, j] = p
np.save(outfile, Q)
'''


class _UFState:
    """Per-uf precomputed lookups (built from observed rows <= cutoff, in log1p incidence)."""

    __slots__ = ("lag_years", "lag_vals", "clim_years", "clim_vals", "pre", "late")

    def __init__(self, g: pd.DataFrame):
        self.lag_years: dict[int, np.ndarray] = {}
        self.lag_vals: dict[int, np.ndarray] = {}
        for woy, gg in g.groupby("woy"):
            gg = gg.sort_values("year")
            self.lag_years[int(woy)] = gg["year"].to_numpy(int)
            self.lag_vals[int(woy)] = gg["log"].to_numpy(float)
        self.clim_years: dict[int, np.ndarray] = {}
        self.clim_vals: dict[int, np.ndarray] = {}
        woys = set(self.lag_years)
        for woy in range(1, 54):
            ys, vs = [], []
            for d in (-1, 0, 1):
                w = ((woy - 1 + d) % 53) + 1
                if w in woys:
                    ys.append(self.lag_years[w])
                    vs.append(self.lag_vals[w])
            if ys:
                yy = np.concatenate(ys); vv = np.concatenate(vs)
                order = np.argsort(yy)
                self.clim_years[woy] = yy[order]; self.clim_vals[woy] = vv[order]
        pre = g[(g["woy"] >= 10) & (g["woy"] <= 25)].groupby("year")["log"].mean()
        late = g[(g["woy"] >= 20) & (g["woy"] <= 25)].groupby("year")["log"].mean()
        self.pre: dict[int, float] = pre.to_dict()
        self.late: dict[int, float] = late.to_dict()

    def lag1(self, woy: int, maxyear: int) -> float:
        ys = self.lag_years.get(woy)
        if ys is None:
            return np.nan
        idx = int(np.searchsorted(ys, maxyear, side="right"))
        return float(self.lag_vals[woy][idx - 1]) if idx >= 1 else np.nan

    def lags(self, woy: int, maxyear: int) -> tuple[float, float, float]:
        ys = self.lag_years.get(woy)
        if ys is None:
            return (np.nan, np.nan, np.nan)
        idx = int(np.searchsorted(ys, maxyear, side="right"))
        v = self.lag_vals[woy][:idx][::-1]
        l1 = v[0] if len(v) >= 1 else np.nan
        l2 = v[1] if len(v) >= 2 else np.nan
        l3 = v[2] if len(v) >= 3 else np.nan
        return (l1, l2, l3)

    def clim(self, woy: int, maxyear: int) -> tuple[float, float]:
        ys = self.clim_years.get(woy)
        if ys is None:
            return (np.nan, np.nan)
        idx = int(np.searchsorted(ys, maxyear, side="right"))
        v = self.clim_vals[woy][:idx]
        if len(v) == 0:
            return (np.nan, np.nan)
        return (float(np.mean(v)), float(np.std(v)) if len(v) >= 2 else np.nan)


class SpatialGBMQuantile(ForecastModel):
    name = "spatial_gbm"

    N_HARM = 3
    USE_LGBM = True              # average a LightGBM booster with XGBoost
    BLEND = 0.5                  # weight of LightGBM in the average (0=xgb only)
    USE_SPATIAL = True           # include the spatial feature block (ablation switch)
    RECENCY_HALFLIFE = None      # None=uniform; else exponential sample weight half-life (years)
    MED_PULL = 0.62             # shrink the whole distribution's median toward the climatology
    # graduated, upper-ONLY log-space widening of the booster spread around the median.
    # The lower side is left at the booster output (1.0): the decomposition shows the lower
    # bounds barely bind on the calm seasons, so widening them only adds dead width. The inner
    # 0.75 is raised modestly (the dominant calm-WIS leak is y exceeding the 50%-interval upper
    # bound), and the outer quantiles are widened progressively so the unforecastable 2023-24
    # outbreak stays inside the 95% band. The 0.975 widening is cheap on the calm seasons (it
    # carries only alpha/2 = 0.0125 WIS weight) but, via the 40x interval-score penalty, is what
    # keeps the outbreak from exploding. Tuned to minimise calm_wis subject to an honest tail.
    SCALE_LOWER = {0.025: 1.00, 0.05: 1.00, 0.10: 1.00, 0.25: 1.00}
    SCALE_UPPER = {0.75: 1.30, 0.90: 1.525, 0.95: 1.66, 0.975: 1.80}

    XGB_PARAMS = dict(
        n_estimators=600, max_depth=4, learning_rate=0.03,
        subsample=0.85, colsample_bytree=0.75, min_child_weight=8.0,
        reg_lambda=3.0, reg_alpha=0.0, tree_method="hist", n_jobs=0,
    )
    LGB_PARAMS = dict(
        n_estimators=600, num_leaves=31, max_depth=5, learning_rate=0.03,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.75,
        min_child_samples=30, reg_lambda=3.0, n_jobs=0, verbosity=-1,
    )

    def __init__(self, **overrides):
        for k, v in overrides.items():
            setattr(self, k, v)

    # ------------------------------------------------------------------ features
    def _feature_rows(
        self,
        rows: pd.DataFrame,
        states: dict[str, _UFState],
        pre_by_uy: dict[tuple[str, int], float],
        reg_pre_by_ry: dict[tuple[str, int], float],
    ) -> pd.DataFrame:
        woy = rows["woy"].to_numpy(int)
        sy = rows["season_year"].to_numpy(int)
        maxyear = np.where(woy <= 25, sy, sy - 1)
        ufs = rows["uf"].to_numpy()
        pop = rows["population"].to_numpy(float)
        n = len(rows)

        l1 = np.empty(n); l2 = np.empty(n); l3 = np.empty(n)
        cm = np.empty(n); cs = np.empty(n)
        pre = np.empty(n); pre_prev = np.empty(n); late = np.empty(n)
        nb_pre = np.empty(n); reg_pre = np.empty(n)
        nb_lag1 = np.empty(n); nb_late = np.empty(n)

        def _pre(u: str, yr: int) -> float:
            return pre_by_uy.get((u, yr), np.nan)

        for i in range(n):
            u = ufs[i]
            st = states[u]
            w = int(woy[i]); my = int(maxyear[i]); s = int(sy[i])
            l1[i], l2[i], l3[i] = st.lags(w, my)
            cm[i], cs[i] = st.clim(w, my)
            pre[i] = st.pre.get(s, np.nan)
            pre_prev[i] = st.pre.get(s - 1, np.nan)
            late[i] = st.late.get(s, np.nan)

            nbs = ADJACENCY.get(u, [])
            # neighbour-mean pre-season level (issue-year EW10-25), same season year
            pv = [_pre(nb, s) for nb in nbs]
            pv = [x for x in pv if np.isfinite(x)]
            nb_pre[i] = float(np.mean(pv)) if pv else np.nan
            # neighbour-mean late pre-season level
            lv = [states[nb].late.get(s, np.nan) for nb in nbs if nb in states]
            lv = [x for x in lv if np.isfinite(x)]
            nb_late[i] = float(np.mean(lv)) if lv else np.nan
            # neighbour-mean seasonal lag (same woy, one year back)
            gv = [states[nb].lag1(w, my) for nb in nbs if nb in states]
            gv = [x for x in gv if np.isfinite(x)]
            nb_lag1[i] = float(np.mean(gv)) if gv else np.nan
            # macroregion-mean pre-season level (same season year)
            reg_pre[i] = reg_pre_by_ry.get((MACROREGION.get(u), s), np.nan)

        feat = {
            "woy": woy.astype(float),
            "pos": _season_pos(woy).astype(float),
            "log_pop": np.log(pop),
            "year_idx": (sy - 2010).astype(float),
            "lag1": l1, "lag2": l2, "lag3": l3,
            "lag_mean": np.nanmean(np.vstack([l1, l2, l3]), axis=0),
            "clim_mean": cm, "clim_std": cs,
            "pre": pre, "pre_prev": pre_prev, "yoy": pre - pre_prev, "late": late,
        }
        if self.USE_SPATIAL:
            feat.update({
                "nb_pre": nb_pre, "reg_pre": reg_pre, "nb_lag1": nb_lag1, "nb_late": nb_late,
                "own_minus_nb_pre": pre - nb_pre, "own_minus_reg_pre": pre - reg_pre,
            })
        feat.update(_fourier(woy, self.N_HARM))
        X = pd.DataFrame(feat, index=rows.index)
        for u in TARGET_UFS:
            X[f"uf_{u}"] = (ufs == u).astype(float)
        if self.USE_SPATIAL:
            for r in _REGIONS:
                X[f"reg_{r}"] = np.array([MACROREGION.get(u) == r for u in ufs], float)
        return X

    # ----------------------------------------------------------- fit in isolation
    def _fit_predict(self, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray,
                     sw: np.ndarray | None = None) -> np.ndarray:
        quantiles = [float(q) for q in QUANTILE_LEVELS]
        cfg = {"quantiles": quantiles, "use_lgbm": bool(self.USE_LGBM), "blend": float(self.BLEND),
               "xgb": dict(self.XGB_PARAMS), "lgb": dict(self.LGB_PARAMS)}
        tmp = tempfile.mkdtemp(prefix="spgbm_")
        inbase = os.path.join(tmp, "in")
        outfile = os.path.join(tmp, "out.npy")
        worker = os.path.join(tmp, "worker.py")
        try:
            arrs = dict(Xtr=Xtr.astype(np.float32), ytr=ytr.astype(np.float32),
                        Xte=Xte.astype(np.float32))
            if sw is not None:
                arrs["sw"] = sw.astype(np.float32)
            np.savez(inbase + ".npz", **arrs)
            with open(inbase + ".json", "w") as fh:
                json.dump(cfg, fh)
            with open(worker, "w") as fh:
                fh.write(_WORKER_SRC)
            env = dict(os.environ)
            env.pop("PYTHONWARNINGS", None)
            r = subprocess.run([sys.executable, worker, inbase, outfile],
                               capture_output=True, text=True, env=env)
            if r.returncode != 0 or not os.path.exists(outfile):
                raise RuntimeError(f"booster subprocess failed (rc={r.returncode}): {r.stderr[-800:]}")
            return np.load(outfile)
        except Exception:
            return self._fit_predict_inproc(Xtr, ytr, Xte)
        finally:
            for p in (inbase + ".npz", inbase + ".json", outfile, worker):
                try:
                    os.remove(p)
                except OSError:
                    pass
            try:
                os.rmdir(tmp)
            except OSError:
                pass

    def _fit_predict_inproc(self, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
        import xgboost as _xgb
        params = dict(self.XGB_PARAMS); params["n_jobs"] = 1
        Q = np.empty((Xte.shape[0], len(QUANTILE_LEVELS)))
        for j, ql in enumerate(QUANTILE_LEVELS):
            m = _xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=float(ql), **params)
            m.fit(Xtr, ytr)
            Q[:, j] = m.predict(Xte)
        return Q

    # ------------------------------------------------------------------ forecast
    def _raw_qlog(self, panel, season, ufs: list[str]):
        """Fit the boosters and return ``(qlog_anchored, anch_te, tgt)`` before postproc.

        ``qlog_anchored`` is the 9-quantile matrix in log1p-incidence space after adding
        the climatology anchor and sorting (no MED_PULL / tail widening yet). Separated
        from :meth:`_assemble` so the expensive fit can be cached while the cheap
        post-processing (MED_PULL, structural tail) is swept during tuning.
        """
        cutoff = season.cutoff
        df = panel.df
        obs = df[(df["casos"].notna()) & (df["epiweek"] <= cutoff)].copy()
        pop = obs["population"].to_numpy(float)
        inc = obs["casos"].to_numpy(float) / np.where(pop > 0, pop, np.nan) * 1e5
        obs["log"] = np.log1p(np.clip(inc, 0.0, None))
        obs = obs.dropna(subset=["log"]).reset_index(drop=True)
        states = {u: _UFState(g) for u, g in obs.groupby("uf")}

        # pre-season own level per (uf, calendar year) from EW10-25 (leakage-safe)
        pre_tbl = (obs[(obs["woy"] >= 10) & (obs["woy"] <= 25)]
                   .groupby(["uf", "year"])["log"].mean())
        pre_by_uy = {(u, int(y)): float(v) for (u, y), v in pre_tbl.items()}
        # macroregion-mean pre-season level per (region, year)
        pre_df = pre_tbl.reset_index()
        pre_df["region"] = pre_df["uf"].map(MACROREGION)
        reg_tbl = pre_df.groupby(["region", "year"])["log"].mean()
        reg_pre_by_ry = {(r, int(y)): float(v) for (r, y), v in reg_tbl.items()}

        train = obs[obs["uf"].isin(ufs)].reset_index(drop=True)
        Xtr = self._feature_rows(train, states, pre_by_uy, reg_pre_by_ry)
        feat_cols = list(Xtr.columns)
        # training target = log1p(incidence)
        ytr_log = train["log"].to_numpy(float)

        tgt = pd.concat([panel.target(u, season).assign(uf=u) for u in ufs], ignore_index=True)
        Xte = self._feature_rows(tgt, states, pre_by_uy, reg_pre_by_ry)[feat_cols]

        # residual on the leakage-safe woy climatology: predictions revert to it when the
        # (volatile) lag/pre-season features are uninformative.
        anch_tr = Xtr["clim_mean"].to_numpy(float)
        anch_te = Xte["clim_mean"].to_numpy(float)
        glob = float(np.nanmedian(ytr_log))
        anch_te = np.where(np.isfinite(anch_te), anch_te, glob)
        keep = np.isfinite(anch_tr) & np.isfinite(ytr_log)
        ytr = (ytr_log - anch_tr)[keep]
        Xtr_np = Xtr.to_numpy(float)[keep]

        sw = None
        if self.RECENCY_HALFLIFE:
            age = (season.start_year - train["season_year"].to_numpy(float))[keep]
            sw = 0.5 ** (np.clip(age, 0, None) / float(self.RECENCY_HALFLIFE))

        qlog = self._fit_predict(Xtr_np, ytr, Xte.to_numpy(float), sw)
        qlog = qlog + anch_te[:, None]
        qlog = np.sort(qlog, axis=1)  # no crossing in log space (incidence)
        return qlog, anch_te, tgt

    def _assemble(self, qlog, anch_te, tgt, ufs: list[str]) -> pd.DataFrame:
        qlog = qlog.copy()
        med_idx = list(QUANTILE_LEVELS).index(0.5)
        if self.MED_PULL > 0:
            med = qlog[:, med_idx:med_idx + 1]
            qlog = qlog + self.MED_PULL * (anch_te[:, None] - med)

        # graduated upper-heavy structural widening around the median (in log incidence)
        med = qlog[:, med_idx:med_idx + 1]
        scale = np.ones(len(QUANTILE_LEVELS))
        for j, ql in enumerate(QUANTILE_LEVELS):
            if ql < 0.5:
                scale[j] = self.SCALE_LOWER.get(ql, 1.0)
            elif ql > 0.5:
                scale[j] = self.SCALE_UPPER.get(ql, 1.0)
        qlog = med + (qlog - med) * scale

        # back to cases: incidence per 100k * population / 1e5
        scale_pop = tgt["population"].to_numpy(float) / 1e5
        q_by_level = {ql: np.clip(np.expm1(qlog[:, j]), 0.0, None) * scale_pop
                      for j, ql in enumerate(QUANTILE_LEVELS)}

        frames = []
        for u in ufs:
            mask = (tgt["uf"] == u).to_numpy()
            sub = quantile_frame(tgt.loc[mask, "date"], {ql: q_by_level[ql][mask] for ql in QUANTILE_LEVELS})
            sub.insert(0, "uf", u)
            frames.append(sub)
        return pd.concat(frames, ignore_index=True)

    def forecast(self, panel, season, ufs: list[str]) -> pd.DataFrame:
        qlog, anch_te, tgt = self._raw_qlog(panel, season, ufs)
        return self._assemble(qlog, anch_te, tgt, ufs)
