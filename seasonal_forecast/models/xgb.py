"""Global gradient-boosted quantile-regression model ("xgb").

One booster per challenge quantile (XGBoost ``reg:quantileerror`` with
``quantile_alpha``, optionally averaged with a LightGBM ``quantile`` booster),
trained on a single design matrix that pools every observed ``(uf, week)`` row
available at the season cutoff. Each booster predicts a quantile of
``log1p(cases)``; the nine predictions are sorted (no crossing) and inverted with
``expm1`` to case counts.

Leakage safety
--------------
``forecast`` retrains from scratch for each season using ONLY rows with
``epiweek <= EW25(start_year)``. Every feature for a target/training row is computed
from data strictly earlier than that row's own week:

* Seasonal lags are the *k*-th most recent observed value at the SAME week-of-year,
  restricted to ``year <= maxyear`` where ``maxyear = season_year`` if ``woy <= 25``
  else ``season_year - 1``. That is exactly the "available across the future season"
  rule: for a spring target week (woy 26-40 of the calendar year after the cutoff) the
  same-woy value of the cutoff year is itself unobserved, so the lag falls back to the
  previous year. The construction is identical for training and test rows.
* Pre-season level (mean ``log1p`` over EW10-25 of the row's season year), its
  year-over-year change, the late pre-season level (EW20-25) and the per-woy
  climatological mean/std all use weeks <= EW25 of the row's season year.

OpenMP isolation
----------------
The model registry eagerly imports torch-based sibling models, and on macOS two
OpenMP runtimes (torch's vs xgboost/lightgbm's) crash the process when the second one
runs a parallel region. To stay self-contained, the booster fit/predict is executed in
a short-lived subprocess that imports only numpy/xgboost/lightgbm (never torch), which
fully isolates the OpenMP runtimes. If that ever fails it falls back to an in-process
single-threaded fit.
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
from .base import ForecastModel, quantile_frame

# Importing xgboost at module import is fine; we just never *fit* in-process when torch
# is present. The registry disables the model only if xgboost is entirely missing.
try:
    import xgboost as xgb  # noqa: F401
except Exception as exc:  # pragma: no cover
    raise ImportError(f"xgboost unavailable: {exc}")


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
    m.fit(Xtr, ytr)
    p = m.predict(Xte).astype(float)
    if have_lgbm:
        lm = lgb.LGBMRegressor(objective="quantile", alpha=float(ql), **lp)
        lm.fit(Xtr, ytr)
        p = (1.0 - blend) * p + blend * lm.predict(Xte).astype(float)
    Q[:, j] = p
np.save(outfile, Q)
'''


class _UFState:
    """Per-uf precomputed lookups (built from observed rows <= cutoff)."""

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


class XGBQuantile(ForecastModel):
    name = "xgb"

    N_HARM = 3
    USE_LGBM = True              # average a LightGBM booster with XGBoost
    BLEND = 0.5                  # weight of LightGBM in the average (0=xgb only)
    RESIDUAL = True              # model log1p(cases) as a residual on the woy climatology
    MED_PULL = 0.45              # shrink the whole distribution's median toward the climatology
    TAIL_SCALE = 1.1             # symmetric log-space widening around the median
    UPPER_SCALE = 1.5            # extra widening of the upper tail (outbreak honesty)

    XGB_PARAMS = dict(
        n_estimators=350, max_depth=4, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.75, min_child_weight=8.0,
        reg_lambda=3.0, reg_alpha=0.0, tree_method="hist", n_jobs=0,
    )
    LGB_PARAMS = dict(
        n_estimators=350, num_leaves=31, max_depth=5, learning_rate=0.05,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.75,
        min_child_samples=30, reg_lambda=3.0, n_jobs=0, verbosity=-1,
    )

    # ------------------------------------------------------------------ features
    def _feature_rows(self, rows: pd.DataFrame, states: dict[str, _UFState]) -> pd.DataFrame:
        woy = rows["woy"].to_numpy(int)
        sy = rows["season_year"].to_numpy(int)
        maxyear = np.where(woy <= 25, sy, sy - 1)
        ufs = rows["uf"].to_numpy()
        pop = rows["population"].to_numpy(float)
        n = len(rows)

        l1 = np.empty(n); l2 = np.empty(n); l3 = np.empty(n)
        cm = np.empty(n); cs = np.empty(n)
        pre = np.empty(n); pre_prev = np.empty(n); late = np.empty(n)
        for i in range(n):
            st = states[ufs[i]]
            w = int(woy[i]); my = int(maxyear[i]); s = int(sy[i])
            l1[i], l2[i], l3[i] = st.lags(w, my)
            cm[i], cs[i] = st.clim(w, my)
            pre[i] = st.pre.get(s, np.nan)
            pre_prev[i] = st.pre.get(s - 1, np.nan)
            late[i] = st.late.get(s, np.nan)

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
        feat.update(_fourier(woy, self.N_HARM))
        X = pd.DataFrame(feat, index=rows.index)
        for u in TARGET_UFS:
            X[f"uf_{u}"] = (ufs == u).astype(float)
        return X

    # ----------------------------------------------------------- fit in isolation
    def _fit_predict(self, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
        quantiles = [float(q) for q in QUANTILE_LEVELS]
        cfg = {"quantiles": quantiles, "use_lgbm": bool(self.USE_LGBM), "blend": float(self.BLEND),
               "xgb": dict(self.XGB_PARAMS), "lgb": dict(self.LGB_PARAMS)}
        tmp = tempfile.mkdtemp(prefix="xgbq_")
        inbase = os.path.join(tmp, "in")
        outfile = os.path.join(tmp, "out.npy")
        worker = os.path.join(tmp, "worker.py")
        try:
            np.savez(inbase + ".npz", Xtr=Xtr.astype(np.float32), ytr=ytr.astype(np.float32),
                     Xte=Xte.astype(np.float32))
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
    def forecast(self, panel, season, ufs: list[str]) -> pd.DataFrame:
        cutoff = season.cutoff
        df = panel.df
        obs = df[(df["casos"].notna()) & (df["epiweek"] <= cutoff)].copy()
        obs["log"] = np.log1p(obs["casos"].to_numpy(float))
        states = {u: _UFState(g) for u, g in obs.groupby("uf")}

        train = obs[obs["uf"].isin(ufs)].reset_index(drop=True)
        Xtr = self._feature_rows(train, states)
        feat_cols = list(Xtr.columns)
        ytr_log = np.log1p(train["casos"].to_numpy(float))

        tgt = pd.concat([panel.target(u, season).assign(uf=u) for u in ufs], ignore_index=True)
        Xte = self._feature_rows(tgt, states)[feat_cols]

        # anchor on the leakage-safe woy climatology so predictions revert to it when
        # the (volatile) lag/pre-season features are uninformative.
        anch_tr = Xtr["clim_mean"].to_numpy(float)
        anch_te = Xte["clim_mean"].to_numpy(float)
        if self.RESIDUAL:
            glob = float(np.nanmedian(ytr_log))
            anch_te = np.where(np.isfinite(anch_te), anch_te, glob)
            keep = np.isfinite(anch_tr) & np.isfinite(ytr_log)
            ytr = (ytr_log - anch_tr)[keep]
            Xtr_np = Xtr.to_numpy(float)[keep]
        else:
            anch_te = np.zeros(len(Xte))
            ytr = ytr_log
            Xtr_np = Xtr.to_numpy(float)

        qlog = self._fit_predict(Xtr_np, ytr, Xte.to_numpy(float))
        qlog = qlog + anch_te[:, None]
        qlog = np.sort(qlog, axis=1)  # no crossing in log space

        med_idx = list(QUANTILE_LEVELS).index(0.5)
        # pull the median (and the whole distribution) toward the climatology anchor:
        # tempers the over-reaction of the lag/pre-season features after a big season.
        if self.MED_PULL > 0:
            med = qlog[:, med_idx:med_idx + 1]
            qlog = qlog + self.MED_PULL * (anch_te[:, None] - med)
        med = qlog[:, med_idx:med_idx + 1]
        scale = np.full(len(QUANTILE_LEVELS), self.TAIL_SCALE)
        scale[med_idx + 1:] *= self.UPPER_SCALE
        qlog = med + (qlog - med) * scale

        q_by_level = {ql: np.clip(np.expm1(qlog[:, j]), 0.0, None)
                      for j, ql in enumerate(QUANTILE_LEVELS)}

        frames = []
        for u in ufs:
            mask = (tgt["uf"] == u).to_numpy()
            sub = quantile_frame(tgt.loc[mask, "date"], {ql: q_by_level[ql][mask] for ql in QUANTILE_LEVELS})
            sub.insert(0, "uf", u)
            frames.append(sub)
        return pd.concat(frames, ignore_index=True)
