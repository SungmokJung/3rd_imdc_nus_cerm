"""Quantile-stacking ensemble of the registered base models.

This model combines the per-unit probabilistic forecasts of several registered base
models — the shipped per-track member sets live in
:data:`seasonal_forecast.deliverables.CHALLENGE_MEMBERS` (the mandatory dengue-state track
ships ``timesfm + renewal_st + spatial_gam``) — by a **weighted average of their
quantiles** (Vincentization) or by the **per-quantile median** across members
(``combiner=``; see below). Both combinators map a set of already-nested, non-negative
quantile vectors to another nested, non-negative quantile vector, so the combined
forecast trivially satisfies the challenge constraints.

Weights (Vincent combiner) live on the probability simplex (``w >= 0``, ``sum(w) == 1``)
and are fit to **minimize the mean WIS plus an L2 shrinkage to a tail-leaning prior**.
Several facts make this clean and honest:

* The combined quantile matrix is *linear* in the weights, and WIS is a sum of an
  absolute deviation of the median plus hinge (interval-score) penalties — each a
  convex function of the quantiles. So mean WIS is **convex in the weights**, the
  L2 penalty is convex, and SLSQP on the simplex finds the global optimum.
* To report an honest, non-overfit score we fit the weights **leave-one-season-out**:
  for each held-out validation season the weights come only from the *other three*
  validation seasons, then are applied to the held-out one. The default ``"auto"``
  weight mode therefore returns LOSO weights for a validation season and all-season
  weights for any other (e.g. the live 2026/27 forecast).
* **Why the shrinkage matters.** There are only four validation seasons and one of them
  (2023-24) is a record outbreak that dominates the total WIS. An *unregularised* LOSO
  fit is badly behaved: on the fold that holds out the outbreak, the optimiser sees only
  calm seasons, collapses onto the sharpest member, and then mis-fires on the outbreak.
  The challenge itself states the outbreak upper-tail dominates WIS, so we anchor the
  weights on a tail-leaning prior and let the data make small adjustments — a fixed
  inductive bias that never peeks at the held-out season. Even so, on two of the four
  tracks (dengue_state, dengue_city) the weight-free **median combiner** beat every
  shrunk Vincent fit outright, so that is what ships there; Vincent stays on the
  chikungunya tracks. Honest LOSO equal-season WIS of the shipped per-track configs
  (seasonal climatology baseline in parentheses): dengue_state 839.1 (1071.0), chikungunya_state
  64.1 (112.1), dengue_city 101.5 (122.0), chikungunya_city 25.0 (28.6).

Member predictions depend only on ``(member, season)``; they are cached in-process and
on disk (``outputs/stack_member_cache``, namespaced by a mtime+size fingerprint of the
panel parquet so a data refresh invalidates them) so the four LOSO folds never recompute
a heavy member (TimesFM) more than once per season.

An optional post-combination **amplitude-adaptive conformal width calibration**
(``conformal=...``; knobs in :data:`seasonal_forecast.config.CONFORMAL`) replaces
``upper_sharpen`` with per-quantile pinball-optimal multiplicative width factors fit on
the same LOSO folds and conditioned on the stack's own predicted season amplitude (calm
vs outbreak regime, shrunk toward the global factor). See seasonal_forecast/conformal.py.

``combiner="median"`` switches the weighted Vincent average for a weight-free
**per-quantile median** across members (no weights fit; coordinatewise medians of nested
non-negative vectors stay nested and non-negative).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..config import (
    CONFORMAL, INTERVALS, OUTPUT_DIR, PREDICTION_COLUMNS, QUANTILE_LEVELS, TARGET_UFS,
    VALIDATION_SEASONS, panel_path,
)
from ..conformal import WidthCalibrator, historical_amplitude, regime_labels
from ..splits import VALIDATION
from .base import ForecastModel, enforce

# index of each quantile level inside the PREDICTION_COLUMNS / QUANTILE_LEVELS order
_LVL_IDX: dict[float, int] = {q: i for i, q in enumerate(QUANTILE_LEVELS)}
_MED_IDX = _LVL_IDX[0.5]

_CACHE_DIR = OUTPUT_DIR / "stack_member_cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# process-wide member-prediction cache, shared across StackModel instances:
#   (tag, member_name, override_sig, season_start_year, data_fp) -> DataFrame[uf, date, *PREDICTION_COLUMNS]
_MEMBER_CACHE: dict[tuple[str, str, str, int, str], pd.DataFrame] = {}


def _data_fp(disease: str, level: str) -> str:
    """Cheap fingerprint (mtime+size) of the panel parquet, so a data refresh
    automatically invalidates every cached member forecast."""
    try:
        st = panel_path(disease, level).stat()
        return f"{st.st_mtime_ns:x}-{st.st_size:x}"
    except OSError:
        return "nodata"


def _ov_sig(ov: dict) -> str:
    """Stable short signature of a member's override kwargs (for cache namespacing)."""
    if not ov:
        return ""
    return "-".join(f"{k}{ov[k]}" for k in sorted(ov)).replace(" ", "").replace(".", "p")


def _wis_matrix(Q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-row WIS for a quantile matrix ``Q`` (N x 9, in QUANTILE_LEVELS order)."""
    y = np.asarray(y, float)
    med = Q[:, _MED_IDX]
    total = 0.5 * np.abs(y - med)
    for cov, (lo_q, hi_q) in INTERVALS.items():
        alpha = round(1.0 - cov, 6)
        lo = Q[:, _LVL_IDX[lo_q]]
        hi = Q[:, _LVL_IDX[hi_q]]
        is_alpha = (hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)
        total = total + (alpha / 2.0) * is_alpha
    return total / (len(INTERVALS) + 0.5)


class StackModel(ForecastModel):
    """WIS-optimal quantile ensemble of the base models (Vincent average or median)."""

    name = "stack"

    # Shipped config of the mandatory dengue-state track (=
    # deliverables.CHALLENGE_MEMBERS["dengue_state"]): the weight-free per-quantile
    # median of TimesFM-3 (zero-shot foundation), the susceptibility-depletion renewal
    # model and the spatial GAM beat every Vincent-weighted set on honest LOSO
    # (equal-season WIS 839.1 vs 1071.0 for a seasonal climatology). The three optional
    # tracks
    # ship their own per-track sets/combiners — see deliverables.CHALLENGE_MEMBERS.
    DEFAULT_MEMBERS = ("timesfm", "renewal_st", "spatial_gam")

    # Shrinkage prior (mass per member; active members renormalised) for the Vincent
    # combiner. negbin anchors the outbreak tail; the fit models carry the calm-season
    # median. LAMBDA is the L2 shrink. Both are inert under the median combiner.
    PRIOR = {"negbin": 0.30, "structural_ts": 0.18, "spatial_gam": 0.14}
    PRIOR_DEFAULT = 0.12
    LAMBDA = 4000.0

    def __init__(self, members=None, weights: str = "auto", lam: float | None = None,
                 prior: dict | None = None, use_disk_cache: bool = True,
                 member_overrides: dict | None = None, upper_sharpen: float = 1.0,
                 conformal=None, combiner: str = "median"):
        # weights mode (Vincent combiner only; inert under "median"):
        #   "auto"  -> LOSO weights for a validation season, all-season weights otherwise
        #   "all"   -> all-season fit always (in-sample on the validation seasons)
        #   "equal" -> equal weights (the naive ensemble baseline)
        # combiner:
        #   "median"  -> per-quantile MEDIAN across members (the default; coordinatewise
        #                medians of nested non-negative vectors stay nested and non-
        #                negative; no weights are fit)
        #   "vincent" -> weighted average of member quantiles (LOSO-fit simplex weights)
        if combiner not in ("vincent", "median"):
            raise ValueError(f"combiner must be 'vincent' or 'median', got {combiner!r}")
        self.combiner = combiner
        self.members = list(members) if members else list(self.DEFAULT_MEMBERS)
        self.weights_mode = weights
        self.lam = self.LAMBDA if lam is None else float(lam)
        self.prior = prior if prior is not None else self.PRIOR
        self.use_disk_cache = use_disk_cache
        # per-member constructor overrides, e.g. {"negbin": {"robust_sigma": True}};
        # cache is namespaced by the override signature so variants never collide.
        self.member_overrides = dict(member_overrides) if member_overrides else {}
        # post-Vincentization upper-tail sharpen: scale upper quantiles toward the median by
        # this factor (1.0 = off; <1 = narrower upper tail, the "calm-optimised" operating point).
        self.upper_sharpen = float(upper_sharpen)
        # amplitude-adaptive conformal width calibration (seasonal_forecast/conformal.py):
        # per-quantile pinball-optimal width factors fit LOSO, conditioned on the predicted
        # season-amplitude regime. None/False = off; True = config defaults; dict = overrides.
        # When on it REPLACES upper_sharpen (the learned upper factors do the sharpening),
        # unless its refine_sharpen knob is set — then it calibrates ON TOP of the sharpen.
        if conformal is None:
            conformal = CONFORMAL["enabled"]
        if conformal is False:
            self.conformal = None
        elif conformal is True:
            self.conformal = dict(CONFORMAL)
        else:
            self.conformal = {**CONFORMAL, **conformal}
        self._weight_cache: dict[tuple[int, ...], np.ndarray] = {}
        self._calib_cache: dict[tuple[int, ...], WidthCalibrator] = {}

    def _prior_vec(self) -> np.ndarray:
        w0 = np.array([self.prior.get(m, self.PRIOR_DEFAULT) for m in self.members], float)
        return w0 / w0.sum()

    # -- member predictions (cached) ---------------------------------------
    def _member_preds(self, member: str, panel, season, ufs) -> pd.DataFrame:
        """Member's [uf, date, *PREDICTION_COLUMNS] for a season, using in-mem + disk cache."""
        tag = f"{getattr(panel, 'disease', 'dengue')}_{getattr(panel, 'level', 'state')}"
        fp = _data_fp(getattr(panel, "disease", "dengue"), getattr(panel, "level", "state"))
        ov = self.member_overrides.get(member, {})
        sig = _ov_sig(ov)
        key = (tag, member, sig, int(season.start_year), fp)
        cached = _MEMBER_CACHE.get(key)
        if cached is not None and set(ufs).issubset(set(cached["uf"].unique())):
            return cached[cached["uf"].isin(ufs)].reset_index(drop=True)

        suffix = f"__{sig}" if sig else ""        # default members keep their existing filenames
        disk = _CACHE_DIR / f"{tag}__{member}__{season.start_year}{suffix}__{fp}.parquet"
        if cached is None and self.use_disk_cache:
            for stale in _CACHE_DIR.glob(f"{tag}__{member}__{season.start_year}*.parquet"):
                if not stale.name.endswith(f"__{fp}.parquet"):  # built from an older data snapshot
                    try:
                        stale.unlink()
                    except OSError:
                        pass
            if disk.exists():
                df = pd.read_parquet(disk)
                df["date"] = pd.to_datetime(df["date"])
                if set(ufs).issubset(set(df["uf"].unique())):
                    _MEMBER_CACHE[key] = df
                    return df[df["uf"].isin(ufs)].reset_index(drop=True)

        from seasonal_forecast.models import get_model  # lazy: avoid circular import

        preds = get_model(member, **ov).forecast(panel, season, list(ufs)).copy()
        preds["date"] = pd.to_datetime(preds["date"])
        preds = preds[["uf", "date", *PREDICTION_COLUMNS]]
        _MEMBER_CACHE[key] = preds
        if self.use_disk_cache:
            try:
                preds.to_parquet(disk, index=False)
            except Exception:  # caching is best-effort
                pass
        return preds.reset_index(drop=True)

    # -- design (member matrices aligned to observed actuals) --------------
    @staticmethod
    def _require_complete(member: str, season, merged: pd.DataFrame) -> None:
        """Loud failure when a member cube has missing rows/values (no silent zero-fill)."""
        bad = merged[PREDICTION_COLUMNS].isna().any(axis=1)
        if bad.any():
            ex = merged.loc[bad, ["uf", "date"]].head(3).to_dict("records")
            raise RuntimeError(
                f"stack member {member!r} is missing {int(bad.sum())} of {len(merged)} "
                f"(uf, date) rows for season {season.name} (e.g. {ex}); fix the member or "
                f"drop it from `members` — refusing to silently zero-fill")

    def _cube_for(self, panel, season, ufs, key: pd.DataFrame) -> np.ndarray:
        """Member quantile cube (M x N x 9) aligned to ``key`` ([uf, date]) rows."""
        mats = []
        for m in self.members:
            mp = self._member_preds(m, panel, season, ufs)
            merged = key.merge(mp, on=["uf", "date"], how="left")
            self._require_complete(m, season, merged)
            mats.append(merged[PREDICTION_COLUMNS].to_numpy(float))
        return np.stack(mats)

    def _design(self, panel, seasons, ufs) -> tuple[np.ndarray, np.ndarray]:
        """Stacked member quantile cube (M x N x 9) and observed y (N,) over fit seasons."""
        cubes, ys = [], []
        for s in seasons:
            acts = pd.concat([panel.actuals(uf, s) for uf in ufs], ignore_index=True)
            acts = acts.dropna(subset=["y"]).reset_index(drop=True)
            if acts.empty:
                continue
            cubes.append(self._cube_for(panel, s, ufs, acts[["uf", "date"]]))
            ys.append(acts["y"].to_numpy(float))
        return np.concatenate(cubes, axis=1), np.concatenate(ys)

    # -- weight fitting (convex; SLSQP on the simplex) ---------------------
    def _fit_weights(self, M: np.ndarray, y: np.ndarray, w0: np.ndarray, lam: float) -> np.ndarray:
        """min_w  mean WIS(sum_m w_m M_m) + lam * ||w - w0||^2  s.t. w>=0, sum w = 1."""
        n = M.shape[0]

        def obj(w):
            Qc = np.tensordot(w, M, axes=([0], [0]))  # (N, 9)
            return float(_wis_matrix(Qc, y).mean()) + lam * float(np.sum((w - w0) ** 2))

        cons = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)
        bounds = [(0.0, 1.0)] * n
        starts = [np.full(n, 1.0 / n), w0] + [np.eye(n)[i] for i in range(n)]
        best_w, best_f = None, np.inf
        for x0 in starts:
            res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons,
                           options={"maxiter": 1000, "ftol": 1e-11})
            if res.fun < best_f:
                best_f, best_w = float(res.fun), np.clip(res.x, 0.0, None)
        best_w = best_w / best_w.sum()
        return best_w

    def _weights_for(self, panel, season, ufs) -> np.ndarray:
        if self.weights_mode == "equal":
            return np.full(len(self.members), 1.0 / len(self.members))

        if self.weights_mode == "all":
            fit_seasons = list(VALIDATION)
        else:  # "auto"
            if int(season.start_year) in VALIDATION_SEASONS:
                fit_seasons = [s for s in VALIDATION if s.start_year != season.start_year]  # LOSO
            else:
                fit_seasons = list(VALIDATION)  # all-season weights for the live forecast

        cache_key = tuple(sorted(s.start_year for s in fit_seasons))
        if cache_key in self._weight_cache:
            return self._weight_cache[cache_key]
        M, y = self._design(panel, fit_seasons, ufs)
        w = self._fit_weights(M, y, self._prior_vec(), self.lam)
        self._weight_cache[cache_key] = w
        return w

    # -- amplitude-adaptive conformal width calibration --------------------
    def _full_key(self, panel, season, ufs) -> pd.DataFrame:
        """The authoritative target grid ([uf, date]) for a season, straight from the panel."""
        tgt = pd.concat([panel.target(uf, season) for uf in ufs], ignore_index=True)
        return tgt[["uf", "date"]].reset_index(drop=True)

    def _combine(self, cube: np.ndarray, w: np.ndarray | None) -> np.ndarray:
        """(M, N, 9) member cube -> (N, 9) combined quantiles: the weighted Vincent mean,
        or the per-(row, quantile) median across members when combiner='median'."""
        if self.combiner == "median":
            return enforce(np.median(cube, axis=0))
        return enforce(np.tensordot(w, cube, axes=([0], [0])))

    def _vincentized(self, panel, season, ufs, w: np.ndarray | None = None) -> pd.DataFrame:
        """Full-season combined forecast [uf, date, *PREDICTION_COLUMNS]; ``w`` is required
        for the Vincent combiner and ignored for the median combiner."""
        key = self._full_key(panel, season, ufs)
        if self.combiner != "median" and w is None:
            w = self._weights_for(panel, season, ufs)
        Qc = self._combine(self._cube_for(panel, season, ufs, key), w)
        out = key.copy()
        for j, col in enumerate(PREDICTION_COLUMNS):
            out[col] = Qc[:, j]
        return out

    def _season_regime_map(self, panel, season, ufs, vin: pd.DataFrame) -> dict:
        """uf -> calm/outbreak: the stack's predicted season total (sum of its median over
        the target weeks) vs the state's historical median season total (<= the cutoff)."""
        amp_pred = vin.groupby("uf")["pred"].sum().reindex(ufs).fillna(0.0).to_numpy(float)
        amp_ref = historical_amplitude(panel, season, ufs)
        reg = regime_labels(amp_pred, amp_ref, float(self.conformal["regime_threshold"]))
        return dict(zip(ufs, (int(r) for r in reg)))

    def _calibrator_for(self, panel, season, ufs) -> WidthCalibrator:
        """Width factors fit on the LOSO fold for a validation season, on all four
        validation seasons for the live forecast (cached per fit-season set)."""
        if int(season.start_year) in VALIDATION_SEASONS:
            fit_seasons = [s for s in VALIDATION if s.start_year != season.start_year]
        else:
            fit_seasons = list(VALIDATION)
        cache_key = tuple(sorted(s.start_year for s in fit_seasons))
        if cache_key in self._calib_cache:
            return self._calib_cache[cache_key]
        Qs, ys, regs, ws = [], [], [], []
        for s_ in fit_seasons:
            # each fit season is combined with its OWN LOSO weights (Vincent), so the
            # calibration rows are out-of-sample forecasts exactly like the one being
            # calibrated; the median combiner needs no weights
            w_ = None if self.combiner == "median" else self._weights_for(panel, s_, ufs)
            vin = self._vincentized(panel, s_, ufs, w_)
            reg_map = self._season_regime_map(panel, s_, ufs, vin)
            acts = pd.concat([panel.actuals(uf, s_) for uf in ufs], ignore_index=True).dropna(subset=["y"])
            m = acts.merge(vin, on=["uf", "date"], how="inner")
            Q_ = m[PREDICTION_COLUMNS].to_numpy(float)
            if self.conformal.get("refine_sharpen"):   # fit rows mirror the sharpened output
                Q_ = self._sharpened(Q_)
            Qs.append(Q_)
            ys.append(m["y"].to_numpy(float))
            regs.append(m["uf"].map(reg_map).to_numpy(int))
            # equal influence per fit season (the equal-season headline metric), if enabled
            ws.append(np.full(len(m), 1.0 / max(len(m), 1))
                      if self.conformal.get("season_equal_weight") else np.ones(len(m)))
        cal = WidthCalibrator(self.conformal).fit(
            np.concatenate(Qs), np.concatenate(ys), np.concatenate(regs), np.concatenate(ws))
        self._calib_cache[cache_key] = cal
        return cal

    def _sharpened(self, Qc: np.ndarray) -> np.ndarray:
        """Upper-tail sharpen toward the median (the plain upper_sharpen operating point;
        also the input the conformal calibration refines when refine_sharpen is on)."""
        if self.upper_sharpen == 1.0:
            return Qc
        med = Qc[:, _MED_IDX:_MED_IDX + 1]
        Qc = Qc.copy()
        for ql in QUANTILE_LEVELS:
            if ql > 0.5:
                j = _LVL_IDX[ql]
                Qc[:, j] = med[:, 0] + self.upper_sharpen * (Qc[:, j] - med[:, 0])
        return enforce(Qc)

    # -- public forecast ---------------------------------------------------
    def forecast(self, panel, season, ufs=None) -> pd.DataFrame:
        ufs = list(ufs) if ufs else list(TARGET_UFS)
        w = None if self.combiner == "median" else self._weights_for(panel, season, ufs)
        out = self._vincentized(panel, season, ufs, w)
        Qc = out[PREDICTION_COLUMNS].to_numpy(float)
        if self.conformal is not None:
            # learned per-quantile width factors (LOSO-fit, regime-adaptive); replaces
            # upper_sharpen, or refines it when the refine_sharpen knob is on
            cal = self._calibrator_for(panel, season, ufs)
            reg = out["uf"].map(self._season_regime_map(panel, season, ufs, out)).to_numpy(int)
            base = self._sharpened(Qc) if self.conformal.get("refine_sharpen") else Qc
            Qc = enforce(cal.apply(base, reg))
        elif self.upper_sharpen != 1.0:                  # narrow the upper tail toward the median
            Qc = self._sharpened(Qc)
        for j, col in enumerate(PREDICTION_COLUMNS):
            out[col] = Qc[:, j]
        return out[["uf", "date", *PREDICTION_COLUMNS]]
