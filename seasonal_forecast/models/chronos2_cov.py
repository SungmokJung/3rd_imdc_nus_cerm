"""Chronos-2 zero-shot foundation-model forecaster **with covariates**.

Amazon's Chronos-2 (``chronos.Chronos2Pipeline``, the single ~120 M-param
``amazon/chronos-2`` checkpoint) is run **zero-shot** on each state's weekly dengue
series, but unlike the univariate Chronos-Bolt baseline (``chronos``, WIS 1104.7) it
is also fed **known-future covariates**:

* the leakage-safe seasonal **climate** path from
  :func:`seasonal_forecast.features.climate.climate_features` — ``temp_med``,
  ``precip_med``, ``rel_humid_med``, ``temp_max`` (observed up to the EW25 cutoff,
  bias-corrected seasonal *forecast* / climatology beyond), and
* deterministic **calendar** covariates: Fourier harmonics of the week-of-year, which
  anchor the dominant annual phase of the Feb–Apr dengue crest.

All covariates are supplied as *known-future* covariates (a value for every history
week and every horizon week), so the model can use them across the whole forecast.

Like the Bolt baseline we forecast in ``log1p`` space (dengue counts are heavily
right-skewed and span orders of magnitude — log space lets the model track the
seasonal swing). We forecast the full contiguous bridge+season horizon at once
(EW26 of the start year → EW40 of the next year) and keep only the EW41…EW40 target
weeks.

Chronos-2 was trained on the quantile grid ``[0.01, 0.05, 0.1 … 0.9, 0.95, 0.99]``,
so seven of the nine challenge levels are exact and the outer ``0.025/0.975`` are
honestly **interpolated** inside ``[0.01, 0.99]`` (not clamped). We still expose a
log-space ``WIDTH_SCALE`` and an upper-only ``TAIL_INFLATE`` so the heavy upper tail
needed for the unforecastable 2023-24 outbreak can be kept honest.

Strictly leakage-safe: the target is ``panel.history`` (already cut at EW25); every
covariate comes from ``climate_features`` (leakage-safe) or is a deterministic calendar
function; bridge weeks not returned by ``climate_features`` are filled from a per-week-
of-year climatology of the observed (≤ cutoff) history. If torch/chronos fail to load,
the module simply does not register (recorded in ``models.LOAD_ERRORS``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from epiweeks import Week

from ..config import QUANTILE_LEVELS, TARGET_UFS
from ..features.climate import climate_features
from .base import ForecastModel, quantile_frame

_CLIM_VARS = ("temp_med", "precip_med", "rel_humid_med", "temp_max")
_LEVELS = list(QUANTILE_LEVELS)
_MED_IX = _LEVELS.index(0.50)


def _horizon(cutoff: int, target_ews: list[int]) -> tuple[int, dict[int, int]]:
    """Steps from the week after ``cutoff`` to the last target week, + epiweek→index map."""
    y, w = divmod(int(cutoff), 100)
    cur = Week(y, w, system="CDC") + 1
    ly, lw = divmod(int(max(target_ews)), 100)
    end = Week(ly, lw, system="CDC")
    seq: list[int] = []
    while cur <= end:
        seq.append(cur.year * 100 + cur.week)
        cur += 1
    return len(seq), {e: i for i, e in enumerate(seq)}


class Chronos2Cov(ForecastModel):
    """Zero-shot Chronos-2 forecaster with climate + calendar covariates."""

    name = "chronos2_cov"

    MODEL_ID = "amazon/chronos-2"
    LOG_SPACE = True            # feed log1p(cases) as the target (and expm1 the output)
    USE_CLIMATE = True          # climate covariates (the A/B lever vs the univariate model)
    USE_FORECAST = True         # climate_features(use_forecast=...): forecast vs climatology future
    USE_CALENDAR = True         # Fourier harmonics of week-of-year as known-future covariates
    HARMONICS = 2               # number of annual Fourier harmonics
    PERIOD = 365.25 / 7.0       # weeks per year
    # CROSS_LEARNING is the key to making covariates help: Chronos-2 leverages the
    # climate/calendar covariates *across all states in the batch* (in-context, not
    # training — every series is history ≤ cutoff, so leakage-safe). With it ON, climate
    # + calendar covariates cut the equal-season WIS from 1395 (univariate, cross-learn)
    # to 1179 (−15%). With it OFF the model over-fits the climate covariate per state and
    # the 2023-24 outbreak median explodes — covariates then HURT (1780 vs 1254). A leak-
    # safe sweep found NO width/tail calibration helps: stretching the log-space tail just
    # re-inflates the already-heavy upper interval, so both knobs default to 1.0.
    CROSS_LEARNING = True       # pool covariate signal across states in-context (leakage-safe)
    WIDTH_SCALE = 1.0           # global log-space stretch of every interval around the median
    TAIL_INFLATE = 1.0          # extra log-space widening of the UPPER 90/95 tails (1.0 = off)
    MIN_CONTEXT = 8             # below this many observed weeks, fall back to a flat climatology
    _DEVICE: str | None = None

    _PIPELINE = None  # process-wide cache (load once)

    def __init__(self, **overrides):
        for k, v in overrides.items():
            key = k.upper() if hasattr(type(self), k.upper()) else k
            setattr(self, key, v)

    @classmethod
    def _pipeline(cls):
        if cls._PIPELINE is None:
            from chronos import Chronos2Pipeline

            dev = cls._DEVICE
            if dev is None:
                dev = "mps" if torch.backends.mps.is_available() else "cpu"
            try:
                cls._PIPELINE = Chronos2Pipeline.from_pretrained(cls.MODEL_ID, device_map=dev)
            except Exception:  # pragma: no cover - mps/accelerator hiccup -> cpu
                cls._PIPELINE = Chronos2Pipeline.from_pretrained(cls.MODEL_ID, device_map="cpu")
        return cls._PIPELINE

    # ----------------------------------------------------------------- covariates
    def _calendar(self, ews: np.ndarray) -> dict[str, np.ndarray]:
        """Deterministic Fourier harmonics of the week-of-year (known into the future)."""
        woy = (ews % 100).astype(float)
        ang = 2.0 * np.pi * woy / self.PERIOD
        out: dict[str, np.ndarray] = {}
        for k in range(1, self.HARMONICS + 1):
            out[f"sin{k}"] = np.sin(k * ang).astype("float32")
            out[f"cos{k}"] = np.cos(k * ang).astype("float32")
        return out

    def _climate_lookup(self, clim_uf: pd.DataFrame, cutoff: int):
        """epiweek -> climate vector, with a per-week-of-year climatology fallback (bridge weeks)."""
        cov_by_ew = {int(r.epiweek): {v: float(getattr(r, v)) for v in _CLIM_VARS}
                     for r in clim_uf.itertuples()}
        hist = clim_uf[clim_uf["epiweek"] <= cutoff]
        climo = {v: hist.assign(_woy=hist["epiweek"] % 100).groupby("_woy")[v].mean()
                 for v in _CLIM_VARS}
        glob = {v: float(hist[v].mean()) if len(hist) else 0.0 for v in _CLIM_VARS}

        def at(ew: int) -> dict[str, float]:
            rec = cov_by_ew.get(int(ew))
            if rec is not None and all(np.isfinite(rec[v]) for v in _CLIM_VARS):
                return rec
            woy = int(ew) % 100
            return {v: float(climo[v].get(woy, glob[v])) if np.isfinite(climo[v].get(woy, np.nan))
                    else glob[v] for v in _CLIM_VARS}

        return at

    def _covariates(self, ews: np.ndarray, clim_at) -> dict[str, np.ndarray]:
        cov: dict[str, np.ndarray] = {}
        if self.USE_CLIMATE and clim_at is not None:
            mat = np.array([[clim_at(int(e))[v] for v in _CLIM_VARS] for e in ews], dtype="float32")
            for j, v in enumerate(_CLIM_VARS):
                cov[v] = mat[:, j]
        if self.USE_CALENDAR:
            cov.update(self._calendar(ews))
        return cov

    # ------------------------------------------------------------------- forecast
    def forecast(self, panel, season, ufs=None):
        ufs = ufs or TARGET_UFS
        pipe = self._pipeline()
        H, idx = _horizon(season.cutoff, season.target_epiweeks())
        horizon_ews = np.array(sorted(idx, key=idx.get))

        clim_by_uf: dict[str, pd.DataFrame] = {}
        if self.USE_CLIMATE:
            clim = climate_features(season, use_forecast=self.USE_FORECAST)
            clim_by_uf = {uf: g.reset_index(drop=True) for uf, g in clim.groupby("uf")}

        inputs, used, degenerate = [], [], []
        for uf in ufs:
            hist = panel.history(uf, season)
            ctx = hist["casos"].to_numpy("float64")
            if ctx.size < self.MIN_CONTEXT or not np.isfinite(ctx).all():
                degenerate.append(uf)
                continue
            hist_ews = hist["epiweek"].to_numpy()
            clim_at = None
            if self.USE_CLIMATE and uf in clim_by_uf:
                clim_at = self._climate_lookup(clim_by_uf[uf], season.cutoff)
            tgt = np.log1p(np.clip(ctx, 0.0, None)).astype("float32") if self.LOG_SPACE else ctx.astype("float32")
            past_cov = self._covariates(hist_ews, clim_at)
            fut_cov = self._covariates(horizon_ews, clim_at)
            item: dict = {"target": tgt}
            if past_cov:
                item["past_covariates"] = past_cov
                item["future_covariates"] = {k: fut_cov[k] for k in past_cov}
            inputs.append(item)
            used.append(uf)

        preds: dict[str, np.ndarray] = {}
        if inputs:
            with torch.no_grad():
                q_list, _ = pipe.predict_quantiles(
                    inputs, prediction_length=H, quantile_levels=_LEVELS,
                    cross_learning=self.CROSS_LEARNING,
                )
            for uf, q in zip(used, q_list):
                arr = np.asarray(q.float().cpu().numpy())   # (n_variates=1, H, 9)
                preds[uf] = arr[0]                            # (H, 9)

        frames = []
        for uf in ufs:
            tgt = panel.target(uf, season)
            rows = np.array([idx[int(e)] for e in tgt["epiweek"].to_numpy()])
            if uf in preds:
                block = preds[uf][rows]                       # (n_targets, 9) in (log1p) space
                q_by_level = self._calibrate(block)
            else:                                             # degenerate context: flat near-zero
                z = np.zeros(len(tgt))
                q_by_level = {ql: z.copy() for ql in QUANTILE_LEVELS}
            f = quantile_frame(tgt["date"], q_by_level)
            f.insert(0, "uf", uf)
            frames.append(f)

        from .base import PREDICTION_COLUMNS, enforce

        out = pd.concat(frames, ignore_index=True)
        out[PREDICTION_COLUMNS] = enforce(out[PREDICTION_COLUMNS].to_numpy(float))
        return out

    def _calibrate(self, block: np.ndarray) -> dict[float, np.ndarray]:
        """Width/tail calibration in log1p space, then back to case space (expm1).

        ``block`` is (H, 9) model quantiles in case space (already expm1'd if not LOG_SPACE;
        in LOG_SPACE the model output is still in log1p-target units, so we work there
        directly). We stretch every level around the median by ``WIDTH_SCALE`` and apply an
        extra ``TAIL_INFLATE`` to the upper 90/95 levels for the heavy outbreak tail.
        """
        if self.LOG_SPACE:
            g = block                                         # already log1p units
        else:
            g = np.log1p(np.clip(block, 0.0, None))
        g50 = g[:, _MED_IX]
        out: dict[float, np.ndarray] = {}
        for j, ql in enumerate(QUANTILE_LEVELS):
            scale = self.WIDTH_SCALE
            if ql >= 0.90:                                    # heavy upper tail (outbreak)
                scale *= self.TAIL_INFLATE
            gnew = g50 + scale * (g[:, j] - g50)
            out[ql] = np.expm1(gnew)
        out[0.50] = np.expm1(g50)
        return out
