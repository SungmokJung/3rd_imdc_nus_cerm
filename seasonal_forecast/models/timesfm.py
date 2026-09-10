"""TimesFM-3 zero-shot foundation-model forecaster (Google, 330M, multivariate).

Google's TimesFM 3.0 (``google/timesfm-3.0-pytorch``, released 2026-08-31; PyPI
``timesfm>=3.0``) is run **zero-shot** on the states' weekly dengue-case histories.
For a season we take the observed series up to the EW25 cutoff as the context and
forecast the whole bridge+season horizon at once (~67 weeks ahead, EW26 of the start
year through EW40 of the next year), then keep only the EW41…EW40 target weeks.

TimesFM-3 is natively
**multivariate** with past-only and past-and-future covariate support, so two modes
are wired (class-attribute knobs):

* ``MULTIVARIATE=True`` — all states stacked as one ``(n_uf, T)`` context, forecast
  jointly in a single forward pass with variate attention, so the model can use
  cross-state co-movement (the 2023-24 outbreak was national). State-specific climate
  cannot be represented in this mode (covariate channels are per *context item*, not
  per variate), but the deterministic calendar harmonics are shared across states and
  are passed as past-future covariate channels.
* ``MULTIVARIATE=False`` (default) — the 26 states as independent univariate contexts
  in one ``predict_batch`` call; with ``USE_CLIMATE=True`` (default) each context
  additionally carries its own leakage-safe **climate** past-future covariates from
  ``climate_features`` (observed ≤ cutoff, bias-corrected forecast / week-of-year
  climatology beyond) plus, optionally, the calendar harmonics.

Measured on the 4 validation seasons (equal-season WIS): joint multivariate mode is
best on the three calm seasons but much worse on the 2023-24 outbreak (3285 vs 2536
univariate — cross-variate attention spreads the national outbreak signal into every
state), while per-state **climate covariates are the big win** (954 vs 1239 without)
and also give the best outbreak tail (1948). Calendar harmonics help a little in
joint mode but hurt once climate covariates are present (redundant phase), so the
default is per-state + climate, calendar off. TimesFM's optional symmetric averaging
(forecast + reversed-context average, 2x compute) is ON: it cut WIS 907 -> 890.
``WIDTH_SCALE=0.85`` (slight sharpening) came from a leakage-safe width/tail sweep:
the model's raw intervals are a touch wide on calm seasons; 0.85 gives near-nominal
coverage (cov50 0.48, cov95 0.95) and the best WIS; the extrapolated upper tail is
already heavy enough that ``TAIL_INFLATE`` > 1 only costs WIS.

TimesFM-3 natively emits nine quantiles on the fixed decile grid ``[0.1, …, 0.9]``
(median at index 4); the challenge needs 0.25/0.75 and the outer 0.025/0.05/0.95/0.975
levels too, so we build the missing levels ourselves in ``log1p``
space: 0.25/0.75 are interpolated between the neighbouring deciles (z-space weights),
and the four outer levels are extrapolated beyond 0.1/0.9 along the LOCAL tail slope
(0.80↔0.90 above, 0.10↔0.20 below), floored by ``MIN_SLOPE_LOG`` and stretched by
``TAIL_INFLATE``, so the 90/95 % intervals are honest rather than clamped. Everything
is then ``WIDTH_SCALE``d around the median, mapped back with ``expm1``, clipped ≥ 0
and nested by ``quantile_frame``.

City tracks (``panel.level == "city"``) get one extra guard: on near-zero, zero-inflated
city contexts TimesFM can emit an explosive exponential fan in log space (raw g90 up to
~28, i.e. ~1e12 cases on a series whose history peaks at ~100 — the 2025-26 Xanxerê
chikungunya run hit WIS 8e9 this way). Every level is therefore capped at
``log1p(CITY_CAP_MULT x historical weekly max)`` (leakage-safe). The state track is
untouched by the cap.

License note: the TimesFM **code** is Apache-2.0, but the **3.0 pretrained weights**
are distributed under Google's ``timesfm-non-commercial-license-v1.0``
(non-commercial, non-production use only) — acceptable for this research challenge,
but the forecasts must not be used commercially. (TimesFM ≤ 2.5 weights remain
Apache-2.0.)

Strictly leakage-safe: the only target input is ``panel.history`` (already cut at
EW25); covariates come from ``climate_features`` (leakage-safe) or are deterministic
calendar functions. If ``timesfm>=3.0``/torch are not installed the module does not
register (recorded in ``models.LOAD_ERRORS``); the ~1.3 GB checkpoint is downloaded
from HuggingFace on first use.
"""

from __future__ import annotations

import importlib.util

if importlib.util.find_spec("timesfm3") is None:  # cheap probe; heavy import stays lazy
    raise ImportError(
        "timesfm>=3.0 not installed — `uv pip install 'timesfm[torch]>=3.0.1'` (or sync the "
        "`foundation` extra); the google/timesfm-3.0-pytorch weights download from HuggingFace "
        "on first use under a NON-COMMERCIAL license"
    )

import numpy as np
import pandas as pd
from epiweeks import Week
from scipy.stats import norm

from ..config import QUANTILE_LEVELS, TARGET_UFS
from ..features.climate import climate_features
from .base import ForecastModel, quantile_frame

_CLIM_VARS = ("temp_med", "precip_med", "rel_humid_med", "temp_max")
# The checkpoint's fixed native quantile grid: nine deciles, median at index 4.
_DEC = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
_IX = {q: i for i, q in enumerate(_DEC)}
_Z = {q: float(norm.ppf(q)) for q in (*QUANTILE_LEVELS, *_DEC)}
_ANCHOR_SPAN = _Z[0.90] - _Z[0.80]  # = |z(0.10) - z(0.20)| ~ 0.44
# z-space interpolation weights for the two challenge levels between native deciles
_W25 = (_Z[0.25] - _Z[0.20]) / (_Z[0.30] - _Z[0.20])
_W75 = (_Z[0.75] - _Z[0.70]) / (_Z[0.80] - _Z[0.70])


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


class TimesFM(ForecastModel):
    """Zero-shot TimesFM-3 forecaster (whole-season, leakage-safe)."""

    name = "timesfm"

    MODEL_ID = "google/timesfm-3.0-pytorch"
    LOG_SPACE = True            # feed log1p(cases) as the context (and expm1 the output)
    MULTIVARIATE = False        # joint (n_uf, T) context; loses to per-state+climate (see module doc)
    USE_CLIMATE = True          # per-state climate covariates (forces the univariate path)
    USE_FORECAST = True         # climate_features(use_forecast=...): forecast vs climatology future
    USE_CALENDAR = False        # Fourier harmonics of week-of-year (redundant once climate is in)
    HARMONICS = 2               # number of annual Fourier harmonics
    PERIOD = 365.25 / 7.0       # weeks per year
    WIDTH_SCALE = 0.85          # global log-space stretch of every interval around the median
    TAIL_INFLATE = 1.0          # extra stretch of the extrapolated outer 90/95 tails (1.0 = off)
    MIN_SLOPE_LOG = 0.12        # floor on the local log-space tail slope (per unit z)
    # City-track guard (panel.level == "city" only; state track untouched). On near-zero,
    # zero-inflated city contexts TimesFM occasionally emits an explosive exponential fan
    # in log space (g90 ~ 28, i.e. ~1e12 cases, on a series whose max is ~100) and the
    # local-slope tail extrapolation amplifies it further. Cap every level at
    # log1p(CITY_CAP_MULT x historical weekly max) — leakage-safe (history <= EW25).
    CITY_CAP_MULT = 10.0        # ceiling = this x the series' observed weekly max
    MIN_CONTEXT = 8             # below this many observed weeks, flat near-zero fallback
    SYMMETRIC_AVERAGING = True  # timesfm's forecast/reversed-context averaging (2x compute, helps)
    BATCH_SIZE = 8              # per_core_batch_size for inference
    _DEVICE: str | None = None  # None -> "cpu" (timesfm3 only honours cuda/cpu)

    _MODEL = None  # process-wide cache (load once)

    def __init__(self, **overrides):
        for k, v in overrides.items():
            key = k.upper() if hasattr(type(self), k.upper()) else k
            setattr(self, key, v)

    @classmethod
    def _pipeline(cls):
        if cls._MODEL is None:
            from timesfm3 import ModelConfig, TimesFM3Evaluator

            cls._MODEL = TimesFM3Evaluator(
                ModelConfig(
                    checkpoint_path=cls.MODEL_ID,
                    per_core_batch_size=cls.BATCH_SIZE,
                    device=cls._DEVICE or "cpu",
                )
            )
        return cls._MODEL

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
        model = self._pipeline()
        H, idx = _horizon(season.cutoff, season.target_epiweeks())
        horizon_ews = np.array(sorted(idx, key=idx.get))

        ctxs: list[tuple[str, np.ndarray, np.ndarray]] = []  # (uf, target, hist epiweeks)
        caps: dict[str, float] = {}                          # uf -> log-space ceiling (city only)
        city_caps = getattr(panel, "level", "state") == "city" and self.CITY_CAP_MULT
        for uf in ufs:
            hist = panel.history(uf, season)
            ctx = hist["casos"].to_numpy("float64")
            if ctx.size < self.MIN_CONTEXT or not np.isfinite(ctx).all():
                continue
            tgt = np.log1p(np.clip(ctx, 0.0, None)).astype("float32") if self.LOG_SPACE else ctx.astype("float32")
            ctxs.append((uf, tgt, hist["epiweek"].to_numpy()))
            if city_caps:
                caps[uf] = float(np.log1p(self.CITY_CAP_MULT * max(ctx.max(), 1.0)))

        preds: dict[str, np.ndarray] = {}
        if ctxs:
            multivariate = (self.MULTIVARIATE and not self.USE_CLIMATE
                            and len({len(t) for _, t, _ in ctxs}) == 1)
            if multivariate:
                preds = self._forecast_joint(model, ctxs, horizon_ews, H)
            else:
                preds = self._forecast_per_state(model, panel, season, ctxs, horizon_ews, H)

        frames = []
        for uf in ufs:
            tgt = panel.target(uf, season)
            rows = np.array([idx[int(e)] for e in tgt["epiweek"].to_numpy()])
            if uf in preds:
                block = preds[uf][rows]                       # (n_targets, 9) in (log1p) space
                q_by_level = self._calibrate(block, cap=caps.get(uf))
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

    def _forecast_joint(self, model, ctxs, horizon_ews: np.ndarray, H: int):
        """One multivariate call: states as variates (+ shared calendar covariates)."""
        matrix = np.stack([t for _, t, _ in ctxs])            # (n_uf, T), equal lengths
        pfc = None
        if self.USE_CALENDAR:                                 # shared across states -> valid channels
            past = self._calendar(ctxs[0][2])
            fut = self._calendar(horizon_ews)
            pfc = [np.stack([np.concatenate([past[k], fut[k]]) for k in past])]  # (C, T+H)
        out = list(model.predict_batch(
            [matrix], horizon=H, past_future_covariates=pfc,
            ts_ids=["states"], return_quantiles=True,
            use_symmetric_averaging=self.SYMMETRIC_AVERAGING, make_positive=True,
        ))[0]
        arr = np.asarray(out.quantiles)                       # (n_uf, H, 9)
        return {uf: arr[i] for i, (uf, _, _) in enumerate(ctxs)}

    def _forecast_per_state(self, model, panel, season, ctxs, horizon_ews: np.ndarray, H: int):
        """Batched univariate contexts, optionally with per-state climate covariates."""
        clim_by_uf: dict[str, pd.DataFrame] = {}
        if self.USE_CLIMATE:
            clim = climate_features(season, use_forecast=self.USE_FORECAST)
            clim_by_uf = {uf: g.reset_index(drop=True) for uf, g in clim.groupby("uf")}

        contexts, covs = [], []
        for uf, tgt, hist_ews in ctxs:
            clim_at = None
            if self.USE_CLIMATE and uf in clim_by_uf:
                clim_at = self._climate_lookup(clim_by_uf[uf], season.cutoff)
            past_cov = self._covariates(hist_ews, clim_at)
            fut_cov = self._covariates(horizon_ews, clim_at)
            contexts.append(tgt)
            if past_cov:                                      # (C, T+H) past-and-future channels
                covs.append(np.stack([np.concatenate([past_cov[k], fut_cov[k]]) for k in past_cov]))
            else:
                covs.append(None)

        outs = list(model.predict_batch(
            contexts, horizon=H,
            past_future_covariates=covs if any(c is not None for c in covs) else None,
            ts_ids=[uf for uf, _, _ in ctxs], return_quantiles=True,
            use_symmetric_averaging=self.SYMMETRIC_AVERAGING, make_positive=True,
        ))
        preds = {}
        for (uf, _, _), out in zip(ctxs, outs, strict=True):
            arr = np.asarray(out.quantiles)                   # (H, 9) for a 1D context
            preds[uf] = arr[0] if arr.ndim == 3 else arr
        return preds

    def _calibrate(self, block: np.ndarray, cap: float | None = None) -> dict[float, np.ndarray]:
        """Map the native deciles to the 9 challenge quantiles, then back to case space.

        ``block`` is (H, 9) model quantiles (log1p units when LOG_SPACE). 0.10/0.50/0.90
        come straight from the model; 0.25/0.75 are interpolated between the neighbouring
        deciles in z-space; the four outer levels are extrapolated beyond 0.1/0.9 along the
        LOCAL log-space tail slope (0.80↔0.90 above, 0.10↔0.20 below), floored and
        ``TAIL_INFLATE``d, then every level is stretched
        around the median by ``WIDTH_SCALE`` and ``expm1``'d back to cases. ``cap`` (city
        track only) is a log1p-space ceiling applied to the raw deciles and to every final
        level, containing the explosive fans the model emits on near-zero contexts.
        """
        g = block if self.LOG_SPACE else np.log1p(np.clip(block, 0.0, None))
        if cap is not None:
            g = np.minimum(g, cap)
        g10, g20, g30 = g[:, _IX[0.1]], g[:, _IX[0.2]], g[:, _IX[0.3]]
        g70, g80, g90 = g[:, _IX[0.7]], g[:, _IX[0.8]], g[:, _IX[0.9]]
        g50 = g[:, _IX[0.5]]
        slope_up = np.maximum((g90 - g80) / _ANCHOR_SPAN, self.MIN_SLOPE_LOG)
        slope_lo = np.maximum((g20 - g10) / _ANCHOR_SPAN, self.MIN_SLOPE_LOG)
        k = self.TAIL_INFLATE

        out: dict[float, np.ndarray] = {
            0.10: g10,
            0.25: g20 + _W25 * (g30 - g20),
            0.50: g50,
            0.75: g70 + _W75 * (g80 - g70),
            0.90: g90,
            0.95: g90 + k * slope_up * (_Z[0.95] - _Z[0.90]),
            0.975: g90 + k * slope_up * (_Z[0.975] - _Z[0.90]),
            0.05: g10 + k * slope_lo * (_Z[0.05] - _Z[0.10]),
            0.025: g10 + k * slope_lo * (_Z[0.025] - _Z[0.10]),
        }
        for q in QUANTILE_LEVELS:
            out[q] = np.expm1(g50 + self.WIDTH_SCALE * (out[q] - g50))
        out[0.50] = np.expm1(g50)
        if cap is not None:
            ceiling = np.expm1(cap)
            for q in QUANTILE_LEVELS:
                out[q] = np.minimum(out[q], ceiling)
        return out
