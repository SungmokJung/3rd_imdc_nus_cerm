"""Amplitude-adaptive conformal width calibration for the stacked forecast.

Post-hoc, per-quantile **multiplicative width calibration** of the Vincentized stack
output (the median is never moved):

    q_cal(t) = med + f_t * (q(t) - med)          for every non-median level t

Each factor f_t is the exact pinball-loss-optimal multiplier on the stack's quantile
offsets: the pinball loss of ``med + f * (q_t - med)`` is convex piecewise-linear in f,
and its minimiser is a weighted quantile of the realised ratios (see
:func:`_fit_level_factors`). Factors are fit on **leave-one-season-out folds only** (the
stack never sees the held-out season when calibrating it), and the all-4-seasons fit is
used for the live forecast.

The factors are conditioned on a **regime indicator** — the stack's own predicted season
amplitude (the sum of its median over the target weeks) against the state's historical
median observed season total, both computable at the EW25 cutoff — so an
outbreak-looking season keeps a wider upper tail while calm seasons sharpen. Regime
factors are shrunk toward the global factor (``shrink_k`` rows' worth of pull), and a
regime with too few fit rows falls back to the global factor entirely. All knobs live in
:data:`seasonal_forecast.config.CONFORMAL`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import QUANTILE_LEVELS

_LVL_IDX: dict[float, int] = {q: i for i, q in enumerate(QUANTILE_LEVELS)}
_MED_IDX = _LVL_IDX[0.5]

CALM, OUTBREAK = 0, 1   # regime labels


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted quantile (inverse-CDF step, midpoint interpolation); 1.0 when empty."""
    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[ok], w[ok]
    if v.size == 0:
        return 1.0
    order = np.argsort(v)
    v, w = v[order], w[order]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, cw, v))


def _fit_level_factors(Q: np.ndarray, y: np.ndarray, f_min: float, f_max: float,
                       row_w: np.ndarray | None = None) -> np.ndarray:
    """Pinball-optimal multiplicative width factor per quantile level (median fixed at 1).

    For an upper level t the minimiser of sum pinball_t(y - med - f*(q_t - med)) is the
    weighted t-quantile of (y - med)/(q_t - med) with weights (q_t - med); for a lower
    level it is the weighted (1-t)-quantile of (med - y)/(med - q_t) — the same
    convex piecewise-linear problem after folding the sign. ``row_w`` multiplies the
    weights (used to give every fit season equal influence, matching the equal-season
    headline metric, so one outbreak season cannot dominate the fit).
    """
    Q = np.asarray(Q, float)
    y = np.asarray(y, float)
    w_row = np.ones(len(y)) if row_w is None else np.asarray(row_w, float)
    med = Q[:, _MED_IDX]
    f = np.ones(len(QUANTILE_LEVELS))
    for ql in QUANTILE_LEVELS:
        if ql == 0.5:
            continue
        off = Q[:, _LVL_IDX[ql]] - med
        if ql > 0.5:
            pos = off > 0
            f[_LVL_IDX[ql]] = _weighted_quantile((y[pos] - med[pos]) / off[pos], off[pos] * w_row[pos], ql)
        else:
            pos = off < 0
            w = -off[pos]                      # width med - q > 0
            f[_LVL_IDX[ql]] = _weighted_quantile((med[pos] - y[pos]) / w, w * w_row[pos], 1.0 - ql)
    return np.clip(f, f_min, f_max)


def historical_amplitude(panel, season, ufs: list[str]) -> np.ndarray:
    """Median complete-season observed case total per uf, using only rows <= the
    season's leakage cutoff (a season counts once its last target week is observed)."""
    df = panel.df
    obs = df[df["uf"].isin(ufs) & (df["epiweek"] <= season.cutoff) & df["casos"].notna()]
    obs = obs[(obs["season_year"] + 1) * 100 + 40 <= season.cutoff]
    med = obs.groupby(["uf", "season_year"])["casos"].sum().groupby("uf").median()
    ref = med.reindex(ufs)
    if ref.isna().any():                    # a uf with no complete season -> pooled median
        ref = ref.fillna(float(med.median()) if len(med) else 1.0)
    return ref.to_numpy(float)


def regime_labels(amp_pred: np.ndarray, amp_ref: np.ndarray, threshold: float) -> np.ndarray:
    """OUTBREAK where the predicted season total exceeds ``threshold`` x the state's
    historical median season total, else CALM."""
    ref = np.maximum(np.asarray(amp_ref, float), 1.0)
    return (np.asarray(amp_pred, float) > threshold * ref).astype(int)


class WidthCalibrator:
    """Per-level multiplicative width factors: a global set plus per-regime sets shrunk
    toward it. ``fit`` on LOSO rows, ``apply`` to the held-out (or live) forecast.

    Guards (config knobs): factors are clipped to [f_min, f_max], and the two far-upper
    levels (0.95, 0.975) are additionally floored at ``upper_tail_floor`` — the honest
    outbreak tail is never narrowed below the input forecast, only the body sharpens.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.global_f = np.ones(len(QUANTILE_LEVELS))
        self.regime_f: dict[int, np.ndarray] = {}
        self.regime_n: dict[int, int] = {}

    def _guarded(self, f: np.ndarray) -> np.ndarray:
        floor = float(self.cfg.get("upper_tail_floor", 1.0))
        for ql in (0.95, 0.975):
            f[_LVL_IDX[ql]] = max(f[_LVL_IDX[ql]], floor)
        return f

    def fit(self, Q: np.ndarray, y: np.ndarray, regimes: np.ndarray,
            row_w: np.ndarray | None = None) -> "WidthCalibrator":
        regimes = np.asarray(regimes, int)
        f_min, f_max = float(self.cfg["f_min"]), float(self.cfg["f_max"])
        self.global_f = self._guarded(_fit_level_factors(Q, y, f_min, f_max, row_w))
        k = float(self.cfg["shrink_k"])
        for r in np.unique(regimes):
            m = regimes == r
            n = int(m.sum())
            self.regime_n[int(r)] = n
            if n < int(self.cfg["min_regime_rows"]):
                continue                    # too few rows: fall back to the global factor
            w_r = None if row_w is None else np.asarray(row_w, float)[m]
            fr = _fit_level_factors(Q[m], y[m], f_min, f_max, w_r)
            self.regime_f[int(r)] = self._guarded((n * fr + k * self.global_f) / (n + k))
        return self

    def factors_for(self, regimes: np.ndarray) -> np.ndarray:
        """(N, 9) factor matrix: the regime's shrunk factor where fitted, else global."""
        regimes = np.asarray(regimes, int)
        out = np.broadcast_to(self.global_f, (len(regimes), len(QUANTILE_LEVELS))).copy()
        for r, fr in self.regime_f.items():
            out[regimes == r] = fr
        return out

    def apply(self, Q: np.ndarray, regimes: np.ndarray) -> np.ndarray:
        """q_cal = med + f * (q - med) per row's regime (median column untouched)."""
        Q = np.asarray(Q, float)
        med = Q[:, _MED_IDX:_MED_IDX + 1]
        f = self.factors_for(regimes)
        f[:, _MED_IDX] = 1.0
        return med + f * (Q - med)
