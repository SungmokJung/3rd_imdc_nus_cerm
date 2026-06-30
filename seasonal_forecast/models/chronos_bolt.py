"""Chronos-Bolt zero-shot foundation-model forecaster.

A time-series foundation model (Amazon Chronos-Bolt) is run **zero-shot** on each
state's weekly dengue-case history. For a season we take the observed series up to the
EW25 cutoff as the context and forecast the whole bridge+season horizon at once
(~16–67 weeks ahead, EW26 of the start year through EW40 of the next year), then keep
only the target weeks (EW41…EW40).

Chronos-Bolt natively emits quantiles only on the grid ``[0.1, 0.2, …, 0.9]``; the
challenge needs the outer ``0.025/0.05/0.95/0.975`` levels too. ``predict_quantiles``
merely clamps anything outside ``[0.1, 0.9]`` to the 0.1/0.9 values, which makes the
90 %/95 % intervals dishonestly narrow. So we reconstruct the tails ourselves: take the
model's inner quantiles, move to ``log1p`` space, estimate an asymmetric (upper vs
lower) log-space slope from the (0.5↔0.9) and (0.1↔0.5) anchors, and extrapolate the
four outer quantiles along a log-normal tail. Everything is clipped to ≥ 0 and nested.

Strictly leakage-safe: the only input is ``panel.history`` (already cut at EW25); the
horizon is anchored on the fixed season cutoff. If torch/chronos fail to load the
module simply does not register (recorded in ``models.LOAD_ERRORS``).
"""

from __future__ import annotations

import numpy as np
import torch
from epiweeks import Week
from scipy.stats import norm

from ..config import QUANTILE_LEVELS, TARGET_UFS
from .base import ForecastModel, quantile_frame

# Levels requested from the model (all inside its native [0.1, 0.9] range). The
# 0.20/0.80 anchors are used only to estimate the LOCAL log-space tail slope so the
# four outer challenge quantiles can be extrapolated a short distance beyond 0.1/0.9.
_REQ = [0.10, 0.20, 0.25, 0.50, 0.75, 0.80, 0.90]
_IX = {q: i for i, q in enumerate(_REQ)}
_Z = {q: float(norm.ppf(q)) for q in (*QUANTILE_LEVELS, 0.20, 0.80)}
_ANCHOR_SPAN = _Z[0.90] - _Z[0.80]  # = |z(0.10) - z(0.20)| ~ 0.44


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


class ChronosBolt(ForecastModel):
    """Zero-shot Chronos-Bolt forecaster (whole-season, leakage-safe)."""

    name = "chronos"

    # Tunables (chosen by a leakage-safe grid sweep over the 4 validation seasons).
    # LOG_SPACE: feed log1p(cases) as the context and expm1 the output — dengue counts
    # are heavily right-skewed and span orders of magnitude across weeks, and forecasting
    # in log space lets the foundation model track the seasonal swing far better (it cut
    # the mean WIS from ~1600 to ~1110). WIDTH_SCALE stretches all intervals around the
    # median in log space (slight <1 sharpening); TAIL_INFLATE widens only the
    # extrapolated outer 95/95 tails.
    MODEL_ID = "amazon/chronos-bolt-small"
    LOG_SPACE = True
    WIDTH_SCALE = 0.85
    TAIL_INFLATE = 1.50
    MIN_SLOPE_LOG = 0.12  # floor on the local log-space tail slope (per unit z)

    _PIPELINE = None  # process-wide cache (load once)

    @classmethod
    def _pipeline(cls):
        if cls._PIPELINE is None:
            from chronos import BaseChronosPipeline

            cls._PIPELINE = BaseChronosPipeline.from_pretrained(
                cls.MODEL_ID, device_map="cpu"
            )
        return cls._PIPELINE

    def _quantiles_from_inner(self, inner: np.ndarray) -> dict[float, np.ndarray]:
        """Build all 9 challenge quantiles from a (H, len(_REQ)) block of model quantiles.

        Inner challenge levels come straight from the model; the four outer levels are
        extrapolated a short distance beyond 0.1/0.9 using the LOCAL log-space slope at
        each tail (0.80↔0.90 above, 0.10↔0.20 below). Anchoring on the local slope keeps
        the extension proportional to the model's own tail, so it never explodes.
        """
        g = np.log1p(np.clip(inner, 0.0, None))  # (H, 7) in log1p space
        g10, g20, g80, g90 = g[:, _IX[0.10]], g[:, _IX[0.20]], g[:, _IX[0.80]], g[:, _IX[0.90]]
        g50 = g[:, _IX[0.50]]
        # local tail slopes (per unit z), floored so degenerate quantiles still widen
        slope_up = np.maximum((g90 - g80) / _ANCHOR_SPAN, self.MIN_SLOPE_LOG)
        slope_lo = np.maximum((g20 - g10) / _ANCHOR_SPAN, self.MIN_SLOPE_LOG)
        k = self.TAIL_INFLATE

        out: dict[float, np.ndarray] = {q: g[:, _IX[q]] for q in (0.10, 0.25, 0.50, 0.75, 0.90)}
        out[0.95] = g90 + k * slope_up * (_Z[0.95] - _Z[0.90])
        out[0.975] = g90 + k * slope_up * (_Z[0.975] - _Z[0.90])
        out[0.05] = g10 + k * slope_lo * (_Z[0.05] - _Z[0.10])
        out[0.025] = g10 + k * slope_lo * (_Z[0.025] - _Z[0.10])

        # optional global width calibration: stretch every level around the median
        for q in QUANTILE_LEVELS:
            out[q] = np.expm1(g50 + self.WIDTH_SCALE * (out[q] - g50))
        out[0.50] = np.expm1(g50)
        return out

    def forecast(self, panel, season, ufs=None):
        ufs = ufs or TARGET_UFS
        pipe = self._pipeline()
        H, idx = _horizon(season.cutoff, season.target_epiweeks())

        contexts, used = [], []
        for uf in ufs:
            hist = panel.history(uf, season)
            ctx = hist["casos"].to_numpy("float32")
            if ctx.size >= 8 and np.isfinite(ctx).all():
                if self.LOG_SPACE:
                    ctx = np.log1p(np.clip(ctx, 0.0, None)).astype("float32")
                contexts.append(torch.tensor(ctx))
                used.append(uf)

        preds: dict[str, np.ndarray] = {}
        if contexts:
            with torch.no_grad():
                q, _ = pipe.predict_quantiles(
                    contexts, prediction_length=H, quantile_levels=_REQ
                )
            arr = q.cpu().numpy()
            if self.LOG_SPACE:  # back to case space (monotone, so quantiles stay ordered)
                arr = np.expm1(arr)
            preds = {uf: arr[i] for i, uf in enumerate(used)}  # (H, 7) each

        frames = []
        for uf in ufs:
            tgt = panel.target(uf, season)
            rows = np.array([idx[int(e)] for e in tgt["epiweek"].to_numpy()])
            if uf in preds:
                inner = preds[uf][rows]  # (n_targets, 5)
            else:  # degenerate context: flat near-zero fallback
                inner = np.zeros((len(tgt), len(_REQ)), float)
            q_by_level = self._quantiles_from_inner(inner)
            f = quantile_frame(tgt["date"], q_by_level)
            f.insert(0, "uf", uf)
            frames.append(f)

        import pandas as pd

        from .base import PREDICTION_COLUMNS, enforce

        out = pd.concat(frames, ignore_index=True)
        out[PREDICTION_COLUMNS] = enforce(out[PREDICTION_COLUMNS].to_numpy(float))
        return out
