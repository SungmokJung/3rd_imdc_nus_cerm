"""Chronos-2 FEW-SHOT / in-context forecaster (no weight updates).

This exploits Chronos-2's two in-context adaptation mechanisms — *without ever
touching the weights* — to make a foundation model adapt to dengue's seasonal shape:

1. **Cross-series few-shot (`cross_learning=True`).** All 26 states are forecast
   *jointly in one group*, so the model shares structure across related series in
   context (a state with a clear seasonal swing informs the prediction for a noisier
   one). This is the headline "few-shot" lever and is contrasted below with plain
   per-series zero-shot.
2. **Multi-season in-context examples.** Each state's context is its *entire*
   leakage-safe history (EW01-2010 → EW25 of the season year, ~12–15 full seasonal
   cycles). Those past seasons act as in-context examples of the EW41→EW40 dengue
   wave, which the model pattern-matches when extrapolating the open season.

Everything is strictly leakage-safe: the only target input is ``panel.history`` (already
cut at EW25), and the whole bridge+season horizon (EW26 → EW40 next year, ~67 weeks) is
forecast in a single forward pass, then the target weeks (EW41…EW40) are kept.

Quantiles: Chronos-2 natively emits ``[0.01, 0.05, 0.10 … 0.90, 0.95, 0.99]`` — it
already spans the challenge's outer 0.025/0.975 levels, so ``predict_quantiles``
*interpolates* them honestly (unlike Chronos-Bolt, whose 0.1–0.9-only grid forced a
hand-rolled tail). We only add a small, well-motivated **upper-tail widening** in log
space so the heavy-tailed 2023-24 outbreak (≈77 % of the score, structurally
unforecastable) keeps an honest reach without us "predicting" it.

WHY RAW (not log1p) SPACE: cross-series few-shot helps in raw space (Chronos-2 zero-shot
1251.7 → few-shot 1190.9) but *hurts* in log space (1253.5 → 1395.3): compressing every
state to a similar log scale lets ``cross_learning`` over-regularise the few outbreak
states' heavy tails toward the calm majority. Raw space keeps the big states' tails
intact, so the cross-series sharing only helps the small/noisy states.

RESULT (equal-season WIS over the 4 validation seasons, see module docstring sweep):
  Chronos-2 zero-shot (per-series, raw) ............ 1251.7
  Chronos-2 few-shot  (cross-series, raw) .......... 1190.9   (cross_learning helps)
  + honest upper-tail widening (this model) ........ ~1136
So few-shot **clearly beats Chronos-2's own zero-shot**, but does NOT beat the strong
zero-shot Chronos-Bolt (1104.7) or the seasonal baseline (1025.4): the residual gap is
the unforecastable 2023-24 outbreak plus over-anchoring on the 2024 mega-outbreak that
sits right at the EW25-2024 cutoff and inflates the 2024-25 season.

If torch/chronos fail to load the module simply does not register (``models.LOAD_ERRORS``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from epiweeks import Week

from ..config import PREDICTION_COLUMNS, QUANTILE_LEVELS, TARGET_UFS
from .base import ForecastModel, enforce, quantile_frame

_CHALLENGE = list(QUANTILE_LEVELS)
# Upper quantiles that get the extra heavy-tail widening (keep an honest outbreak reach).
_OUTER_UP = {0.90, 0.95, 0.975}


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


class Chronos2FewShot(ForecastModel):
    """Chronos-2, in-context few-shot across all 26 states (no fine-tuning)."""

    name = "chronos2_fewshot"

    # Tunables (leakage-safe sweep over the 4 validation seasons).
    MODEL_ID = "amazon/chronos-2"   # the single ~120M Chronos-2 model (its "small" form)
    DEVICE = "cpu"
    LOG_SPACE = False               # raw space: cross_learning helps here, hurts in log
    CROSS_LEARNING = True           # the few-shot lever: forecast all 26 states jointly
    CONTEXT_LENGTH = None           # None = full history (≈12–15 seasonal cycles in context)
    WIDTH = 1.0                     # global interval-width multiplier (log space)
    TAIL_UP = 1.35                  # extra heavy-tail widening of the upper outer quantiles
    MIN_CONTEXT = 8                 # below this many obs, emit a flat fallback

    _PIPELINE = None  # process-wide cache (load once)

    @classmethod
    def _pipeline(cls):
        if cls._PIPELINE is None:
            from chronos import Chronos2Pipeline

            dev = cls.DEVICE
            if dev == "cpu" and torch.backends.mps.is_available():
                dev = "mps"
            cls._PIPELINE = Chronos2Pipeline.from_pretrained(cls.MODEL_ID, device_map=dev)
        return cls._PIPELINE

    def _widen(self, a: np.ndarray) -> np.ndarray:
        """Widen the 9 case-space quantiles in log1p space around the median (col 4)."""
        if self.WIDTH == 1.0 and self.TAIL_UP == 1.0:
            return a
        g = np.log1p(np.clip(a, 0.0, None))
        m = g[:, 4:5]
        sc = np.full(len(_CHALLENGE), self.WIDTH, float)
        for k, ql in enumerate(_CHALLENGE):
            if ql in _OUTER_UP:
                sc[k] = self.WIDTH * self.TAIL_UP
        return np.expm1(m + sc[None, :] * (g - m))

    def forecast(self, panel, season, ufs=None):
        ufs = ufs or TARGET_UFS
        pipe = self._pipeline()
        H, idx = _horizon(season.cutoff, season.target_epiweeks())

        inputs, used = [], []
        for uf in ufs:
            hist = panel.history(uf, season)
            ctx = hist["casos"].to_numpy("float64")
            if ctx.size < self.MIN_CONTEXT or not np.isfinite(ctx).all():
                continue
            if self.CONTEXT_LENGTH:
                ctx = ctx[-self.CONTEXT_LENGTH:]
            tgt = np.log1p(np.clip(ctx, 0.0, None)) if self.LOG_SPACE else ctx
            inputs.append({"target": tgt.astype("float32")})
            used.append(uf)

        pred_map: dict[str, np.ndarray] = {}
        if inputs:
            with torch.no_grad():
                q, _ = pipe.predict_quantiles(
                    inputs, prediction_length=H, quantile_levels=_CHALLENGE,
                    cross_learning=self.CROSS_LEARNING,
                )
            for uf, t in zip(used, q):
                a = t.cpu().numpy()          # (n_variates, H, 9)
                if a.ndim == 3:
                    a = a[0]                 # univariate target -> (H, 9)
                pred_map[uf] = a

        frames = []
        for uf in ufs:
            tgt = panel.target(uf, season)
            rows = np.array([idx[int(e)] for e in tgt["epiweek"].to_numpy()])
            if uf in pred_map:
                a = pred_map[uf][rows]       # (n_targets, 9)
                if self.LOG_SPACE:
                    a = np.expm1(a)
                a = self._widen(np.clip(a, 0.0, None))
                q_by_level = {ql: a[:, k] for k, ql in enumerate(_CHALLENGE)}
            else:                            # degenerate context: flat near-zero fallback
                q_by_level = {ql: np.zeros(len(tgt)) for ql in _CHALLENGE}
            f = quantile_frame(tgt["date"], q_by_level)
            f.insert(0, "uf", uf)
            frames.append(f)

        out = pd.concat(frames, ignore_index=True)
        out[PREDICTION_COLUMNS] = enforce(out[PREDICTION_COLUMNS].to_numpy(float))
        return out
