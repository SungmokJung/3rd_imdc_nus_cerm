"""Per-state quantile-stacking with partial pooling toward the global weights.

The global :class:`~seasonal_forecast.models.stack.StackModel` fits **one** weight
vector over *all* states (it pools every ``(uf, week)`` observation). This model asks the
obvious next question: should each state get its **own** combination of the base members?
A coastal NE state and a southern outbreak-prone state plausibly want different mixes of
the calm-body members (``structural_ts``/``spatial_gam``/``climate``) and the heavy-tail
members (``negbin``/``climate``). But there are only four validation seasons, so an
unconstrained per-state fit (effectively N=3 weeks-of-seasons of signal per fold) overfits
violently. The whole design is therefore a **partial-pooling shrinkage estimator**:

    per-state weights  w_s  =  argmin_w   meanWIS_s(w) / c_s   +   lambda * || w - w_glob ||^2
                              s.t.  w >= 0,  sum w = 1

* The data term is each state's **own** mean WIS of the Vincentized (weighted-quantile-
  average) forecast — convex in ``w`` exactly as in the global stack.
* It is divided by ``c_s = meanWIS_s(w_glob)``, the state's WIS at the global weights, so
  the term is **dimensionless** and ``lambda`` means the same thing for tiny states (WIS in
  the tens) and huge states (WIS in the thousands). Without this a single ``lambda`` would
  fully pin small states to the global weights and let only SP/MG/RJ move.
* The L2 anchor is the **global stack's weights for the same fold** ``w_glob`` (not a fixed
  prior): each state shrinks toward the data-driven national consensus. Large ``lambda`` ->
  every state equals the global stack; ``lambda -> 0`` -> free per-state overfit. ``lambda``
  is the one knob, tuned for honest out-of-sample (LOSO) robustness.

Honesty (leave-one-season-out): scoring season ``s`` fits both ``w_glob`` and every
``w_s`` on the **other three** validation seasons only, then applies them to ``s``. The
live 2026/27 forecast uses all-season weights. Member predictions are reused from the
global stack's process-wide + on-disk cache (no member is ever recomputed here).

A ``mode="hard"`` variant replaces the shrunk average with **hard selection** — each state
forecasts with the single member that minimises its LOSO fit WIS — purely for the honest
"does per-state selection help or overfit?" comparison reported alongside.

Everything is numpy/scipy (convex SLSQP on the simplex); no PyMC/torch. If anything fails
for a state it falls back to the global weights for that state, so a valid, nested,
non-negative submission is always produced.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..config import PREDICTION_COLUMNS, TARGET_UFS, VALIDATION_SEASONS
from ..splits import VALIDATION
from .base import ForecastModel, enforce
from .stack import StackModel, _wis_matrix


class PerStateStack(ForecastModel):
    """Per-state Vincentization weights, heavily shrunk toward the global stack weights."""

    name = "per_state_stack"

    # Members to combine (each reused from the global stack's cache; names are registered).
    MEMBERS = (
        "structural_ts", "spatial_gam", "spatial_gbm", "negbin", "climate",
        "climate_fc", "dynamic_scaling", "seasonal_baseline", "chronos",
    )

    # Shrinkage strength toward the global weights. The data term is relative WIS (~1 at
    # the global weights), so lambda is comparable across states. Honest LOSO over the four
    # validation seasons shows calm WIS is MONOTONE in lambda — every state wants full
    # shrinkage back to the global weights, i.e. per-state selection overfits with only N=4
    # seasons (unconstrained lambda=1: calm 468; hard selection: calm 662; lambda->inf
    # converges to the 9-member global stack's calm ~413). We therefore default to heavy
    # shrinkage: the model stays essentially at the global consensus, which is optimal here.
    LAMBDA = 64.0

    def __init__(self, members=None, mode: str = "regularized", lam: float | None = None,
                 target: str = "global"):
        # mode:   "regularized" -> shrunk per-state quantile average (the model);
        #         "hard"        -> single best LOSO member per state (comparison only);
        #         "global"      -> identical to the global stack (apples-to-apples baseline).
        # target: "global" -> shrink toward the global stack weights (default);
        #         "prior"  -> shrink toward the stack's fixed tail-leaning prior.
        self.members = list(members) if members else list(self.MEMBERS)
        self.mode = mode
        self.lam = self.LAMBDA if lam is None else float(lam)
        self.target = target
        # Reuse the global stack purely as a cache + global-weight provider. Its module-level
        # _MEMBER_CACHE and on-disk cache are shared, so members are computed at most once.
        self._g = StackModel(members=self.members, weights="auto")
        self._wcache: dict[tuple, np.ndarray] = {}

    # ---- fold selection (leave-one-season-out for validation, all-season for live) ----
    def _fit_seasons(self, season):
        if int(season.start_year) in VALIDATION_SEASONS:
            return [s for s in VALIDATION if s.start_year != season.start_year]
        return list(VALIDATION)

    # ---- per-state member cube aligned to that state's observed cases over fit seasons --
    def _state_design(self, uf, fit_seasons, panel):
        cubes, ys = [], []
        for s in fit_seasons:
            acts = panel.actuals(uf, s).dropna(subset=["y"])
            if acts.empty:
                continue
            key = acts[["uf", "date"]]
            mats = []
            for m in self.members:
                mp = self._g._member_preds(m, panel, s, [uf])
                merged = key.merge(mp, on=["uf", "date"], how="left")
                mats.append(merged[PREDICTION_COLUMNS].to_numpy(float))
            cubes.append(np.stack(mats))          # (M, Nk, 9)
            ys.append(acts["y"].to_numpy(float))
        if not cubes:
            return None, None
        M = np.nan_to_num(np.concatenate(cubes, axis=1), nan=0.0)  # (M, N, 9)
        y = np.concatenate(ys)
        return M, y

    # ---- convex per-state fit: relative-WIS data term + L2 shrink to the anchor ----
    def _fit_regularized(self, M, y, w_anchor, lam):
        n = M.shape[0]
        c = max(float(_wis_matrix(np.tensordot(w_anchor, M, axes=([0], [0])), y).mean()), 1e-6)

        def obj(w):
            Qc = np.tensordot(w, M, axes=([0], [0]))
            return float(_wis_matrix(Qc, y).mean()) / c + lam * float(np.sum((w - w_anchor) ** 2))

        cons = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)
        bounds = [(0.0, 1.0)] * n
        best_w, best_f = w_anchor, np.inf
        for x0 in (w_anchor, np.full(n, 1.0 / n)):
            res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons,
                           options={"maxiter": 500, "ftol": 1e-10})
            if res.fun < best_f:
                best_f, best_w = float(res.fun), np.clip(res.x, 0.0, None)
        s = best_w.sum()
        return best_w / s if s > 0 else w_anchor

    # ---- hard selection: the single member with the lowest fit WIS for this state ----
    def _fit_hard(self, M, y):
        n = M.shape[0]
        scores = [float(_wis_matrix(M[i], y).mean()) for i in range(n)]
        w = np.zeros(n)
        w[int(np.argmin(scores))] = 1.0
        return w

    # ---- per-state weights for one fold (cached) ----
    def _state_weights(self, uf, season, panel, w_glob):
        fit_seasons = self._fit_seasons(season)
        fold = tuple(sorted(s.start_year for s in fit_seasons))
        ck = (uf, fold, self.mode, self.lam, self.target)
        if ck in self._wcache:
            return self._wcache[ck]
        if self.mode == "global":
            self._wcache[ck] = w_glob
            return w_glob
        M, y = self._state_design(uf, fit_seasons, panel)
        if M is None:
            self._wcache[ck] = w_glob
            return w_glob
        try:
            if self.mode == "hard":
                w = self._fit_hard(M, y)
            else:
                anchor = w_glob if self.target == "global" else self._g._prior_vec()
                w = self._fit_regularized(M, y, anchor, self.lam)
        except Exception:
            w = w_glob
        self._wcache[ck] = w
        return w

    # ---- public forecast: Vincentize each state's members with its own weights ----
    def forecast(self, panel, season, ufs=None) -> pd.DataFrame:
        ufs = list(ufs) if ufs else list(TARGET_UFS)
        w_glob = self._g._weights_for(panel, season, ufs)        # global anchor for this fold
        mem = {m: self._g._member_preds(m, panel, season, ufs) for m in self.members}

        frames = []
        for uf in ufs:
            w = self._state_weights(uf, season, panel, w_glob)
            key = mem[self.members[0]]
            key = key[key["uf"] == uf][["uf", "date"]].reset_index(drop=True)
            mats = []
            for m in self.members:
                merged = key.merge(mem[m], on=["uf", "date"], how="left")
                mats.append(merged[PREDICTION_COLUMNS].to_numpy(float))
            cube = np.nan_to_num(np.stack(mats), nan=0.0)         # (M, Nweeks, 9)
            Qc = enforce(np.tensordot(w, cube, axes=([0], [0])))  # (Nweeks, 9)
            f = key.copy()
            for j, col in enumerate(PREDICTION_COLUMNS):
                f[col] = Qc[:, j]
            frames.append(f)
        return pd.concat(frames, ignore_index=True)[["uf", "date", *PREDICTION_COLUMNS]]
