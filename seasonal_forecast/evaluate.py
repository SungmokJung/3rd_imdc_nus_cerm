"""Backtest a model over the four validation seasons (WIS + constraint checks)."""

from __future__ import annotations

import pandas as pd

from .config import PRED_DIR
from .splits import VALIDATION
from .wis import score, summarise, validate_constraints


def run_model(model, panel, seasons=None, ufs=None, save: bool = True, verbose: bool = True):
    """Forecast each season, check constraints, score vs observed. Returns (per_week, by_season, overall)."""
    seasons = seasons or VALIDATION
    ufs = ufs or sorted(panel.df["uf"].unique())   # the panel's own units (any disease/level)
    tag = f"{getattr(panel, 'disease', 'dengue')}_{getattr(panel, 'level', 'state')}"
    scored, problems = [], {}
    for s in seasons:
        preds = model.forecast(panel, s, ufs)
        viol = validate_constraints(preds)
        if viol:
            problems[s.name] = viol
        acts = pd.concat([panel.actuals(uf, s) for uf in ufs], ignore_index=True)
        sc = score(preds, acts)
        if not sc.empty:
            sc["season"] = s.name
            scored.append(sc)
    per_week = pd.concat(scored, ignore_index=True) if scored else pd.DataFrame()
    by_season = summarise(per_week, ["season"]) if not per_week.empty else pd.DataFrame()
    if per_week.empty:
        return per_week, by_season, pd.DataFrame()
    # Headline WIS = the challenge's "WIS across the four tests" = EQUAL average of the
    # per-season mean WIS (NOT pooled over all weeks, which over-weights full seasons vs
    # the still-open 2025/26 season). Keep the pooled mean for reference.
    pooled = summarise(per_week)
    overall = pooled.copy()
    overall["wis_pooled"] = float(pooled["wis"].iloc[0])
    overall["wis"] = float(by_season["wis"].mean())
    if save:
        per_week.to_csv(PRED_DIR / f"{model.name}__{tag}__scored.csv", index=False)
    if verbose:
        print(f"[{model.name}] WIS = {overall['wis'].iloc[0]:.1f} (equal-season; pooled {overall['wis_pooled'].iloc[0]:.1f})"
              + (f"  | CONSTRAINT ISSUES: {problems}" if problems else "  | constraints OK"))
        for _, r in by_season.iterrows():
            print(f"    {r['season']}: WIS {r['wis']:.0f}  cov50 {r['cov50']:.2f}  cov80 {r['cov80']:.2f}"
                  f"  cov90 {r['cov90']:.2f}  cov95 {r['cov95']:.2f}")
    return per_week, by_season, overall


def save_predictions(model, panel, season, ufs=None):
    """Write a model's predictions for one season to the prediction cache (for stacking)."""
    ufs = ufs or TARGET_UFS
    preds = model.forecast(panel, season, ufs)
    path = PRED_DIR / f"{model.name}__{season.name}.csv"
    preds.to_csv(path, index=False)
    return path
