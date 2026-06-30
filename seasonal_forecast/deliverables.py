"""Produce competition deliverables for any challenge (disease × level).

Writes to ``deliverables/<disease>_<level>/``: submission CSVs (4 validation tests +
2026/27 forecast, all target units, columns uf,date,lower_95…pred…upper_95) and a
validation fan-chart grid per season + the forecast. The forecaster is a WIS-optimal
stack of the members that are valid for that challenge (spatial models need state
adjacency, so cities use a per-unit member set).

    uv run python -m seasonal_forecast.deliverables                       # dengue state (full stack)
    uv run python -m seasonal_forecast.deliverables --disease chikungunya --level state
    uv run python -m seasonal_forecast.deliverables --disease dengue --level city
"""

from __future__ import annotations

import argparse
import math
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from .config import INTERVALS, PREDICTION_COLUMNS, QUANTILE_TO_COLUMN, ROOT, target_units
from .data import Panel
from .models import get_model
from .splits import FORECAST, VALIDATION
from .wis import validate_constraints

# Per-challenge stack config {members, lam}. The optional challenges were tuned (honest LOSO,
# lam sweep + member ablation, N=4-overfit gains rejected, coverage targeted ~0.95):
#   chik-state 77.6->65.7 (-15%)  dengue-city 105.0->99.9 / cov95 0.91->0.96
#   chik-city 29.4->29.0 / cov95 0.83->0.93 (ds_tail30 = heavier-tail variant lifts coverage)
# dengue_state: fit-max 6m, chosen by 11-season LOSO (2014-2024) robustness, not the 4-season
# backtest. Drops gbm_epi + negbin (both under-helped on typical years / were outbreak-fold
# overfits); keeps chronos (load-bearing across years). lam=8000 leans on the tail prior.
# Upper-tail widening was tested (g sweep) and only slides the calm<->outbreak frontier — no
# free lunch — so we ship plain (g=1). See outputs/robust_summary.csv.
CHALLENGE_MEMBERS = {
    "dengue_state": {"members": ("structural_ts", "spatial_gam", "climate", "chronos",
                                 "seasonal_baseline", "adaptive_latent"), "lam": 8000},
    "chikungunya_state": {"members": ("chronos", "structural_ts"), "lam": 500},
    "dengue_city": {"members": ("negbin", "structural_ts"), "lam": 4000},
    "chikungunya_city": {"members": ("structural_ts", "climate", "ds_tail30"), "lam": 2000},
}
_SHADE = {0.95: 0.13, 0.90: 0.20, 0.80: 0.30, 0.50: 0.45}
_FAN, _OBS, _MED = "#1f6f8b", "#c1121f", "#0B2545"


def _panel_ax(ax, sub, act, title, hist=None):
    sub = sub.sort_values("date"); x = pd.to_datetime(sub["date"])
    for cov, a in _SHADE.items():
        lo, hi = INTERVALS[cov]
        ax.fill_between(x, sub[QUANTILE_TO_COLUMN[lo]], sub[QUANTILE_TO_COLUMN[hi]], color=_FAN, alpha=a, lw=0)
    ax.plot(x, sub["pred"], color=_MED, lw=1.1)
    if hist is not None and not hist.empty:
        ax.plot(pd.to_datetime(hist["date"]), hist["casos"], color="#777", lw=0.8, alpha=0.7)
    if act is not None and not act.empty:
        ax.plot(pd.to_datetime(act["date"]), act["y"], "-", color=_OBS, lw=1.0)
        ax.plot(pd.to_datetime(act["date"]), act["y"], "o", color=_OBS, ms=1.7, mec="white", mew=0.2)
    ax.set_title(title, fontsize=8.5, fontweight="bold", pad=2)
    ax.tick_params(labelsize=6)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.margins(x=0.02)


def _grid(preds, panel, season, units, labels, title, path, with_hist=False):
    ncols = min(5, len(units)); nrows = math.ceil(len(units) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.5 * ncols, 2.0 * nrows + 0.7), squeeze=False)
    axes = axes.ravel()
    for ax, uf in zip(axes, units):
        act = None if season.is_forecast else panel.actuals(uf, season)
        hist = None
        if with_hist:
            s = panel.series(uf)
            hist = s[(s["epiweek"] >= season.cutoff - 120) & (s["epiweek"] <= season.cutoff)][["date", "casos"]]
        _panel_ax(ax, preds[preds["uf"] == uf], act, labels.get(uf, uf), hist)
    for ax in axes[len(units):]:
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=_FAN, alpha=a) for a in _SHADE.values()]
    handles += [plt.Line2D([], [], color=_MED, lw=1.5), plt.Line2D([], [], color=_OBS, marker="o", ls="", ms=4)]
    fig.legend(handles, [f"{int(c*100)}% PI" for c in _SHADE] + ["median", "observed"],
               loc="lower center", ncol=6, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.998)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96)); fig.savefig(path, dpi=140); plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--disease", default="dengue"); ap.add_argument("--level", default="state")
    args = ap.parse_args(); warnings.filterwarnings("ignore")
    disease, level = args.disease, args.level
    tag = f"{disease}_{level}"
    deliv = ROOT / "deliverables" / tag
    (deliv / "submission").mkdir(parents=True, exist_ok=True); (deliv / "validation_plots").mkdir(parents=True, exist_ok=True)
    panel = Panel.load(disease, level); units = target_units(disease, level)
    from .config import CITY_TARGETS
    labels = {str(g): f"{n} ({g})" for g, (n, _) in CITY_TARGETS[disease].items()} if level == "city" else {u: u for u in units}
    cfg = CHALLENGE_MEMBERS[tag]
    if cfg is None:                                  # dengue-state: shipped 8-member default
        model = get_model("stack")
    elif isinstance(cfg, dict):                      # tuned: {members, lam}
        model = get_model("stack", members=cfg["members"], lam=cfg.get("lam"))
    else:                                            # plain member tuple
        model = get_model("stack", members=cfg)
    print(f"deliverables: {tag}  ({len(units)} units, stack cfg={cfg or 'default-8'}) -> {deliv}")

    for season in VALIDATION + [FORECAST]:
        preds = model.forecast(panel, season, units)
        viol = validate_constraints(preds)
        stag = f"{season.start_year}-{season.start_year+1}"
        out = preds[["uf", "date", *PREDICTION_COLUMNS]].sort_values(["uf", "date"])
        out.to_csv(deliv / "submission" / f"{tag}_{stag}.csv", index=False)
        print(f"  wrote submission/{tag}_{stag}.csv ({out['uf'].nunique()} units, {len(out)} rows) [{'OK' if not viol else viol}]")
        if season.is_forecast:
            _grid(preds, panel, season, units, labels, f"{disease.title()} {level} — FINAL forecast {stag}",
                  deliv / "validation_plots" / f"forecast_{stag}.png", with_hist=True)
        else:
            _grid(preds, panel, season, units, labels, f"{disease.title()} {level} — validation {stag}: median + 50/80/90/95% PI vs observed",
                  deliv / "validation_plots" / f"validation_{stag}.png")


if __name__ == "__main__":
    main()
