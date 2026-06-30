"""Per-state results view: WIS-by-season bar + a 26-panel grid overlaying every
validation forecast (and the 2026/27 forecast) on each state's full observed history.

Each state's panel shows the observed cases (black) across the whole record, with the
shipped stack's median + 95% interval for all four validation seasons and the live
forecast drawn in their own time windows (symlog y so low/zero weeks are visible).

    uv run python -m seasonal_forecast.per_state_plots
"""

from __future__ import annotations

import argparse
import math
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CITY_TARGETS, ROOT, target_units
from .data import Panel
from .splits import VALIDATION, FORECAST
from .wis import wis

SEASONS = VALIDATION + [FORECAST]
COLORS = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--disease", default="dengue"); ap.add_argument("--level", default="state")
    args = ap.parse_args(); warnings.filterwarnings("ignore")
    disease, level = args.disease, args.level
    tag = f"{disease}_{level}"
    DELIV = ROOT / "deliverables" / tag
    SUB = DELIV / "submission"
    units = target_units(disease, level)
    labels = ({str(g): n for g, (n, _) in CITY_TARGETS[disease].items()} if level == "city"
              else {u: u for u in units})

    def _load(stag):
        return pd.read_csv(SUB / f"{tag}_{stag}.csv", parse_dates=["date"], dtype={"uf": str})

    panel = Panel.load(disease, level)
    preds = {s.name: _load(s.name) for s in SEASONS}

    # ---- WIS per validation season (bar) ----
    rows = []
    for s in VALIDATION:
        stag = f"{s.start_year}-{s.start_year+1}"
        acts = pd.concat([panel.actuals(uf, s) for uf in units], ignore_index=True)
        m = preds[stag].merge(acts[["uf", "date", "y"]], on=["uf", "date"], how="inner").dropna(subset=["y"])
        rows.append({"season": stag, "wis": float(wis(m["y"].to_numpy(float), m).mean())})
    wdf = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(wdf["season"], wdf["wis"], color=["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"])
    for b, v in zip(bars, wdf["wis"]):
        ax.annotate(f"{v:.0f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=9)
    ax.set_title(f"{disease.title()} {level} — mean WIS per validation season (lower=better) · stack")
    ax.set_ylabel("Weighted Interval Score"); ax.grid(axis="y", ls="--", alpha=0.6)
    fig.tight_layout(); fig.savefig(DELIV / "wis_by_season.png", dpi=140); plt.close(fig)
    print(f"  wrote {tag}/wis_by_season.png  ({dict(zip(wdf.season, wdf.wis.round(0)))})")

    # ---- per-unit grid: all forecast windows over the full observed history ----
    cols = min(4, len(units)); rowsn = math.ceil(len(units) / cols)
    fig, axes = plt.subplots(rowsn, cols, figsize=(5.0 * cols, 2.6 * rowsn), constrained_layout=True, squeeze=False)
    axes = axes.flatten()
    for i, uf in enumerate(units):
        ax = axes[i]
        hist = panel.series(uf).dropna(subset=["casos"])
        ax.plot(pd.to_datetime(hist["date"]), hist["casos"], color="#bbbbbb", alpha=0.55, lw=0.6,
                label="observed (history)" if i == 0 else "", zorder=1)
        for season, color in zip(SEASONS, COLORS):
            p = preds[season.name]; p = p[p["uf"] == uf].sort_values("date")
            if p.empty:
                continue
            d = pd.to_datetime(p["date"])
            ax.fill_between(d, p["lower_95"], p["upper_95"], color=color, alpha=0.16, zorder=2)
            ax.plot(d, p["pred"], color=color, lw=1.3, label=season.name if i == 0 else "", zorder=3)
            if not season.is_forecast:                      # bold observed INSIDE the window
                act = panel.actuals(uf, season).sort_values("date")
                if not act.empty:
                    ax.plot(pd.to_datetime(act["date"]), act["y"], color="black", lw=1.4, zorder=4,
                            label="observed (in window)" if (i == 0 and season is SEASONS[0]) else "")
        ax.set_title(labels.get(uf, uf), fontsize=8.5, fontweight="bold")
        ax.set_yscale("symlog", linthresh=10); ax.tick_params(labelsize=6)
    for j in range(len(units), len(axes)):
        axes[j].axis("off")
    handles, leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg, loc="lower center", ncol=6, fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.012))
    fig.suptitle(f"{disease.title()} {level} forecasts per unit — median + 95% PI per validation season "
                 "(blue 22/23, green 23/24, orange 24/25, red 25/26) + 2026/27 (purple), over observed (black, symlog)",
                 fontsize=13, fontweight="bold")
    fig.savefig(DELIV / "per_state_forecasts.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {tag}/per_state_forecasts.png")


if __name__ == "__main__":
    main()
