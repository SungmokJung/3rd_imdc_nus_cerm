"""Per-unit fan charts: observed weekly cases over the full record, with each requested
season's shipped forecast overlaid as nested 95/80/50% bands + bold median, and the
observed points that fall inside the forecast window drawn bold on top (validation
seasons are observed through EW25 2026; the live 2026/27 season has no observations).
The EW25 leakage cutoff of each requested season is marked with a vertical line.

Y-axis is symlog (log above ~1 case) by default for the state tracks — submissions and
observations both contain exact zeros, which a pure log axis cannot draw — and linear
for the city tracks; override with --log / --no-log.

    uv run python -m seasonal_forecast.plots --disease dengue --level state
    uv run python -m seasonal_forecast.plots --disease dengue --level state --season 2023-2024
"""

from __future__ import annotations

import argparse
import math
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .calendar_utils import week_start
from .config import CITY_TARGETS, ROOT, target_units
from .data import Panel
from .splits import ALL_SEASONS

# one colour per season, stable across every figure (matches the old per_state_plots key)
SEASON_COLORS = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
# nested central intervals, lightest (widest) first
BANDS = [("95", 0.10), ("80", 0.20), ("50", 0.32)]


def _season_color(season) -> str:
    return SEASON_COLORS[ALL_SEASONS.index(season) % len(SEASON_COLORS)]


def _cutoff_date(season) -> pd.Timestamp:
    return week_start(season.cutoff)


def _apply_yscale(ax, log: bool) -> None:
    if log:
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(bottom=0)


def _draw_forecast(ax, p: pd.DataFrame, color: str, label: str | None = None) -> None:
    """Nested 95/80/50% bands + bold median for one season's forecast on one axes."""
    p = p.sort_values("date")
    d = pd.to_datetime(p["date"])
    for band, alpha in BANDS:
        ax.fill_between(d, p[f"lower_{band}"], p[f"upper_{band}"], color=color, alpha=alpha,
                        lw=0, zorder=2, label=f"{band}% PI ({label})" if band == "50" and label else None)
    ax.plot(d, p["pred"], color=color, lw=2.0, zorder=5, label=label)


def _draw_observed_window(ax, hist: pd.DataFrame, p: pd.DataFrame, label: str | None = None) -> int:
    """Bold markers on the observed points that fall inside the forecast window."""
    m = p[["date"]].merge(hist[["date", "casos"]], on="date", how="left").dropna(subset=["casos"])
    if m.empty:
        return 0
    ax.plot(pd.to_datetime(m["date"]), m["casos"], "o", color="black", ms=4.5, zorder=6, label=label)
    return len(m)


def _unit_labels(disease: str, level: str, units: list[str]) -> dict[str, str]:
    if level == "city":
        return {str(g): n for g, (n, _) in CITY_TARGETS[disease].items()}
    return {u: u for u in units}


def plot_unit(panel: Panel, preds: dict[str, pd.DataFrame], seasons: list, uf: str,
              label: str, log: bool, out) -> None:
    """One full-page fan chart for a single unit: full observed history + every
    requested season's forecast bands/median, bold observed points in each window."""
    fig, ax = plt.subplots(figsize=(11, 5.5))
    hist = panel.series(uf).dropna(subset=["casos"])
    ax.plot(pd.to_datetime(hist["date"]), hist["casos"], color="#333333", lw=0.9, alpha=0.85,
            zorder=1, label="observed (full history)")
    labelled_window = False
    for season in seasons:
        p = preds[season.name]
        p = p[p["uf"] == uf]
        if p.empty:
            continue
        color = _season_color(season)
        _draw_forecast(ax, p, color, label=season.name)
        n = _draw_observed_window(ax, hist, p, label=None if labelled_window else "observed (in window)")
        labelled_window = labelled_window or n > 0
        ax.axvline(_cutoff_date(season), color=color, ls="--", lw=0.9, alpha=0.6, zorder=1,
                   label="EW25 cutoff" if season is seasons[0] else None)
    _apply_yscale(ax, log)
    ax.set_title(f"{label} — {panel.disease.title()} {panel.level} — observed vs shipped forecast",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("weekly cases")
    ax.grid(axis="y", ls="--", alpha=0.4)
    ax.legend(fontsize=8, ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_grid(panel: Panel, pred: pd.DataFrame, season, units: list[str],
              labels: dict[str, str], log: bool, out) -> None:
    """Small-multiples grid of every unit for ONE season."""
    color = _season_color(season)
    cols = 5 if len(units) > 16 else 4
    rows = math.ceil(len(units) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.3 * rows),
                             constrained_layout=True, squeeze=False)
    axes = axes.flatten()
    for i, uf in enumerate(units):
        ax = axes[i]
        hist = panel.series(uf).dropna(subset=["casos"])
        ax.plot(pd.to_datetime(hist["date"]), hist["casos"], color="#666666", lw=0.6, alpha=0.8, zorder=1)
        p = pred[pred["uf"] == uf]
        if not p.empty:
            _draw_forecast(ax, p, color)
            _draw_observed_window(ax, hist, p)
        ax.axvline(_cutoff_date(season), color=color, ls="--", lw=0.7, alpha=0.6, zorder=1)
        _apply_yscale(ax, log)
        ax.set_title(labels.get(uf, uf), fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=6)
    for j in range(len(units), len(axes)):
        axes[j].axis("off")
    observed_note = ("black dots = observed in window" if not season.is_forecast
                     else "no observations yet (live forecast)")
    fig.suptitle(f"{panel.disease.title()} {panel.level} — {season.name} — median + 50/80/95% bands "
                 f"over observed history ({observed_note}; dashed = EW25 cutoff)",
                 fontsize=13, fontweight="bold")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--disease", choices=["dengue", "chikungunya"], default="dengue")
    ap.add_argument("--level", choices=["state", "city"], default="state")
    ap.add_argument("--season", action="append", default=None,
                    help="season tag, e.g. 2023-2024 (repeatable; default = all five)")
    ap.add_argument("--outdir", default=None, help="default deliverables/<track>/figures")
    log = ap.add_mutually_exclusive_group()
    log.add_argument("--log", dest="log", action="store_true", default=None)
    log.add_argument("--no-log", dest="log", action="store_false")
    ap.add_argument("--units-only", action="store_true", help="skip the per-season grid figures")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    disease, level = args.disease, args.level
    tag = f"{disease}_{level}"
    use_log = (level == "state") if args.log is None else args.log
    seasons = [s for s in ALL_SEASONS if args.season is None or s.name in args.season]
    if not seasons:
        raise SystemExit(f"no season matches {args.season}; valid: {[s.name for s in ALL_SEASONS]}")
    outdir = (ROOT / args.outdir) if args.outdir else ROOT / "deliverables" / tag / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    panel = Panel.load(disease, level)
    units = target_units(disease, level)
    labels = _unit_labels(disease, level, units)
    preds = {s.name: pd.read_csv(ROOT / "deliverables" / tag / "submission" / f"{tag}_{s.name}.csv",
                                 parse_dates=["date"], dtype={"uf": str}) for s in seasons}

    stag = seasons[0].name if len(seasons) == 1 else "all"
    for uf in units:
        plot_unit(panel, preds, seasons, uf, labels.get(uf, uf), use_log, outdir / f"fan_{uf}_{stag}.png")
    print(f"  wrote {len(units)} per-unit fan charts -> {outdir.relative_to(ROOT)} (seasons={stag})")

    if not args.units_only:
        for s in seasons:
            plot_grid(panel, preds[s.name], s, units, labels, use_log, outdir / f"grid_{s.name}.png")
            print(f"  wrote grid_{s.name}.png")


if __name__ == "__main__":
    main()
