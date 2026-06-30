"""Per-model-vs-ensemble view: how each stack member forecasts each unit, against the
shipped ensemble it gets blended into.

The shipped deliverable (``per_state_forecasts.png``) shows only the *ensemble* median +
PI. This view opens the ensemble up: for every forecast window it draws each member's
**median** as a thin coloured line (one fixed colour per model), the **ensemble** median
bold in red with its grey 95% PI band, and the **observed** truth in black. So per unit
you can see which members the ensemble is leaning on, where members disagree, and how the
Vincentized blend sits relative to each of them.

Two artifacts (both to ``deliverables/<disease>_<level>/``):
  * ``per_model_vs_ensemble_<season>.png`` — one clean grid per season (member medians +
    ensemble median/band + observed), with that season's LOSO stack weights in the legend.
  * ``per_model_vs_ensemble.png``          — the combined full-history grid (every window,
    symlog), the direct analog of per_state_forecasts but coloured by model not by season.

    uv run python -m seasonal_forecast.per_model_plots
    uv run python -m seasonal_forecast.per_model_plots --disease chikungunya --level state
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

from .config import CITY_TARGETS, INTERVALS, QUANTILE_TO_COLUMN, ROOT, target_units
from .data import Panel
from .deliverables import CHALLENGE_MEMBERS
from .models import get_model
from .splits import FORECAST, VALIDATION

SEASONS = VALIDATION + [FORECAST]
# nested PI shading (same convention as the deliverables fan charts)
_SHADE = {0.95: 0.13, 0.90: 0.20, 0.80: 0.30, 0.50: 0.45}

# fixed colour per member (stable across every panel and figure); red is reserved for the
# ensemble and black for observed, so members avoid both.
MEMBER_COLORS = {
    "structural_ts": "#1f77b4", "spatial_gam": "#2ca02c", "gbm_epi": "#ff7f0e",
    "negbin": "#9467bd", "climate": "#17becf", "chronos": "#8c564b",
    "seasonal_baseline": "#e377c2", "adaptive_latent": "#bcbd22",
    # tuned optional-challenge members that aren't in the dengue-state default:
    "ds_tail30": "#7f7f7f", "dynamic_scaling": "#7f7f7f",
}
_FALLBACK = ["#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173"]
ENS, OBS = "#d62728", "#000000"


def _build_stack(tag: str):
    """The exact stack shipped for this challenge (default-8 for dengue-state, else tuned)."""
    cfg = CHALLENGE_MEMBERS[tag]
    if cfg is None:
        return get_model("stack")
    if isinstance(cfg, dict):
        return get_model("stack", members=cfg["members"], lam=cfg.get("lam"))
    return get_model("stack", members=cfg)


def _color(member: str, i: int) -> str:
    return MEMBER_COLORS.get(member) or _FALLBACK[i % len(_FALLBACK)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--disease", default="dengue"); ap.add_argument("--level", default="state")
    args = ap.parse_args(); warnings.filterwarnings("ignore")
    disease, level = args.disease, args.level
    tag = f"{disease}_{level}"
    deliv = ROOT / "deliverables" / tag
    deliv.mkdir(parents=True, exist_ok=True)
    units = target_units(disease, level)
    labels = ({str(g): f"{n} ({g})" for g, (n, _) in CITY_TARGETS[disease].items()}
              if level == "city" else {u: u for u in units})

    panel = Panel.load(disease, level)
    model = _build_stack(tag)
    members = list(model.members)

    # full member quantile frames + ensemble (full quantiles) per season; weights (LOSO).
    ens = {s.name: model.forecast(panel, s, units) for s in SEASONS}
    med = {s.name: {m: model._member_preds(m, panel, s, units) for m in members} for s in SEASONS}
    weights = {s.name: dict(zip(members, model._weights_for(panel, s, units))) for s in SEASONS}
    print(f"per_model: {tag}  ({len(units)} units, {len(members)} members) -> {deliv}")

    cols = min(4, len(units)); rowsn = math.ceil(len(units) / cols)

    # ---- 1) one clean grid per season ----------------------------------------
    for season in SEASONS:
        w = weights[season.name]
        fig, axes = plt.subplots(rowsn, cols, figsize=(5.0 * cols, 2.6 * rowsn),
                                 constrained_layout=True, squeeze=False)
        axes = axes.flatten()
        for i, uf in enumerate(units):
            ax = axes[i]
            e = ens[season.name]; e = e[e["uf"] == uf].sort_values("date")
            ed = pd.to_datetime(e["date"])
            ax.fill_between(ed, e["lower_95"], e["upper_95"], color=ENS, alpha=0.10, lw=0, zorder=1)
            for j, m in enumerate(members):
                p = med[season.name][m]; p = p[p["uf"] == uf].sort_values("date")
                ax.plot(pd.to_datetime(p["date"]), p["pred"], color=_color(m, j),
                        lw=1.0, alpha=0.85, zorder=2,
                        label=(f"{m} (w={w[m]:.2f})" if i == 0 else ""))
            ax.plot(ed, e["pred"], color=ENS, lw=2.1, zorder=4,
                    label=("ENSEMBLE" if i == 0 else ""))
            if not season.is_forecast:
                act = panel.actuals(uf, season).sort_values("date")
                ax.plot(pd.to_datetime(act["date"]), act["y"], color=OBS, lw=1.5, zorder=5,
                        marker="o", ms=2.2, mec="white", mew=0.3,
                        label=("observed" if i == 0 else ""))
            ax.set_title(labels.get(uf, uf), fontsize=8.5, fontweight="bold")
            ax.set_yscale("symlog", linthresh=10); ax.tick_params(labelsize=6)
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        for j in range(len(units), len(axes)):
            axes[j].axis("off")
        handles, leg = axes[0].get_legend_handles_labels()
        fig.legend(handles, leg, loc="lower center", ncol=min(6, len(handles)),
                   fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.012))
        tt = "FINAL forecast" if season.is_forecast else "validation"
        fig.suptitle(f"{disease.title()} {level} — {tt} {season.name}: each stack member's median "
                     f"(coloured) vs the ENSEMBLE (red, +95% PI) over observed (black, symlog)",
                     fontsize=13, fontweight="bold")
        out = deliv / f"per_model_vs_ensemble_{season.name}.png"
        fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
        print(f"  wrote {out.relative_to(ROOT)}")

    # ---- 2) combined full-history grid (per_state_forecasts analog) ----------
    fig, axes = plt.subplots(rowsn, cols, figsize=(5.0 * cols, 2.6 * rowsn),
                             constrained_layout=True, squeeze=False)
    axes = axes.flatten()
    for i, uf in enumerate(units):
        ax = axes[i]
        hist = panel.series(uf).dropna(subset=["casos"])
        ax.plot(pd.to_datetime(hist["date"]), hist["casos"], color="#cccccc", alpha=0.6, lw=0.6,
                zorder=1, label=("observed (history)" if i == 0 else ""))
        for season in SEASONS:
            for j, m in enumerate(members):
                p = med[season.name][m]; p = p[p["uf"] == uf].sort_values("date")
                ax.plot(pd.to_datetime(p["date"]), p["pred"], color=_color(m, j),
                        lw=0.9, alpha=0.75, zorder=2,
                        label=(m if (i == 0 and season is SEASONS[0]) else ""))
            e = ens[season.name]; e = e[e["uf"] == uf].sort_values("date")
            ax.plot(pd.to_datetime(e["date"]), e["pred"], color=ENS, lw=1.7, zorder=4,
                    label=("ENSEMBLE" if (i == 0 and season is SEASONS[0]) else ""))
            if not season.is_forecast:
                act = panel.actuals(uf, season).sort_values("date")
                ax.plot(pd.to_datetime(act["date"]), act["y"], color=OBS, lw=1.3, zorder=5,
                        label=("observed (in window)" if (i == 0 and season is SEASONS[0]) else ""))
        ax.set_title(labels.get(uf, uf), fontsize=8.5, fontweight="bold")
        ax.set_yscale("symlog", linthresh=10); ax.tick_params(labelsize=6)
    for j in range(len(units), len(axes)):
        axes[j].axis("off")
    handles, leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg, loc="lower center", ncol=min(6, len(handles)),
               fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.012))
    fig.suptitle(f"{disease.title()} {level} — each stack member's median (coloured, one colour/model) "
                 "vs the ENSEMBLE (red) over all forecast windows + observed history (symlog)",
                 fontsize=13, fontweight="bold")
    out = deliv / "per_model_vs_ensemble.png"
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {out.relative_to(ROOT)}")

    # ---- 3) per-member FAN grids: each model's own 50/80/90/95% CI vs ensemble ----
    # One figure per member, over the full history (all windows), so the model's
    # interval width/coverage is visible next to the ensemble median (red) it feeds.
    fandir = deliv / "member_fans"; fandir.mkdir(exist_ok=True)
    for j, m in enumerate(members):
        col = _color(m, j)
        wbar = sum(weights[s.name][m] for s in SEASONS) / len(SEASONS)
        fig, axes = plt.subplots(rowsn, cols, figsize=(5.0 * cols, 2.6 * rowsn),
                                 constrained_layout=True, squeeze=False)
        axes = axes.flatten()
        for i, uf in enumerate(units):
            ax = axes[i]
            hist = panel.series(uf).dropna(subset=["casos"])
            ax.plot(pd.to_datetime(hist["date"]), hist["casos"], color="#cccccc", alpha=0.6,
                    lw=0.6, zorder=1, label=("observed (history)" if i == 0 else ""))
            for season in SEASONS:
                p = med[season.name][m]; p = p[p["uf"] == uf].sort_values("date")
                x = pd.to_datetime(p["date"])
                for cov, a in _SHADE.items():
                    lo, hi = INTERVALS[cov]
                    ax.fill_between(x, p[QUANTILE_TO_COLUMN[lo]], p[QUANTILE_TO_COLUMN[hi]],
                                    color=col, alpha=a, lw=0, zorder=2,
                                    label=(f"{int(cov*100)}% PI" if (i == 0 and season is SEASONS[0]) else ""))
                ax.plot(x, p["pred"], color=col, lw=1.1, zorder=3,
                        label=(f"{m} median" if (i == 0 and season is SEASONS[0]) else ""))
                e = ens[season.name]; e = e[e["uf"] == uf].sort_values("date")
                ax.plot(pd.to_datetime(e["date"]), e["pred"], color=ENS, lw=1.0, ls="--", zorder=4,
                        label=("ENSEMBLE median" if (i == 0 and season is SEASONS[0]) else ""))
                if not season.is_forecast:
                    act = panel.actuals(uf, season).sort_values("date")
                    ax.plot(pd.to_datetime(act["date"]), act["y"], color=OBS, lw=1.2, zorder=5,
                            label=("observed (in window)" if (i == 0 and season is SEASONS[0]) else ""))
            ax.set_title(labels.get(uf, uf), fontsize=8.5, fontweight="bold")
            ax.set_yscale("symlog", linthresh=10); ax.tick_params(labelsize=6)
        for k in range(len(units), len(axes)):
            axes[k].axis("off")
        handles, leg = axes[0].get_legend_handles_labels()
        fig.legend(handles, leg, loc="lower center", ncol=min(8, len(handles)),
                   fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.012))
        fig.suptitle(f"{disease.title()} {level} — {m} (mean stack weight {wbar:.2f}): its 50/80/90/95% PI fan "
                     "vs the ENSEMBLE median (red dashed) over observed (black, symlog)",
                     fontsize=13, fontweight="bold")
        out = fandir / f"member_fan_{m}.png"
        fig.savefig(out, dpi=120, bbox_inches="tight"); plt.close(fig)
        print(f"  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
