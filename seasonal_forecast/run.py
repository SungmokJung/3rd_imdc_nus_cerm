"""CLI: build the panel and backtest one or more registered models.

    uv run python -m seasonal_forecast.run --build           # (re)build the panel
    uv run python -m seasonal_forecast.run                   # backtest all models
    uv run python -m seasonal_forecast.run --models stack
"""

from __future__ import annotations

import argparse
import warnings

import pandas as pd

from .data import Panel, build_panel
from .evaluate import run_model
from .models import available, get_model

warnings.filterwarnings("ignore")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="rebuild the panel parquet")
    ap.add_argument("--models", default="", help="comma list of model names (default: all registered)")
    args = ap.parse_args()

    if args.build:
        df = build_panel(cache=True)
        print(f"built panel: {len(df):,} rows, {df['uf'].nunique()} UFs, "
              f"epiweeks {df['epiweek'].min()}–{df['epiweek'].max()}")

    panel = Panel.load(rebuild=args.build)
    names = [m.strip() for m in args.models.split(",") if m.strip()] or available()
    rows = []
    for nm in names:
        try:
            _, by_season, overall = run_model(get_model(nm), panel)
        except Exception as exc:
            print(f"[{nm}] FAILED: {type(exc).__name__}: {exc}")
            continue
        if not overall.empty:
            bs = by_season.set_index("season")
            calm = [s for s in bs.index if s != "2023-2024"]   # the 3 non-outbreak seasons
            rows.append({"model": nm, "wis": round(float(overall["wis"].iloc[0]), 1),
                         "calm_wis": round(float(bs.loc[calm, "wis"].mean()), 1),   # fit on normal seasons
                         "outbreak_wis": round(float(bs.loc["2023-2024", "wis"]), 0) if "2023-2024" in bs.index else float("nan"),
                         "calm_mae": round(float(bs.loc[calm, "ae"].mean()), 0),     # median fit (point accuracy)
                         "cov50": round(float(overall["cov50"].iloc[0]), 2),
                         "cov80": round(float(overall["cov80"].iloc[0]), 2),
                         "cov90": round(float(overall["cov90"].iloc[0]), 2),
                         "cov95": round(float(overall["cov95"].iloc[0]), 2)})
    if rows:
        print("\n=== LEADERBOARD (WIS=equal-season avg; calm_wis=mean of the 3 non-outbreak seasons; "
              "calm_mae=median abs err there) ===")
        print(pd.DataFrame(rows).sort_values("calm_wis").to_string(index=False))


if __name__ == "__main__":
    main()
