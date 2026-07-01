"""Produce the competition forecast CSVs for any challenge (disease × level).

Writes ``deliverables/<disease>_<level>/submission/<track>_<season>.csv`` (the four
validation tests + the 2026/27 forecast; columns ``uf,date,lower_95…pred…upper_95``).
Two interval calibrations of the same per-track WIS-optimal stack:

* **default (earlier)** — the equal-season-robust stack (heavier upper tail; hedges a
  record-outbreak season). Writes to ``deliverables/<track>/``.
* **``--calm``** — a calmer variant (robust seasonal-baseline spread + a sharper upper
  tail), for a season not expected to be a record outbreak. Writes to
  ``deliverables/<track>_calm/``.

    uv run python -m seasonal_forecast.deliverables --disease dengue      --level state
    uv run python -m seasonal_forecast.deliverables --disease dengue      --level state --calm
    uv run python -m seasonal_forecast.deliverables --disease chikungunya --level city
"""

from __future__ import annotations

import argparse
import warnings

from .config import PREDICTION_COLUMNS, ROOT, target_units
from .data import Panel
from .models import get_model
from .splits import FORECAST, VALIDATION
from .wis import validate_constraints

# Per-challenge stack {members, lam}: the members to Vincentize and the L2 shrinkage toward the
# tail-leaning prior. Chosen per track by leave-one-season-out backtesting.
CHALLENGE_MEMBERS = {
    "dengue_state": {"members": ("structural_ts", "spatial_gam", "climate", "chronos",
                                 "seasonal_baseline", "adaptive_latent"), "lam": 8000},
    "chikungunya_state": {"members": ("chronos", "structural_ts"), "lam": 500},
    "dengue_city": {"members": ("negbin", "structural_ts"), "lam": 4000},
    "chikungunya_city": {"members": ("structural_ts", "climate", "ds_tail30"), "lam": 2000},
}

# --calm interval calibration, applied to every track's stack.
CALM_MEMBER_OVERRIDES = {"seasonal_baseline": {"robust_sigma": True, "robust_trim": 0.10}}
CALM_UPPER_SHARPEN = 0.8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--disease", default="dengue")
    ap.add_argument("--level", default="state")
    ap.add_argument("--calm", action="store_true",
                    help="calmer variant (robust spread + sharper upper tail) -> deliverables/<track>_calm/")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    disease, level = args.disease, args.level
    tag = f"{disease}_{level}"
    suffix = "_calm" if args.calm else ""
    deliv = ROOT / "deliverables" / f"{tag}{suffix}"
    (deliv / "submission").mkdir(parents=True, exist_ok=True)
    panel = Panel.load(disease, level)
    units = target_units(disease, level)
    cfg = CHALLENGE_MEMBERS[tag]
    extra = ({"member_overrides": CALM_MEMBER_OVERRIDES, "upper_sharpen": CALM_UPPER_SHARPEN}
             if args.calm else {})
    model = get_model("stack", members=cfg["members"], lam=cfg["lam"], **extra)
    print(f"deliverables: {tag}{suffix}  ({len(units)} units, "
          f"{'calm' if args.calm else 'default (earlier)'}) -> {deliv}")

    for season in VALIDATION + [FORECAST]:
        preds = model.forecast(panel, season, units)
        viol = validate_constraints(preds)
        stag = f"{season.start_year}-{season.start_year + 1}"
        out = preds[["uf", "date", *PREDICTION_COLUMNS]].sort_values(["uf", "date"])
        out.to_csv(deliv / "submission" / f"{tag}_{stag}.csv", index=False)
        print(f"  wrote submission/{tag}_{stag}.csv "
              f"({out['uf'].nunique()} units, {len(out)} rows) [{'OK' if not viol else viol}]")


if __name__ == "__main__":
    main()
