"""Produce the competition forecast CSVs for any challenge (disease × level).

Writes ``deliverables/<disease>_<level>/submission/<track>_<season>.csv`` (the four
validation tests + the 2026/27 forecast; columns ``uf,date,lower_95…pred…upper_95``)
using the per-track WIS-optimal stack with the calibrated interval settings below.

    uv run python -m seasonal_forecast.deliverables --disease dengue      --level state
    uv run python -m seasonal_forecast.deliverables --disease chikungunya --level state
    uv run python -m seasonal_forecast.deliverables --disease dengue      --level city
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

# Per-challenge stack config: the members to combine, the L2 shrinkage toward the
# tail-leaning prior (Vincent only), the combiner ("vincent" weighted-quantile average |
# "median" per-quantile median), the post-combination upper-tail sharpen, optional
# per-member overrides, and the conformal width calibration (off unless it wins LOSO).
# Selected on the EW25-2026 refreshed panels; every number below is an honest
# leave-one-season-out equal-season WIS ("old shipped" = the previously submitted CSVs
# re-scored on the refreshed panels; "climatology" = a seasonal climatology baseline):
#   dengue_state      839.1  (old shipped 1012.8; climatology 1071.0)
#   chikungunya_state  64.1  (old shipped   66.3; climatology  112.1)
#   dengue_city       101.5  (old shipped  104.4; climatology  122.0)
#   chikungunya_city   25.0  (old shipped   28.7; climatology   28.6)
CHALLENGE_MEMBERS = {
    "dengue_state": {"members": ("timesfm", "renewal_st", "spatial_gam"), "lam": 8000,
                     "combiner": "median", "upper_sharpen": 1.0},
    "chikungunya_state": {"members": ("timesfm", "structural_ts", "renewal_st"), "lam": 500,
                          "combiner": "vincent", "upper_sharpen": 0.8},
    "dengue_city": {"members": ("renewal_st", "structural_ts", "negbin"), "lam": 4000,
                    "combiner": "median", "upper_sharpen": 1.0},
    "chikungunya_city": {"members": ("renewal_st", "structural_ts"), "lam": 2000,
                         "combiner": "vincent", "upper_sharpen": 1.0},
}

# Per-member constructor overrides per track (no shipped stack needs one; every member
# runs with its own defaults).
MEMBER_OVERRIDES = {}
UPPER_SHARPEN = 1.0   # fallback only; each track sets its own


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--disease", default="dengue")
    ap.add_argument("--level", default="state")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    disease, level = args.disease, args.level
    tag = f"{disease}_{level}"
    deliv = ROOT / "deliverables" / tag
    (deliv / "submission").mkdir(parents=True, exist_ok=True)
    panel = Panel.load(disease, level)
    units = target_units(disease, level)
    cfg = CHALLENGE_MEMBERS[tag]
    model = get_model("stack", members=cfg["members"], lam=cfg["lam"],
                      member_overrides=cfg.get("member_overrides", MEMBER_OVERRIDES),
                      upper_sharpen=cfg.get("upper_sharpen", UPPER_SHARPEN),
                      combiner=cfg.get("combiner", "vincent"),
                      conformal=cfg.get("conformal"))
    print(f"deliverables: {tag}  ({len(units)} units, members={cfg['members']}) -> {deliv}")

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
