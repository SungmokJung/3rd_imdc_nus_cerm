"""Single source of truth for challenge constants and all model hyperparameters.

Everything tunable lives here so experiments change one file. The probabilistic
schema (9 quantiles, nested 50/80/90/95% intervals) and the leakage rules (forecasts
for season-start year Y use only data through EW25 of Y) are fixed by the challenge;
the per-model blocks below are free to tune.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "seasonal_forecast" / "outputs"
PANEL_PATH = OUTPUT_DIR / "panel_state.parquet"
PRED_DIR = OUTPUT_DIR / "predictions"       # per-model cached predictions (one csv per model)
FIG_DIR = OUTPUT_DIR / "figures"
for _d in (OUTPUT_DIR, PRED_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Merged raw datasets (base + IMDC-2026 update through EW25 2026) — scripts/merge_2026_update.py
PROCESSED_DIR = DATA_DIR / "processed"
DENGUE_CSV = PROCESSED_DIR / "dengue_merged.csv.gz"
POPULATION_CSV = DATA_DIR / "datasus_population_2001_2025.csv"
CLIMATE_CSV = PROCESSED_DIR / "climate_merged.csv.gz"
FORECASTING_CLIMATE_CSV = PROCESSED_DIR / "forecasting_climate_merged.csv.gz"
OCEAN_CSV = PROCESSED_DIR / "ocean_climate_oscillations_merged.csv.gz"

# ---------------------------------------------------------------------------
# Probabilistic-forecast schema (fixed by the challenge)
# ---------------------------------------------------------------------------
QUANTILE_LEVELS: tuple[float, ...] = (0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975)
QUANTILE_TO_COLUMN: dict[float, str] = {
    0.025: "lower_95", 0.05: "lower_90", 0.10: "lower_80", 0.25: "lower_50",
    0.50: "pred",
    0.75: "upper_50", 0.90: "upper_80", 0.95: "upper_90", 0.975: "upper_95",
}
PREDICTION_COLUMNS: list[str] = [QUANTILE_TO_COLUMN[q] for q in QUANTILE_LEVELS]
# central-interval coverage -> (lower quantile, upper quantile)
INTERVALS: dict[float, tuple[float, float]] = {
    0.50: (0.25, 0.75), 0.80: (0.10, 0.90), 0.90: (0.05, 0.95), 0.95: (0.025, 0.975),
}

# ---------------------------------------------------------------------------
# Geography & calendar (fixed by the challenge)
# ---------------------------------------------------------------------------
EXCLUDED_UF: str = "ES"          # Espírito Santo is excluded from the mandatory challenge
SEASON_START_WEEK: int = 41      # a season runs EW41 of year Y ...
SEASON_END_WEEK: int = 40        # ... through EW40 of year Y+1
CUTOFF_WEEK: int = 25            # forecasts for season Y use only data through EW25 of Y
HISTORY_START_YEAR: int = 2010   # earliest training data we use
VALIDATION_SEASONS: tuple[int, ...] = (2022, 2023, 2024, 2025)  # season-start years (4 tests)
FORECAST_SEASON: int = 2026      # the live 2026/27 forecast (no observed target)

# UF (IBGE 2-digit code) -> abbreviation. 27 federative units; ES dropped downstream.
UF_CODE_TO_ABBR: dict[int, str] = {
    11: "RO", 12: "AC", 13: "AM", 14: "RR", 15: "PA", 16: "AP", 17: "TO",
    21: "MA", 22: "PI", 23: "CE", 24: "RN", 25: "PB", 26: "PE", 27: "AL", 28: "SE", 29: "BA",
    31: "MG", 32: "ES", 33: "RJ", 35: "SP",
    41: "PR", 42: "SC", 43: "RS",
    50: "MS", 51: "MT", 52: "GO", 53: "DF",
}
TARGET_UFS: list[str] = [a for c, a in sorted(UF_CODE_TO_ABBR.items()) if a != EXCLUDED_UF]
assert len(TARGET_UFS) == 26

# ---------------------------------------------------------------------------
# Optional challenges: diseases, levels, and the selected city targets
# ---------------------------------------------------------------------------
DISEASES = ("dengue", "chikungunya")
LEVELS = ("state", "city")

# geocode -> (name, parent UF). The 15 dengue / 10 chikungunya city targets (Instructions §3).
DENGUE_CITY: dict[int, tuple[str, str]] = {
    2931350: ("Teixeira de Freitas", "BA"), 2933307: ("Vitória da Conquista", "BA"),
    2302503: ("Brejo Santo", "CE"), 3119401: ("Coronel Fabriciano", "MG"),
    3549805: ("São José do Rio Preto", "SP"), 3541406: ("Presidente Prudente", "SP"),
    1200401: ("Rio Branco", "AC"), 1200203: ("Cruzeiro do Sul", "AC"),
    1716109: ("Paraíso do Tocantins", "TO"), 4113700: ("Londrina", "PR"),
    4103701: ("Cambé", "PR"), 4104808: ("Cascavel", "PR"),
    5201405: ("Aparecida de Goiânia", "GO"), 5102637: ("Campo Novo do Parecis", "MT"),
    5215231: ("Novo Gama", "GO"),
}
CHIK_CITY: dict[int, tuple[str, str]] = {
    2211001: ("Teresina", "PI"), 2931350: ("Teixeira de Freitas", "BA"),
    3143302: ("Montes Claros", "MG"), 3119401: ("Coronel Fabriciano", "MG"),
    1721000: ("Palmas", "TO"), 1716109: ("Paraíso do Tocantins", "TO"),
    4104808: ("Cascavel", "PR"), 4219507: ("Xanxerê", "SC"),
    5103403: ("Cuiabá", "MT"), 5102637: ("Campo Novo do Parecis", "MT"),
}
CITY_TARGETS = {"dengue": DENGUE_CITY, "chikungunya": CHIK_CITY}


def target_units(disease: str = "dengue", level: str = "state") -> list[str]:
    """Forecast units for a challenge: state abbreviations, or city geocodes (as strings)."""
    if level == "state":
        return list(TARGET_UFS)
    return [str(g) for g in CITY_TARGETS[disease]]


def panel_path(disease: str = "dengue", level: str = "state"):
    return OUTPUT_DIR / f"panel_{disease}_{level}.parquet"


RAW_CSV = {"dengue": DENGUE_CSV, "chikungunya": PROCESSED_DIR / "chikungunya_merged.csv.gz"}

# ---------------------------------------------------------------------------
# Model hyperparameters (free to tune)
# ---------------------------------------------------------------------------
# Seasonal baseline: per-week-of-year historical distribution of cases.
# Default is a log-space Student-t: the historical median as the centre, the historical
# log-spread as scale, and a heavy Student-t tail (tail_df) so the upper intervals reach
# a rare +2.5–3σ outbreak at ~nominal rate WITHOUT predicting it (the empirical quantiles
# are capped at the historical max and structurally under-cover an unprecedented season —
# see scripts/feasibility analysis: empirical 1937 -> lognormal 1110 -> Student-t df=3 1030).
BASELINE = {
    "history_years": None,      # None = all history through the cutoff; or an int N (most recent N years)
    "quantile_method": "student_t",  # "student_t" (heavy log-tail) | "lognormal" | "empirical"
    "tail_df": 4.0,             # Student-t degrees of freedom (smaller = heavier upper/lower
                                # tail). 4.0 beat 3.0 on refreshed (EW25-2026) data on all
                                # four tracks: 1071 vs 1110 dengue_state, 112 vs 140
                                # chik_state, 122 vs 135 dengue_city, 28.6 vs 29.0 chik_city.
    "center": "median",         # "median" | "mean" of the per-week historical cases
    "smooth_window": 2,         # pool +/- this many weeks-of-year to stabilise small samples
    "min_obs_per_week": 5,      # below this many obs, widen the smoothing window
    "sigma_floor_log": 0.10,    # floor on the log-space spread (avoid degenerate 0-width intervals)
    "sigma_scale": 1.0,         # global multiplier on interval width (calibration knob)
    # Post-outbreak "hangover" guard: the tail scale is std(log pool), so once a record
    # outbreak year enters the per-woy pool it permanently inflates the spread and over-
    # widens every later season. When robust_sigma is on, the spread is computed from an
    # UPPER-winsorised log pool (cap the top robust_trim fraction) — it resists a single
    # outbreak year but matches plain std when there is no outlier. Default off (no change).
    "robust_sigma": False,
    "robust_trim": 0.10,        # winsorise the top this-fraction of the log pool before std
    # "simulated" quantile method (Monte-Carlo predictive quantiles): draw the weekly
    # level in log1p space from the same body-matched Student-t as "student_t", add count
    # noise around the simulated level, and take empirical quantiles across the paths.
    # The count noise makes intervals asymmetric and near-discrete at low counts (narrow
    # where counts are low) while the log-space t draw keeps an honest right tail.
    "sim_paths": 2000,          # Monte-Carlo paths per week (empirical-quantile stability)
    "sim_noise": "poisson",     # count noise around the simulated level: "poisson" | "nb" | "none"
    "sim_nb_dispersion": 50.0,  # NB size k, Var = mu + mu^2/k (only for sim_noise="nb")
    "sim_seed": 20260908,       # base seed; the actual draw is seeded per (uf, season)
    # ENSO-conditioned analogue climatology: each historical season's contribution to the
    # per-week-of-year pool is weighted by the similarity of its ENSO onset state to the
    # forecast season's, weight = floor + (1-floor) * exp(-|enso(y) - enso(Y)| / scale).
    # The state is the mean weekly ENSO over ``analogue_enso_weeks`` (weeks-of-year of the
    # season-start year), persistence-filled beyond that year's own EW25 cutoff — so every
    # season (validation or live) is weighted by a state observed at its own issue date
    # (leakage-safe). Off by default; ship only if LOSO-neutral-or-better.
    "analogue_enso": False,
    "analogue_enso_scale": 0.6,   # kernel width, ONI-like units (0.6 ~ "same regime")
    "analogue_enso_weeks": (13, 25),  # woy window of the start year defining the ENSO onset
    "analogue_enso_floor": 0.0,   # min relative kernel weight (keeps pools from collapsing)
}


def winsor_std(x, trim: float = 0.10, robust: bool = True) -> float:
    """std of x after capping its upper tail at the (1-trim) quantile. ``robust=False`` = plain std.

    Resists a single anomalous (outbreak) value inflating the spread, while leaving a
    spread with no upper outlier essentially unchanged (the cap sits near the bulk).
    """
    import numpy as _np
    x = _np.asarray(x, float)
    x = x[_np.isfinite(x)]
    if x.size == 0:
        return 0.0
    if not robust or x.size < 5:
        return float(_np.std(x))
    cap = float(_np.quantile(x, 1.0 - trim))
    return float(_np.std(_np.minimum(x, cap)))

# ---------------------------------------------------------------------------
# Amplitude-adaptive conformal width calibration of the STACK (our contribution)
# ---------------------------------------------------------------------------
# Post-Vincentization, per-quantile multiplicative width calibration of the stack output:
#     q_cal(t) = med + f_t * (q(t) - med)          (median unchanged)
# Each factor f_t is pinball-loss-optimal, fit on leave-one-season-out folds only, and
# conditioned on the stack's own predicted season amplitude (predicted median season
# total vs the state's historical median season total -> "calm"/"outbreak" regime) with
# shrinkage toward the global factor, so data-poor regimes fall back to the pooled fit.
# When enabled on a StackModel it REPLACES upper_sharpen (the learned upper factors do
# the sharpening). See seasonal_forecast/conformal.py.
CONFORMAL = {
    "enabled": False,           # master switch (StackModel's conformal=... overrides)
    "regime_threshold": 1.5,    # predicted season total > this x historical median -> "outbreak"
    "shrink_k": 500.0,          # rows' worth of shrinkage of a regime factor toward global
    "min_regime_rows": 100,     # regimes with fewer fit rows fall back to the global factor
    "f_min": 0.5,               # clip factors into [f_min, f_max]
    "f_max": 2.0,
    "upper_tail_floor": 1.0,    # the far-upper (95/97.5%) factors never go below this:
                                # calibration may sharpen the body but never narrows the
                                # honest outbreak tail below the input forecast
    "season_equal_weight": True,  # every fit season contributes equally to the pinball
                                # fit (matches the equal-season headline metric; one
                                # outbreak season cannot dominate the factors)
    "refine_sharpen": False,    # True: calibrate ON TOP of upper_sharpen instead of
                                # replacing it (fit rows then mirror the sharpened output)
}
