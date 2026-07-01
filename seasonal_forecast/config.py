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

DENGUE_CSV = DATA_DIR / "dengue.csv"
POPULATION_CSV = DATA_DIR / "datasus_population_2001_2025.csv"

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


RAW_CSV = {"dengue": DENGUE_CSV, "chikungunya": ROOT / "data" / "chikungunya.csv"}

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
    "tail_df": 3.0,             # Student-t degrees of freedom (smaller = heavier upper/lower tail)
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
