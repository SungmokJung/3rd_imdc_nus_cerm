# How to add a forecasting model

Drop one file `seasonal_forecast/models/<your_model>.py` defining a `ForecastModel`
subclass. It is auto-discovered and registered by its `name`. Do **not** edit shared
files (`__init__.py`, `config.py`) — keep everything in your own module.

## The contract
```python
from .base import ForecastModel, from_lognormal, from_samples, quantile_frame

class MyModel(ForecastModel):
    name = "my_model"          # unique, lowercase

    def forecast_one(self, panel, season, uf):           # per-state models
        hist = panel.history(uf, season)   # observed rows, ALREADY cut at EW25 of the season year
        tgt  = panel.target(uf, season)    # the season's target weeks (uf, epiweek, date, woy, population)
        # ... build the 9 quantiles for each target week ...
        return from_lognormal(tgt["date"], center_log, sigma_log)   # or from_samples / quantile_frame
```
For a **global / multivariate** model, override `forecast(self, panel, season, ufs)` and
return a long frame `[uf, date, lower_95 … pred … upper_95]`. The base class enforces
nesting + non-negativity; intervals must still be sensible.

## Data available (`panel` is a `seasonal_forecast.data.Panel`)
- `panel.history(uf, season)` → observed rows ≤ EW25 of `season.start_year` (leakage-safe), columns: `uf, uf_code, epiweek, date, woy, season_year, casos, population`.
- `panel.target(uf, season)` → the target-season rows to predict (same columns; `casos` is NaN for the open future).
- `panel.df` → the full long panel if you need cross-state structure.
- Extra raw covariates (optional, you load them yourself from `data/`): `climate.csv`, `ocean_climate_oscillations.csv`, `environ_vars.csv`. Aggregate by `uf_code = geocode // 100000`. **Only use values dated ≤ EW25 of the season year**; fill the future from a weekly climatology.

## Helpers (in `models/base.py`)
- `quantile_frame(dates, {level: array})` — assemble from explicit quantiles.
- `from_lognormal(dates, center_log, sigma_log)` — Gaussian in log1p space.
- `from_samples(dates, [sample_array_per_week])` — empirical quantiles from samples.

## Rules
- **Leakage**: only use `panel.history(...)` (already cut) or covariates ≤ EW25 of the season year. Predict the whole season at once (no rolling/recursion on observed future).
- **Format**: weekly Sunday dates (the target dates are already Sundays), non-negative, nested 9 quantiles.

## Evaluate
```python
from seasonal_forecast.data import Panel
from seasonal_forecast.evaluate import run_model
run_model(MyModel(), Panel.load())     # prints mean WIS + per-season + constraints
```
**WIS convention**: the headline WIS is the **equal-season average** (mean of the four
per-season mean WIS = the challenge's "WIS across the four tests"), NOT pooled over all
weeks. `run_model` prints both. Target to beat: a simple seasonal climatology with a
heavy (e.g. log-space Student-t) upper tail. The 2023-24 season is ~77% of the score and
is an *unforecastable* outbreak — the only lever there is an honest heavy upper tail (it
self-selects); real model skill shows on the three calm seasons. Lower WIS is better.
