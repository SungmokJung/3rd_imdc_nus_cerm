# Dengue & Chikungunya seasonal forecasting — IMDC 2026 (3rd Infodengue–Mosqlimate Challenge)

Probabilistic, whole-season weekly forecasts of dengue and chikungunya cases for Brazilian
states and cities. A clean, self-contained pipeline (`seasonal_forecast/`) builds a config-driven
seasonal baseline, grows an auto-discovered **model zoo**, and combines models with a WIS-optimal
**stack**, backtested honestly over the four validation seasons under the challenge's leakage rule.
Forecasts are uploaded to the platform with `mosqlient` (`seasonal_forecast/submit.py`).

> Schema: 9 quantiles (median + nested 50/80/90/95 % intervals), weekly Sunday dates, the
> **EW41 → EW40** next-season horizon, scored by the **Weighted Interval Score (WIS)**,
> equal-season average. **Leakage rule:** a season-Y forecast uses only data through **EW25 of
> year Y**. Reproducible Python via **`uv`**.

---

## 1. Team and Contributors

- **Team:** NUS-CERM
- **Institution:** Centre for Epidemic Research and Modelling, National University of Singapore (NUS)
- **Contributors:**
  - Sung-mok Jung (NUS)
  - Swapnil Mishra (NUS)
  - Angkana T. Huang (NUS)
  - Bimandra Adiputra Djaafara (NUS)
  - Rhys Earl (NUS)
  - Yeonsu Lee (NUS)
  - Hannah E. Clapham (NUS)

## 2. Repository Structure
```
seasonal_forecast/            the clean, self-contained pipeline
  config.py                   ALL constants + hyperparameters (schema, geography, leakage rule, model HPs)
  calendar_utils.py           MMWR epiweek <-> Sunday date, season generation (handles 53-week years)
  data.py                     (disease, level) panel builder + leakage-safe accessors (cuts history at EW25)
  splits.py                   the 4 validation seasons + the 2026/27 forecast window
  wis.py                      WIS, scoring, constraint validation (nesting + non-negativity)
  features/                   climate, spatial (adjacency/macroregion), extra (St/relR0/ocean/afya/episcanner)
  models/                     auto-discovered zoo (drop a file = new model): seasonal_baseline, negbin,
                              structural_ts, spatial_gam, climate, chronos, gbm_epi, adaptive_latent,
                              stack (Vincentization), ...   (see MODEL_GUIDE.md)
  evaluate.py / run.py        backtest harness + CLI WIS leaderboard
  deliverables.py             writes the per-track forecast CSVs
  submit.py                   uploads forecasts to mosqlimate.org via mosqlient (the actual submission)
  MODEL_GUIDE.md              the one contract every model obeys
deliverables/                 per-track forecast CSVs: the default (earlier) forecasts in <track>/
                              and the calmer variant in <track>_calm/ (see §5)
scripts/fetch_data.sh         downloads the organizer data files the pipeline needs into data/
data/                         raw challenge CSVs (gitignored; `bash scripts/fetch_data.sh` pulls them
                              from the Mosqlimate FTP). Two small derived reconstructions ARE committed
                              here: St.csv, relR0_brazil_states_weekly.csv (declared in §4)
```

## 3. Libraries and Dependencies
Managed with `uv`. Core install is light; heavier model families and the platform client are
optional extras (each model imports its backend lazily and degrades gracefully if absent):
```bash
uv sync                          # core (numpy, pandas, polars, sklearn, lightgbm, xgboost, epiweeks, ...)
uv sync --extra deep             # torch (GP / deep members)
uv sync --extra foundation       # Chronos / GluonTS (TS foundation models)
uv sync --extra geo              # geopandas (shapefiles / state adjacency)
uv sync --extra submit           # mosqlient (upload forecasts to the platform)
```

## 4. Data and Variables
Raw files live in `data/` (gitignored; run `bash scripts/fetch_data.sh` to download the needed files
from the Mosqlimate FTP — https://sprint.mosqlimate.org/data/).
The challenge scores **probable** cases (Infodengue `casprov`). `data.py` aggregates
municipality-level case data to the modelling unit — **state** (sum the member geocodes) or
**city** (select the target geocodes, `config.DENGUE_CITY` / `config.CHIK_CITY`) — and builds a
unified weekly panel: cases (the target), population (for incidence), and, via `features/`,
population-weighted climate, spatial structure (state land-border adjacency + macroregion), and
the optional external sources (susceptibility St/Stk, weekly relR0, ENSO/IOD/PDO, Afya, EPISCANNER).

- **Targets / units** are fixed by the challenge and listed in `config.py`
  (`TARGET_UFS` — 26 states excl. Espírito Santo; `DENGUE_CITY` — 15 cities; `CHIK_CITY` — 10 cities).
- **Pre-processing** (aggregation, incidence, climate weighting, leakage cut) is all in `data.py`
  and `features/`.
- **Variable selection** was decided by **honest leave-one-season-out** backtesting; the feature
  builders are in `features/`.

**Additional datasets (declared per challenge rules).** Every track except the mandatory
dengue-state one reproduces from the organizer FTP files alone. The dengue-state stack's
`adaptive_latent` member additionally uses two small, open, all-Brazil derived products that are
**committed to this repo** (`data/St.csv`, `data/relR0_brazil_states_weekly.csv`) so the pipeline
reproduces without any private input:
- **St.csv** — annual population *susceptible fraction* per state (2000–2024; reconstruction
  posterior median per UF). Used backward-looking and leakage-safe (latest year ≤ issue).
- **relR0_brazil_states_weekly.csv** — weekly climate-driven *relative reproduction number* per
  state (1999→2026). It leads cases ~10 weeks, so it is exposed lagged and future-filled from its
  own week-of-year climatology.

  The processing code that produces and validates both products lives on the
  `archive/phase1-susceptibility` branch (`src/dengue_forecast/data/susceptibility.py` +
  `REPORT_SUSCEPTIBILITY.md`).

## 5. Model Training
The recommended forecaster is the **stack**: a WIS-optimal quantile average (Vincentization) of
the model zoo, with non-negative weights fit **leave-one-season-out** and L2-shrunk to a
tail-leaning prior. The mandatory dengue-state track ships a robustness-selected 6-member stack
(chosen by **11-season LOSO, 2014–2024**, not the 4-season backtest, to avoid overfitting the lone
2023-24 outbreak fold); each optional track uses its own per-track tuned 2–3 member stack.
Hyperparameters live in `config.py`; per-track stack composition + shrinkage are in
`seasonal_forecast/deliverables.py` (`CHALLENGE_MEMBERS`). Train, score, and write the forecasts:
```bash
uv run python -m seasonal_forecast.run                                          # WIS leaderboard (dengue state)
uv run python -m seasonal_forecast.deliverables --disease dengue      --level state   # mandatory track
uv run python -m seasonal_forecast.deliverables --disease chikungunya --level state
uv run python -m seasonal_forecast.deliverables --disease dengue      --level city
uv run python -m seasonal_forecast.deliverables --disease chikungunya --level city
# add --calm to any of the above for the calmer variant (-> deliverables/<track>_calm/)
```
This produces `deliverables/<disease>_<level>/submission/<track>_<season>.csv` for the four
validation seasons and the 2026/27 forecast. The **default** is the equal-season-robust forecast
(heavier upper tail, hedges a record-outbreak season); add **`--calm`** for a calmer variant
(sharper upper tail) written to `deliverables/<track>_calm/`, for a season not expected to be a
record outbreak.

### Submitting to the platform
Forecasts are registered through `mosqlient.upload_prediction` (one frame per unit), **not** by
committing CSVs. `seasonal_forecast/submit.py` slices the per-track CSVs into the per-unit frames
the API expects and uploads them:
```bash
# dry-run first (prints every planned upload, calls nothing):
uv run python -m seasonal_forecast.submit --dry-run
# validation round (4 seasons, all 4 tracks); needs API_KEY in .env + the public repo + commit:
uv run python -m seasonal_forecast.submit --phase validation --repository <owner>/3rd_imdc_<inst>_<team>
# the live 2026-2027 forecast:
uv run python -m seasonal_forecast.submit --phase forecast   --repository <owner>/3rd_imdc_<inst>_<team>
# add --calm to submit the calmer variant instead (register it as a separate model)
```

## 6. Data Usage Restriction
The leakage rule — *a season-Y forecast may use only data through EW25 of year Y, then predict
EW41 of Y through EW40 of Y+1* — is enforced **in code**, not by convention:

- `config.CUTOFF_WEEK = 25`, `SEASON_START_WEEK = 41`, `SEASON_END_WEEK = 40`.
- `data.Panel.history(uf, season)` returns observed rows **truncated at EW25 of the season's start
  year**; `Panel.target(...)` returns the EW41→EW40 weeks to predict (case values masked).
  Models receive *only* `history(...)`; they never see the target weeks.
- Every model forecasts the **whole season at once** (no rolling/recursion that would peek at
  observed future weeks). Any external covariate is likewise cut at EW25 and the future filled from
  a weekly climatology (`features/climate.py`). The contract is documented in
  `seasonal_forecast/MODEL_GUIDE.md`.

## 7. Predictive Uncertainty
Each model emits the median (`pred`) plus the nested **50/80/90/95 %** predictive intervals from its
own native quantiles. The seasonal baseline and several members carry a heavy log-space **Student-t
upper tail** to hedge rare high-incidence (outbreak) weeks. The **stack** Vincentizes
(quantile-averages) the members with LOSO-fit non-negative weights; nesting and non-negativity are
enforced and validated in `wis.py`.

## 8. References
- IMDC 2026 challenge: https://sprint.mosqlimate.org/ · rules: https://sprint.mosqlimate.org/instructions/
- Submission template: https://github.com/Mosqlimate-project/imdc_template_2026
- `mosqlient` client: https://github.com/Mosqlimate-project/mosqlimate-client
- Bracher, Ray, Gneiting & Reich (2021), *Evaluating epidemic forecasts in an interval format*,
  PLOS Comput. Biol. 17(2): e1008618. https://doi.org/10.1371/journal.pcbi.1008618 (WIS).
