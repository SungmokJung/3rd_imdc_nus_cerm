# Dengue & Chikungunya seasonal forecasting — IMDC 2026 (3rd Infodengue–Mosqlimate Challenge)

Probabilistic, whole-season weekly forecasts of dengue and chikungunya cases for Brazilian
states and cities. A self-contained pipeline (`seasonal_forecast/`) builds an auto-discovered
model zoo and combines per-track model stacks, backtested with leave-one-season-out validation
over the four validation seasons under the challenge's leakage rule. Forecasts are uploaded to
the platform with `mosqlient` (`seasonal_forecast/submit.py`).

> Schema: 9 quantiles (median + nested 50/80/90/95 % intervals), weekly Sunday dates, the
> **EW41 → EW40** next-season horizon, scored by the **Weighted Interval Score (WIS)**.
> **Leakage rule:** a season-Y forecast uses only data through **EW25 of year Y**.
> Reproducible Python via **`uv`**.

---

## 1. Team and Contributors

- **Team:** NUS-CERM
- **Institution:** Centre for Epidemic Research and Modelling, National University of Singapore (NUS)
- **Contributors:**
  - Sung-mok Jung (NUS) - sungmok@nus.edu.sg
  - Swapnil Mishra (NUS)
  - Angkana T. Huang (NUS)
  - Bimandra Adiputra Djaafara (NUS)
  - Rhys Earl (NUS)
  - Yeonsu Lee (NUS)
  - Hannah E. Clapham (NUS)

## 2. Repository Structure
```
seasonal_forecast/            the forecasting pipeline
  config.py                   all constants + hyperparameters (schema, geography, leakage rule, model HPs)
  calendar_utils.py           MMWR epiweek <-> Sunday date, season generation (handles 53-week years)
  data.py                     (disease, level) panel builder + leakage-safe accessors (cuts history at EW25)
  splits.py                   the 4 validation seasons + the 2026/27 forecast window
  wis.py                      WIS scoring + constraint validation (nesting + non-negativity)
  features/                   climate, spatial (adjacency/macroregion), extra (St/relR0/ocean/afya/episcanner)
  models/                     auto-discovered model zoo (one file = one model); see MODEL_GUIDE.md
  evaluate.py / run.py        backtest harness + CLI WIS leaderboard
  deliverables.py             writes the per-track forecast CSVs
  plots.py                    per-unit fan charts of forecasts vs observations
  submit.py                   uploads forecasts to mosqlimate.org via mosqlient
scripts/                      data refresh (2026 mid-season update merge)
deliverables/                 per-track forecast CSVs (the submission for each track)
data/                         raw challenge CSVs (gitignored; download from the Mosqlimate FTP)
```

## 3. Libraries and Dependencies
Managed with `uv`. Core install is light; heavier model families and the platform client are
optional extras (each model imports its backend lazily and degrades gracefully if absent):
```bash
uv sync                          # core (numpy, pandas, polars, scipy, sklearn, statsmodels, matplotlib, ...)
uv sync --extra deep             # torch (backend for the TimesFM-3 member)
uv sync --extra foundation       # TimesFM (time-series foundation model)
uv sync --extra submit           # mosqlient (upload forecasts to the platform)
```
> **License note (TimesFM-3, research use):** the state-track stacks include the `timesfm`
> member — Google's TimesFM 3.0 (`google/timesfm-3.0-pytorch`), whose weights are distributed
> under Google's **TimesFM Non-Commercial License v1.0** (research / non-production use only).
> Our use qualifies: non-commercial academic research for a public-health forecasting challenge.
> Anyone reusing this pipeline commercially should drop `timesfm` from the stack (per-track
> members live in `deliverables.CHALLENGE_MEMBERS`); all other members are our own code under
> the repo license.

## 4. Data and Variables
Raw files live in `data/` (gitignored; download from the Mosqlimate FTP — https://sprint.mosqlimate.org/data/).
The challenge scores **probable** cases (Infodengue `casprov`). `data.py` aggregates
municipality-level case data to the modelling unit — **state** (sum the member geocodes) or
**city** (select the target geocodes, `config.DENGUE_CITY` / `config.CHIK_CITY`) — and builds a
unified weekly panel: cases (the target), population (for incidence), and, via `features/`,
population-weighted climate, spatial structure (state land-border adjacency + macroregion), and
the optional external sources (susceptibility St/Stk, weekly relR0, ENSO/IOD/PDO, Afya, EPISCANNER).

- **Targets / units** are fixed by the challenge and listed in `config.py`
  (`TARGET_UFS` — 26 states excl. Espírito Santo; `DENGUE_CITY` — 15 cities; `CHIK_CITY` — 10 cities).
- **Pre-processing** (aggregation, incidence, climate weighting, leakage cut) is in `data.py`
  and `features/`. The 2026 mid-season data update (cases/climate through EW25 2026) is merged
  by `scripts/merge_2026_update.py`.
- **Variable selection** was decided by leave-one-season-out backtesting. Only
  organizer-provided and open, all-Brazil sources are used, per challenge rules.

## 5. Model Training
The forecaster is a per-track **stack** of model-zoo members, combined either by a WIS-optimal
quantile average (**Vincentization**; non-negative weights fit leave-one-season-out, L2-shrunk
to a tail-leaning prior) or by the **per-quantile median** across members. The shipped per-track
stacks (`seasonal_forecast/deliverables.py` → `CHALLENGE_MEMBERS`):

| track | members | combiner |
|---|---|---|
| dengue_state (mandatory) | timesfm, renewal_st, spatial_gam | median |
| chikungunya_state | timesfm, structural_ts, renewal_st | vincent (λ=500, upper_sharpen 0.8) |
| dengue_city | renewal_st, structural_ts, negbin | median |
| chikungunya_city | renewal_st, structural_ts | vincent (λ=2000) |

Main members (all in `models/`, all obeying the MODEL_GUIDE leakage contract):
- **renewal_st** — susceptibility-depletion renewal model: a mechanistic-statistical hybrid
  (generation-interval convolution, an R0 profile anchored to the climatological curve,
  susceptible depletion from the St/Stk estimates, Negative-Binomial observation noise;
  quantiles from Monte-Carlo trajectories).
- **timesfm** — Google's TimesFM-3 foundation model, zero-shot per state with leakage-safe
  climate covariates (state tracks). See the license note in §3.
- **spatial_gam** — ridge-penalised additive model on log-incidence, pooled across states:
  a periodic-spline annual cycle with macroregion deviations, state intercepts, and a
  pre-season spatial covariate (own + land-border-neighbour early-season activity), with a
  two-piece Gaussian/Student-t predictive law for an honest heavy upper tail.
- **structural_ts** — per-state structural (state-space) time-series model: a local linear
  trend plus a stochastic trigonometric seasonal, Kalman-smoothed, with the level
  re-anchored to recent pre-season activity for the long open-season horizon.
- **negbin** — harmonic Negative-Binomial GLM: a Fourier seasonal basis plus a damped
  calendar trend with a population offset; predictive draws combine coefficient
  uncertainty with NB2 overdispersion so the spread grows with the level.

Hyperparameters live in `config.py`; per-track stack composition is in
`seasonal_forecast/deliverables.py` (`CHALLENGE_MEMBERS`). Train, score, and write forecasts:
```bash
uv run python -m seasonal_forecast.run --models stack                                   # WIS backtest, dengue-state stack
uv run python -m seasonal_forecast.deliverables   --disease dengue      --level state   # mandatory track
uv run python -m seasonal_forecast.deliverables   --disease chikungunya --level state
uv run python -m seasonal_forecast.deliverables   --disease dengue      --level city
uv run python -m seasonal_forecast.deliverables   --disease chikungunya --level city
uv run python -m seasonal_forecast.plots          --disease dengue      --level state   # fan charts
```
This produces `deliverables/<disease>_<level>/submission/<track>_<season>.csv` for the four
validation seasons and the 2026/27 forecast.

### Submitting to the platform
Forecasts are registered through `mosqlient.upload_prediction` (one frame per unit), **not** by
committing CSVs. `seasonal_forecast/submit.py` slices the per-track CSVs into the per-unit
frames the API expects and uploads them:
```bash
# dry-run first (prints every planned upload, calls nothing):
uv run python -m seasonal_forecast.submit --dry-run
# validation round (4 seasons, all 4 tracks); needs API_KEY in .env + the public repo + commit:
uv run python -m seasonal_forecast.submit --phase validation --repository <owner>/3rd_imdc_<inst>_<team>
# the live 2026-2027 forecast:
uv run python -m seasonal_forecast.submit --phase forecast   --repository <owner>/3rd_imdc_<inst>_<team>
```

## 6. Data Usage Restriction
The leakage rule — *a season-Y forecast may use only data through EW25 of year Y, then predict
EW41 of Y through EW40 of Y+1* — is enforced **in code**, not by convention:

- `config.CUTOFF_WEEK = 25`, `SEASON_START_WEEK = 41`, `SEASON_END_WEEK = 40`.
- `data.Panel.history(uf, season)` returns observed rows **truncated at EW25 of the season's
  start year**; `Panel.target(...)` returns the EW41→EW40 weeks to predict (case values masked).
  Models receive *only* `history(...)`; they never see the target weeks.
- Every model forecasts the **whole season at once** (no rolling/recursion on observed future
  weeks). External covariates are likewise cut at EW25, with the future filled from a weekly
  climatology or the organizer-provided seasonal climate forecasts (`features/climate.py`).
  The contract is documented in `seasonal_forecast/MODEL_GUIDE.md`.

## 7. Predictive Uncertainty
Each model emits the median (`pred`) plus the nested **50/80/90/95 %** predictive intervals from
its own native quantiles — Monte-Carlo trajectory ensembles (renewal_st, negbin), zero-shot
quantile heads (timesfm), or two-piece predictive laws with a heavy Student-t upper tail
(spatial_gam) that hedge rare high-incidence outbreak weeks. The **stack** combines member quantiles per track —
per-quantile **median** on the dengue tracks, **Vincent** quantile average with LOSO-fit
non-negative weights on the chikungunya tracks — with a per-track upper-tail sharpening toward
the median calibrated by backtesting. Nesting and non-negativity are enforced and validated in
`wis.py`.

## 8. References
- IMDC 2026 challenge: https://sprint.mosqlimate.org/ · rules: https://sprint.mosqlimate.org/instructions/
- Submission template: https://github.com/Mosqlimate-project/imdc_template_2026
- `mosqlient` client: https://github.com/Mosqlimate-project/mosqlimate-client
- TimesFM (Google Research): https://github.com/google-research/timesfm — TimesFM-3.0 weights
  (`google/timesfm-3.0-pytorch`) under the TimesFM Non-Commercial License v1.0 (see §3).
- Bracher, Ray, Gneiting & Reich (2021), *Evaluating epidemic forecasts in an interval format*,
  PLOS Comput. Biol. 17(2): e1008618. https://doi.org/10.1371/journal.pcbi.1008618 (WIS).
