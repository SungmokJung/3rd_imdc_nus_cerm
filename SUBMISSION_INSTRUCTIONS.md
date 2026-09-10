# IMDC 2026 — Final submission instructions (2026-09-10)

Everything is ready. This file is the exact handoff: what to push, what to run, what to expect.

## What you have

- `imdc2026_nus-cerm_submission_20260910.zip` (repo root) — the complete, verified working tree:
  full source (`seasonal_forecast/`, `scripts/`), `pyproject.toml` + `uv.lock`, `README.md`,
  all 20 submission CSVs under `deliverables/`.
  Excluded by design: `.env`, `.venv/`, raw GB-scale data (`data/`, `new_data_imdc_2026/`),
  caches, figures. No secrets inside.
- All 20 CSVs (4 tracks × 5 seasons) pass the full schema check: correct units
  (26 states / 15 dengue cities / 10 chik cities), Sunday dates, EW41→EW40 grid
  (53 weeks for 2025-26 — 2025 has an EW53), nested non-negative quantiles, no gaps/NaNs.

## Final per-track models (each track has its own strategy, chosen by honest LOSO backtest)

| Track | Members | Combiner | LOSO WIS (old → new) | Baseline |
|---|---|---|---|---|
| dengue_state | timesfm, renewal_st, spatial_gam | per-quantile median | 1012.8 → **839.1** | 1071.0 |
| chikungunya_state | timesfm, structural_ts, renewal_st | Vincent (weighted), sharpen 0.8 | 66.3 → **64.1** | 112.1 |
| dengue_city | renewal_st, structural_ts, negbin | per-quantile median | 104.4 → **101.5** | 122.0 |
| chikungunya_city | renewal_st, structural_ts | Vincent (weighted) | 28.7 → **25.0** | 28.6 |

## Steps — in order

1. **Replace the competition repo content** with this zip:
   ```bash
   cd ~/Documents/GitHub/3rd_imdc_nus_nus-cerm
   git rm -r --quiet . ; git clean -fdx --exclude=.env   # optional: start clean, keeps .env
   unzip -o ~/Documents/GitHub/dengue-forecasting-challenge/imdc2026_nus-cerm_submission_20260910.zip
   ```
2. **Commit and push** (the platform requires the commit hash to exist publicly):
   ```bash
   git add -A && git commit -m "IMDC 2026 final: refreshed data to EW25 2026 + per-track stacks (timesfm/renewal_st/...)" && git push
   git rev-parse HEAD   # this is the commit the upload will reference
   ```
3. **Make sure `.env` has `API_KEY`** (your Mosqlimate platform key) in that repo.
4. **Dry-run, then live upload** (from the competition repo, after push):
   ```bash
   uv sync --extra submit
   uv run python -m seasonal_forecast.submit --phase forecast --dry-run
   uv run python -m seasonal_forecast.submit --phase forecast --repository <owner>/3rd_imdc_nus_nus-cerm
   ```
   Expected: **77 uploads** (26 dengue_state + 15 dengue_city + 26 chikungunya_state + 10 chikungunya_city),
   disease codes A90 / A92.0, adm_level 1 for states / 2 for cities, `case_definition="probable"`.
5. Validation-season re-upload (`--phase validation` or `--phase all`) is optional — that deadline
  (2026-07-01) has passed; try only if the platform still accepts them. The forecast upload is the
  one due **2026-09-10**.

## Reproducing the forecasts from scratch (not needed for the upload)

```bash
uv sync --extra foundation   # TimesFM-3 (needed by both state-track stacks); ~1.3 GB weights download once
uv run python -m seasonal_forecast.deliverables --disease dengue --level state   # ...and the other 3 tracks
uv run python -m seasonal_forecast.run --models stack                            # dengue_state leaderboard
uv run python -m seasonal_forecast.plots --disease dengue --level state          # fan-chart figures
```

Notes: TimesFM-3 weights are under a non-commercial research license (fine for this challenge — see
README §3). Data is not in the zip; re-download from the Mosqlimate FTP and re-run
`scripts/merge_2026_update.py` if panels must be rebuilt. Submission CSVs alone are sufficient for the upload.
