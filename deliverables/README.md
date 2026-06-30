# Deliverables — IMDC challenges (dengue & chikungunya, state & city)

One folder per challenge, each self-contained:

| folder | challenge | units | WIS (eq-season) |
|---|---|---|---|
| `dengue_state/` | **mandatory** — dengue, state | 26 UF | ~950–964 |
| `chikungunya_state/` | chikungunya, state | 26 UF | 77.6 |
| `dengue_city/` | dengue, 15 cities | 15 | 105.0 |
| `chikungunya_city/` | chikungunya, 10 cities | 10 | 29.4 |

Each `<challenge>/` contains:
- `submission/` — 5 CSVs (4 validation tests + the 2026/27 forecast), all target units, columns
  `uf, date, lower_95, lower_90, lower_80, lower_50, pred, upper_50, upper_80, upper_90, upper_95`
  (median + 50/80/90/95% intervals); Sunday dates, non-negative, nested.
- `validation_plots/` — a fan-chart grid per validation season + the 2026/27 forecast.
- `per_state_forecasts.png` — every unit's full history + median & 95% band for all 4 validation
  seasons (blue/green/orange/red) and 2026/27 (purple), with the observed drawn in each window.
- `wis_by_season.png` — mean WIS per validation season.

See **`CHALLENGES_SUMMARY.md`** for the per-challenge model composition and the dengue↔chikungunya
interaction study, and **`MODEL_SUMMARY.md`** for the full dengue-state model details + what didn't work.

Regenerate any challenge:
```
uv run python -m seasonal_forecast.deliverables   --disease <dengue|chikungunya> --level <state|city>
uv run python -m seasonal_forecast.per_state_plots --disease <dengue|chikungunya> --level <state|city>
```
