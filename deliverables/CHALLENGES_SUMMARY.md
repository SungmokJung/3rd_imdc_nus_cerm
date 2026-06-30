# All challenges — summary (dengue & chikungunya, state & city)

The clean `seasonal_forecast/` pipeline is generalised to **(disease × level)**, so the same
WIS-optimal stack runs on every IMDC challenge. Each `deliverables/<disease>_<level>/` folder
holds the submission CSVs (4 validation tests + 2026/27 forecast, all target units, columns
`uf,date,lower_95…pred…upper_95`), the per-season validation fan-chart grids, the per-unit
overlay (`per_state_forecasts.png`), and the WIS-by-season bar. WIS = equal-season average.

## Leaderboard per challenge

The optional challenges were **tuned per challenge** (branch `tune-optional-challenges`): each
agent ran an honest leave-one-season-out lam-sweep + member ablation, rejected N=4-overfit gains,
and targeted cov95 ≈ 0.95. The tuned configs (members, stack-shrinkage `lam`):

| challenge | units | tuned stack (members · lam) | WIS (was → now) | cov95 (was → now) |
|---|---|---|---|---|
| **dengue · state** (mandatory) | 26 UF | fit-max 6m (str,gam,clim,chr,base,adl) · λ8000 | 949.5 → **941.7** | 0.97 |
| **chikungunya · state** | 26 UF | chronos, structural_ts · λ500 | 77.6 → **65.7** (−15%) | 0.98 → 0.97 |
| **dengue · city** | 15 cities | negbin, structural_ts · λ4000 | 105.0 → **99.9** (−5%) | 0.91 → **0.96** |
| **chikungunya · city** | 10 cities | structural_ts, climate, ds_tail30 · λ2000 | 29.4 → **29.0** | 0.83 → **0.93** |

`ds_tail30` is a heavier-tail variant (lifts the low-count chik-city coverage). WIS scales differ
by orders of magnitude across challenges (chik/cities have far fewer cases), so absolute scores
are not comparable across challenges. **Key tuning finding: fewer is better** — every optional
challenge's best stack is 2–3 members; the dengue-state-tuned 7-member sets carried under-covered
or inert members. The coverage fixes came mostly from *pruning* under-covered members, not adding
tails (except chik-city, which needed `ds_tail30`).

## What's shared vs challenge-specific
- **Shared backbone:** the per-unit models (`seasonal_baseline` with a log-Student-t tail,
  `negbin`, `structural_ts`, `dynamic_scaling`, `chronos`, `adaptive_latent`) work on *any*
  unit using only that unit's own case history + calendar + population. `structural_ts` is the
  most reliable single model everywhere (best/near-best on all four).
- **State-only:** the **spatial** model (`spatial_gam`) needs the state-adjacency graph, so it
  is used at state level only (it errors on city geocodes). `climate` uses each state's weather
  (cities reuse their parent state's climate). The dengue-specific feature models
  (`gbm_epi` = episcanner, `adaptive_latent` = susceptibility/relR0) are kept where they help.
- The mandatory **dengue-state** challenge ships a **fit-max 6-member stack** (drop `gbm_epi` +
  `negbin`, keep `chronos`), chosen by **11-season leave-one-season-out (2014-2024)** robustness
  rather than the 4-season backtest — the 4-season "winners" were overfits to the lone 2023-24
  outbreak fold and fit normal years worse. Keeps `negbin` only as an explicit outbreak-insurance
  alternative (the prior 8-member default). The optional challenges use their per-challenge tuned
  2–3 member stacks (table above).
- **Coverage (now fixed by tuning):** the optional challenges were previously under-covered
  (dengue-city cov95 0.91, chik-city 0.83); per-challenge member selection (+ the `ds_tail30`
  heavier-tail variant for chik-city) lifted them to 0.96 / 0.93.

## Dengue ↔ Chikungunya interaction (honest study)
Both diseases share the *Aedes aegypti* vector, so we tested whether one helps forecast the
other (within-state, 26 states × 2015-2024):

- **Co-occurrence: yes.** Contemporaneous within-state corr(log dengue, log chik) = **+0.40** —
  they rise together (shared vector + climate).
- **Timing:** dengue peaks ~week 15 (mid-April), chikungunya ~week 18 (early May) — **dengue
  leads chik by ~3 weeks** nationally.
- **Forecasting value: limited** (leave-one-season-out, the honest test):
  - chik[Y-1] → dengue[Y] corr = **-0.54** (prior-year chik *anti*-predicts dengue — an
    intriguing competition / alternating-cycle signal, but risky to use on its own),
  - dengue[Y-1] → chik[Y] = +0.18 (weak),
  - the strong links (+0.29…+0.35) are **same-season**, hence *not usable* at the EW25 cutoff.

**Verdict:** the two diseases genuinely co-occur and dengue slightly leads, but using one to
*forecast* the other adds little robust, leakage-safe signal beyond the shared climate the
models already exploit — the only out-of-sample cross-signal is weak (dengue→chik) or negative
(chik→dengue). Not adopted as a covariate; the negative chik→dengue link is flagged for future
study (possible cross-protection), not baked in without more validation.
