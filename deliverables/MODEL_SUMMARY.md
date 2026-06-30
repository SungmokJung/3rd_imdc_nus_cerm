# Final model summary — IMDC mandatory dengue-state challenge

Branch `clean-baseline`. Self-contained pipeline `seasonal_forecast/`. 26 UFs (Espírito Santo
excluded). Metric = **Weighted Interval Score (WIS)**, reported as the **equal-season average**
across the four validation tests (the challenge's "WIS across the 4 tests"; pooled-over-weeks
is also tracked but is not the scoring convention).

---

## 1. The shipped model: robustness-selected **stack** (fit-max 6m)

A **Vincentization ensemble** (weighted average of the nine quantiles) of **6 members**, L2-shrunk
toward a tail-leaning prior (`lam=8000`). Weights are non-negative, sum to 1, fit to **minimise WIS
leave-one-season-out (LOSO)**: for a validation season the weights come only from the *other* three
seasons (honest); the live 2026/27 forecast uses all-season weights.

**Performance (4-season validation):** equal-season WIS **941.7** · calm-season WIS **369.6** (mean
of the 3 non-outbreak seasons, **−6.6%** vs the prior 8-member default's 395.8) · 95% coverage **0.97**.
Per season: 2022-23 = **368**, 2023-24 = **2658** (outbreak), 2024-25 = **505**, 2025-26 = **235**.

| weight | member | role | key inputs/features |
|---|---|---|---|
| 0.24 | **structural_ts** | best calm **fit** | per-state state-space (local-linear trend + stochastic annual seasonal); level re-anchored to the recent 13 wk; recent level pooled to macroregion; Student-t(df 2.5) upper tail |
| 0.19 | **spatial_gam** | smooth calm fit | additive splines: periodic woy + smooth trend + macroregion effect + **neighbour** pre-season incidence; Ridge on log-incidence |
| 0.18 | **climate** | climate-driven fit | per-state Ridge: Fourier(woy) + climate (temp/precip/humidity) at lags 2/4/8/12 wk + trend + recent-level anchor |
| 0.16 | **adaptive_latent** *(structural-epi)* | calm fit, diverse view | latent profile (cases / St) × forecast-year St × relR0 ratio × momentum (12-wk, decayed 0.95/wk); mixed 0.70·median+0.35·mean point; 1+0.015·weeks horizon widening |
| 0.14 | **seasonal_baseline** | robust floor + tail | per-week-of-year historical case quantiles (pooled ±2 wk) + log-space Student-t(df 3) tail |
| 0.10 | **chronos** | diversity + tail hedge | Chronos-Bolt foundation model, zero-shot, univariate log1p series + outer-tail extrapolation |

**Why this 6-member set (11-season robustness, not the 4-season backtest).** Selecting members on
the 4 validation seasons is dominated by the single 2023-24 outbreak (~69% of the equal-season
average) and overfits: an exhaustive 247-subset sweep's "winners" (e.g. `nb+clim+chr+adl`, WIS 920)
win that one fold but fit *every normal year worse*. We instead ranked candidate sets by honest
**leave-one-season-out across 11 seasons (2014-2024)** — a mix of one record outbreak, ~6 moderate
years and 3 genuinely low years. There this set is the most robust: it **beats the prior 8-member
default in 7 of 11 seasons** (geometric-mean WIS ratio 0.982), is the sharpest on every calm year,
and coverage holds (cov95 0.93 even in the 2023-24 outbreak). Two members were dropped:

* **gbm_epi** (episcanner GBM) — sharp standalone calm fit but *narrow* intervals; in the blend it
  under-hedges and its calm role is redundant with structural_ts/spatial_gam. Dropping it helps.
* **negbin** — the principled NB2 outbreak hedge. Dropping it costs ~+2.4% WIS on the *record*
  outbreak only; the chronos + seasonal_baseline + structural Student-t tails keep cov95 at 0.93
  there, so on the 10/11 non-record seasons the sharper fit wins. (negbin's structural level-scaling
  tail is still the safer choice if you expect an **unprecedented** outbreak — see note below.)

chronos, by contrast, is **load-bearing across years** (dropping it — the originally-proposed cut —
is robustly *worse*, beating the default in only 1/11 seasons).

**Outbreak hedge, tested.** Upper-tail widening (inflate only quantiles above the median) was swept
on the 11-season LOSO to try to recover negbin's outbreak protection without its calm-season cost.
It only **slides along the calm↔outbreak frontier** (no free lunch): a tiny g≈1.1 reaches outbreak
parity but forfeits the typical-year edge, larger g is strictly worse. So we ship plain (g=1).
Artifacts: `outputs/robust_summary.csv`, `outputs/robust_widen_sweep.csv`, the per-model fan plots
in `deliverables/dengue_state/member_fans/`.

**Trade-off / insurance.** If you weight the risk of an **unprecedented** 2026-27 outbreak (bigger
than 2023-24) heavily, keep the prior 8-member default (or add negbin back): its structural tail
*extrapolates* beyond the observed range in a way 11-season LOSO cannot reward. The premium is ~1.8%
worse expected WIS in a typical year.

---

## 2. Full leaderboard (equal-season WIS / calm_wis)

| model | WIS | calm_wis | note |
|---|---|---|---|
| **stack (SHIPPED, fit-max 6m)** | **941.7** | **369.6** | 11-season-robust set: drop gbm_epi+negbin, keep chronos; lam 8000 |
| stack (prior 8-member default) | 949.5 | 395.8 | the previous ship; outbreak-insurance alternative (keeps negbin) |
| stack (4-season WIS-min, overfit) | 920.0 | 443.8 | `nb+clim+chr+adl`: wins the 1 outbreak fold, worst-but-2 across 11 seasons — rejected |
| adaptive_latent | 1033 | 396 | structural-epi (St latent + momentum); good calm fit, under-hedges outbreak (cov95 0.82) standalone |
| negbin | 953.8 | ~502 | heavy-tail count model |
| climate_fc | 959.4 | ~456 | climate + forecasted climate (~+1% only) |
| climate | 967.3 | 473 | climate + seasonality |
| dynamic_scaling | 1009 | 538 | intensity-factor scaling |
| seasonal_baseline | 1025.4 | 485 | per-woy quantiles + Student-t tail |
| structural_ts | 1060 | **342** | best *single* calm fit |
| spatial_car | 1086 | 358 | BYM2/ICAR graph |
| spatial_gam | 1016 | 359 | smooth additive |
| spatial_gbm | 1193 | 361 | GBM + spatial |
| spatial_hier | 1099 | 361 | Bayesian macroregion pooling |
| gbm_epi | 1176 | **321** | GBM + episcanner (best calm GBM) |
| chronos (Bolt zero-shot) | 1105 | — | foundation, univariate |
| chronos2_finetune | 1126 | — | Chronos-2 fine-tuned |
| chronos2_fewshot | 1135 | — | Chronos-2 few-shot |
| chronos2_cov | 1179 | — | Chronos-2 + covariates |
| xgb | 1187 | — | plain GBM |
| gp | 2406 | — | Gaussian process |

*Single good-fit models (structural_ts, gbm_epi) have high overall WIS because they under-hedge the
outbreak; their calm fit is excellent. The stack combines calm fit (spatial/structural) with the
outbreak hedge (negbin).*

---

## 3. What has NOT worked — and why

### Data sources rejected
| source | verdict | evidence |
|---|---|---|
| **ocean (ENSO/IOD/PDO @ EW25)** | ❌ **mirage** | a climate ridge with it hit WIS 882 (looked like it beat the stack) but it's **N=4 overfit** — a single national scalar matching the 4 validation seasons by coincidence (val-only ENSO r +0.96, PDO −1.0); **15-season leave-one-out corr −0.22**. Would *hurt* the real forecast. |
| **susceptibility (St / Stk)** | ➖ neutral | −2 calm WIS (within noise); the reconstruction is backward-looking (a big outbreak depletes susceptibles, so S is low *after*). |
| **relR0** | ❌ hurts | +12 calm; it leads cases ~10 wk but the lagged-into-the-future part is climatology-filled, so it injects noise the booster can't fully suppress. |
| **afya (doctor access)** | ❌ hurts | +16 calm. |
| **forecasted climate (climate_fc)** | ➖ marginal | +1.1% calm, and only on the Oct–Dec shoulder — the seasonal forecast reaches ~6 months, never the Feb–Apr peak that dominates WIS. |

### Models rejected
| model | why out |
|---|---|
| spatial_gbm | superseded by **gbm_epi** (same model + episcanner → better calm) |
| spatial_car (BYM2/ICAR graph) | only a **thin ~0.8%** edge over macroregion pooling — the full graph isn't worth the MCMC; regional grouping already captures the spatial signal |
| spatial_hier | good, but dominated by structural_ts/spatial_gam inside the stack |
| **per_state_stack** | **overfits with only N=4 seasons** — regularized per-state weights are monotone in shrinkage and converge to the global consensus (0/26 states deviate); hard per-state selection scores calm 662 |
| chronos2 (covariates / few-shot / fine-tune) | each beat its own zero-shot, but all lose to Chronos-Bolt and the baseline — **foundation models are not competitive here** |
| dynamic_scaling | the intensity factor is fooled by post-outbreak elevated early activity (anti-predictive after a peak) |
| xgb (plain), gp | under-covering / weak (gp 2406) |

### Methodology lessons
- **The 2023-24 outbreak is ~77% of the total WIS and is irreducible** — unforecastable at EW25 from
  every signal tested. You can only *hedge* it (honest heavy upper tail = `negbin` + the structural
  tails), not predict it. All achievable skill is on the 3 calm seasons.
- **Seed-stable ≠ generalizes.** The ocean model passed the run-to-run noise check yet failed
  leave-one-out across 15 seasons. With only 4 validation seasons, always confirm a gain with
  LOO across **all ~15 historical seasons** before trusting it.
- **WIS convention matters:** equal-season average (1169 in our baseline check), not pooled (1322).
