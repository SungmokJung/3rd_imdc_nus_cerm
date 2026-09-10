"""Susceptibility-depletion renewal forecaster ("renewal_st").

A mechanistic-statistical hybrid: weekly incidence evolves as a **renewal process**
whose effective reproduction number is modulated by *susceptibility depletion*.

Model (per forecast unit, per season)::

    Lambda_t = sum_k g_k * mu_{t-k}                   # generation-interval convolution
    lam_t    = R0_clim(woy_t) * m_t * (S_t / S0) * (Lambda_t + iota_t) * L * restore_t
    y_t      ~ NegBin(lam_t, r)                       # overdispersed observation noise
    S_{t+1}  = S_t - KAPPA * lam_t                    # susceptible depletion (count space)
    restore_t = exp(-RESTORE * log(mu_{t-1} / anchor_{t-1}))   # pullback toward the ray

where ``mu`` is the latent mean trajectory, ``m_t`` the analogue season's shape anomaly
(+ AR(1) process noise), ``L`` the trajectory's season-level x susceptibility multiplier
(incidence space), and the anchor ray is ``c(woy) x L x (S_t / S0)``.

* **Generation interval** ``g``: discrete gamma (mean ``GEN_MEAN`` = 2.5 wk, sd 1.0 wk)
  over delays 1..6 wk — dengue's serial interval (intrinsic incubation ~1 wk + extrinsic
  ~1-2 wk + reporting week) weekly-discretised. The same kernel is used for chikungunya
  (similar ~2-3 wk serial interval).
* **Anchored R0 climatology** (the key estimator): ``c(woy)`` = the historical median
  incidence curve (pooled +/-``CURVE_POOL`` weeks), and ``R0_clim(w) = c(w) / (g * c)(w)``
  — the reproduction profile *of the climatological curve itself*. By construction the
  deterministic recursion with anomaly ``m = 1`` reproduces the typical season exactly,
  so the median trajectory is anchored to climatology and anomalies (not estimator bias)
  drive deviations. A raw per-week ratio estimator (y_t/Lambda_t) was tried first and
  compounds its upward bias over the ~12-week growth phase (median season totals came out
  1.3-2.6x too high); the anchored profile fixes that by construction.
* **Susceptibility ``S``** (dengue): from ``Stk.csv`` — the per-(state, year, serotype)
  susceptible fraction, aggregated as ``max_k S_k`` (the most-invadable serotype carries
  the outbreak potential); leakage-safe by construction (latest year <= min(issue, 2024)).
  Only the *relative* level ``S_rel = S / mean(S_hist)`` is identifiable, so absolute
  scale cancels. Chikungunya has a single serotype and no Stk: susceptibility is instead
  estimated mechanistically as a continuous weekly series from the observed trailing
  attack rate, ``S(t) = exp(-KAPPA * cases(t-3yr..t) / N)`` (durable immunity).
* **Scenarios** (block bootstrap over historical seasons): each trajectory draws one
  historical season and applies its log-incidence anomaly, split into a *level* (season
  median, applied in incidence space with gain ``LEVEL_AMP`` — a sustained level anomaly
  would compound over the ~12-week growth phase if applied to R, far exceeding the
  observed inter-season variance) and a *shape* (timing) residual applied to R in full,
  plus a bounded AR(1) process noise on R and a lognormal jitter on the susceptibility
  level. Seasons before the disease was *established* in the unit (e.g. pre-2014
  chikungunya) are excluded — they are structural zeros, not quiet-transmission analogues
  — and seasons are drawn with weight ``exp(-|log S_season - log S_forecast| / TAU_S)``
  (susceptibility-matched analogues; ~uniform for dengue where Stk moves slowly, real
  for chikungunya cities with large attack-rate swings). When history contains an
  outbreak season the upper tail inherits it honestly, and a body-matched Student-t
  refit (``TAIL_DF``, sigma capped by ``TAIL_SIG_CAP``) keeps the far upper quantiles
  heavy enough for city-scale boom-bust (observed up to ~90x the median season).
* Optional **relR0 modulation**: when the (currently absent) weekly relR0 file exists,
  weeks within the entomological lead (~10 wk) of the cutoff are multiplied by the
  *observed* relR0 anomaly (leakage-safe: relR0 at week t-10 is known at the cutoff for
  the first ~10 simulated weeks); deeper weeks get the climatology ratio (~1). With the
  file missing this is a verified no-op fallback.

Forecasts simulate ``N_TRAJ`` trajectories over the target season (EW41→EW40) and take
empirical quantiles per target week (``from_samples``). Trajectories are initialised on
the climatological ray (``c x level x depletion``); the observed incidence level at the
cutoff is deliberately NOT carried forward as momentum — the linear recursion preserves
any multiple of ``c``, and empirically a huge in-flight season is followed by a *smaller*
one (immunity), so the only current-year signal entering the season is the susceptibility
depletion bookkeeping: the observed in-flight season (EW41(Y-1)→EW25(Y)) plus a
deterministic climatological bridge over the unobserved EW26-40 gap deplete the
``Stk``-based reservoir entering the season. Incidence is capped at ``CAP_WEEK_FRAC`` of
the population and the depletion floor ``S >= 0`` self-limits every trajectory (max season
attack rate ~ S0 / KAPPA of the population), so no numeric blowup.

HONEST NOTE: St/Stk is backward-looking (ends 2024) and its year-over-year relative
signal is small (S_rel ~ 0.96-1.09 across the validation issues); the relR0 file is
currently absent from the repo (the modulation path is a verified no-op fallback). The
measured WIS skill vs the seasonal baseline (dengue_state 1027 vs 1110; chik_state 85 vs
140; dengue_city 130 vs 135; chik_city 27 vs 29, equal-season means over the four
validation seasons) comes mostly from (a) the in-flight-season susceptibility depletion —
ablating KAPPA to 0 costs ~700 WIS on dengue_state (1749 vs 1054) — and (b) the analogue
bootstrap with the restoring-force-anchored renewal dynamics; the Stk level itself is a
minor term. Hyperparameters were tuned on the four validation seasons (RESTORE, LEVEL_AMP
per disease, MULT_CAP, KAPPA) — the dengue/chik LEVEL_AMP split is the only
disease-conditional knob beyond KAPPA.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from epiweeks import Week
from scipy.stats import gamma as gamma_dist
from scipy.stats import norm, t as tdist

from ..config import QUANTILE_LEVELS, UF_CODE_TO_ABBR
from .base import ForecastModel, from_samples, quantile_frame

try:  # the extra-source providers are optional: missing raw files must not kill the model
    from ..features.extra import _ST_LAST_YEAR, _load_relr0, _load_stk
except Exception:  # pragma: no cover
    _ST_LAST_YEAR = 2024
    _load_stk = _load_relr0 = None


def _mmwr_range(start: int, end: int) -> list[int]:
    """Contiguous MMWR epiweeks (YYYYWW) from ``start`` to ``end`` inclusive."""
    w = Week(start // 100, start % 100, system="CDC")
    e = Week(end // 100, end % 100, system="CDC")
    out = []
    while w <= e:
        out.append(w.year * 100 + w.week)
        w += 1
    return out


class RenewalStModel(ForecastModel):
    name = "renewal_st"

    # --- simulation -------------------------------------------------------------
    N_TRAJ = 600               # Monte-Carlo trajectories per (unit, season)
    SEED = 20260908            # base seed; per (disease, level, uf, season) via crc32
    # --- generation interval (discrete gamma, weekly) ----------------------------
    GEN_MEAN = 2.5             # weeks — dengue serial interval ~2-3 wk
    GEN_SD = 1.0
    GEN_K = 6                  # truncate the kernel at this many weekly delays
    # --- anchored climatological curve / R0 profile -------------------------------
    CURVE_POOL = 2             # pool +/- this many weeks-of-year for the median curve
    SPARSE_MEAN_W = 0.25       # where the woy median is 0, fall back to this x the mean
    R0_MAX = 6.0               # clip on the climatological reproduction profile
    CURVE_MIN_ABS = 2.0        # a woy counts as a transmission week if c(woy) >= this ...
    CURVE_MIN_PER_CAP = 2e-7   # ... or this fraction of population, whichever is larger
    MIN_CURVE_WEEKS = 20       # below this many transmission weeks, borrow the state profile
    # --- susceptibility / depletion ----------------------------------------------
    KAPPA = {"dengue": 8.0, "chikungunya": 3.0}   # true infections per reported case
    CHIK_RECENT_WEEKS = 156    # window for the chikungunya S0 attack-rate estimate
    S0_FLOOR = 0.05            # susceptibility never starts below this fraction
    SIGMA_S = 0.10             # lognormal jitter on the forecast-year S level (incidence space)
    TAU_S = 0.5                # analogue-sampling temperature: weight seasons by how their
                               # susceptibility context matches the forecast year's (log units)
    TAIL_DF = 3.0              # Student-t heavy UPPER tail refit at the upper quantiles
                               # (elementwise max with the empirical tail; None = off)
    TAIL_SIG_CAP = 1.3         # cap on the refit's log-body sigma (the sim's own IQR is
                               # already wide; refitting an uncapped df=3 tail on top of it
                               # squares the spread and explodes the far quantiles)
    # --- scenario anomalies ---------------------------------------------------------
    LEVEL_AMP = {"dengue": 0.9, "chikungunya": 0.3}   # gain on a season's level anomaly
                               # (incidence space; chik levels are dominated by the
                               # non-stationary establishment trend, so they are damped)
    LEVEL_Q = 0.5              # quantile of a season's weekly residuals that defines its
                               # level (0.75 was tried to avoid off-season dilution of city
                               # outbreaks — it inflated the level-pool variance and lost)
    SHAPE_AMP = 1.0            # gain on a season's within-season timing residuals (R space)
    RESID_CLIP = 2.5           # clip on log-incidence residuals
    AR_RHO = 0.5               # AR(1) persistence of weekly process noise
    AR_SIGMA_SCALE = 0.1       # AR innovation sd = this x historical within-season scatter
    RESTORE = 0.5              # weekly restoring force toward the anchor ray (log-ratio gain)
    MULT_CAP = (0.25, 4.0)     # clip on the total R0 multiplier path
    MIN_SEASON_WEEKS = 20      # a season needs this many observed weeks to be an analogue
    # --- observation noise ---------------------------------------------------------
    NB_R_DEFAULT = 25.0        # NegBin size when the moment estimate is unavailable
    NB_R_RANGE = (8.0, 100.0)  # floor keeps week-to-week observation noise modest
    # --- numerical guards -----------------------------------------------------------
    CAP_WEEK_FRAC = 0.02       # weekly incidence cap (fraction of population)
    IMMIG_ABS = 0.05           # baseline imported cases per week
    IMMIG_REL = 0.02           # + this fraction of the woy-mean cases
    RELR0_LEAD = 10            # entomological lead of relR0 over cases (weeks)

    def __init__(self, **overrides):
        for k, v in overrides.items():
            setattr(self, k.upper() if not k.isupper() else k, v)
        self._state_profile_cache: dict = {}
        self._state_panel_cache: dict = {}

    # ------------------------------------------------------------------ pieces
    def _gen_kernel(self) -> np.ndarray:
        """Discretised gamma generation-interval pmf over delays 1..GEN_K weeks."""
        shape = (self.GEN_MEAN / self.GEN_SD) ** 2
        scale = self.GEN_SD**2 / self.GEN_MEAN
        k = np.arange(1, self.GEN_K + 1)
        g = gamma_dist.cdf(k + 0.5, shape, scale=scale) - gamma_dist.cdf(k - 0.5, shape, scale=scale)
        return g / g.sum()

    def _susceptibility(self, panel, uf: str, issue_year: int) -> tuple[dict[int, float], float, float]:
        """Return ``(S_frac by calendar year, S0_frac entering the season, S_bar)``.

        Dengue: ``max_k S_k`` from Stk per (state, year), latest <= min(issue, 2024).
        Chikungunya: no serotype-resolved susceptibility exists; S0 comes from the
        observed recent attack rate (durable immunity), history years all get S_rel = 1.
        Cities inherit their parent state's Stk series.
        """
        if panel.disease == "dengue" and _load_stk is not None:
            try:
                abbr = uf if uf in UF_CODE_TO_ABBR.values() else UF_CODE_TO_ABBR.get(int(uf) // 100_000)
                stk = _load_stk()
                g = stk[(stk.uf == abbr) & (stk.year <= min(issue_year, _ST_LAST_YEAR))]
                s_by_year = g.groupby("year")["Sk"].max().to_dict()
                if s_by_year:
                    last = max(s_by_year)
                    s0 = float(np.clip(s_by_year[last], self.S0_FLOOR, 1.0))
                    return s_by_year, s0, float(np.mean(list(s_by_year.values())))
            except Exception:
                pass
        return {}, 1.0, 1.0   # chikungunya / missing Stk: S_rel = 1, depletion still applies

    def _curve(self, y: np.ndarray, obs: np.ndarray, woy: np.ndarray) -> np.ndarray:
        """Climatological incidence curve c(woy): pooled historical median per week-of-year.

        Where the pooled median is 0 but the mean is not (sparse units with rare outbreak
        years), use ``SPARSE_MEAN_W`` x the mean so the profile keeps a small foothold.
        Returns an array indexed 1..53 (index 0 unused).
        """
        c = np.zeros(54)
        for w in range(1, 54):
            pool = np.concatenate([y[obs & (woy == ((w - 1 + d) % 53) + 1)]
                                   for d in range(-self.CURVE_POOL, self.CURVE_POOL + 1)])
            pool = pool if len(pool) else np.array([0.0])
            med = float(np.median(pool))
            c[w] = med if med > 0 else self.SPARSE_MEAN_W * float(pool.mean())
        return c

    def _fit_profile(self, y, obs, woy, year, s_rel_arr, population):
        """Fit the anchored R0 profile + per-season anomaly analogues (all <= cutoff).

        Returns ``{r0_by_woy, c_by_woy, season_shapes, season_levels, resid_sd, n_weeks}``
        or ``None`` when the unit has too little transmission to estimate anything.
        """
        c = self._curve(y, obs, woy)
        g = self._gen_kernel()
        # circular generation-interval convolution of the climatological curve (1..53 circle)
        circ = np.concatenate([c[1:], c[1:]])               # two copies of the 53-point circle
        conv = np.convolve(circ, g)                          # [t-1] = sum_k g_k * circ[t-k]
        mid = np.concatenate([[0.0], conv[:len(circ) - 1]])  # mid[t] = (g*circ)(t)
        lam_c = np.zeros(54)
        lam_c[1:54] = mid[53:106]                            # second copy = wrapped convolution
        with np.errstate(divide="ignore", invalid="ignore"):
            r0 = np.where(lam_c > 1e-6, c / np.maximum(lam_c, 1e-6), 0.0)
        r0 = np.clip(np.where(np.isfinite(r0), r0, 0.0), 0.0, self.R0_MAX)

        curve_min = max(self.CURVE_MIN_ABS, self.CURVE_MIN_PER_CAP * population)
        n_weeks = int((c[1:] >= curve_min).sum())
        if n_weeks < 5:
            return None

        # per-week log-incidence residual vs the susceptibility-adjusted climatology
        with np.errstate(divide="ignore", invalid="ignore"):
            resid = np.log(y + 0.5) - np.log(c[woy] + 0.5) - np.log(np.maximum(s_rel_arr, 1e-3))
        resid = np.clip(np.where(obs & np.isfinite(resid), resid, np.nan),
                        -self.RESID_CLIP, self.RESID_CLIP)

        # per-season analogue: level (median residual over the season) + shape path.
        # Seasons before the disease was *established* in the unit (e.g. pre-2014
        # chikungunya) are excluded: structurally-zero seasons are not quiet-transmission
        # analogues, and susceptibility-matched sampling would otherwise draw them for
        # naive populations.
        season_year = np.where(woy >= 41, year, year - 1)
        seas_tot = {s: float(y[obs & (season_year == s)].sum()) for s in sorted(set(season_year[obs]))}
        pos = np.array([v for v in seas_tot.values() if v > 0])
        est_min = max(20.0, 0.05 * float(np.median(pos))) if len(pos) else np.inf
        established = -np.inf
        for s in sorted(seas_tot):
            if seas_tot[s] >= est_min:
                established = s
                break
        shapes: list[dict[int, float]] = []
        levels: list[float] = []
        season_ids: list[int] = []
        within_scatter: list[float] = []
        for s in sorted(set(season_year[obs])):
            if s < established:
                continue
            m = obs & (season_year == s)
            if m.sum() < self.MIN_SEASON_WEEKS:
                continue
            r_s = resid[m]
            r_s = r_s[np.isfinite(r_s)]
            if len(r_s) < self.MIN_SEASON_WEEKS:
                continue
            level = float(np.quantile(r_s, self.LEVEL_Q))
            path: dict[int, float] = {}
            for w in np.unique(woy[m]):
                vals = resid[m & (woy == w)]
                vals = vals[np.isfinite(vals)]
                if len(vals):
                    path[int(w)] = float(np.mean(vals) - level)
            shapes.append(path)
            levels.append(level)
            season_ids.append(int(s))
            within_scatter.extend((r_s - level).tolist())
        # re-centre the level pool so the median analogue reproduces the median curve c
        # (a high LEVEL_Q shifts every level up; the pool median is the reference season)
        if levels:
            levels = (np.asarray(levels) - float(np.median(levels))).tolist()
        resid_sd = float(np.clip(np.std(within_scatter), 0.05, 1.0)) if within_scatter else 0.3
        return {"r0_by_woy": r0, "c_by_woy": c, "season_shapes": shapes,
                "season_levels": levels, "season_ids": season_ids,
                "resid_sd": resid_sd, "n_weeks": n_weeks}

    # ------------------------------------------------------------------ prep
    def _prepare(self, panel, season, uf: str):
        """Build all per-(unit, season) arrays. Returns a dict (or None for empty units)."""
        hist = panel.history(uf, season)
        tgt = panel.target(uf, season).sort_values("epiweek")
        if tgt.empty:
            return None
        weeks = _mmwr_range(season.train_start, int(tgt["epiweek"].max()))
        idx = {ew: i for i, ew in enumerate(weeks)}
        woy = np.array([w % 100 for w in weeks], dtype=int)
        year = np.array([w // 100 for w in weeks], dtype=int)
        y = np.zeros(len(weeks))
        obs = np.zeros(len(weeks), dtype=bool)
        for ew, cc in zip(hist["epiweek"].to_numpy(), hist["casos"].to_numpy(float)):
            i = idx.get(int(ew))
            if i is not None and np.isfinite(cc):
                y[i] = max(float(cc), 0.0)
                obs[i] = True
        cutoff_i = idx.get(season.cutoff)
        if cutoff_i is None:
            return None
        pop = tgt["population"].dropna()
        population = float(pop.iloc[-1]) if len(pop) else float(hist["population"].median())
        if not np.isfinite(population) or population <= 0:
            population = 1e6

        s_by_year, s0_frac, s_bar = self._susceptibility(panel, uf, season.start_year)
        t0 = idx[int(tgt["epiweek"].min())]                # season start (EW41 of issue year)
        t_prev0 = idx.get((season.start_year - 1) * 100 + 41, cutoff_i)  # in-flight season start
        s_week = None
        if panel.disease != "dengue":
            # chikungunya: continuous weekly susceptibility from the trailing attack rate
            # (durable immunity, single serotype): S(t) = exp(-KAPPA * cases(t-3yr..t) / N)
            kappa_c = self.KAPPA.get("chikungunya", 3.0)
            csum = np.cumsum(y)
            a = np.maximum(0, np.arange(len(y)) - self.CHIK_RECENT_WEEKS)
            prev = np.where(a > 0, csum[np.maximum(a - 1, 0)], 0.0)
            s_week = np.clip(np.exp(-kappa_c * (csum - prev) / max(population, 1.0)),
                             self.S0_FLOOR, 1.0)
            s0_frac = float(s_week[t_prev0])               # entering the in-flight season
            s_bar = float(s_week[:cutoff_i + 1].mean())
        # susceptibility entering the in-flight (previous) season — the depletion reservoir
        if s_by_year:
            s_prev_frac = float(np.clip(s_by_year.get(min(season.start_year - 1, _ST_LAST_YEAR), s0_frac),
                                        self.S0_FLOOR, 1.0))
        else:
            s_prev_frac = s0_frac
        last_s_year = max(s_by_year) if s_by_year else None

        def s_rel_of(yr: int) -> float:
            if not s_by_year:
                return 1.0
            s = s_by_year.get(yr, s_by_year[last_s_year] if yr > last_s_year else None)
            if s is None:  # year before the Stk series: use the earliest known
                s = s_by_year[min(s_by_year)]
            return float(np.clip(s, self.S0_FLOOR, 1.0) / max(s_bar, 1e-6))

        ys, obss, woys = y[:cutoff_i + 1], obs[:cutoff_i + 1], woy[:cutoff_i + 1]
        if s_week is not None:
            s_rel_arr = s_week[:cutoff_i + 1] / max(s_bar, 1e-6)
        else:
            s_rel_arr = np.array([s_rel_of(int(yr)) for yr in year[:cutoff_i + 1]])
        fit = self._fit_profile(ys, obss, woys, year[:cutoff_i + 1], s_rel_arr, population)

        # fallback: a sparse city unit borrows its parent state's profile + analogues
        analog_w = None
        borrowed = False
        if (fit is None or fit["n_weeks"] < self.MIN_CURVE_WEEKS) and panel.level == "city":
            state = self._state_profile(panel, uf, season)
            if state is not None:
                fit, analog_w = state
                borrowed = True
        if fit is not None and not borrowed and self.TAU_S > 0 and fit["season_ids"]:
            # susceptibility-matched analogue sampling: a historical season is drawn with
            # weight exp(-|log S_season - log S_forecast| / TAU_S) — arrival-wave seasons
            # (S ~ 1) stop dominating the tail once the population is partly immune, and
            # quiet seasons stop dominating it when the unit is susceptible again.
            def season_susc(sid: int) -> float:
                if s_by_year:
                    return float(np.clip(s_by_year.get(min(sid, _ST_LAST_YEAR), s_by_year[min(s_by_year)]),
                                         self.S0_FLOOR, 1.0))
                i = idx.get(sid * 100 + 41)
                return float(s_week[i]) if (s_week is not None and i is not None) else 1.0

            lv = np.log([season_susc(sid) for sid in fit["season_ids"]])
            ww = np.exp(-np.abs(lv - np.log(max(s0_frac, self.S0_FLOOR))) / self.TAU_S)
            analog_w = ww / ww.sum()

        # immigration floor from the unit's own woy-mean cases
        immig = np.full(54, self.IMMIG_ABS)
        for w in range(1, 54):
            vals = ys[(woys == w) & obss]
            if len(vals):
                immig[w] = self.IMMIG_ABS + self.IMMIG_REL * float(vals.mean())

        # NegBin observation size from method-of-moments on the climatological fit
        r = self.NB_R_DEFAULT
        if fit is not None:
            mu = fit["c_by_woy"][woys] * s_rel_arr
            vv = (ys - mu) ** 2 - mu
            est = np.where(obss & (vv > 0) & (mu >= 5.0), mu**2 / np.maximum(vv, 1e-6), np.nan)
            if np.isfinite(est).any():
                r = float(np.clip(np.nanmedian(est), *self.NB_R_RANGE))

        target_pos = [idx[int(ew)] for ew in tgt["epiweek"]]
        return {
            "weeks": weeks, "y": y, "woy": woy, "cutoff_i": cutoff_i,
            "target_pos": target_pos, "tgt": tgt, "population": population,
            "fit": fit, "immig": immig, "nb_r": r, "analog_w": analog_w,
            "s0_frac": s0_frac, "s0_rel": float(np.clip(s0_frac, self.S0_FLOOR, 1.0) / max(s_bar, 1e-6)),
            "s_prev_frac": s_prev_frac, "t0": t0, "t_prev0": t_prev0,
            "relr0_mult": self._relr0_multipliers(season, uf, weeks, cutoff_i),
        }

    def _state_profile(self, panel, uf: str, season):
        """Parent-state fit for a sparse city unit (cached per season)."""
        try:
            abbr = UF_CODE_TO_ABBR.get(int(uf) // 100_000)
        except (ValueError, TypeError):
            abbr = None
        if abbr is None:
            return None
        key = (panel.disease, season.name, abbr)
        if key in self._state_profile_cache:
            return self._state_profile_cache[key]
        out = None
        try:
            from ..data import Panel
            if panel.disease not in self._state_panel_cache:
                self._state_panel_cache[panel.disease] = Panel.load(panel.disease, "state")
            prep = self._prepare(self._state_panel_cache[panel.disease], season, abbr)
            out = (prep["fit"], prep["analog_w"]) if prep is not None else None
        except Exception:
            out = None
        self._state_profile_cache[key] = out
        return out

    def _relr0_multipliers(self, season, uf: str, weeks: list[int], cutoff_i: int):
        """Leakage-safe relR0 anomaly multipliers for the first RELR0_LEAD simulated weeks.

        relR0 leads cases by ~RELR0_LEAD weeks, so for a simulated week t the driver is
        relR0 at t-LEAD — observed whenever t-LEAD <= cutoff. Returns an array over the
        full week index (1.0 where no signal). No-op when the relR0 file is absent.
        """
        mult = np.ones(len(weeks))
        if _load_relr0 is None:
            return mult
        try:
            r = _load_relr0()
        except Exception:
            return mult
        try:
            abbr = uf if uf in UF_CODE_TO_ABBR.values() else UF_CODE_TO_ABBR.get(int(uf) // 100_000)
            g = r[r.uf == abbr]
            if g.empty:
                return mult
            obs_r = dict(zip(g.epiweek, g.relR0))
            pre = g[g.epiweek <= season.cutoff]
            clim = pre.assign(woy=pre.epiweek % 100).groupby("woy")["relR0"].mean().to_dict()
            lead = int(self.RELR0_LEAD)
            for t in range(cutoff_i + 1, len(weeks)):
                src = t - lead
                if src < 0 or src > cutoff_i:
                    break  # deeper weeks: driver not observed -> ratio 1
                ew = weeks[src]
                rv, cv = obs_r.get(ew), clim.get(ew % 100)
                if rv is not None and cv and np.isfinite(rv) and cv > 0:
                    mult[t] = float(np.clip(rv / cv, 0.25, 4.0))
        except Exception:
            return np.ones(len(weeks))
        return mult

    # ------------------------------------------------------------------ forecast
    def forecast_one(self, panel, season, uf: str) -> pd.DataFrame:
        tgt = panel.target(uf, season).sort_values("epiweek")
        prep = self._prepare(panel, season, uf)
        if prep is None or prep["fit"] is None:
            # no usable signal anywhere -> an honest all-zero forecast
            return from_samples(tgt["date"], [np.zeros(8) for _ in range(len(tgt))])

        rng = np.random.default_rng(
            self.SEED + zlib.crc32(f"{panel.disease}|{panel.level}|{uf}|{season.name}".encode()))
        fit = prep["fit"]
        B, K = self.N_TRAJ, self.GEN_K
        g_rev = self._gen_kernel()[::-1]
        y, woy = prep["y"], prep["woy"]
        cutoff_i = prep["cutoff_i"]
        T = len(y)
        N = prep["population"]
        kappa = self.KAPPA.get(panel.disease, 6.0)
        cap = self.CAP_WEEK_FRAC * N

        # Scenario multipliers, split by where they act:
        #  * on R (compounding through the recursion): only the within-season SHAPE
        #    (timing) residuals + a small AR(1) process noise. A sustained LEVEL anomaly
        #    applied here compounds over the ~12-week growth phase (exp(0.2*12) ~ x11)
        #    and exploded the intervals on the first two runs.
        #  * on INCIDENCE (no compounding): the season LEVEL anomaly + susceptibility
        #    level + its jitter. The historical season levels are already incidence-space
        #    log anomalies, so LEVEL_AMP ~ 1 reproduces the observed inter-season spread.
        shapes = fit["season_shapes"] or [{}]
        levels = np.array(fit["season_levels"] or [0.0])
        t0, t_prev0 = prep["t0"], prep["t_prev0"]
        shape_mat = np.zeros((len(shapes), T))
        for si, path in enumerate(shapes):
            for t in range(t0 - self.GEN_K, T):
                shape_mat[si, t] = path.get(int(woy[t]), 0.0)
        pick = (rng.choice(len(shapes), size=B, p=prep["analog_w"])
                if prep["analog_w"] is not None else rng.integers(0, len(shapes), B))
        mult_r = self.SHAPE_AMP * shape_mat[pick]
        sigma_w = self.AR_SIGMA_SCALE * fit["resid_sd"]
        e = np.zeros(B)
        for t in range(t0, T):
            e = self.AR_RHO * e + rng.normal(0.0, sigma_w, B)
            mult_r[:, t] += e
        mult_r = np.exp(np.clip(mult_r, np.log(self.MULT_CAP[0]), np.log(self.MULT_CAP[1])))

        level_amp = (self.LEVEL_AMP.get(panel.disease, 0.6)
                     if isinstance(self.LEVEL_AMP, dict) else self.LEVEL_AMP)
        lev_mult = (np.exp(level_amp * levels[pick]
                           + rng.normal(0.0, self.SIGMA_S, B)) * prep["s0_rel"])
        r = max(prep["nb_r"], 1e-3)

        # --- susceptibility depletion bookkeeping --------------------------------
        # The reservoir entering the in-flight (previous) season is Stk-based (dengue) or
        # attack-rate-based (chikungunya); the OBSERVED cases from EW41(Y-1) through the
        # EW25(Y) cutoff deplete it, and a deterministic climatological bridge covers the
        # unobserved gap EW26-40. The anchored R0 profile makes any multiple of the
        # climatological curve a fixed ray of the (linear) recursion, so the observed
        # off-season level must NOT be carried into the season as momentum — empirically
        # a huge in-flight season is followed by a *smaller* one (depletion), and carrying
        # the June level forward overshot calm post-outbreak seasons by up to 25x. The
        # only current-year signal entering the season is therefore this depletion factor
        # (mechanistically correctly signed), not the incidence level itself.
        s0n = max(prep["s_prev_frac"] * N, 1.0)
        s_start = s0n - kappa * float(y[t_prev0:cutoff_i + 1].sum())
        mu_g = y[max(0, cutoff_i - self.GEN_K + 1):cutoff_i + 1].astype(float)  # bridge seed
        s_tmp = s_start
        r0_w, immig = fit["r0_by_woy"], prep["immig"]
        for t in range(cutoff_i + 1, t0):
            lam_conv = float((mu_g[-self.GEN_K:] * g_rev[-len(mu_g):]).sum()) if len(mu_g) >= 1 else 0.0
            lam = (r0_w[woy[t]] * max(s_tmp / s0n, 0.0) * prep["relr0_mult"][t]
                   * (lam_conv + immig[woy[t]]) * prep["s0_rel"])
            lam = min(max(lam, 0.0), cap)
            mu_g = np.append(mu_g, lam)[-self.GEN_K:]
            s_tmp = max(s_tmp - kappa * lam, 0.0)
        s_start = max(s_tmp, 0.0)

        # --- trajectory simulation over the target season -------------------------
        # The recursion runs on the LATENT MEAN trajectory (deterministic given a
        # scenario); NegBin observation noise is added on the output only. Feeding the
        # NB draws back into the convolution made week noise compound multiplicatively
        # and blew the intervals up (cov95 -> 1.0 on the first anchored run).
        # RESTORE is a restoring force toward the anchor ray (c x level x depletion):
        # the anchored recursion is knife-edge critical (any multiple of c is a fixed
        # ray), so without feedback every shape/noise excursion permanently shifts the
        # level and the median drifts below the anchor (Jensen drain — measured at ~8x
        # under-prediction). The pullback reads as extra density-dependence beyond
        # susceptibility depletion (vector saturation, behaviour, reporting).
        mu = np.zeros((B, T))
        init = (fit["c_by_woy"][woy[t0 - K:t0]] * mult_r[:, t0 - K:t0]
                * lev_mult[:, None] * (s_start / s0n))
        mu[:, t0 - K:t0] = np.maximum(init, 0.0)
        s_rem = np.full(B, s_start)
        rho = np.ones(B)
        for t in range(t0, T):
            lam_conv = (mu[:, t - K:t] * g_rev).sum(axis=1)
            restore = np.exp(-self.RESTORE * np.log(np.maximum(rho, 1e-3)))
            lam = (r0_w[woy[t]] * mult_r[:, t] * (s_rem / s0n)
                   * (lam_conv + immig[woy[t]]) * lev_mult * restore)
            lam = np.minimum(np.maximum(lam, 0.0), cap)
            mu[:, t] = lam
            anchor = np.maximum(fit["c_by_woy"][woy[t]] * lev_mult * (s_rem / s0n), 1e-6)
            rho = np.maximum(lam, 1e-6) / anchor
            s_rem = np.maximum(s_rem - kappa * lam, 0.0)
        y_sim = (rng.negative_binomial(r, r / (r + mu)) if r < 1e5 else rng.poisson(mu)).astype(float)
        np.minimum(y_sim, N, out=y_sim)

        samples = [y_sim[:, pos] for pos in prep["target_pos"]]
        if not self.TAIL_DF:
            return from_samples(tgt["date"], samples)
        q = {ql: np.array([np.quantile(s_, ql) for s_ in samples]) for ql in QUANTILE_LEVELS}
        # Honest heavy UPPER tail (same idiom as the seasonal baseline): body-matched
        # Student-t refit of the outer upper quantiles, elementwise max with the
        # empirical tail — reaches a rare +~3sigma outbreak at ~nominal rate without
        # predicting it. Cities' boom-bust seasons (up to ~90x the median) need this;
        # the empirical analogue tail alone truncates at ~10x.
        med, u75 = q[0.5], q[0.75]
        with np.errstate(divide="ignore", invalid="ignore"):
            sig = np.where(med >= 1.0,
                           np.log(np.maximum(u75, med * 1.0001) / np.maximum(med, 1e-6)) / norm.ppf(0.75),
                           0.0)
        sig = np.clip(np.where(np.isfinite(sig), sig, 0.0), 1e-4, self.TAIL_SIG_CAP)
        df = float(self.TAIL_DF)
        scale = norm.ppf(0.75) / tdist.ppf(0.75, df)
        for ql in (0.90, 0.95, 0.975):
            q[ql] = np.maximum(q[ql], med * np.exp(sig * tdist.ppf(ql, df) * scale))
        return quantile_frame(tgt["date"], q)
