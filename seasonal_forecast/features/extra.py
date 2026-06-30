"""Leakage-safe providers for the extra data sources, for the model zoo to consume.

Each function takes a Season and returns covariates known at the EW25 cutoff of that
season (data dated > cutoff is never used; future weeks are filled from a pre-cutoff
climatology / persistence). Sources:

* susceptibility (St.csv / Stk.csv) — annual susceptible fraction (+ serotype) per state;
  backward-looking, so used as a level feature only (latest year <= issue).
* relR0 (relR0_brazil_states_weekly.csv) — weekly relative R0; it LEADS cases ~10 wk,
  so exposed lagged + future-filled from its own week-of-year climatology.
* ocean (ocean_climate_oscillations.csv) — national ENSO/IOD/PDO; observed <= cutoff,
  future persisted (slow indices).
* afya (access_afya_dengue_2021_2026.csv.gz) — doctor-access early indicator; pre-season
  level (EW18-25 of the issue year), known at the cutoff.
* episcanner (episcanner_dengue_state.parquet) — prior-completed-epidemic parameters,
  the fit for the most recent year <= issue.

HONEST NOTE: prior testing found these aggregate-WIS-neutral on this task (susceptibility
backward-looking, ENSO@EW25 unforecastable, afya ~1.5%, episcanner ~0). Re-test with a
leakage audit + LOSO + run-to-run noise check; do not trust a single-run gain.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ..calendar_utils import week_start
from ..config import DATA_DIR, HISTORY_START_YEAR, TARGET_UFS, UF_CODE_TO_ABBR

_ST_LAST_YEAR = 2024  # St/Stk reconstruction ends here


# --------------------------------------------------------------------------- St / Stk
@lru_cache(maxsize=1)
def _load_st() -> pd.DataFrame:
    d = pd.read_csv(DATA_DIR / "St.csv").rename(columns={"id": "uf_code", "median_value": "S"})
    d["uf"] = d["uf_code"].map(UF_CODE_TO_ABBR)
    return d[["uf", "uf_code", "year", "S"]]


@lru_cache(maxsize=1)
def _load_stk() -> pd.DataFrame:
    d = pd.read_csv(DATA_DIR / "Stk.csv").rename(columns={"id": "uf_code", "median_value": "Sk"})
    d["uf"] = d["uf_code"].map(UF_CODE_TO_ABBR)
    return d[["uf", "uf_code", "year", "serotype", "Sk"]]


def susceptibility_features(season) -> pd.DataFrame:
    """Per-uf susceptibility level (leakage-safe: latest year <= issue, <=2024).

    Returns uf, S_level (susceptible fraction entering the peak period), S_z (standardised
    vs the state's own history), Sk_max, Sk_spread (serotype most-invadable / dispersion).
    """
    st, stk = _load_st(), _load_stk()
    yr = min(season.start_year, _ST_LAST_YEAR)         # latest susceptibility known at issue
    rows = []
    for uf in TARGET_UFS:
        g = st[(st.uf == uf) & (st.year <= yr)].sort_values("year")
        if g.empty:
            continue
        S = float(g.S.iloc[-1]); hist = g.S.to_numpy()
        sd = hist.std() or 1.0
        k = stk[(stk.uf == uf) & (stk.year == g.year.iloc[-1])]["Sk"].to_numpy()
        rows.append({"uf": uf, "S_level": S, "S_z": (S - hist.mean()) / sd,
                     "Sk_max": float(k.max()) if len(k) else np.nan,
                     "Sk_spread": float(k.max() - k.min()) if len(k) else np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- relR0
@lru_cache(maxsize=1)
def _load_relr0() -> pd.DataFrame:
    d = pd.read_csv(DATA_DIR / "relR0_brazil_states_weekly.csv").rename(columns={"state_code": "uf_code"})
    d["uf"] = d["uf_code"].map(UF_CODE_TO_ABBR)
    d["relR0"] = d["relR0"].clip(lower=0)
    return d[["uf", "uf_code", "epiweek", "relR0"]]


def relr0_features(season) -> pd.DataFrame:
    """Per-(uf, epiweek) relR0 over history+target, future filled from pre-cutoff woy-climatology.

    relR0 leads cases ~10wk; expose the raw series (callers lag it) + a leakage-safe
    pre-season level. Returns uf, epiweek, relr0, relr0_preseason.
    """
    r = _load_relr0()
    cutoff = season.cutoff
    weeks = sorted(set(season.target_epiweeks()) | set(range(HISTORY_START_YEAR * 100 + 1, cutoff + 1)))
    out = []
    for uf in TARGET_UFS:
        g = r[r.uf == uf]
        obs = dict(zip(g.epiweek, g.relR0))
        pre = g[g.epiweek <= cutoff]
        clim = pre.assign(woy=pre.epiweek % 100).groupby("woy")["relR0"].mean().to_dict()
        woy_pre = pre[(pre.epiweek % 100 >= 10) & (pre.epiweek % 100 <= 25) & (pre.epiweek // 100 == season.start_year)]
        preseason = float(woy_pre.relR0.mean()) if len(woy_pre) else float(pre.relR0.tail(8).mean())
        for ew in weeks:
            val = obs.get(ew) if ew <= cutoff else None
            if val is None or not np.isfinite(val):
                val = clim.get(ew % 100, np.nan)
            out.append({"uf": uf, "epiweek": ew, "relr0": val, "relr0_preseason": preseason})
    df = pd.DataFrame(out)
    df["relr0"] = df.groupby("uf")["relr0"].transform(lambda s: s.ffill().bfill())
    return df


# --------------------------------------------------------------------------- ocean (ENSO/IOD/PDO)
@lru_cache(maxsize=1)
def _load_ocean() -> pd.DataFrame:
    from ..calendar_utils import _week  # noqa
    d = pd.read_csv(DATA_DIR / "ocean_climate_oscillations.csv", parse_dates=["date"])
    # map each date to its epiweek via MMWR
    from epiweeks import Week
    d["epiweek"] = [int(f"{w.year}{w.week:02d}") for w in
                    (Week.fromdate(dt.date(), system="CDC") for dt in d["date"])]
    return d.groupby("epiweek", as_index=False)[["enso", "iod", "pdo"]].mean()


def ocean_features(season) -> pd.DataFrame:
    """National ENSO/IOD/PDO per epiweek (history+target). Observed <= cutoff, future persisted.

    Returns epiweek, enso, iod, pdo, plus *_cutoff = the value at the EW25 cutoff (the
    leakage-safe pre-season teleconnection state).
    """
    o = _load_ocean().sort_values("epiweek")
    cutoff = season.cutoff
    weeks = sorted(set(season.target_epiweeks()) | set(range(HISTORY_START_YEAR * 100 + 1, cutoff + 1)))
    obs = {c: dict(zip(o.epiweek, o[c])) for c in ("enso", "iod", "pdo")}
    last = o[o.epiweek <= cutoff].tail(1)
    cutval = {c: float(last[c].iloc[0]) if len(last) else 0.0 for c in ("enso", "iod", "pdo")}
    rows = []
    for ew in weeks:
        r = {"epiweek": ew}
        for c in ("enso", "iod", "pdo"):
            r[c] = obs[c].get(ew, np.nan) if ew <= cutoff else cutval[c]   # persist beyond cutoff
            r[f"{c}_cutoff"] = cutval[c]
        rows.append(r)
    df = pd.DataFrame(rows).sort_values("epiweek")
    for c in ("enso", "iod", "pdo"):
        df[c] = df[c].ffill().bfill()
    return df


# --------------------------------------------------------------------------- afya
@lru_cache(maxsize=1)
def _load_afya() -> pd.DataFrame:
    from epiweeks import Week
    d = pd.read_csv(DATA_DIR / "access_afya_dengue_2021_2026.csv.gz")
    d = d[d["accessed_disease"] == "Dengue"].copy()
    d["uf_code"] = d["geocode"] // 100_000
    d["uf"] = d["uf_code"].map(UF_CODE_TO_ABBR)
    d["epiweek"] = [int(f"{w.year}{w.week:02d}") for w in
                    (Week.fromdate(pd.Timestamp(x).date(), system="CDC") for x in d["access_date"])]
    return d.groupby(["uf", "epiweek"], as_index=False)["access_count"].sum()


def afya_features(season) -> pd.DataFrame:
    """Per-uf pre-season Afya doctor-access level (EW18-25 of the issue year; 2021+ only)."""
    a = _load_afya()
    y = season.start_year
    rows = []
    for uf in TARGET_UFS:
        g = a[(a.uf == uf) & (a.epiweek // 100 == y) & (a.epiweek % 100 >= 18) & (a.epiweek % 100 <= 25)]
        rows.append({"uf": uf, "afya_preseason": float(np.log1p(g.access_count.sum())) if len(g) else np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- episcanner
@lru_cache(maxsize=1)
def _load_epi() -> pd.DataFrame:
    d = pd.read_parquet(DATA_DIR / "episcanner_dengue_state.parquet")
    d["uf"] = d["uf_code"].map(UF_CODE_TO_ABBR)
    return d


def episcanner_features(season) -> pd.DataFrame:
    """Per-uf prior-completed-epidemic parameters (most recent fit year <= issue year)."""
    e = _load_epi()
    y = season.start_year
    cols = ["epi_r0_mean", "epi_r0_p90", "epi_frac_outbreak", "epi_size_total", "epi_peak_week", "epi_duration"]
    rows = []
    for uf in TARGET_UFS:
        g = e[(e.uf == uf) & (e.year <= y)].sort_values("year")
        if g.empty:
            rows.append({"uf": uf, **{c: np.nan for c in cols}}); continue
        last = g.iloc[-1]
        rec = {"uf": uf}
        for c in cols:
            rec[c] = float(last[c]) if c in g else np.nan
        rec["epi_size_total"] = float(np.log1p(max(rec["epi_size_total"], 0)))
        rows.append(rec)
    return pd.DataFrame(rows)
