"""Leakage-safe climate covariates, with bias-corrected *forecasted* climate.

Observed reanalysis (``climate.csv``, read from ``config.CLIMATE_CSV``) is only known up
to the EW25 cutoff. Beyond it we use the SEASONAL CLIMATE FORECAST
(``forecasting_climate.csv``, read from ``config.FORECASTING_CLIMATE_CSV``; monthly, ≤6
months ahead) — but first we **learn the forecast↔observed bias** on the historical overlap
(per calendar month) and correct the forecast, then fill the future weeks with the
corrected forecast where it reaches, and a per-week-of-year **climatology** beyond the
forecast horizon (the Feb–Apr peak is 8–10 months out, past the 6-month forecast).

``climate_features(season, use_forecast=True)`` returns one leakage-safe weekly frame
``uf, uf_code, epiweek, date, temp_med, precip_med, rel_humid_med, temp_max`` covering
history (≤ cutoff = observed) and the whole target season (future = corrected forecast
/ climatology). Set ``use_forecast=False`` to fill the future from climatology only —
the A/B that answers "does the forecast actually help?".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from ..config import CLIMATE_CSV, FORECASTING_CLIMATE_CSV, OUTPUT_DIR, TARGET_UFS, UF_CODE_TO_ABBR

OBS_VARS = ["temp_med", "precip_med", "rel_humid_med", "temp_max"]
# forecast file provides temp_med, umid_med (humidity), precip_tot -> map the two clean ones
FC_VARS = {"temp_med": "temp_med", "rel_humid_med": "umid_med"}
_OBS_CACHE = OUTPUT_DIR / "climate_obs.parquet"
_FC_CACHE = OUTPUT_DIR / "climate_fc.parquet"


def _build_obs() -> pd.DataFrame:
    if _OBS_CACHE.exists():
        return pd.read_parquet(_OBS_CACHE)
    lf = (pl.scan_csv(CLIMATE_CSV, schema_overrides={"geocode": pl.Int64, "epiweek": pl.Int64})
          .with_columns((pl.col("geocode") // 100_000).cast(pl.Int32).alias("uf_code"))
          .group_by(["uf_code", "epiweek"]).agg([pl.col(v).mean() for v in OBS_VARS]))
    try:
        df = lf.collect(engine="streaming").to_pandas()
    except TypeError:
        df = lf.collect(streaming=True).to_pandas()
    df["year"] = df["epiweek"] // 100
    df["month"] = pd.to_datetime(df["epiweek"].astype(str).str.slice(0, 4) + "-01-01")  # placeholder
    df.to_parquet(_OBS_CACHE, index=False)
    return df


def _build_fc() -> pd.DataFrame:
    if _FC_CACHE.exists():
        return pd.read_parquet(_FC_CACHE)
    lf = (pl.scan_csv(FORECASTING_CLIMATE_CSV,
                      schema_overrides={"geocode": pl.Int64, "forecast_months_ahead": pl.Int32})
          .with_columns((pl.col("geocode") // 100_000).cast(pl.Int32).alias("uf_code"))
          .group_by(["uf_code", "reference_month", "forecast_months_ahead"])
          .agg([pl.col(s).mean().alias(d) for d, s in FC_VARS.items()]))
    try:
        df = lf.collect(engine="streaming").to_pandas()
    except TypeError:
        df = lf.collect(streaming=True).to_pandas()
    ref = df["reference_month"].astype(str).str.slice(0, 7)   # "YYYY-MM" (drop any time part)
    df["ref_year"] = ref.str.slice(0, 4).astype(int)
    df["ref_month"] = ref.str.slice(5, 7).astype(int)
    tidx = (df["ref_year"] * 12 + (df["ref_month"] - 1)) + df["forecast_months_ahead"]
    df["target_year"], df["target_month"] = tidx // 12, tidx % 12 + 1
    df.to_parquet(_FC_CACHE, index=False)
    return df


def _obs_monthly(obs: pd.DataFrame) -> pd.DataFrame:
    """Observed monthly means per uf (for bias estimation and climatology)."""
    o = obs.copy()
    o["year"] = o["epiweek"] // 100
    # MMWR week -> approximate calendar month via week-of-year midpoint
    o["month"] = ((o["epiweek"] % 100 - 1) * 7 + 4) // 30 + 1
    o["month"] = o["month"].clip(1, 12)
    return o.groupby(["uf_code", "year", "month"], as_index=False)[list(FC_VARS)].mean()


def climate_features(season, use_forecast: bool = True) -> pd.DataFrame:
    from ..calendar_utils import week_start

    cutoff = season.cutoff
    cutoff_year, cutoff_woy = divmod(cutoff, 100)
    cutoff_month = int(np.clip((cutoff_woy - 1) * 7 // 30 + 1, 1, 12))
    obs = _build_obs()
    obs = obs[obs["uf_code"].isin([c for c, a in UF_CODE_TO_ABBR.items() if a in TARGET_UFS])]

    # bias per (uf_code, calendar month): mean(forecast - observed) on overlap, forecasts issued any time
    fc = _build_fc()
    om = _obs_monthly(obs)
    merged = fc.merge(om, left_on=["uf_code", "target_year", "target_month"],
                      right_on=["uf_code", "year", "month"], suffixes=("_fc", "_obs"))
    bias = {}
    for v in FC_VARS:
        merged[f"{v}_bias"] = merged[f"{v}_fc"] - merged[f"{v}_obs"]
        bias[v] = merged.groupby(["uf_code", "target_month"])[f"{v}_bias"].mean()

    frames = []
    for uf in TARGET_UFS:
        uc = [c for c, a in UF_CODE_TO_ABBR.items() if a == uf][0]
        o = obs[obs["uf_code"] == uc]
        hist = o[o["epiweek"] <= cutoff]
        clim = {v: hist.assign(woy=hist["epiweek"] % 100).groupby("woy")[v].mean() for v in OBS_VARS}
        weeks = sorted(set(o[o["epiweek"] <= cutoff]["epiweek"]).union(season.target_epiweeks()))
        rec = {ew: o.loc[o["epiweek"] == ew, OBS_VARS].iloc[0].to_dict()
               for ew in weeks if (o["epiweek"] == ew).any() and ew <= cutoff}
        # forecasts issued at/before the cutoff (leakage-safe), latest issue per target month
        favail = fc[(fc["uf_code"] == uc) & ((fc["ref_year"] < cutoff_year)
                    | ((fc["ref_year"] == cutoff_year) & (fc["ref_month"] <= cutoff_month)))]
        favail = favail.sort_values(["ref_year", "ref_month"]).groupby(["target_year", "target_month"]).last()
        rows = []
        for ew in weeks:
            woy = ew % 100
            r = {"uf": uf, "uf_code": uc, "epiweek": ew, "date": week_start(ew)}
            if ew <= cutoff and ew in rec:
                r.update(rec[ew])
            else:                                   # future week: forecast (corrected) or climatology
                ty, tm = divmod(ew // 100 * 12 + ((woy - 1) * 7 // 30), 12)  # approx target year/month
                tm += 1
                for v in OBS_VARS:
                    val = float(clim[v].get(woy, np.nan))     # climatology fallback
                    if use_forecast and v in FC_VARS and (ty, tm) in favail.index:
                        fcv = favail.loc[(ty, tm), v]
                        b = bias[v].get((uc, tm), 0.0)
                        val = float(fcv - b)                  # bias-corrected forecast
                    r[v] = val
            rows.append(r)
        frames.append(pd.DataFrame(rows))
    out = pd.concat(frames, ignore_index=True)
    for v in OBS_VARS:                                        # any residual gaps -> per-uf mean
        out[v] = out.groupby("uf")[v].transform(lambda s: s.fillna(s.mean()))
    return out
