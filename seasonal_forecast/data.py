"""Build and serve the state-level weekly panel of dengue cases.

One tidy table over (uf, epiweek) for every target state and every week from EW01
2010 through the last validation/forecast target week. Observed weeks carry ``casos``;
future target weeks exist with ``casos = NaN`` so models can emit rows for the open
season. Cases are summed from municipality geocodes (``uf_code = geocode // 100_000``);
population is the state yearly total (for incidence-based models). Dates are the MMWR
Sunday for each epiweek.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import polars as pl

from .calendar_utils import week_start
from .config import (
    CITY_TARGETS, HISTORY_START_YEAR, POPULATION_CSV, RAW_CSV, TARGET_UFS, UF_CODE_TO_ABBR,
    panel_path, target_units,
)
from .splits import ALL_SEASONS


def _aggregate_cases(disease: str, level: str) -> pd.DataFrame:
    """Weekly cases by unit. state: summed over municipalities per uf_code; city: per geocode."""
    lf = pl.scan_csv(RAW_CSV[disease], schema_overrides={"geocode": pl.Int64, "epiweek": pl.Int64, "casos": pl.Int64})
    if level == "city":
        geos = list(CITY_TARGETS[disease])
        lf = (lf.filter(pl.col("geocode").is_in(geos))
                .with_columns([pl.col("geocode").cast(pl.Utf8).alias("uf"),
                               (pl.col("geocode") // 100_000).cast(pl.Int32).alias("uf_code")])
                .group_by(["uf", "uf_code", "epiweek"]).agg(pl.col("casos").sum()))
    else:
        lf = (lf.with_columns((pl.col("geocode") // 100_000).cast(pl.Int32).alias("uf_code"))
                .group_by(["uf_code", "epiweek"]).agg(pl.col("casos").sum()))
    try:
        return lf.collect(engine="streaming").to_pandas()
    except TypeError:
        return lf.collect(streaming=True).to_pandas()


def _population(level: str, disease: str) -> pd.DataFrame:
    """Yearly population per unit (state: summed; city: that geocode)."""
    p = pl.read_csv(POPULATION_CSV, schema_overrides={"geocode": pl.Int64, "year": pl.Int32, "population": pl.Int64})
    if level == "city":
        geos = list(CITY_TARGETS[disease])
        p = p.filter(pl.col("geocode").is_in(geos)).with_columns(pl.col("geocode").cast(pl.Utf8).alias("uf"))
        return p.select(["uf", "year", "population"]).to_pandas()
    p = (p.with_columns((pl.col("geocode") // 100_000).cast(pl.Int32).alias("uf_code"))
          .group_by(["uf_code", "year"]).agg(pl.col("population").sum()))
    return p.to_pandas()


def build_panel(disease: str = "dengue", level: str = "state", cache: bool = True) -> pd.DataFrame:
    cases = _aggregate_cases(disease, level)
    pop = _population(level, disease)
    units = target_units(disease, level)
    ukey = "uf"

    weeks = set(int(w) for w in cases["epiweek"] if w // 100 >= HISTORY_START_YEAR)
    for s in ALL_SEASONS:
        weeks.update(s.target_epiweeks())
    epiweeks = sorted(weeks)

    grid = pd.MultiIndex.from_product([units, epiweeks], names=[ukey, "epiweek"]).to_frame(index=False)
    if level == "city":
        grid["uf_code"] = (grid["uf"].astype("int64") // 100_000).astype("int32")
    else:
        abbr_to_code = {a: c for c, a in UF_CODE_TO_ABBR.items()}
        grid["uf_code"] = grid["uf"].map(abbr_to_code).astype("int32")
    grid["year"] = grid["epiweek"] // 100
    grid["woy"] = grid["epiweek"] % 100
    grid["season_year"] = np.where(grid["woy"] >= 41, grid["year"], grid["year"] - 1)
    date_map = {e: week_start(e) for e in epiweeks}
    grid["date"] = pd.to_datetime(grid["epiweek"].map(date_map))

    cjoin = ["uf", "uf_code", "epiweek"] if level == "city" else ["uf_code", "epiweek"]
    df = grid.merge(cases, on=[c for c in cjoin if c in cases.columns], how="left")
    pjoin = "uf" if level == "city" else "uf_code"
    pyr = pop["year"].clip(pop["year"].min(), pop["year"].max()); pop = pop.assign(year=pyr)
    df["_jy"] = df["year"].clip(int(pop["year"].min()), int(pop["year"].max()))
    df = df.merge(pop.rename(columns={"year": "_jy"}), on=[pjoin, "_jy"], how="left").drop(columns="_jy")
    df["population"] = df.groupby("uf")["population"].ffill().bfill()

    df = df.sort_values(["uf", "epiweek"]).reset_index(drop=True)
    if cache:
        df.to_parquet(panel_path(disease, level), index=False)
    return df


@dataclass
class Panel:
    """Accessor over the panel for the seasonal-forecast models."""

    df: pd.DataFrame
    disease: str = "dengue"
    level: str = "state"

    @classmethod
    def load(cls, disease: str = "dengue", level: str = "state", rebuild: bool = False) -> "Panel":
        p = panel_path(disease, level)
        if rebuild or not p.exists():
            build_panel(disease, level, cache=True)
        return cls(pd.read_parquet(p), disease=disease, level=level)

    def series(self, uf: str) -> pd.DataFrame:
        return self.df[self.df["uf"] == uf].sort_values("epiweek").reset_index(drop=True)

    def history(self, uf: str, season) -> pd.DataFrame:
        """Observed rows for a uf from HISTORY_START up to the season cutoff (leakage-safe)."""
        s = self.series(uf)
        mask = (s["epiweek"] >= season.train_start) & (s["epiweek"] <= season.cutoff) & s["casos"].notna()
        return s[mask].reset_index(drop=True)

    def target(self, uf: str, season) -> pd.DataFrame:
        """Target-season rows (calendar + population) for a uf, ordered by epiweek."""
        s = self.series(uf)
        weeks = set(season.target_epiweeks())
        return s[s["epiweek"].isin(weeks)].sort_values("epiweek").reset_index(drop=True)

    def actuals(self, uf: str, season) -> pd.DataFrame:
        t = self.target(uf, season)
        return t[["date", "casos"]].rename(columns={"casos": "y"}).dropna(subset=["y"]).assign(uf=uf)
