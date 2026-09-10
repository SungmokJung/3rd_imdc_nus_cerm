"""Merge the IMDC-2026 data update files (coverage through EW25 2026) into the base datasets.

Writes merged copies to ``data/processed/`` — the originals in ``data/`` and
``new_data_imdc_2026/`` are never modified. Where base and update overlap (the
re-shipped EW01+ 2026 window, whose values may be revised) rows are deduped on the
natural key, PREFERRING the update. The loaders (``config.RAW_CSV``, ``features/*``)
read the merged files; rebuild the panels afterwards with
``seasonal_forecast.data.build_panel``.

    uv run python scripts/merge_2026_update.py
"""

from __future__ import annotations

import gzip
import shutil
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
NEW_DIR = ROOT / "new_data_imdc_2026"
OUT_DIR = DATA_DIR / "processed"

CASES_SCHEMA = {"geocode": pl.Int64, "epiweek": pl.Int64, "casos": pl.Int64}


def _sink_gz(lf: pl.LazyFrame, out: Path) -> None:
    """sink_csv has no gzip support: stream to a temp .csv, then compress."""
    tmp = out.with_suffix("")
    try:
        lf.sink_csv(tmp)
        with open(tmp, "rb") as f_in, gzip.open(out, "wb", compresslevel=6) as f_out:
            shutil.copyfileobj(f_in, f_out)
    finally:
        tmp.unlink(missing_ok=True)


def _merge(base: Path, update: Path, out: Path, keys: list[str],
           schema: dict | None = None, fix=None, sort: str | None = None) -> None:
    """Concat base+update, dropping base rows whose natural key the update re-ships."""
    b = pl.scan_csv(base, schema_overrides=schema)
    u = pl.scan_csv(update, schema_overrides=schema)
    if fix is not None:
        b, u = fix(b, u)
    u = u.select(b.collect_schema().names())     # align the update to the base column order
    uk = u.select(keys).unique()
    n_base = b.select(pl.len()).collect(engine="streaming").item()
    n_upd = u.select(pl.len()).collect(engine="streaming").item()
    n_drop = b.join(uk, on=keys, how="semi").select(pl.len()).collect(engine="streaming").item()
    merged = pl.concat([b.join(uk, on=keys, how="anti"), u])
    if sort is not None:
        merged = merged.sort(sort)
    _sink_gz(merged, out)
    print(f"{out.name}: base {n_base:,} + update {n_upd:,} - {n_drop:,} superseded base rows"
          f" = {n_base - n_drop + n_upd:,}")


def _fix_chik(b: pl.LazyFrame, u: pl.LazyFrame):
    # the chikungunya update mislabels every row as "dengue" — the FILE is chikungunya
    return b, u.with_columns(pl.lit("chikungunya").alias("disease"))


def _fix_fc(b: pl.LazyFrame, u: pl.LazyFrame):
    # base mixes "YYYY-MM-DD" and "YYYY-MM-DD HH:MM:SS" reference months; the update
    # calls the humidity column rel_umid_med (base: umid_med)
    norm = pl.col("reference_month").str.slice(0, 10)
    return b.with_columns(norm), u.rename({"rel_umid_med": "umid_med"}).with_columns(norm)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _merge(DATA_DIR / "dengue.csv", NEW_DIR / "dengue_update_2026.csv.gz",
           OUT_DIR / "dengue_merged.csv.gz", ["geocode", "epiweek"], CASES_SCHEMA)
    _merge(DATA_DIR / "chikungunya.csv", NEW_DIR / "chikungunya_update_2026.csv.gz",
           OUT_DIR / "chikungunya_merged.csv.gz", ["geocode", "epiweek"], CASES_SCHEMA, fix=_fix_chik)
    _merge(DATA_DIR / "climate.csv", NEW_DIR / "climate_update_2026.csv.gz",
           OUT_DIR / "climate_merged.csv.gz", ["geocode", "epiweek"],
           {"geocode": pl.Int64, "epiweek": pl.Int64})
    _merge(DATA_DIR / "forecasting_climate.csv", NEW_DIR / "forecasting_climate_update_2026.csv.gz",
           OUT_DIR / "forecasting_climate_merged.csv.gz",
           ["geocode", "reference_month", "forecast_months_ahead"],
           {"geocode": pl.Int64, "forecast_months_ahead": pl.Int32}, fix=_fix_fc)
    # ocean: the zip re-shipped a re-gridded base (Sunday-start dates + epiweek col, through
    # 2026-05-10) — use IT as the base and extend with the update rows through EW25 2026
    _merge(NEW_DIR / "ocean_climate_oscillations.csv.gz", NEW_DIR / "ocean_climate_oscillations_update_2026.csv.gz",
           OUT_DIR / "ocean_climate_oscillations_merged.csv.gz", ["epiweek"],
           {"epiweek": pl.Int64}, sort="epiweek")


if __name__ == "__main__":
    main()
