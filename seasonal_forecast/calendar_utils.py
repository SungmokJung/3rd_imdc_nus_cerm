"""MMWR/epiweek calendar helpers (CDC system — weeks start on Sunday).

Wraps the ``epiweeks`` library so every date in the project is the **Sunday** that
starts its MMWR week, and season target weeks are generated deterministically.
"""

from __future__ import annotations

import pandas as pd
from epiweeks import Week

from .config import SEASON_END_WEEK, SEASON_START_WEEK


def _week(epiweek: int) -> Week:
    y, w = divmod(int(epiweek), 100)
    return Week(y, w, system="CDC")


def week_start(epiweek: int) -> pd.Timestamp:
    """Sunday that starts the given epiweek (YYYYWW)."""
    return pd.Timestamp(_week(epiweek).startdate())


def season_epiweeks(start_year: int) -> list[int]:
    """Epiweeks of the season EW41(start_year) … EW40(start_year+1), in order.

    Length is 52 or 53 weeks depending on whether ``start_year`` has an EW53.
    """
    w = Week(start_year, SEASON_START_WEEK, system="CDC")
    end = Week(start_year + 1, SEASON_END_WEEK, system="CDC")
    out: list[int] = []
    while w <= end:
        out.append(w.year * 100 + w.week)
        w += 1
    return out


def season_dates(start_year: int) -> pd.DatetimeIndex:
    """Sunday dates for every week of the season (aligned to :func:`season_epiweeks`)."""
    return pd.DatetimeIndex([week_start(e) for e in season_epiweeks(start_year)])


def cutoff_epiweek(start_year: int, cutoff_week: int) -> int:
    """Max training epiweek for a season: EW``cutoff_week`` of ``start_year``."""
    return start_year * 100 + cutoff_week
