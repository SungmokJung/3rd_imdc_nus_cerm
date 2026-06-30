"""The four validation seasons + the live forecast, with leakage-safe cutoffs."""

from __future__ import annotations

from dataclasses import dataclass

from .calendar_utils import cutoff_epiweek, season_dates, season_epiweeks
from .config import CUTOFF_WEEK, FORECAST_SEASON, HISTORY_START_YEAR, VALIDATION_SEASONS


@dataclass(frozen=True)
class Season:
    """One forecast task: predict EW41(year)→EW40(year+1) using data ≤ EW25(year)."""

    start_year: int
    is_forecast: bool = False

    @property
    def name(self) -> str:
        return f"{self.start_year}-{self.start_year + 1}"

    @property
    def cutoff(self) -> int:
        return cutoff_epiweek(self.start_year, CUTOFF_WEEK)

    @property
    def train_start(self) -> int:
        return HISTORY_START_YEAR * 100 + 1

    def target_epiweeks(self) -> list[int]:
        return season_epiweeks(self.start_year)

    def target_dates(self):
        return season_dates(self.start_year)


VALIDATION: list[Season] = [Season(y) for y in VALIDATION_SEASONS]
FORECAST: Season = Season(FORECAST_SEASON, is_forecast=True)
ALL_SEASONS: list[Season] = VALIDATION + [FORECAST]
