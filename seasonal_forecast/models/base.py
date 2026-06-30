"""The shared forecast contract every model implements.

A model produces, for each target week of a season, the nine challenge quantiles in
the long format ``[uf, date, lower_95 … pred … upper_95]`` with nesting and
non-negativity already enforced. Implement either :meth:`forecast_one` (per-state)
or override :meth:`forecast` (global / multivariate). Helpers build valid quantile
frames from an empirical sample or a (log-space) centre+spread.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..config import PREDICTION_COLUMNS, QUANTILE_LEVELS, QUANTILE_TO_COLUMN


def enforce(q: np.ndarray) -> np.ndarray:
    """Sort along the quantile axis (forbid crossing) and clip to non-negative."""
    return np.clip(np.sort(np.asarray(q, float), axis=1), 0.0, None)


def quantile_frame(dates, q_by_level: dict[float, np.ndarray]) -> pd.DataFrame:
    """Assemble a submission frame from ``{quantile_level: array}`` (all 9 levels)."""
    mat = np.column_stack([np.asarray(q_by_level[q], float) for q in QUANTILE_LEVELS])
    mat = enforce(mat)
    out = pd.DataFrame({"date": pd.to_datetime(pd.Series(dates)).dt.tz_localize(None)})
    for j, q in enumerate(QUANTILE_LEVELS):
        out[QUANTILE_TO_COLUMN[q]] = mat[:, j]
    return out[["date", *PREDICTION_COLUMNS]]


def from_lognormal(dates, center_log: np.ndarray, sigma_log: np.ndarray) -> pd.DataFrame:
    """Quantiles from a Gaussian in log1p space: q = expm1(center + z*sigma)."""
    center_log = np.asarray(center_log, float)
    sigma_log = np.asarray(sigma_log, float)
    q = {ql: np.expm1(center_log + norm.ppf(ql) * sigma_log) for ql in QUANTILE_LEVELS}
    q[0.5] = np.expm1(center_log)
    return quantile_frame(dates, q)


def from_samples(dates, samples_per_week: list[np.ndarray]) -> pd.DataFrame:
    """Empirical quantiles from a per-week sample of historical/simulated values."""
    q = {ql: np.array([np.quantile(s, ql) if len(s) else 0.0 for s in samples_per_week]) for ql in QUANTILE_LEVELS}
    return quantile_frame(dates, q)


class ForecastModel(ABC):
    name: str = "base"

    def forecast(self, panel, season, ufs: list[str]) -> pd.DataFrame:
        frames = []
        for uf in ufs:
            f = self.forecast_one(panel, season, uf).copy()
            f.insert(0, "uf", uf)
            frames.append(f)
        out = pd.concat(frames, ignore_index=True)
        out[PREDICTION_COLUMNS] = enforce(out[PREDICTION_COLUMNS].to_numpy(float))
        return out

    def forecast_one(self, panel, season, uf: str) -> pd.DataFrame:
        raise NotImplementedError(f"{type(self).__name__} must implement forecast_one or override forecast")
