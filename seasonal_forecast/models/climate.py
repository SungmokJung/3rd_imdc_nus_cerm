"""Climate + seasonality regression (per-state).

For each state we regress ``log1p(incidence)`` (cases per 100k) on

* **Fourier harmonics** of the week-of-year (the dominant annual seasonality),
* **climate covariates at entomological lags** (~4/8/12 weeks): population-weighted
  state means of ``temp_med``, ``precip_med``, ``rel_humid_med``, ``temp_max`` taken
  ``L`` weeks earlier (mosquito development / transmission delay), and
* a **linear time trend** (slow secular drift in reporting / susceptibility).

The fit is a ridge regression (climate covariates are collinear), and the predictive
spread is a (two-piece) log-normal whose width comes from the in-sample residual std,
widened on the upper tail because dengue's risk is right-skewed.

Leakage handling (critical): a season starting in year *Y* may use data only through
EW25 of *Y*. The target weeks run EW41(Y)…EW40(Y+1), so **every** climate value needed
for those weeks — and even the lagged inputs of the first few target weeks — falls after
the cutoff and is therefore *unknown at forecast time*. We replace all climate values
dated after the cutoff with each state's **per-week-of-year climatology** computed from
history ≤ cutoff, and build the lagged features from that filled series. Training rows
(all ≤ cutoff) use the actual observed climate. The whole season is predicted at once.

The aggregated climate panel (``uf_code × epiweek``) is cached under ``outputs/``; it is
built on first use from ``data/climate.csv`` (population-weighted municipal mean).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ..config import DATA_DIR, OUTPUT_DIR, QUANTILE_LEVELS, QUANTILE_TO_COLUMN
from .base import ForecastModel, quantile_frame

_CLIM_COLS = ("temp_med", "precip_med", "rel_humid_med", "temp_max")
_CLIM_PARQUET = OUTPUT_DIR / "climate_uf_epiweek.parquet"
_EPOCH = pd.Timestamp("1995-01-01")  # a Sunday -> (date-epoch).days // 7 is a continuous week index


def _build_climate_parquet() -> pd.DataFrame:
    """Aggregate data/climate.csv to (uf_code, epiweek) as a population-weighted municipal mean."""
    import polars as pl

    pop_csv = DATA_DIR / "datasus_population_2001_2025.csv"
    pop = (
        pl.read_csv(pop_csv, schema_overrides={"geocode": pl.Int64, "year": pl.Int32, "population": pl.Int64})
        .group_by("geocode").agg(pl.col("population").mean().alias("w"))
    )
    lf = (
        pl.scan_csv(DATA_DIR / "climate.csv", schema_overrides={"geocode": pl.Int64, "epiweek": pl.Int64})
        .select(["geocode", "epiweek", *_CLIM_COLS])
        .with_columns((pl.col("geocode") // 100_000).cast(pl.Int32).alias("uf_code"))
        .join(pop.lazy(), on="geocode", how="left")
        .with_columns(pl.col("w").fill_null(pl.col("w").median()))
    )
    agg = (
        lf.group_by(["uf_code", "epiweek"])
        .agg([(pl.col(c) * pl.col("w")).sum().alias(c) for c in _CLIM_COLS] + [pl.col("w").sum().alias("wsum")])
        .with_columns([(pl.col(c) / pl.col("wsum")).alias(c) for c in _CLIM_COLS])
        .drop("wsum")
        .sort(["uf_code", "epiweek"])
    )
    try:
        df = agg.collect(engine="streaming")
    except TypeError:
        df = agg.collect(streaming=True)
    df = df.to_pandas()
    _CLIM_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_CLIM_PARQUET, index=False)
    return df


_WIDX_CACHE: dict[int, int] = {}


def _widx(epiweek: np.ndarray) -> np.ndarray:
    """Continuous integer week index from the MMWR Sunday date (handles 52/53-week years)."""
    from ..calendar_utils import week_start

    out = np.empty(len(epiweek), dtype=int)
    for i, e in enumerate(epiweek):
        e = int(e)
        wi = _WIDX_CACHE.get(e)
        if wi is None:
            wi = (week_start(e) - _EPOCH).days // 7
            _WIDX_CACHE[e] = wi
        out[i] = wi
    return out


class ClimateSeasonalModel(ForecastModel):
    name = "climate"

    # --- tunable hyperparameters -------------------------------------------------
    HARMONICS = 3          # number of annual Fourier harmonics on week-of-year
    LAGS = (2, 4, 8, 12)   # entomological lags (weeks) for the climate covariates
    CLIM_FEATURES = _CLIM_COLS
    USE_CLIMATE = True     # toggled off for the seasonality-only ablation
    USE_TREND = True
    RIDGE_ALPHA = 3.0      # on standardised features
    PERIOD = 365.25 / 7.0  # weeks per year
    SIGMA_SCALE = 1.00     # overall multiplier on the residual log-sd
    SIGMA_UP_EXTRA = 1.45  # additional widening of the UPPER tail (right-skew of risk)
    SIGMA_FLOOR = 0.50     # floor on the log-space spread
    HORIZON_GROWTH = 1.00  # sigma grows ~ sqrt(1 + g * h/H) with weeks-ahead h
    MIN_TRAIN = 80         # below this many usable training rows, drop climate/trend
    ANCHOR_WEEKS = 6       # weeks before the cutoff used to estimate the current-level offset
    ANCHOR_DAMP = 0.22     # damped shift of the whole season by the recent fit residual (0 = off)

    def __init__(self, **overrides):
        for k, v in overrides.items():
            setattr(self, k.upper() if k.upper() in vars(type(self)) or hasattr(type(self), k.upper()) else k, v)
        self._clim = self._load_climate()

    # --- climate panel access ----------------------------------------------------
    def _load_climate(self) -> dict[int, pd.DataFrame]:
        if _CLIM_PARQUET.exists():
            df = pd.read_parquet(_CLIM_PARQUET)
        else:
            df = _build_climate_parquet()
        df = df.copy()
        df["woy"] = (df["epiweek"] % 100).astype(int)
        df["widx"] = _widx(df["epiweek"].to_numpy())
        return {int(c): g.reset_index(drop=True) for c, g in df.groupby("uf_code")}

    # --- Fourier design ----------------------------------------------------------
    def _fourier(self, woy: np.ndarray) -> np.ndarray:
        ang = 2.0 * np.pi * (woy.astype(float)) / self.PERIOD
        cols = []
        for k in range(1, self.HARMONICS + 1):
            cols.append(np.sin(k * ang))
            cols.append(np.cos(k * ang))
        return np.column_stack(cols)

    def forecast_one(self, panel, season, uf: str) -> pd.DataFrame:
        hist = panel.history(uf, season)
        tgt = panel.target(uf, season)
        uf_code = int(hist["uf_code"].iloc[0]) if len(hist) else None
        clim = self._clim.get(uf_code)

        n_use = int(hist["casos"].notna().sum())
        use_climate = self.USE_CLIMATE and clim is not None and n_use >= self.MIN_TRAIN
        use_trend = self.USE_TREND and n_use >= self.MIN_TRAIN

        # ---- filled, leakage-safe climate series keyed by continuous week index ----
        filled: dict[int, np.ndarray] = {}
        woy_of: dict[int, int] = {}
        if use_climate:
            cutoff_widx = int(_widx(np.array([season.cutoff]))[0])
            le = clim[clim["epiweek"] <= season.cutoff]
            # per-week-of-year climatology from history <= cutoff
            climo = {int(w): le.loc[le["woy"] == w, list(self.CLIM_FEATURES)].mean().to_numpy(float)
                     for w in le["woy"].unique()}
            glob = le[list(self.CLIM_FEATURES)].mean().to_numpy(float)
            actual = {int(r.widx): np.array([getattr(r, c) for c in self.CLIM_FEATURES], float)
                      for r in le.itertuples()}
            # woy for ANY needed week index: union of climate + this state's panel calendar
            for r in clim.itertuples():
                woy_of[int(r.widx)] = int(r.woy)
            s_all = panel.series(uf)
            for ew, wi in zip(s_all["epiweek"].to_numpy(), _widx(s_all["epiweek"].to_numpy())):
                woy_of[int(wi)] = int(ew % 100)

            def fill(wi: int) -> np.ndarray:
                if wi <= cutoff_widx and wi in actual:
                    return actual[wi]
                w = woy_of.get(wi)
                return climo.get(w, glob) if w is not None else glob
        else:
            def fill(wi: int) -> np.ndarray:  # noqa: ARG001
                return np.empty(0)

        def features(epiweek: np.ndarray) -> np.ndarray:
            woy = (epiweek % 100).astype(int)
            wi = _widx(epiweek)
            blocks = [self._fourier(woy)]
            if use_trend:
                blocks.append(wi.astype(float).reshape(-1, 1))
            if use_climate:
                for L in self.LAGS:
                    lag_block = np.array([fill(int(w) - L) for w in wi])
                    blocks.append(lag_block)
            return np.column_stack(blocks)

        # ---- assemble training matrix ----------------------------------------------
        pop_h = hist["population"].to_numpy(float)
        inc = hist["casos"].to_numpy(float) / np.where(pop_h > 0, pop_h, np.nan) * 1e5
        y = np.log1p(np.clip(inc, 0, None))
        ok = np.isfinite(y)
        Xtr = features(hist["epiweek"].to_numpy())[ok]
        ytr = y[ok]

        if len(ytr) < 12:  # degenerate state: fall back to a flat log-normal climatology
            mu = np.full(len(tgt), np.log1p(np.nanmedian(inc) if np.isfinite(inc).any() else 0.0))
            sig = max(float(np.nanstd(y)) if np.isfinite(y).any() else 1.0, self.SIGMA_FLOOR)
            return self._quantiles(tgt, mu, np.full(len(tgt), sig), np.full(len(tgt), sig))

        scaler = StandardScaler().fit(Xtr)
        model = Ridge(alpha=self.RIDGE_ALPHA).fit(scaler.transform(Xtr), ytr)
        resid = ytr - model.predict(scaler.transform(Xtr))
        sigma_res = max(float(np.std(resid)), self.SIGMA_FLOOR)

        # ---- predict the whole season ----------------------------------------------
        Xtg = scaler.transform(features(tgt["epiweek"].to_numpy()))
        mu = model.predict(Xtg)
        # leakage-safe current-level anchor: shift the whole season by a damped version of the
        # mean fit residual over the last ANCHOR_WEEKS observed weeks (all <= cutoff). Captures a
        # persistent over/under-level (e.g. an outbreak already visible at the cutoff).
        if self.ANCHOR_DAMP > 0 and len(resid) >= self.ANCHOR_WEEKS:
            mu = mu + self.ANCHOR_DAMP * float(np.mean(resid[-self.ANCHOR_WEEKS:]))
        # guard against trend/extrapolation blow-ups: cap at a margin over observed log-incidence
        mu = np.clip(mu, None, float(np.nanmax(y)) + 1.0)

        h = np.arange(len(tgt), dtype=float)
        grow = np.sqrt(1.0 + self.HORIZON_GROWTH * h / max(len(tgt) - 1, 1))
        sig_lo = sigma_res * self.SIGMA_SCALE * grow
        sig_hi = sig_lo * self.SIGMA_UP_EXTRA
        return self._quantiles(tgt, mu, sig_lo, sig_hi)

    def _quantiles(self, tgt, mu, sig_lo, sig_hi) -> pd.DataFrame:
        """Two-piece log-normal on log1p(incidence), scaled back to cases by population."""
        pop = tgt["population"].to_numpy(float)
        scale = pop / 1e5
        q: dict[float, np.ndarray] = {}
        for ql in QUANTILE_LEVELS:
            z = norm.ppf(ql)
            sig = np.where(z >= 0, sig_hi, sig_lo)
            q[ql] = np.expm1(mu + z * sig) * scale
        q[0.5] = np.expm1(mu) * scale
        return quantile_frame(tgt["date"], {ql: q[ql] for ql in QUANTILE_LEVELS})
