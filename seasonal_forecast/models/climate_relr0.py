"""Climate regression + relR0 lead + ocean (ENSO/IOD/PDO) state ("climate_relr0").

This extends the plain :class:`ClimateSeasonalModel` (Fourier seasonality + lagged
temp/precip/humidity climate + linear trend, ridge in log1p-incidence with a two-piece
log-normal spread) with two extra *physics* blocks:

* **relR0 lead** — the climate-driven relative transmissibility ``relR0`` LEADS cases by
  ~10 weeks, so we add it at an entomological lead lag (``RELR0_LAGS``, default 10 wk) on
  top of the climate lags, plus a leakage-safe **pre-season relR0 level** per (uf, season
  year) from EW10-25 (the only relR0 information that is actually *observed* before the
  forecast season starts — the lagged target-season relR0 itself is filled from the
  pre-cutoff week-of-year climatology, so it carries little beyond the Fourier shape).
* **ocean state** — national ENSO / IOD / PDO. Observed concurrent value for the (past)
  training rows; for the open target season the value is the slow-index state persisted
  from the EW25 cutoff (the ``ocean_features`` provider does this fill). So the ocean block
  contributes a single teleconnection-state *level shift* to the whole forecast season.

Both blocks come from the leakage-safe providers in
:mod:`seasonal_forecast.features.extra` (``relr0_features`` / ``ocean_features``), which
already cut at EW25 and fill the future from a pre-cutoff climatology / persistence. We
never touch a value dated after the season cutoff.

Toggles (``USE_RELR0`` / ``USE_OCEAN``) make the per-source ablation a one-liner. With
both off the model is byte-identical to ``climate`` (same features, same ridge, same
spread) — that is the ablation control. ``FEATURE_JITTER`` adds a tiny seeded Gaussian
perturbation to the standardised training features so a handful of "seeds" give a
run-to-run noise floor for an otherwise deterministic ridge fit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ..features.extra import ocean_features, relr0_features
from .climate import ClimateSeasonalModel, _widx


def _valid_epiweek_mask(epiweek: np.ndarray) -> np.ndarray:
    """True where the integer is a real MMWR epiweek (the extra providers emit a synthetic
    week grid that includes impossible weeks like ``YYYY53`` in 52-week years / ``YYYY99``)."""
    from epiweeks import Week

    out = np.zeros(len(epiweek), dtype=bool)
    seen: dict[int, bool] = {}
    for i, e in enumerate(epiweek):
        e = int(e)
        ok = seen.get(e)
        if ok is None:
            try:
                Week(e // 100, e % 100, system="CDC")
                ok = True
            except (ValueError, Exception):
                ok = False
            seen[e] = ok
        out[i] = ok
    return out


class ClimateRelR0Model(ClimateSeasonalModel):
    name = "climate_relr0"

    # --- extra-source switches (ablation levers) ---------------------------------
    USE_RELR0 = True          # add lagged relR0 lead + pre-season relR0 level
    USE_OCEAN = True          # add ENSO/IOD/PDO (concurrent in train, cutoff-persisted in target)
    RELR0_LAGS = (10,)        # entomological LEAD lag(s) for relR0 (weeks); relR0 leads cases ~10wk
    USE_RELR0_PRESEASON = True  # leakage-safe per-(uf,year) pre-season relR0 level (EW10-25)
    OCEAN_COLS = ("enso", "iod", "pdo")

    # run-to-run noise probe: tiny seeded jitter on standardised training features.
    FEATURE_JITTER = 0.0      # std of Gaussian noise added to standardised Xtr (0 = deterministic)
    JITTER_SEED = 0

    def __init__(self, **overrides):
        super().__init__(**overrides)

    # ----------------------------------------------------- extra leakage-safe fills
    def _relr0_fill(self, season, uf: str, woy_of: dict[int, int]):
        """Return ``(fill(widx), preseason_by_year, glob)`` for relR0 in continuous-week space."""
        rdf = relr0_features(season)
        rg = rdf[rdf["uf"] == uf]
        rg = rg[_valid_epiweek_mask(rg["epiweek"].to_numpy())]
        cutoff = season.cutoff
        wi = _widx(rg["epiweek"].to_numpy())
        vals = rg["relr0"].to_numpy(float)
        by_widx = {int(w): float(v) for w, v in zip(wi, vals) if np.isfinite(v)}
        pre = rg[rg["epiweek"] <= cutoff]
        climo = pre.assign(woy=pre["epiweek"] % 100).groupby("woy")["relr0"].mean().to_dict()
        glob = float(pre["relr0"].mean()) if len(pre) else float(np.nanmean(vals))
        # per-(year) pre-season level from EW10-25 (all <= cutoff for any training/target row)
        ps = pre[(pre["epiweek"] % 100 >= 10) & (pre["epiweek"] % 100 <= 25)]
        preseason_by_year = (ps.assign(year=ps["epiweek"] // 100)
                             .groupby("year")["relr0"].mean().to_dict())

        def fill(w: int) -> float:
            v = by_widx.get(w)
            if v is not None:
                return v
            wy = woy_of.get(w)
            return climo.get(wy, glob) if wy is not None else glob

        return fill, {int(k): float(v) for k, v in preseason_by_year.items()}, glob

    def _ocean_fill(self, season):
        """Return ``(fill(widx)->vec, cutoff_vec)`` for the ocean indices in week-index space."""
        odf = ocean_features(season)
        odf = odf[_valid_epiweek_mask(odf["epiweek"].to_numpy())]
        cols = list(self.OCEAN_COLS)
        wi = _widx(odf["epiweek"].to_numpy())
        mat = odf[cols].to_numpy(float)
        by_widx = {int(w): mat[i] for i, w in enumerate(wi)}
        cutvec = odf[[f"{c}_cutoff" for c in cols]].iloc[0].to_numpy(float)

        def fill(w: int) -> np.ndarray:
            v = by_widx.get(w)
            return v if v is not None else cutvec

        return fill, cutvec

    # --------------------------------------------------------------- forecast (one)
    def forecast_one(self, panel, season, uf: str) -> pd.DataFrame:
        hist = panel.history(uf, season)
        tgt = panel.target(uf, season)
        uf_code = int(hist["uf_code"].iloc[0]) if len(hist) else None
        clim = self._clim.get(uf_code)

        n_use = int(hist["casos"].notna().sum())
        use_climate = self.USE_CLIMATE and clim is not None and n_use >= self.MIN_TRAIN
        use_trend = self.USE_TREND and n_use >= self.MIN_TRAIN
        use_relr0 = self.USE_RELR0 and n_use >= self.MIN_TRAIN
        use_ocean = self.USE_OCEAN and n_use >= self.MIN_TRAIN

        # ---- woy lookup for any needed continuous week index (from this state's calendar) ----
        woy_of: dict[int, int] = {}
        s_all = panel.series(uf)
        for ew, widx in zip(s_all["epiweek"].to_numpy(), _widx(s_all["epiweek"].to_numpy())):
            woy_of[int(widx)] = int(ew % 100)

        # ---- filled, leakage-safe climate series keyed by continuous week index ----
        if use_climate:
            cutoff_widx = int(_widx(np.array([season.cutoff]))[0])
            le = clim[clim["epiweek"] <= season.cutoff]
            climo = {int(w): le.loc[le["woy"] == w, list(self.CLIM_FEATURES)].mean().to_numpy(float)
                     for w in le["woy"].unique()}
            glob = le[list(self.CLIM_FEATURES)].mean().to_numpy(float)
            actual = {int(r.widx): np.array([getattr(r, c) for c in self.CLIM_FEATURES], float)
                      for r in le.itertuples()}
            for r in clim.itertuples():
                woy_of[int(r.widx)] = int(r.woy)

            def clim_fill(wi: int) -> np.ndarray:
                if wi <= cutoff_widx and wi in actual:
                    return actual[wi]
                w = woy_of.get(wi)
                return climo.get(w, glob) if w is not None else glob

        # ---- extra leakage-safe blocks ----
        if use_relr0:
            r0_fill, preseason_by_year, r0_glob = self._relr0_fill(season, uf, woy_of)
        if use_ocean:
            oc_fill, oc_cut = self._ocean_fill(season)

        def features(epiweek: np.ndarray, season_year: np.ndarray | None = None) -> np.ndarray:
            woy = (epiweek % 100).astype(int)
            wi = _widx(epiweek)
            blocks = [self._fourier(woy)]
            if use_trend:
                blocks.append(wi.astype(float).reshape(-1, 1))
            if use_climate:
                for L in self.LAGS:
                    blocks.append(np.array([clim_fill(int(w) - L) for w in wi]))
            if use_relr0:
                for L in self.RELR0_LAGS:
                    blocks.append(np.array([r0_fill(int(w) - L) for w in wi]).reshape(-1, 1))
                if self.USE_RELR0_PRESEASON:
                    sy = season_year if season_year is not None else np.where(woy >= 41, epiweek // 100, epiweek // 100 - 1)
                    ps = np.array([preseason_by_year.get(int(y), r0_glob) for y in sy]).reshape(-1, 1)
                    blocks.append(ps)
            if use_ocean:
                blocks.append(np.array([oc_fill(int(w)) for w in wi]))
            return np.column_stack(blocks)

        # ---- assemble training matrix ----------------------------------------------
        pop_h = hist["population"].to_numpy(float)
        inc = hist["casos"].to_numpy(float) / np.where(pop_h > 0, pop_h, np.nan) * 1e5
        y = np.log1p(np.clip(inc, 0, None))
        ok = np.isfinite(y)
        Xtr = features(hist["epiweek"].to_numpy(), hist["season_year"].to_numpy())[ok]
        ytr = y[ok]

        if len(ytr) < 12:
            mu = np.full(len(tgt), np.log1p(np.nanmedian(inc) if np.isfinite(inc).any() else 0.0))
            sig = max(float(np.nanstd(y)) if np.isfinite(y).any() else 1.0, self.SIGMA_FLOOR)
            return self._quantiles(tgt, mu, np.full(len(tgt), sig), np.full(len(tgt), sig))

        scaler = StandardScaler().fit(Xtr)
        Xtr_s = scaler.transform(Xtr)
        if self.FEATURE_JITTER > 0:
            rng = np.random.default_rng(self.JITTER_SEED)
            Xtr_s = Xtr_s + rng.normal(0.0, self.FEATURE_JITTER, Xtr_s.shape)
        model = Ridge(alpha=self.RIDGE_ALPHA).fit(Xtr_s, ytr)
        resid = ytr - model.predict(Xtr_s)
        sigma_res = max(float(np.std(resid)), self.SIGMA_FLOOR)

        # ---- predict the whole season ----------------------------------------------
        Xtg = scaler.transform(features(tgt["epiweek"].to_numpy(), tgt["season_year"].to_numpy()))
        mu = model.predict(Xtg)
        if self.ANCHOR_DAMP > 0 and len(resid) >= self.ANCHOR_WEEKS:
            mu = mu + self.ANCHOR_DAMP * float(np.mean(resid[-self.ANCHOR_WEEKS:]))
        mu = np.clip(mu, None, float(np.nanmax(y)) + 1.0)

        h = np.arange(len(tgt), dtype=float)
        grow = np.sqrt(1.0 + self.HORIZON_GROWTH * h / max(len(tgt) - 1, 1))
        sig_lo = sigma_res * self.SIGMA_SCALE * grow
        sig_hi = sig_lo * self.SIGMA_UP_EXTRA
        return self._quantiles(tgt, mu, sig_lo, sig_hi)
