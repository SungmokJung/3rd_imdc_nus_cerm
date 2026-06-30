"""Spatial structure for Brazil's states: macroregion grouping + land-border adjacency.

Provides the two structures spatial models need — the 5 macroregions (for hierarchical
pooling) and the state adjacency graph (for spatial lags / CAR / neighbour features) —
plus a leakage-safe helper for neighbour pre-season signals (known at the EW25 cutoff).
ES is kept in the adjacency (it can be a neighbour of a target state) but is never a
forecast target.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# UF -> macroregion (N, NE, SE, S, CO)
MACROREGION: dict[str, str] = {
    "RO": "N", "AC": "N", "AM": "N", "RR": "N", "PA": "N", "AP": "N", "TO": "N",
    "MA": "NE", "PI": "NE", "CE": "NE", "RN": "NE", "PB": "NE", "PE": "NE", "AL": "NE", "SE": "NE", "BA": "NE",
    "MG": "SE", "ES": "SE", "RJ": "SE", "SP": "SE",
    "PR": "S", "SC": "S", "RS": "S",
    "MS": "CO", "MT": "CO", "GO": "CO", "DF": "CO",
}

# Land-border adjacency between Brazilian federative units (DF is an enclave in GO).
ADJACENCY: dict[str, list[str]] = {
    "AC": ["AM", "RO"],
    "AL": ["BA", "PE", "SE"],
    "AM": ["AC", "RO", "RR", "PA", "MT"],
    "AP": ["PA"],
    "BA": ["AL", "SE", "PE", "PI", "TO", "GO", "MG", "ES"],
    "CE": ["PI", "PE", "PB", "RN"],
    "DF": ["GO"],
    "ES": ["BA", "MG", "RJ"],
    "GO": ["DF", "MT", "MS", "MG", "BA", "TO"],
    "MA": ["PA", "TO", "PI"],
    "MG": ["BA", "GO", "MS", "SP", "RJ", "ES"],
    "MS": ["MT", "GO", "MG", "SP", "PR"],
    "MT": ["RO", "AM", "PA", "TO", "GO", "MS"],
    "PA": ["AP", "AM", "RR", "MT", "TO", "MA"],
    "PB": ["RN", "CE", "PE"],
    "PE": ["PB", "CE", "PI", "BA", "AL"],
    "PI": ["MA", "CE", "PE", "BA", "TO"],
    "PR": ["SP", "MS", "SC"],
    "RJ": ["MG", "ES", "SP"],
    "RN": ["CE", "PB"],
    "RO": ["AC", "AM", "MT"],
    "RR": ["AM", "PA"],
    "RS": ["SC"],
    "SC": ["PR", "RS"],
    "SE": ["AL", "BA"],
    "SP": ["RJ", "MG", "MS", "PR"],
    "TO": ["PA", "MA", "PI", "BA", "GO", "MT"],
}


def preseason_incidence(panel, season, weeks=(10, 25)) -> dict[str, float]:
    """Each uf's mean log1p-incidence over EW``weeks`` of the issue year (known at cutoff).

    A leakage-safe spatial signal: a state's own and its neighbours'/region's early-season
    activity in the issue year, available at EW25. Returns ``{uf: level}`` for all UFs.
    """
    df = panel.df.copy()
    df["woy"] = df["epiweek"] % 100
    lo, hi = weeks
    pre = df[(df["epiweek"] // 100 == season.start_year) & (df["woy"] >= lo) & (df["woy"] <= hi)]
    pre = pre.dropna(subset=["casos"])
    g = pre.groupby("uf").apply(lambda d: np.log1p(d["casos"].sum() / d["population"].mean() * 1e5))
    return {uf: float(v) for uf, v in g.items()}


def neighbour_mean(level: dict[str, float], uf: str, *, include_self: bool = False) -> float:
    """Mean of a per-uf signal over ``uf``'s neighbours (optionally including itself)."""
    nb = list(ADJACENCY.get(uf, []))
    if include_self:
        nb = [uf, *nb]
    vals = [level[n] for n in nb if n in level and np.isfinite(level[n])]
    return float(np.mean(vals)) if vals else float("nan")


def region_mean(level: dict[str, float], uf: str) -> float:
    """Mean of a per-uf signal over all UFs in ``uf``'s macroregion."""
    reg = MACROREGION.get(uf)
    vals = [v for u, v in level.items() if MACROREGION.get(u) == reg and np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")
