"""Episcanner-only GBM — the one extra source that survived honest checking.

Of St/Stk, relR0, ocean, afya, episcanner, only episcanner's prior-epidemic size
generalises (leave-one-season-out corr +0.26 over 361 state-seasons; leak-safe — the
year-Y epidemic completes before the EW25 cutoff). ocean was an N=4 ENSO mirage
(LOO -0.22), relR0/afya injected noise, susceptibility was neutral. This drops them all
and keeps episcanner on top of the spatial_gbm design.
"""
from __future__ import annotations
from .gbm_extra import GBMExtra


class GBMEpi(GBMExtra):
    name = "gbm_epi"
    USE_SUSC = False
    USE_RELR0 = False
    USE_OCEAN = False
    USE_AFYA = False
    USE_EPI = True
