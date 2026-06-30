"""Heavier upper-tail seasonal members for the chikungunya-CITY challenge.

Chikungunya city series are low-count, so their seasonal intervals have narrow upper
tails and the default stack under-covers (cov95 ~0.83). Log-space tail widening
(SeasonalBaseline sigma_scale / low tail_df) is unusable here — for low counts the
multiplicative log-tail produces astronomically large upper quantiles and blows up WIS.

The controlled lever is :class:`DynamicScaling`'s *additive* ``tail_widen``: it keeps the
median and 50% body fixed and only stretches the outer (>=90%) quantiles away from the
median by a fixed factor, so coverage rises in a bounded, WIS-stable way. These are just
``DynamicScaling`` with a baked-in ``tail_widen`` so they can serve as registered stack
members (the stack instantiates members by name with no args). Leakage-safe — the intensity
factor still uses only EW1-25 of the issue year. Own file, auto-discovered; nothing shared
is edited.
"""

from __future__ import annotations

from .dynamic_scaling import DynamicScaling


class DSTail25(DynamicScaling):
    name = "ds_tail25"

    def __init__(self, **kw):
        kw.setdefault("tail_widen", 2.5)
        super().__init__(**kw)


class DSTail30(DynamicScaling):
    name = "ds_tail30"

    def __init__(self, **kw):
        kw.setdefault("tail_widen", 3.0)
        super().__init__(**kw)


class DSTail40(DynamicScaling):
    name = "ds_tail40"

    def __init__(self, **kw):
        kw.setdefault("tail_widen", 4.0)
        super().__init__(**kw)
