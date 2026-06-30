"""Model registry with auto-discovery.

Every ``*.py`` file in this directory that defines a :class:`ForecastModel` subclass
is imported and registered automatically — so a new model is added simply by dropping
a file here (no edits to shared files, no merge conflicts between parallel authors).
Heavy/optional model families import defensively: a missing dependency disables just
that one model and records the error in :data:`LOAD_ERRORS`.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

from .base import ForecastModel  # noqa: F401

REGISTRY: dict[str, type] = {}
LOAD_ERRORS: dict[str, str] = {}

_PKG_DIR = Path(__file__).parent
for _mod in pkgutil.iter_modules([str(_PKG_DIR)]):
    if _mod.name == "base":
        continue
    try:
        m = importlib.import_module(f"{__name__}.{_mod.name}")
        for _obj in vars(m).values():
            if isinstance(_obj, type) and issubclass(_obj, ForecastModel) and _obj is not ForecastModel:
                REGISTRY[_obj.name] = _obj
    except Exception as exc:  # pragma: no cover - optional deps
        LOAD_ERRORS[_mod.name] = f"{type(exc).__name__}: {exc}"


def register(cls):
    REGISTRY[cls.name] = cls
    return cls


def get_model(name: str, **params) -> ForecastModel:
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; available: {sorted(REGISTRY)}; load errors: {LOAD_ERRORS}")
    return REGISTRY[name](**params)


def available() -> list[str]:
    return sorted(REGISTRY)
