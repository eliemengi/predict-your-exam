"""Import every template module so that ``core.REGISTRY`` is complete (import side effect, deterministic order)."""
from __future__ import annotations

from exampredict.generator.v2 import (  # noqa: F401
    t_algebra,
    t_extra,
    t_functions,
    t_linalg,
    t_logic,
    t_numbers,
    t_poly,
)
from exampredict.generator.v2.core import REGISTRY

TEMPLATES = REGISTRY
