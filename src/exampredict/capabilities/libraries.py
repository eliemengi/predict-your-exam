"""Closed list of task-family registries. A course names one of them in its private generation settings; there is no import by an
arbitrary name. Every registry offers ``ALL``, ``CONCEPTS``, ``ADMISSIBLE``, ``VARIABLE_PARTS``, ``fingerprints`` and
``corpus_entries``."""
from __future__ import annotations

import importlib
from types import ModuleType

DEFAULT = "extended"
REGISTRIES = {"extended": "exampredict.capabilities.extended", "digital": "exampredict.capabilities.digital"}


def load(name: str | None = None) -> ModuleType:
    if (name or DEFAULT) not in REGISTRIES:
        raise ValueError(f"unknown task-family registry {name!r}; known: {', '.join(REGISTRIES)}")
    return importlib.import_module(REGISTRIES[name or DEFAULT])
