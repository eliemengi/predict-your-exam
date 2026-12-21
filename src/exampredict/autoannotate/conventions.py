"""Versioned annotation conventions (config/annotation/conventions_v*.yaml).

Conventions are engineering labelling policies: they make annotation deterministic. They are not
human verification and never change an item's verification status.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from exampredict.annotation import Taxonomy
from exampredict.config import CONFIG_DIR

DEFAULT_CONVENTIONS = CONFIG_DIR / "annotation" / "conventions_v1.yaml"
_ITEM = re.compile(r"(?P<exam>[A-Z]{2}-\d{4}-\d{2}-\d{2})/(?P<ref>\d+[a-z]?)")


class ConventionError(ValueError):
    pass


@dataclass(frozen=True)
class Convention:
    name: str
    adopted: str
    options: tuple[str, ...]
    items: tuple[tuple[str, str], ...]
    exceptions: dict[tuple[str, str], str]
    rule: str


@dataclass(frozen=True)
class Conventions:
    conventions_id: str
    version: int
    taxonomy: str
    sha256: str
    conventions: dict[str, Convention]
    taxonomy_gaps: tuple[dict[str, str], ...]

    @property
    def label(self) -> str:
        return f"{self.conventions_id}@{self.version}"

    def target(self, exam_key: str, ref: str) -> tuple[str, str] | None:
        """(convention, option to apply) for an item governed by a convention, else None."""
        for c in self.conventions.values():
            if (exam_key, ref) in c.items:
                return c.name, c.exceptions.get((exam_key, ref), c.adopted)
        return None


def _item(key: Any, where: str) -> tuple[str, str]:
    m = _ITEM.fullmatch(str(key))
    if not m:
        raise ConventionError(f"{where}: item {key!r} must look like MT-2024-06-17/3c")
    return m["exam"], m["ref"]


def load_conventions(path: Path | None = None, tax: Taxonomy | None = None) -> Conventions:
    path = path or DEFAULT_CONVENTIONS
    blob = path.read_bytes()
    raw = yaml.safe_load(blob.decode("utf-8")) or {}
    if raw.get("status") != "engineering_default":
        raise ConventionError("conventions must declare status: engineering_default (never a verification)")
    if tax is not None and raw.get("taxonomy") != f"{tax.taxonomy_id}@{tax.version}":
        raise ConventionError(f"taxonomy mismatch {raw.get('taxonomy')!r}")
    out, owner = {}, {}
    for name, c in (raw.get("conventions") or {}).items():
        options = tuple(str(o) for o in c.get("options") or [])
        if c.get("adopted") not in options:
            raise ConventionError(f"{name}: adopted option {c.get('adopted')!r} not in options {options}")
        items = tuple(_item(k, name) for k in c.get("items") or [])
        exceptions = {}
        for k, e in (c.get("exceptions") or {}).items():
            key = _item(k, f"{name}.exceptions")
            if key not in items:
                raise ConventionError(f"{name}: exception {k} is not one of its items")
            if not isinstance(e, dict) or e.get("option") not in options or not e.get("reason"):
                raise ConventionError(f"{name}: exception {k} needs a known option and a reason")
            exceptions[key] = str(e["option"])
        for key in items:
            if key in owner:
                raise ConventionError(f"item {'/'.join(key)} is governed by both {owner[key]} and {name}")
            owner[key] = name
        if not c.get("rule") or not c.get("rationale"):
            raise ConventionError(f"{name}: rule and rationale are required")
        out[name] = Convention(name, str(c["adopted"]), options, items, exceptions, str(c["rule"]))
    gaps = tuple(dict(g) for g in raw.get("taxonomy_gaps") or [])
    return Conventions(str(raw["conventions_id"]), int(raw["version"]), str(raw["taxonomy"]),
                       hashlib.sha256(blob).hexdigest(), out, gaps)
