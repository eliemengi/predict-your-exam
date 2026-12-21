"""Opaque identifiers. Display names are never identity; ids are random, prefixed and rename-stable."""
from __future__ import annotations

import re
import secrets

PREFIXES = {"profile": "prf", "course": "crs", "source": "src", "revision": "rev", "run": "run"}
_ID = re.compile(r"^(prf|crs|src|rev|run)_[0-9a-f]{12}$")


class IdError(ValueError):
    pass


def new_id(kind: str) -> str:
    try:
        return f"{PREFIXES[kind]}_{secrets.token_hex(6)}"
    except KeyError as exc:
        raise IdError(f"unknown id kind {kind!r}") from exc


def check(value: str, kind: str | None = None) -> str:
    """Validate an id (and optionally its kind). Ids are the only user-influenced path components."""
    if not isinstance(value, str) or not _ID.match(value):
        raise IdError(f"invalid id {value!r}")
    if kind is not None and not value.startswith(PREFIXES[kind] + "_"):
        raise IdError(f"{value!r} is not a {kind} id")
    return value


def is_id(value: object, kind: str | None = None) -> bool:
    try:
        check(value, kind)  # type: ignore[arg-type]
    except IdError:
        return False
    return True
