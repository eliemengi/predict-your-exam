"""Parse point expressions printed in task headings, e.g.

    "2+2+1+2+1 = 8 Punkte"   -> [2,2,1,2,1], total 8
    "1+6+7*2 = 21 Punkte"    -> [1,6,2,2,2,2,2,2,2], total 21
    "2+4 · 3+2 · 4 = 22"     -> [2,3,3,3,3,4,4], total 22
    "8 Punkte"               -> parts None, total 8

Convention (verified against subtask-label counts by the validators): ``k*p`` / ``k · p`` means
``k`` sub-parts worth ``p`` points each. If the label count contradicts this, the caller flags it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_MULT = re.compile(r"^\s*(\d+)\s*[*·×x]\s*(\d+(?:[.,]\d+)?)\s*$")
_NUM = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*$")


@dataclass(frozen=True)
class PointExpression:
    raw: str
    parts: tuple[float, ...] | None   # per sub-part points in order, None if not itemised
    total: float | None               # value stated after '=' (or the sole number)
    consistent: bool                  # sum(parts) == total (True if nothing to compare)
    has_multiplier: bool


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def parse(raw: str) -> PointExpression | None:
    """Return None if `raw` does not look like a point expression."""
    s = raw.strip().strip("()").replace("Punkte", "").replace("Punkt", "").strip()
    if not s or not re.search(r"\d", s):
        return None
    if not re.fullmatch(r"[\d\s+*·×x=.,]+", s):
        return None
    lhs, _, rhs = s.partition("=")
    total = _num(rhs) if rhs.strip() else None
    terms = [t for t in lhs.split("+") if t.strip()]
    if not terms:
        return None
    if total is None and len(terms) == 1 and _NUM.match(terms[0]):
        return PointExpression(raw, None, _num(terms[0]), True, False)
    parts: list[float] = []
    has_mult = False
    for t in terms:
        m = _MULT.match(t)
        if m:
            has_mult = True
            parts.extend([_num(m.group(2))] * int(m.group(1)))
            continue
        n = _NUM.match(t)
        if not n:
            return None
        parts.append(_num(n.group(1)))
    if total is None:
        total = sum(parts)
    return PointExpression(raw, tuple(parts), total, abs(sum(parts) - total) < 1e-9, has_mult)
