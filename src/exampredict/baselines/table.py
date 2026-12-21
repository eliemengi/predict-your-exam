"""Exam-level label table reconstructed from a stored dataset snapshot.

Baselines and the evaluation framework consume this table (not raw annotations), so every
result references an immutable snapshot. Missing labels stay missing (``nan``).
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class ExamLabels:
    exam_key: str
    exam_date: dt.date
    semester: str
    attempt: str
    present: dict[str, float]     # unit -> 1 / 0 / nan
    share: dict[str, float]       # unit -> share or nan

    @property
    def term(self) -> str:
        return self.semester[:2]

    @property
    def labelled(self) -> bool:
        return any(not math.isnan(v) for v in self.present.values())


@dataclass
class LabelTable:
    unit_kind: str
    units: list[str]
    exams: list[ExamLabels]                        # chronological, history rows only
    target: dict[str, dict[str, Any]] = field(default_factory=dict)   # unit -> target-row features
    snapshot: dict[str, Any] = field(default_factory=dict)            # snapshot metadata

    def by_key(self, key: str) -> ExamLabels:
        return next(e for e in self.exams if e.exam_key == key)

    def without(self, keys: set[str]) -> LabelTable:
        return LabelTable(self.unit_kind, self.units, [e for e in self.exams if e.exam_key not in keys],
                          self.target, self.snapshot)

    def restrict_units(self, drop: set[str]) -> LabelTable:
        """Drop units and renormalise point shares over the remaining units (sensitivity analysis)."""
        units = [u for u in self.units if u not in drop]
        exams = []
        for e in self.exams:
            tot = sum(e.share[u] for u in units if not math.isnan(e.share[u]))
            share = {u: (e.share[u] / tot if tot > 0 else math.nan) for u in units}
            exams.append(ExamLabels(e.exam_key, e.exam_date, e.semester, e.attempt,
                                    {u: e.present[u] for u in units}, share))
        return LabelTable(self.unit_kind, units, exams, {u: v for u, v in self.target.items() if u in units},
                          self.snapshot)


def from_rows(df: pd.DataFrame, snapshot: dict[str, Any] | None = None) -> LabelTable:
    hist = df[df.row_role == "history"]
    units = sorted(df.unit_id.unique())
    exams = []
    for key, g in hist.groupby("exam_id", sort=False):
        g = g.set_index("unit_id")
        r = g.iloc[0]
        exams.append(ExamLabels(str(key), dt.date.fromisoformat(str(r.exam_date)), str(r.semester_id),
                                str(r.attempt),
                                {u: float(g.target_present.get(u, math.nan)) for u in units},
                                {u: float(g.target_point_share.get(u, math.nan)) for u in units}))
    exams.sort(key=lambda e: e.exam_date)
    tgt = df[df.row_role == "target"]
    target = {str(r["unit_id"]): r.to_dict() for _, r in tgt.iterrows()}
    unit_kind = str(df.unit_kind.iloc[0]) if len(df) else "topic"
    return LabelTable(unit_kind, units, [e for e in exams if e.labelled], target, snapshot or {})
