"""Temporal leakage guards for chronological, examination-level backtesting.

Rules enforced here:
1. Training data for a prediction with information cutoff C contains only exams dated < C.
2. Exams are the unit of splitting; sub-parts of one exam never end up on both sides.
3. "Current coverage" features (exercise sheets / lectures of a semester) may only be used for
   the semester they belong to, and only if they were available before the cutoff. They are
   never back-assigned to historical semesters.
"""
from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol


class Dated(Protocol):
    exam_key: str
    exam_date: dt.date


class TemporalLeakageError(RuntimeError):
    pass


@dataclass(frozen=True)
class Fold:
    test_key: str
    cutoff: dt.date
    train_keys: tuple[str, ...]


def available_before(exams: Iterable[Dated], cutoff: dt.date) -> list[Dated]:
    return sorted((e for e in exams if e.exam_date < cutoff), key=lambda e: e.exam_date)


def rolling_origin_folds(exams: Sequence[Dated], min_train: int = 1) -> list[Fold]:
    """One fold per exam (chronological), training on all strictly earlier exams."""
    ordered = sorted(exams, key=lambda e: e.exam_date)
    dates = [e.exam_date for e in ordered]
    if len(set(dates)) != len(dates):
        raise ValueError("two exams share a date; define an explicit ordering first")
    folds = []
    for i, e in enumerate(ordered):
        train = tuple(x.exam_key for x in ordered[:i])
        if len(train) >= min_train:
            folds.append(Fold(e.exam_key, e.exam_date, train))
    return folds


def assert_no_leakage(train: Iterable[Dated], cutoff: dt.date) -> None:
    bad = [e.exam_key for e in train if e.exam_date >= cutoff]
    if bad:
        raise TemporalLeakageError(f"exams on/after cutoff {cutoff} in training data: {bad}")


def assert_coverage_feature_allowed(feature_semester: str, target_semester: str,
                                    available_on: dt.date | None, cutoff: dt.date) -> None:
    """Coverage of semester X may only describe semester X, and only if available before the cutoff."""
    if feature_semester != target_semester:
        raise TemporalLeakageError(
            f"coverage from {feature_semester} must not be assigned to {target_semester}")
    if available_on is None or available_on >= cutoff:
        raise TemporalLeakageError(f"coverage material not provably available before {cutoff}")
