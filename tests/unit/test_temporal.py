# Synthetic example documents and exam records.
import datetime as dt
from dataclasses import dataclass

import pytest

from exampredict.evaluation.temporal import (
    TemporalLeakageError,
    assert_coverage_feature_allowed,
    assert_no_leakage,
    available_before,
    rolling_origin_folds,
)


@dataclass(frozen=True)
class E:
    exam_key: str
    exam_date: dt.date


EXAMS = [E("MT-2024-06-17", dt.date(2024, 6, 17)), E("MT-2023-12-11", dt.date(2023, 12, 11)),
         E("MT-2025-05-12", dt.date(2025, 5, 12)), E("MT-2025-06-23", dt.date(2025, 6, 23))]


def test_folds_are_chronological_and_exam_level():
    folds = rolling_origin_folds(EXAMS)
    assert [f.test_key for f in folds] == ["MT-2024-06-17", "MT-2025-05-12", "MT-2025-06-23"]
    assert folds[-1].train_keys == ("MT-2023-12-11", "MT-2024-06-17", "MT-2025-05-12")
    for f in folds:
        assert f.test_key not in f.train_keys


def test_available_before_is_strict():
    assert [e.exam_key for e in available_before(EXAMS, dt.date(2025, 5, 12))] == ["MT-2023-12-11", "MT-2024-06-17"]


def test_leakage_detected():
    with pytest.raises(TemporalLeakageError):
        assert_no_leakage(EXAMS, dt.date(2025, 1, 1))


def test_current_coverage_never_back_assigned():
    with pytest.raises(TemporalLeakageError):
        assert_coverage_feature_allowed("WS2026/27", "WS2024/25", dt.date(2026, 11, 29), dt.date(2024, 12, 16))
    with pytest.raises(TemporalLeakageError):  # not available before cutoff
        assert_coverage_feature_allowed("WS2026/27", "WS2026/27", dt.date(2026, 12, 20), dt.date(2026, 12, 10))
    assert_coverage_feature_allowed("WS2026/27", "WS2026/27", dt.date(2026, 11, 29), dt.date(2026, 12, 10))


def test_duplicate_dates_require_explicit_order():
    with pytest.raises(ValueError):
        rolling_origin_folds([E("a", dt.date(2024, 1, 1)), E("b", dt.date(2024, 1, 1))])
