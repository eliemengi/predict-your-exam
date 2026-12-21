import pytest

from exampredict.segment.points import parse


@pytest.mark.parametrize("raw,parts,total", [
    ("2+2+1+2+1 = 8 Punkte", (2, 2, 1, 2, 1), 8),
    ("7*2 = 14 Punkte", (2,) * 7, 14),
    ("1+6+7*2 = 21 Punkte", (1, 6) + (2,) * 7, 21),
    ("2+4 · 3+2 · 4 = 22 Punkte", (2, 3, 3, 3, 3, 4, 4), 22),
    ("12+3 · 3+4+5 = 30 Punkte", (12, 3, 3, 3, 4, 5), 30),
    ("3+10+2+7=22", (3, 10, 2, 7), 22),
    ("12 + 7 + 7 + 6 = 32 Punkte", (12, 7, 7, 6), 32),
])
def test_itemised(raw, parts, total):
    pe = parse(raw)
    assert pe is not None and pe.parts == tuple(float(p) for p in parts) and pe.total == total and pe.consistent


def test_total_only():
    pe = parse("8 Punkte")
    assert pe.parts is None and pe.total == 8


def test_inconsistent_sum_is_reported_not_fixed():
    pe = parse("2+3 = 6 Punkte")
    assert pe.total == 6 and not pe.consistent and pe.parts == (2.0, 3.0)


@pytest.mark.parametrize("raw", ["mindestens Teile (a) und (b)", "Seite 5; darf abgetrennt werden", "", "a+b"])
def test_non_point_text(raw):
    assert parse(raw) is None
