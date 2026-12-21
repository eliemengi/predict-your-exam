# Synthetic example documents and exam records.
import datetime as dt

from exampredict.segment.exam import parse_cover_table, parse_exam, semester_for

COVER = """Midterm (Haupttermin)
SS 2025
Demo / Mathematik 1
12.05.2025
Hinweise
• Dauer: 90 Minuten
Aufgabe
1
2
Σ
Punkte
9
11
20
Erreicht
"""

PAGE2 = """Aufgabe 1: Teilbarkeit (3+6 = 9 Punkte)
(a). ggT(12, 8)
(b). ggT(15, 4)
Aufgabe 2: Permutationen
(2·4+3 = 11 Punkte)
(a). eins
(b). zwei
(c). drei
(d). (+4 Zusatzpunkte) Bonus
"""


def test_semester_derivation():
    assert semester_for(dt.date(2023, 12, 11), "WS 23")[0] == "WS2023/24"
    assert semester_for(dt.date(2025, 2, 11), "WS 2024")[0] == "WS2024/25"
    assert semester_for(dt.date(2025, 6, 23), "SS 2025")[0] == "SS2025"
    code, flags = semester_for(dt.date(2025, 6, 23), "WS 2025")
    assert code == "SS2025" and flags and flags[0].kind == "semester_mismatch"


def test_parse_exam_happy_path_with_bonus():
    rec = parse_exam("k", "exam_midterm", [(1, COVER), (2, PAGE2)])
    assert rec.exam_key == "MT-2025-05-12" and rec.attempt == "main" and rec.total_points == 20
    assert [t.points for t in rec.tasks] == [9, 11]
    t2 = rec.tasks[1]
    assert [(s.label, s.points, s.is_bonus) for s in t2.subtasks] == [
        ("a", 4, False), ("b", 4, False), ("c", 3, False), ("d", 4, True)]
    assert not [f for f in rec.flags if f.severity == "error"]
    assert any(f.kind == "author_unstated" for f in rec.flags)


def test_cover_vs_heading_mismatch_is_flagged():
    cover = COVER.replace("\n11\n20\n", "\n12\n21\n")
    rec = parse_exam("k", "exam_midterm", [(1, cover), (2, PAGE2)])
    kinds = {f.kind for f in rec.flags if f.severity == "error"}
    assert "cover_vs_heading_points" in kinds and "total_points_mismatch" in kinds


def test_subtask_count_mismatch_is_flagged():
    page = PAGE2.replace("(c). drei\n", "")
    rec = parse_exam("k", "exam_midterm", [(1, COVER), (2, page)])
    assert any(f.kind == "subtask_count_mismatch" for f in rec.flags)
    assert all(s.points is None for s in rec.tasks[1].subtasks if not s.is_bonus)


def test_cover_table_with_bonus_columns():
    lines = "Aufgabe\n1\n2\nΣ1−2\nBonus\nΣ\nNote\nPunkte\n40\n60\n100\n20\n100\nErreicht".splitlines()
    table, flags = parse_cover_table(lines)
    assert table == {"1": 40, "2": 60, "total": 100, "bonus": 20, "total_with_bonus": 100} and not flags


def test_attempt_label_zweittermin_is_resit():
    cover = COVER.replace("(Haupttermin)", "(Zweittermin)")
    assert parse_exam("k", "exam_midterm", [(1, cover), (2, PAGE2)]).attempt == "resit"
