# Synthetic example documents and exam records.
"""Unit tests for labels, historical features, structure and curriculum helpers (synthetic data)."""
import datetime as dt
import math

import pytest

from exampredict.annotation import AnnotationItem, ExamAnnotation, load_taxonomy
from exampredict.evaluation.temporal import TemporalLeakageError
from exampredict.features.config import load_feature_config
from exampredict.features.curriculum import map_exercise, parse_stand
from exampredict.features.historical import Obs, historical_features
from exampredict.features.labels import build_exam, task_group_labels, topic_labels
from exampredict.features.structure import DescriptorSet, link_texts, topic_sequence

TAX = load_taxonomy()
CFG = load_feature_config()
CODES = ["MOD", "POLY", "LA", "FUNC"]
PARAMS = {"smoothing_alpha": 1, "smoothing_beta": 1, "recent_k": 2, "half_life_exams": 2.0}


def _seg(points_b=10.0, bonus=False):
    return {"exam_key": "MT-X", "doc_key": "d", "kind": "midterm", "attempt": "main", "exam_date": "2025-01-01",
            "semester": "WS2024/25", "total_points": 40.0, "author_stated": None,
            "tasks": [{"number": 1, "subtasks": [{"label": "a", "points": 10.0, "is_bonus": False, "page_no": 2},
                                                 {"label": "b", "points": points_b, "is_bonus": False, "page_no": 2}]},
                      {"number": 2, "subtasks": [{"label": "", "points": 20.0, "is_bonus": False, "page_no": 3}]},
                      {"number": 3, "subtasks": [{"label": "", "points": 5.0, "is_bonus": True, "page_no": 3}]}]}


def _ann(status="proposed", reviewer=None, drop=None, rejected=None):
    items = {
        "1a": AnnotationItem("1a", {"MOD.LINEQ": 1.0}, ["MOD.INV"], ["SOLVE_EQUATION"], 0.9, status),
        "1b": AnnotationItem("1b", {"MOD.ARITH": 0.5, "LA.SPACE": 0.5}, [], ["COMPUTE", "EXPLAIN"], 0.6, status),
        "2": AnnotationItem("2", {"POLY.DIV": 1.0}, ["FUNC.DEF"], ["COMPUTE"], 0.9, status),
        "3": AnnotationItem("3", {"FUNC.PROP": 1.0}, [], ["PROOF"], 0.9, status),   # bonus part
    }
    if drop:
        items.pop(drop)
    if rejected:
        items[rejected].status = "rejected"
    return ExamAnnotation("MT-X", "d", "a", reviewer, status, items)


def test_point_shares_multi_topic_weighting_and_bonus_exclusion():
    lab = topic_labels(build_exam(_seg(), _ann()), CODES, TAX, "exploratory")
    # regular points 10+10+20 = 40; bonus task 3 (FUNC) excluded from numerator and denominator
    assert lab["MOD"].share == pytest.approx((10 + 5) / 40)
    assert lab["LA"].share == pytest.approx(5 / 40)
    assert lab["POLY"].share == pytest.approx(20 / 40)
    assert lab["FUNC"].present == 0.0 and lab["FUNC"].share == 0.0   # only bonus -> not a regular occurrence
    assert lab["FUNC"].vehicle_present == 1.0                         # vehicle kept separate
    assert sum(v.share for v in lab.values()) == pytest.approx(1.0)
    assert lab["MOD"].present == 1.0 and lab["LA"].present == 1.0


def test_task_type_points_split_equally():
    lab = task_group_labels(build_exam(_seg(), _ann()), CFG.task_type_groups, "exploratory")
    assert lab["CALC"].share == pytest.approx((10 + 5 + 20) / 40)
    assert lab["REASON"].share == pytest.approx(5 / 40)
    assert lab["PROOF"].present == 0.0           # proof only in the bonus part
    assert sum(v.share for v in lab.values()) == pytest.approx(1.0)


def test_missing_coverage_is_missing_not_zero():
    exam = build_exam(_seg(), _ann(drop="2"))
    assert exam.problems and not exam.usable("exploratory")
    lab = topic_labels(exam, CODES, TAX, "exploratory")
    assert all(math.isnan(v.present) and math.isnan(v.share) for v in lab.values())
    assert not build_exam(_seg(), None).usable("exploratory")
    assert not build_exam(_seg(), _ann(rejected="1a")).usable("exploratory")


def test_unknown_points_give_missing_share_but_known_occurrence():
    lab = topic_labels(build_exam(_seg(points_b=None), _ann()), CODES, TAX, "exploratory")
    assert lab["MOD"].present == 1.0 and math.isnan(lab["MOD"].share)


def test_proposed_vs_verified_modes():
    proposed = build_exam(_seg(), _ann())
    assert proposed.usable("exploratory") and not proposed.usable("validated")
    verified = build_exam(_seg(), _ann(status="verified", reviewer="Erika Musterfrau"))
    assert verified.annotation_status == "verified" and verified.usable("validated")
    no_reviewer = build_exam(_seg(), _ann(status="verified"))
    assert not no_reviewer.usable("validated")
    with pytest.raises(ValueError):
        proposed.usable("anything")


def _obs(key, date, present, share, term="WS", vehicle=0.0):
    return Obs(key, dt.date.fromisoformat(date), term, present, share, vehicle)


def test_historical_feature_values():
    hist = [_obs("A", "2023-12-11", 1.0, 0.2), _obs("B", "2024-06-01", 0.0, 0.0, "SS"),
            _obs("C", "2024-12-01", 1.0, 0.4), _obs("D", "2025-05-01", math.nan, math.nan, "SS"),
            _obs("E", "2025-06-01", 0.0, 0.0, "SS", vehicle=1.0)]
    f, used = historical_features(dt.date(2025, 12, 1), "WS", hist, PARAMS)
    assert used == ["A", "B", "C", "E"]                      # missing label skipped, not counted as absent
    assert f["hist_n_prev"] == 4 and f["hist_prev_count"] == 2
    assert f["hist_occ_rate"] == 0.5 and f["hist_occ_rate_smoothed"] == pytest.approx(3 / 6)
    assert f["hist_recent_rate"] == 0.5                      # last 2 observed: C=1, E=0
    assert f["hist_same_term_n"] == 2 and f["hist_same_term_rate"] == 1.0
    assert f["hist_absence_streak"] == 1 and f["hist_presence_streak"] == 0
    assert f["hist_exams_since_last"] == 1
    assert f["hist_days_since_last"] == (dt.date(2025, 12, 1) - dt.date(2024, 12, 1)).days
    w = [0.5 ** (a / 2) for a in (3, 2, 1, 0)]
    assert f["hist_rw_rate"] == pytest.approx((w[0] + w[2]) / sum(w))
    assert f["hist_share_mean"] == pytest.approx(0.15)       # unconditional (zeros included)
    assert f["hist_share_mean_cond"] == pytest.approx(0.3)   # only exams with the topic
    assert f["hist_share_max"] == 0.4 and f["hist_share_last"] == 0.0
    assert f["hist_vehicle_rate"] == 0.25


def test_historical_cold_start_and_never_seen():
    f, used = historical_features(dt.date(2024, 1, 1), "WS", [], PARAMS)
    assert used == [] and f["hist_n_prev"] == 0 and f["hist_occ_rate_smoothed"] == 0.5
    assert math.isnan(f["hist_occ_rate"]) and math.isnan(f["hist_share_mean"])
    f, _ = historical_features(dt.date(2025, 1, 1), "WS", [_obs("A", "2024-01-01", 0.0, 0.0)], PARAMS)
    assert math.isnan(f["hist_exams_since_last"]) and math.isnan(f["hist_share_std"])


def test_history_on_or_after_cutoff_is_rejected():
    with pytest.raises(TemporalLeakageError):
        historical_features(dt.date(2024, 1, 1), "WS", [_obs("A", "2024-01-01", 1.0, 0.5)], PARAMS)


def test_parse_stand_and_title_mapping():
    assert parse_stand("Stand: 29. November 2026") == dt.date(2026, 11, 29)
    assert parse_stand("unbekannt") is None
    ds = DescriptorSet(CFG.raw["descriptors"])
    rules = CFG.raw["exercise_title_rules"]
    assert map_exercise({"title": "Lineare Gleichungen mit Restklassen", "text": ""}, rules, ds)[0] == ["MOD"]
    assert map_exercise({"title": "Mengenoperationen", "text": ""}, rules, ds)[0] == ["SETS"]
    assert map_exercise({"title": "Polynomring R[X]", "text": ""}, rules, ds)[0] == ["POLY"]
    topics, method = map_exercise({"title": "Fehlersuche", "text": "Berechnen Sie ggT(12, 18)"}, rules, ds)
    assert method == "descriptor" and "DIV" in topics


def test_similarity_levels_and_evidence():
    ds = DescriptorSet(CFG.raw["descriptors"])
    thr = CFG.raw["similarity"]
    left = {"exact": "Berechnen Sie ggT(84, 30) mit dem erweiterten Euklidischen Algorithmus.",
            "diffnum": "Erstellen Sie die Multiplikationstafel für Z_6.",
            "concept": "Ist f injektiv? Begründen Sie."}
    right = {"r1": "Berechnen Sie ggT(84, 30) mit dem erweiterten Euklidischen Algorithmus.",
             "r2": "Erstellen Sie die Multiplikationstafel für Z_7 und Z_11.",
             "r3": "Zeigen Sie, dass g surjektiv ist, und bestimmen Sie die Wertetabelle."}
    links = {lk.left: lk for lk in link_texts(left, right, ds, thr)}
    assert links["exact"].level == "exact" and links["exact"].right == "r1"
    assert links["diffnum"].level == "same_type_diff_numbers"
    assert "operation_table" in links["diffnum"].evidence["shared_tags"]
    assert links["concept"].level in ("shared_concept", "same_structure", "same_type_diff_numbers")
    assert all(0 <= lk.score <= 1 for lk in links.values())


def test_topic_sequence_merges_repeats():
    items = [("1a", {"MOD.ARITH": 1}), ("1b", {"MOD.INV": 1}), ("2", {"POLY.DIV": 1}), ("3", {})]
    assert topic_sequence(items, TAX.coarse) == ["MOD", "POLY"]
