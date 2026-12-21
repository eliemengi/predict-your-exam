"""PYE history statistics (exampredict.course.history): segmentation parsing/validation, per-paper normalised
shares with a subtask-level scope filter, occurrence summaries, leakage-free rolling backtest, dependence-aware
novelty. Synthetic data only."""
from __future__ import annotations

import pytest

from exampredict.course import history as H

SEG = "\n".join([
    "# paper task sub points primary secondary method scope note",
    "A\t1\ta\t6\tT.X\tT.Y\tm1\tin\t",
    "A\t1\tb\t4\tT.Y\t\tm2\tin\t",
    "A\t2\t-\t10\tT.Z\t\tm3\tout\t",
    "B\t1\t-\t10\tT.X\t\tm1\tin\tsynthetic",
    "C\t1\t-\t5\tT.Z\t\tm3\tout\t",
    "D\t1\ta\t3\tT.Y\tT.X\tm2\tin\t",
    "D\t1\tb\t7\tT.X\t\tm1\tunc\t",
    "E\t1\t-\t10\tT.Y\t\tm2\tin\t",
    "F\t1\t-\t10\tT.X\t\tm1\tin\t",
])
PAPERS = {"A": {"task_points": {"1": 10, "2": 10}, "total_points": 20},
          "B": {"task_points": {"1": 10}, "total_points": 10},
          "C": {"task_points": {"1": 5}, "total_points": 5},
          "D": {"task_points": {"1": 10}, "total_points": 10},
          "E": {"task_points": {"1": 10}, "total_points": 10},
          "F": {"task_points": {"1": 10}, "total_points": 10}}
ORDER = list(PAPERS)


def test_parse_and_validate_reproduce_printed_points():
    rows = H.parse_segmentation(SEG)
    assert len(rows) == 9 and rows[0]["secondary"] == ["T.Y"] and rows[3]["note"] == "synthetic"
    assert H.validate(rows, PAPERS) == []
    bad = dict(PAPERS, A={"task_points": {"1": 11, "2": 10}, "total_points": 21})
    assert any("task 1" in e for e in H.validate(rows, bad))
    assert any("unknown scope" in e for e in H.validate(rows + [dict(rows[0], sub="z", scope="maybe")], PAPERS))
    assert any("duplicate" in e for e in H.validate(rows + [dict(rows[0])], PAPERS))
    with pytest.raises(H.HistoryError):
        H.parse_segmentation("A\t1\ta\tsix\tT.X\t\tm\tin")


def test_scope_filter_is_subtask_level_and_empty_papers_are_missing():
    rows = H.parse_segmentation(SEG)
    full = H.paper_vectors(rows, ORDER)
    inb = H.paper_vectors(rows, ORDER, keep=("in",))
    assert full["A"]["shares"] == {"T.X": 0.3, "T.Y": 0.2, "T.Z": 0.5}
    assert inb["A"]["shares"] == {"T.X": 0.6, "T.Y": 0.4} and inb["A"]["kept_fraction"] == 0.5
    assert inb["C"]["missing"] and inb["C"]["shares"] == {}          # missing, never a zero observation
    assert inb["D"]["shares"] == {"T.Y": 1.0}
    with_unc = H.paper_vectors(rows, ORDER, keep=("in", "unc"))
    assert with_unc["D"]["shares"] == {"T.X": 0.7, "T.Y": 0.3}
    split = H.paper_vectors(rows, ORDER, topic_of=lambda r: {"T.X": 0.5, "T.W": 0.5} if r["primary"] == "T.Z"
                            else {r["primary"]: 1.0})
    assert split["C"]["shares"] == {"T.W": 0.5, "T.X": 0.5}
    with pytest.raises(H.HistoryError):
        H.paper_vectors(rows, ORDER, topic_of=lambda r: {r["primary"]: 0.9})
    # secondary tags never carry points but are counted as presence
    assert H.secondary_presence(rows, ["A", "D"], keep=("in",))["T.X"] == 2
    assert inb["D"]["shares"].get("T.X") is None


def test_occurrence_table_excludes_missing_papers_and_smooths():
    rows = H.parse_segmentation(SEG)
    v = H.paper_vectors(rows, ORDER, keep=("in",))
    tab = {r["topic"]: r for r in H.occurrence_table(v, ORDER, half_life=2.0)}
    assert tab["T.X"]["n_papers"] == 5                                   # C is missing, not counted
    assert tab["T.X"]["present"] == 3 and tab["T.X"]["freq_jeffreys"] == pytest.approx(3.5 / 6)
    lo, hi = tab["T.X"]["wilson95"]
    assert 0 < lo < 0.6 < hi < 1
    assert tab["T.Y"]["mean_share"] == pytest.approx((0.4 + 0 + 1 + 1 + 0) / 5)
    assert sum(r["mean_share"] for r in tab.values()) == pytest.approx(1.0)
    assert sum(r["recency_mean_share"] for r in tab.values()) == pytest.approx(1.0)


def test_mixture_restrict_tvd():
    a, b = {"x": 2.0, "y": 2.0}, {"y": 1.0, "z": 1.0}
    m = H.mixture(a, b, 0.75)
    assert m == pytest.approx({"x": 0.375, "y": 0.5, "z": 0.125})
    assert H.mixture(a, b, 1.0) == pytest.approx({"x": 0.5, "y": 0.5, "z": 0.0})
    with pytest.raises(H.HistoryError):
        H.mixture(a, b, 1.5)
    r, dropped = H.restrict({"x": 0.5, "y": 0.25, "z": 0.25}, ["x", "y"])
    assert r == pytest.approx({"x": 2 / 3, "y": 1 / 3}) and dropped == pytest.approx(0.25)
    assert H.tvd(a, a) == 0 and H.tvd({"x": 1}, {"y": 1}) == pytest.approx(1.0)
    assert H.recency_weights(["p", "q", "r"], 1.0) == {"p": 0.25, "q": 0.5, "r": 1.0}


def test_backtest_uses_only_earlier_papers():
    rows = H.parse_segmentation(SEG)
    v = H.paper_vectors(rows, ORDER, keep=("in",))
    seen = []

    def spy(vectors, train, vocab):
        seen.append(list(train))
        return {"T.X": 1.0}

    res = H.rolling_backtest(v, ORDER, ["T.X", "T.Y"], min_train=2, predictors={"spy": spy})
    used = [p for p in ORDER if not v[p]["missing"]]
    assert [f["target"] for f in res["folds"]] == used[2:]
    for f, tr in zip(res["folds"], seen):
        assert f["target"] not in tr and tr == used[:used.index(f["target"])]
    full = H.rolling_backtest(v, ORDER, ["T.X", "T.Y"], min_train=2)
    s = full["summary"]
    assert set(s) == {"uniform_vocab", "uniform_seen", "prior_mean", "last", "last5_mean", "recency_hl4"}
    assert all(x["folds"] == 3 for x in s.values())
    assert sum(x["folds_best_tvd"] for x in s.values()) >= 3
    # changing a future paper never changes an earlier fold
    v2 = {k: dict(x) for k, x in v.items()}
    v2["F"] = dict(v2["F"], shares={"T.Y": 1.0})
    again = H.rolling_backtest(v2, ORDER, ["T.X", "T.Y"], min_train=2)
    assert again["folds"][0] == full["folds"][0]


def test_novelty_counts_only_later_reuse():
    tp = {"A": {"1": 10, "2": 10}, "B": {"1": 10}, "C": {"1": 5}}
    dups = [{"a": ["B", "1"], "b": ["A", "2"], "kind": "near"},
            {"a": ["A", "1"], "b": ["C", "1"], "kind": "related"}]
    res = H.novelty(["A", "B", "C"], tp, dups)
    assert res["per_paper"]["A"]["novelty"] == 1.0                     # the earlier paper keeps its evidence
    assert res["per_paper"]["B"]["novelty"] == 0.0 and res["per_paper"]["B"]["reused_tasks"] == ["1"]
    assert res["n_eff_novelty"] == pytest.approx(2.0)
    wider = H.novelty(["A", "B", "C"], tp, dups, kinds=("identical", "near", "related"))
    assert wider["n_eff_novelty"] == pytest.approx(1.0)
    with pytest.raises(H.HistoryError):
        H.novelty(["A"], tp, [{"a": ["A", "1"], "b": ["A", "2"], "kind": "similar"}])
