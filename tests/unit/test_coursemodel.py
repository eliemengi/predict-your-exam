"""Corpus, chronological backtest and ablations of ``exampredict.coursemodel`` on synthetic data."""
from __future__ import annotations

import ast
import datetime as dt
import json
from pathlib import Path

import pytest
from tests.unit.coursemodel_synth import freeze, make_store

from exampredict.baselines.models import Context
from exampredict.coursemodel import analyses as A
from exampredict.coursemodel import backtest as B
from exampredict.coursemodel import corpus as C
from exampredict.coursemodel.models import LagKernel, ReuseSource, TeachingOnly
from exampredict.evaluation.framework import FoldResult

PKG = Path(C.__file__).parent


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return make_store(tmp_path_factory.mktemp("store"))


@pytest.fixture(scope="module")
def result(store):
    return B.run(store)


def edit(store: Path, name: str, fn) -> None:
    p = store / "corpus" / "v1" / name
    d = json.loads(p.read_text(encoding="utf-8"))
    fn(d)
    p.write_text(json.dumps(d), encoding="utf-8")


# ----------------------------------------------------------------- corpus
def test_changed_file_is_refused(tmp_path):
    s = make_store(tmp_path)
    edit(s, "papers.json", lambda d: d["papers"]["X01"].update(total_points=1))
    with pytest.raises(C.CorpusError, match="changed after"):
        C.load(s)


@pytest.mark.parametrize(("change", "message"), [
    (lambda d: d["papers"]["X01"].update(total_points=1), "printed 1"),
    (lambda d: d["papers"]["X05"].update(sha256=d["papers"]["X04"]["sha256"]), "same document"),
    (lambda d: d["papers"]["X05"].update(copies=[{"name": "merged", "sha256": d["papers"]["X01"]["sha256"]}]), "same document"),
    (lambda d: d["papers"]["X05"].update(sort_date=d["papers"]["X04"]["sort_date"]), "strictly increasing"),
    (lambda d: d["papers"]["X05"].update(former_exam="maybe"), "provenance")])
def test_inconsistent_corpus_is_refused(tmp_path, change, message):
    s = make_store(tmp_path)
    edit(s, "papers.json", change)
    freeze(s / "corpus" / "v1")
    with pytest.raises(C.CorpusError, match=message):
        C.load(s)


def test_manifest_cannot_name_a_file_outside(tmp_path):
    s = make_store(tmp_path)
    p = s / "corpus" / "v1" / "manifest.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m["files"]["../../secret.txt"] = "0" * 64
    p.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(C.CorpusError, match="invalid file name"):
        C.load(s)


def test_labels_shares_and_method_rule(store):
    c = C.load(store)
    t = C.label_table(c)
    assert t.units == list(c.units) and all(abs(sum(e.share.values()) - 1) < 1e-12 for e in t.exams)
    assert c.unit_of({"paper": "X", "task": "1", "sub": "a", "primary": "T.A", "method": "M.SPECIAL"}) == "UC"
    with pytest.raises(C.CorpusError, match="no unit"):
        c.unit_of({"paper": "X", "task": "1", "sub": "a", "primary": "T.Z", "method": "M.1"})


def test_repeated_tasks_reduce_the_effective_number(store):
    c = C.load(store)
    s = C.summary(c)
    assert s["novelty"]["X02"] == 1.0 and s["novelty"]["X09"] < 1.0 and s["effective_papers"] < s["papers"]
    full, novel = C.label_table(c).by_key("X09"), C.label_table(c, novel_only=True).by_key("X09")
    assert full.share != novel.share


# ----------------------------------------------------------------- backtest
def test_folds_leave_the_latest_paper_out_of_the_choice(store):
    dev, test = B.folds(C.load(store), B.load_protocol()[0])
    assert test == "X12" and dev == ["X08", "X09", "X10", "X11"]


def test_run_is_reproducible_and_chronological(store, result):
    r, path = result
    r2, path2 = B.run(store)
    assert path == path2 and r["run_id"] == r2["run_id"] and "PROVISIONAL" in r["status"]
    for t in r["tables"].values():
        assert {c["status"] for c in t["leakage_checks"]} == {"pass"} and len(t["leakage_checks"]) == 2
        assert t["n_folds"]["development"] == 4


def test_selection_ignores_the_temporal_test():
    rule = {"default": "D@all", "margin": 0.01, "min_win_share": 0.6, "min_win_share_untested": 0.75}

    def rs(pid, vals):
        return [FoldResult(pid, "rolling_origin", f"f{i}", "SS2020", dt.date(2020, 1, 1), (), {"m": v}) for i, v in enumerate(vals)]
    old = rs("D@all", [.3]) + rs("A@all", [.4]) + rs("G@all", [.2])
    dev = rs("D@all", [.3, .3, .3, .3])
    assert B.select(rule, "m", dev + rs("A@all", [.1] * 4), old)["chosen"] == "D@all"           # worse in the older era
    assert B.select(rule, "m", dev + rs("G@all", [.1, .1, .3, .3]), old)["chosen"] == "D@all"    # too few wins
    assert B.select(rule, "m", dev + rs("G@all", [.1, .1, .1, .3]), old)["chosen"] == "G@all"
    assert B.select(rule, "m", dev + rs("N", [.1, .1, .3, .3]), old)["chosen"] == "D@all"        # untested: more wins needed
    assert B.select(rule, "m", dev + rs("N", [.1, .1, .1, .3]), old)["chosen"] == "N"
    assert B.select(rule, "m", dev + rs("G@all", [.295] * 4), old)["chosen"] == "D@all"          # below the margin


def test_ablations_state_what_cannot_be_tested(result):
    a = result[0]["ablations"]
    assert a["lecture_notes"]["status"] == "not_testable" and a["script_added"]["status"] == "not_testable"
    assert a["official_practice_papers"]["status"] == "not_separable"
    assert a["exercises_added"]["folds"] == 4 and a["papers_of_unresolved_provenance"]["status"] == "not_testable"
    lo, hi = a["older_era"]["interval95"]
    assert lo <= a["older_era"]["change"] <= hi


def test_teaching_evidence_counts_only_before_the_paper(store):
    c = C.load(store)
    p, units = TeachingOnly("T", c.teaching("exercises")), tuple(c.units)
    late = p.predict([], Context("k", "SS", units, exam_date=dt.date(2015, 1, 1)))
    early = p.predict([], Context("k", "SS", units, exam_date=dt.date(2013, 1, 1)))
    assert late["UA"].share == 0.5 and {x.share for x in early.values()} == {0.25}


def test_lag_kernel_finds_a_cycle():
    from exampredict.baselines.table import ExamLabels
    prof = [{"a": 1.0, "b": 0.0, "c": 0.0}, {"a": 0.0, "b": 1.0, "c": 0.0}, {"a": 0.0, "b": 0.0, "c": 1.0}]
    ex = [ExamLabels(str(i), dt.date(2000 + i, 1, 1), f"SS{2000 + i}", "unknown", prof[i % 3], prof[i % 3]) for i in range(12)]
    m = LagKernel({"rate": 10.0, "prior_pairs": 2.0})
    w = m.weights(ex)
    assert w[2] > 3 * w[0] and w[5] > 3 * w[4]
    out = m.predict(ex, Context("n", "SS", ("a", "b", "c")))
    assert max(out, key=lambda u: out[u].share) == "a"


REUSE = {"window": 6, "half_life_exams": 4.0, "bandwidth": 1.0, "repeat_again": 0.25, "prior_exams": 0.5}


def _cyclic(n=10, period=4):
    """Every paper from ``period`` on repeats the only task of the paper ``period`` positions earlier."""
    from exampredict.baselines.table import ExamLabels
    us = [f"u{i}" for i in range(period)]
    ex = [ExamLabels(f"k{i}", dt.date(2000 + i, 1, 1), f"SS{2000 + i}", "unknown", {u: float(u == us[i % period]) for u in us},
                     {u: float(u == us[i % period]) for u in us}) for i in range(n)]
    pairs = [(f"k{i}", "1", f"k{i - period}", "1", "identical") for i in range(period, n)]
    return us, ex, pairs, {f"k{i}": {"1": {us[i % period]: 10.0}} for i in range(n)}


def test_reuse_source_follows_the_distance_of_the_sources():
    us, ex, pairs, tasks = _cyclic()
    out = ReuseSource(REUSE, pairs, tasks).predict(ex[:9], Context("k9", "SS", tuple(us)))
    assert max(out, key=lambda u: out[u].share) == us[9 % 4] and abs(sum(p.share for p in out.values()) - 1) < 1e-9


def test_reuse_source_never_sees_a_repetition_of_the_held_out_paper():
    us, ex, pairs, tasks = _cyclic()
    ctx = Context("k8", "SS", tuple(us))
    past = [p for p in pairs if p[0] < "k8"]
    assert ReuseSource(REUSE, pairs, tasks).predict(ex[:8], ctx) == ReuseSource(REUSE, past, tasks).predict(ex[:8], ctx)
    wrong = {**tasks, "k8": {"1": {us[0]: 1.0}}, "k9": {"1": {us[1]: 1.0}}}
    assert ReuseSource(REUSE, pairs, wrong).predict(ex[:8], ctx) == ReuseSource(REUSE, pairs, tasks).predict(ex[:8], ctx)


def test_protocol_versions_differ_only_in_the_new_candidate():
    one, two = B.load_protocol(1)[0], B.load_protocol(2)[0]
    assert {k for k in two if two[k] != one.get(k)} == {"version", "reuse_source"}


def test_analyses(store):
    c = C.load(store)
    r = A.reuse(c)
    assert r["per_paper"]["X09"]["identical"] > 0 and r["per_paper"]["X10"]["identical"] == 0 < r["per_paper"]["X10"]["identical_or_near"]
    d = A.dependencies(c, ["X08", "X09"])
    assert d["folds"] == 2 and set(d["log_loss"]) == {"frequency", "transition"}
    assert A.structure(c, ["X08", "X09"])["median_current"]["tasks"] == 4


def test_package_names_no_course():
    """The modelling package knows no course, no folder and no topic."""
    for p in PKG.glob("*.py"):
        text = p.read_text(encoding="utf-8")
        for word in ("theo", "tcs1", "ti1_", "hka", "data/pye", "C:\\"):
            assert word.lower() not in text.lower().replace("theory", ""), f"{p.name}: {word}"
        assert not any(isinstance(n, ast.ImportFrom) and (n.module or "").startswith("exampredict.generator") for n in ast.walk(ast.parse(text)))
