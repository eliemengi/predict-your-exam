"""Parts of the course models that came with the third course: colour layers of a paper, papers of another lecturer, protocol
version 3, private modelling settings and the choice of a task-family registry. Synthetic data only."""
from __future__ import annotations

import datetime as dt
import json
import random

import pymupdf
import pytest
import yaml

from exampredict.backend import courses as K
from exampredict.backend.service import Backend
from exampredict.baselines.models import Context
from exampredict.capabilities import digital as D
from exampredict.coursemodel import backtest as B
from exampredict.coursemodel import corpus as C
from exampredict.coursemodel import exam as E
from exampredict.coursemodel import layers as L
from exampredict.coursemodel import planner as P
from exampredict.coursemodel import production as R
from exampredict.coursemodel.models import WithOther
from exampredict.studyscope import ScopeRequest, load_catalogue, resolve
from tests.unit.coursemodel_synth import freeze, make_course, make_store


# question and solution layers ----------------------------------------------------------------------------------------
def _paper(*items: tuple[str, tuple[float, float, float]], lines: int = 0) -> bytes:
    d = pymupdf.open()
    p = d.new_page()
    for i, (t, colour) in enumerate(items):
        p.insert_text((50, 60 + 18 * i), t, color=colour)
    for i in range(lines):
        p.draw_line((300, 60 + 5 * i), (400, 60 + 5 * i), color=(0, 0, 1))
    return d.tobytes()


BLACK, BLUE, WHITE, GREEN = (0, 0, 0), (0, 0, 1), (1, 1, 1), (0, 0.6, 0)


def test_question_and_solution_are_separated_by_colour():
    r = L.split_document(_paper(("Aufgabe 1 (5 Punkte)", BLACK), ("Bestimmen Sie x.", BLACK), *[("x = 3 und " * 5, BLUE)] * 6, ("Aufgabe 2", BLACK), ("?", GREEN)))
    assert "x = 3" in r.text("solution") and "x = 3" not in r.text("question") and r.has_solution_layer
    assert r.text("unclear") == "?" and 0 < r.quality()["unclear_share"] < 0.1
    t = L.tasks(r)
    assert list(t) == ["0", "1", "2"] and t["1"][1][1] == "Bestimmen Sie x."


def test_hidden_text_is_never_part_of_the_question():
    r = L.split_document(_paper(("Aufgabe 1 Zeichnen Sie das Netz und vieles mehr an Text.", BLACK), *[("geheime Antwort " * 3, WHITE)] * 6))
    assert "geheim" not in r.text("question") and r.quality()["hidden_text"] and not r.has_solution_layer


def test_scan_and_drawn_solution():
    d = pymupdf.open()
    d.new_page()
    assert L.split_document(d.tobytes()).scan
    r = L.split_document(_paper(("Aufgabe 1 Tragen Sie die Signale in das Diagramm unten ein.", BLACK), lines=70))
    assert r.drawings["solution"] == 70 and r.has_solution_layer


def test_colour_models():
    assert L.layer(0x000000) == "question" and L.layer(0x0000FF) == "solution" and L.layer(0xFFFFFF) == "hidden"
    assert L.layer((0.0,)) == "question" and L.layer((1.0, 1.0, 0.0, 0.0)) == "solution" and L.layer(None) == "unclear" == L.layer((1.0, 0.0, 0.0))


# papers of another lecturer ------------------------------------------------------------------------------------------
def _with_comparison(tmp_path, change=None):
    s = make_store(tmp_path)
    papers = {"Y1": {"semester": "SS2012", "sha256": "f" * 64, "name": "y1", "lecturer": "N", "total_points": 10, "read_points": 10, "sort_date": "2012-07-01",
                     "tasks": [{"task": "1", "points": 8, "unit": "UD"}, {"task": "2", "points": 2, "unit": None}]},
              "Y2": {"semester": "SS2014", "sha256": "e" * 64, "name": "y2", "lecturer": "N", "total_points": 5, "read_points": 5, "sort_date": "2014-07-01",
                     "tasks": [{"task": "1", "points": 5, "unit": None}]}}
    if change:
        change(papers)
    d = s / "corpus" / "v1"
    (d / "comparison.json").write_text(json.dumps({"papers": papers}), encoding="utf-8")
    freeze(d)
    return s


def test_comparison_papers_stay_outside_the_corpus(tmp_path):
    c = C.load(_with_comparison(tmp_path))
    assert not {"Y1", "Y2"} & set(c.order) and not {"Y1", "Y2"} & {e.key for e in C.label_table(c).exams if hasattr(e, "key")}
    o = c.other_lecturer()
    assert len(o) == 1 and o[0].share["UD"] == 1.0                                           # a paper without a unit is no observation
    p = WithOther(o)
    late, early = (p.predict([], Context("k", "SS", tuple(c.units), exam_date=d)) for d in (dt.date(2013, 1, 1), dt.date(2012, 1, 1)))
    assert late["UD"].share == 1.0 and {x.share for x in early.values()} == {0.25}           # nothing dated after the held-out paper


def test_a_paper_cannot_be_in_both_groups(tmp_path):
    with pytest.raises(C.CorpusError, match="also a paper of the course"):
        C.load(_with_comparison(tmp_path, lambda p: p["Y1"].update(sha256=f"{3:064x}")))


# protocol and settings -----------------------------------------------------------------------------------------------
def test_version_three_adds_only_the_other_lecturer():
    two, three = B.load_protocol(2)[0], B.load_protocol(3)[0]
    assert {k for k in three if three[k] != two.get(k)} == {"version", "other_lecturer"} and set(two) <= set(three)
    assert B.DEFAULT_PROTOCOL == 2                                                           # stored runs of other courses stay reproducible


def test_settings_are_closed(tmp_path):
    s = make_store(tmp_path)
    assert B.protocol_of(s) == 2
    for text, message in (("protocol: 9", "unknown protocol"), ("model: best", "unknown settings")):
        (s / "modelling.yaml").write_text(text, encoding="utf-8")
        with pytest.raises(B.BacktestError, match=message):
            B.protocol_of(s)


def test_version_three_reports_the_ablation_and_keeps_the_choice(tmp_path):
    s = _with_comparison(tmp_path)
    two, _ = B.run(s)
    (s / "modelling.yaml").write_text("protocol: 3\nplanning_shares: selected\n", encoding="utf-8")
    three, _ = B.run(s)
    assert three["protocol"]["version"] == 3 and three["run_id"] != two["run_id"]
    assert two["tables"]["unit"]["selection"]["chosen"] == three["tables"]["unit"]["selection"]["chosen"]
    assert "other_lecturer" in "".join(three["ablations"]) and "other_lecturer" not in "".join(two["ablations"])
    body = R.fit(s)
    assert body["evaluation"] == three["run_id"] and sum(body["expected_shares"].values()) == pytest.approx(1)
    (s / "modelling.yaml").write_text("protocol: 3\nplanning_shares: unknown@all\n", encoding="utf-8")
    with pytest.raises(B.BacktestError, match="unknown method"):
        R.fit(s)


# planner -------------------------------------------------------------------------------------------------------------
def test_combinations_are_complete_or_a_reproducible_sample():
    rng = random.Random(1)
    state = rng.getstate()
    assert len(P._combinations(8, 3, None, rng)) == len(P._combinations(8, 3, 56, rng)) == 56 and rng.getstate() == state
    a, b = (P._combinations(20, 6, 500, random.Random(4)) for _ in range(2))
    assert a.tolist() == b.tolist() and len(a) <= 500 and all(len(set(x)) == 6 for x in a.tolist())


# a course with the digital registry behind the shared backend --------------------------------------------------------
@pytest.fixture(scope="module")
def digital(tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    B.run(make_course(root, library="digital"))
    return root


@pytest.fixture(scope="module")
def digital_body(digital):
    return R.fit(digital / "data/courses/synth")


def _scope(root, **req):
    return resolve(load_catalogue(root / "data/courses/synth/scope/synth_v1.yaml"), ScopeRequest.from_dict(req))


@pytest.mark.parametrize(("req", "processor"), [({"mode": "taught"}, False), ({"mode": "full"}, True), ({"mode": "full", "exclude_topics": ["UC"]}, False)])
def test_trials_with_digital_families(digital, digital_body, req, processor):
    store = digital / "data/courses/synth"
    s, cfg = _scope(digital, **req), yaml.safe_load((store / "generation.yaml").read_text(encoding="utf-8"))
    body = {**digital_body, "task_families": {"expected_shares": {}, "occurrence": {}}}
    before, seen = sorted(p.name for p in store.rglob("*")), set()
    for seed in range(8 if processor else 4):
        _, tasks, recs = E.trial(s, body, cfg, {}, seed)
        assert all(r["ok"] and r["level"] == "exact" for r in recs) and all(set(D.CONCEPTS[t.family]) <= s.concepts for t in tasks)
        exam, sol = E.sources(cfg, s, tasks, recs, 1)
        assert "Lösungsvorschlag" not in exam and "Lösungsvorschlag" in sol
        seen |= {t.family for t in tasks}
    assert any(n.startswith("cpu") for n in seen) == processor
    assert before == sorted(p.name for p in store.rglob("*"))


def test_preflight_explains_what_a_small_selection_lacks(digital):
    b = Backend(courses=K.load_courses(digital / "config", digital / "data/courses", digital))
    out = b.generation_preflight("synth", {"mode": "units", "units": ["2"]})
    fams = {f["family"] for f in out["task_families"]}
    need = {x["family"]: x["missing_concepts"] for x in out["needs_more_units"]}
    assert "flipflop_timing" in fams and need["counter_design"] and not fams & set(need) and not out["creates_exam"]


def test_unknown_registry_is_refused():
    with pytest.raises(E.ExamRefused, match="unknown task-family registry"):
        E.library({"families": "os"})
