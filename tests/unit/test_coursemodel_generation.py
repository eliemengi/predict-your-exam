"""Course model behind the backend: private course entry, production model, planner, trials and declared builds (synthetic course)."""
from __future__ import annotations

import datetime as dt
import json
import random
import shutil

import pytest
import yaml

from exampredict.backend import courses as K
from exampredict.backend import materials as M
from exampredict.backend.contracts import BackendError, PredictionRefused
from exampredict.backend.service import Backend
from exampredict.capabilities import extended as X
from exampredict.capabilities.tasks import GenerationError, rng_for
from exampredict.course.practice.exam import notation_from
from exampredict.course.practice.texdoc import find_tectonic
from exampredict.coursemodel import backtest as B
from exampredict.coursemodel import cli
from exampredict.coursemodel import exam as E
from exampredict.coursemodel import planner as P
from exampredict.coursemodel import production as R
from exampredict.studyscope import ScopeRequest, load_catalogue, resolve
from tests.unit.coursemodel_synth import freeze, make_course


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    B.run(make_course(root))
    return root


@pytest.fixture(scope="module")
def body(evaluated):
    return R.fit(evaluated / "data/courses/synth")


@pytest.fixture
def project(evaluated, tmp_path):
    """A fresh copy, so that a test may change the store."""
    root = tmp_path / "p"
    shutil.copytree(evaluated, root)
    edit(root, "target.yaml", lambda t: t["scope"].update(catalogue=str(root / "data/courses/synth/scope/synth_v1.yaml")))
    return root


def store_of(root):
    return root / "data/courses/synth"


def edit(root, name, fn) -> None:
    p = store_of(root) / name
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    fn(d)
    p.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False), encoding="utf-8")


def backend(root) -> Backend:
    return Backend(courses=K.load_courses(root / "config", root / "data/courses", root))


def scope(root, **req):
    return resolve(load_catalogue(store_of(root) / "scope/synth_v1.yaml"), ScopeRequest.from_dict(req))


# private course entries ----------------------------------------------------------------------------------------------
def test_private_course_is_found_and_keeps_to_its_folder(project):
    assert set(backend(project).course("synth").to_dict()) and list(K.load_courses(project / "config", None, project)) == []
    edit(project, "course.yaml", lambda c: c.update(store="data"))
    with pytest.raises(BackendError, match="must be the folder"):
        backend(project)
    edit(project, "course.yaml", lambda c: c.update(store="../elsewhere"))
    with pytest.raises(BackendError, match="leaves the project"):
        backend(project)


def test_private_course_cannot_replace_a_public_one(project):
    (project / "config").mkdir()
    shutil.copy(store_of(project) / "course.yaml", project / "config/synth.yaml")
    with pytest.raises(BackendError, match="defined twice"):
        backend(project)


def test_private_course_needs_the_id_of_its_folder(project):
    shutil.copytree(store_of(project), project / "data/courses/other")
    with pytest.raises(BackendError, match="invalid course id"):
        backend(project)


def test_catalogue_outside_project_and_store_is_refused(project, tmp_path):
    outside = tmp_path / "c_v1.yaml"
    shutil.copy(store_of(project) / "scope/synth_v1.yaml", outside)
    edit(project, "target.yaml", lambda t: t["scope"].update(catalogue=str(outside)))
    with pytest.raises(BackendError, match="outside the project"):
        backend(project).knowledge("synth")


# production model ----------------------------------------------------------------------------------------------------
def test_model_names_its_evidence_and_is_reproducible(evaluated, body):
    assert body == R.fit(store_of(evaluated))
    assert "not a prediction" in body["notice"] and body["status"].startswith("PROVISIONAL")
    for part in (body, body["task_families"]):
        assert sum(part["shares"].values()) == pytest.approx(1, abs=1e-4) and all(0 <= p <= 1 for p in part["occurrence"].values())
        assert part["method"] not in part["challengers"] and part["performance"]
        assert part["method_kind"] in ("baseline", "heuristic", "statistical", "ml")


def test_model_is_refused_after_a_source_update(project):
    """New evidence changes the corpus: neither the old evaluation nor the old model may be used silently."""
    b = backend(project)
    old = b.train("synth")
    d = store_of(project) / "corpus"
    shutil.copytree(d / "v1", d / "v2")
    p = d / "v2/duplicates.json"
    p.write_text(json.dumps({"pairs": []}), encoding="utf-8")
    freeze(d / "v2")
    with pytest.raises(BackendError, match="run the evaluation first"):
        b.train("synth")
    a = b.adapter("synth")
    a.readiness = lambda today=None: [{"ok": True}]
    with pytest.raises(BackendError, match="earlier corpus"):
        a.predict(old["body"], a.resolve_scope({"mode": "full"}))


def test_failed_leakage_check_blocks_the_model(evaluated):
    run = json.loads(json.dumps(B.latest_run(store_of(evaluated)), default=str))
    run["tables"]["unit"]["leakage_checks"][0]["status"] = "fail"
    with pytest.raises(B.BacktestError, match="leakage"):
        R.fit(store_of(evaluated), run)


# prediction gate -----------------------------------------------------------------------------------------------------
def test_prediction_needs_the_owner_and_a_future_examination(project):
    b = backend(project)
    m = b.train("synth")
    b.save_scope("synth", "all", "prediction", {"mode": "full"})
    with pytest.raises(PredictionRefused, match="owner"):
        b.request_prediction("synth", m["model_id"], "all")
    for auth in ({"by": "agent", "date": "2099-01-01"}, {"by": "owner"}):
        edit(project, "target.yaml", lambda t: t.update(prediction_authorisation=auth))
        with pytest.raises(PredictionRefused):
            backend(project).request_prediction("synth", m["model_id"], "all")
    edit(project, "target.yaml", lambda t: t.update(prediction_authorisation={"by": "owner", "date": "2099-01-01"}))
    b = backend(project)
    out = b.request_prediction("synth", m["model_id"], "all")
    assert out["status"] == "PROVISIONAL" and "not calibrated" in out["note"] and sum(out["shares"].values()) == pytest.approx(1)
    late = {c["condition"]: c["ok"] for c in b.adapter("synth").readiness(dt.date(2099, 2, 1))}
    assert late["exam_not_held"] is False


# scope and planner ---------------------------------------------------------------------------------------------------
def cfg_of(root):
    return E.load_generation(store_of(root))


def test_untaught_material_stays_out_unless_it_is_asked_for(evaluated):
    cf = {n for n, c in X.CONCEPTS.items() if "context_free_grammars" in c}
    um = cfg_of(evaluated)["unit_of_method"]
    reg, prep = P.usable(scope(evaluated, mode="taught"), um)
    assert not cf & {*reg, *prep} and len(reg) > 15
    reg, prep = P.usable(scope(evaluated, mode="full"), um)
    assert cf <= set(reg) and not prep
    reg, prep = P.usable(scope(evaluated, mode="taught", preview_topics=["UC"]), um)
    assert cf <= set(prep) and not cf & set(reg)
    assert P.usable(scope(evaluated, mode="taught", exclude_topics=["UA"]), um)[0].count("set_operations") == 0


def test_catalogue_update_opens_a_unit_without_code(project):
    b = backend(project)
    req = {"mode": "taught"}
    n = len(b.generation_preflight("synth", req)["task_families"])
    cat = yaml.safe_load((store_of(project) / "scope/synth_v1.yaml").read_text(encoding="utf-8"))
    last = cat["units"][-1]
    for version, change, more in ((2, {"published": True}, False), (3, {"taught": "notes"}, True)):       # published is not taught
        last.update(change)
        cat["version"] = version
        (store_of(project) / f"scope/synth_v{version}.yaml").write_text(yaml.safe_dump(cat), encoding="utf-8")
        assert (len(backend(project).generation_preflight("synth", req)["task_families"]) > n) is more


def test_plan_respects_structure_and_discloses_gaps(evaluated, body):
    c = cfg_of(evaluated)
    for seed in range(6):
        pl = P.plan(scope(evaluated, mode="full"), body["expected_shares"], c["unit_of_method"], c["structure"], random.Random(seed))
        assert sum(p for _, p in pl.families) == pl.points == 60 and 3 <= len(pl.families) <= 6 and 0 <= pl.tvd < 0.3
        assert max(p for _, p in pl.families) <= 0.6 * 60 + 1 and len({f for f, _ in pl.families}) == len(pl.families)
    small = P.plan(scope(evaluated, mode="topics", topics=["UD"]),
                   body["expected_shares"], c["unit_of_method"], c["structure"], random.Random(1))
    assert small.points + small.missing_points == 60 and small.missing_points > 0          # a narrow selection is not padded
    assert set(small.unit_points) == {"UD"} and small.out_of_scope


def test_plan_refuses_an_unmapped_method(evaluated, body):
    c = cfg_of(evaluated)
    um = {k: v for k, v in c["unit_of_method"].items() if k != "cyk_table"} | {"power_set": "UX"}
    with pytest.raises(P.PlanError, match="cyk_table"):
        P.plan(scope(evaluated, mode="full"), body["expected_shares"], um, c["structure"], random.Random(1))


def test_draw_reproduces_the_expected_shares():
    exp, occ = {"A": 0.6, "B": 0.3, "C": 0.1, "D": 0.0}, {"A": 0.95, "B": 0.6, "C": 0.25, "D": 0.1}
    rng, tot = random.Random(5), dict.fromkeys(exp, 0.0)
    for _ in range(3000):
        d = P.draw(exp, occ, set("ABCD"), rng)
        assert sum(d.values()) == pytest.approx(1)
        for k, v in d.items():
            tot[k] += v / 3000
    assert tot["D"] == 0 and tot["A"] > tot["B"] > tot["C"] > 0.05
    assert set(k for k, v in P.draw(exp, occ, {"B"}, rng).items() if v) == {"B"}


# papers in memory ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("req", [{"mode": "taught"}, {"mode": "full"}, {"mode": "taught", "preview_topics": ["UC"]}])
def test_trials_are_valid_in_scope_and_reproducible(evaluated, body, req):
    s, c = scope(evaluated, **req), cfg_of(evaluated)
    body = {**body, "task_families": {"expected_shares": {}, "occurrence": {}}}
    before = sorted(p.name for p in store_of(evaluated).rglob("*"))
    for seed in range(4):
        pl, tasks, recs = E.trial(s, body, c, {}, seed)
        assert all(r["ok"] and r["level"] in X.ADMISSIBLE for r in recs)
        assert [t.to_dict() for t in tasks] == [t.to_dict() for t in E.trial(s, body, c, {}, seed)[1]]
        for t in tasks:
            need = set(X.CONCEPTS[t.family])
            assert need <= s.concepts | s.preview_concepts and ("Vorbereitungsaufgabe" in t.intro) == (not need <= s.concepts)
        exam, sol = E.sources(c, s, tasks, recs, 1)
        assert "Lösungsvorschlag" not in exam and "Inoffizielle Probeklausur" in exam and "Lösungsvorschlag" in sol
    assert before == sorted(p.name for p in store_of(evaluated).rglob("*"))                # nothing was written


def test_known_tasks_are_never_repeated(evaluated):
    fam = X.ALL["cyk_table"]
    pl = P.Plan((("cyk_table", fam.default_points),), fam.default_points, {}, {}, 0.0, 0, 1, {}, {})
    nt = notation_from(cfg_of(evaluated))
    tasks, _ = E.instantiate(pl, 3, nt, {}, "k")
    known = {f: "past" for f in X.fingerprints("cyk_table", tasks[0].semantic)}
    try:
        again, _ = E.instantiate(pl, 3, nt, known, "k")
    except GenerationError:
        return
    assert not X.fingerprints("cyk_table", again[0].semantic) & set(known)


def test_wrong_solution_never_reaches_a_paper(evaluated, monkeypatch):
    import dataclasses

    fam = X.ALL["cyk_table"]
    monkeypatch.setitem(X.ALL, "cyk_table", dataclasses.replace(fam, check=lambda ti: {**fam.check(ti), "ok": False}))
    pl = P.Plan((("cyk_table", fam.default_points),), fam.default_points, {}, {}, 0.0, 0, 1, {}, {})
    with pytest.raises(GenerationError, match="validation failed"):
        E.instantiate(pl, 3, notation_from(cfg_of(evaluated)), {}, "k")


def test_a_paper_that_reveals_a_solution_is_replanned(evaluated, body, monkeypatch):
    s, c, real, calls = scope(evaluated, mode="full"), cfg_of(evaluated), E.gates.tex_leaks, []

    def leaks(*a):
        calls.append(1)
        return ["leak"] if len(calls) == 1 else real(*a)
    monkeypatch.setattr(E.gates, "tex_leaks", leaks)
    body = {**body, "task_families": {"expected_shares": {}, "occurrence": {}}}
    assert E.trial(s, body, c, {}, 1)[1] and len(calls) >= 2
    monkeypatch.setattr(E.gates, "tex_leaks", lambda *a: ["leak"])
    with pytest.raises(GenerationError, match="leak gate"):
        E.trial(s, body, c, {}, 1)


def test_missing_originality_corpus_is_an_error(evaluated):
    with pytest.raises(E.ExamRefused, match="not found"):
        E.corpus_fingerprints(store_of(evaluated), {**cfg_of(evaluated), "originality": ["../../../../secret.yaml"]})


# declared builds -----------------------------------------------------------------------------------------------------
DECLARED = {"scope": {"mode": "full"}, "seeds": [1, 2, 3], "declared_by": "owner", "declared_on": "2099-01-01"}


@pytest.mark.parametrize("change", [{"declared_by": "agent"}, {"declared_on": None}, {"seeds": []}])
def test_build_needs_a_declaration_of_the_owner(project, body, change):
    s = scope(project, mode="full")
    with pytest.raises(E.ExamRefused, match="declared by the owner"):
        E.build(store_of(project), "tc1", s, {"model_id": "m", "body": body}, project)
    edit(project, "generation.yaml", lambda g: g.update(exams={"tc1": {**DECLARED, **change}}))
    with pytest.raises(E.ExamRefused, match="declared by the owner"):
        E.build(store_of(project), "tc1", s, {"model_id": "m", "body": body}, project)
    with pytest.raises(E.ExamRefused):
        E.declared({"exams": {"../x": DECLARED}}, "../x")


def test_build_is_write_once_and_needs_committed_sources(project, body, monkeypatch):
    edit(project, "generation.yaml", lambda g: g.update(exams={"tc1": DECLARED}))
    body = {**body, "task_families": {"expected_shares": {}, "occurrence": {}}}
    s, model, st = scope(project, mode="full"), {"model_id": "m", "body": body}, store_of(project)
    monkeypatch.setattr(E.blueprint, "git_state", lambda root: {"src_dirty": True, "commit": "c"})
    with pytest.raises(E.ExamRefused, match="uncommitted"):
        E.build(st, "tc1", s, model, project)
    monkeypatch.setattr(E.blueprint, "git_state", lambda root: {"src_dirty": False, "commit": "c"})
    monkeypatch.setattr(E, "render", lambda *a, **k: (b"exam", b"solutions"))
    man = E.build(st, "tc1", s, model, project)
    assert man["seed"] == 1 and "no forecast" in man["notice"] and (st / "exams/tc1/exam.pdf").read_bytes() == b"exam"
    with pytest.raises(E.ExamRefused, match="never overwritten"):
        E.build(st, "tc1", s, model, project)
    # the tasks of the first paper are known to the second one
    edit(project, "generation.yaml", lambda g: g["exams"].update(tc2=DECLARED))
    E.build(st, "tc2", s, model, project)
    a, b = (json.loads((st / f"exams/{x}/instances.json").read_text(encoding="utf-8"))["tasks"] for x in ("tc1", "tc2"))
    fa, fb = ({f for t in ts for f in X.fingerprints(t["family"], t["semantic"])} for ts in (a, b))
    assert fa and fb and not fa & fb


@pytest.mark.skipif(find_tectonic() is None, reason="tectonic not installed")
def test_rendered_pdfs_pass_the_gates(evaluated, body):
    s, c = scope(evaluated, mode="full"), cfg_of(evaluated)
    _, tasks, recs = E.trial(s, {**body, "task_families": {"expected_shares": {}, "occurrence": {}}}, c, {}, 2)
    pdf, sol = E.render(*E.sources(c, s, tasks, recs, 1), find_tectonic())
    assert pdf[:5] == sol[:5] == b"%PDF-"


def test_self_test_counts_failures(evaluated, body):
    s, c = scope(evaluated, mode="full"), cfg_of(evaluated)
    r = E.self_test(s, {**body, "task_families": {"expected_shares": {}, "occurrence": {}}}, c, {}, range(3))
    assert r["valid"] + len(r["failed"]) == r["seeds"] == 3
    r = E.self_test(s, body, {**c, "structure": {**c["structure"], "points": 2}}, {}, range(2))
    assert r["valid"] == 0 and len(r["failed"]) == 2 and r["tvd"] is None


def test_command_line_self_test_and_refused_build(project, monkeypatch, capsys):
    import argparse

    b = backend(project)
    with pytest.raises(BackendError, match="no model"):
        cli.self_test(b, "synth", {"mode": "full"}, 1)
    b.train("synth")
    b.save_scope("synth", "taught", "generation", {"mode": "taught"})
    b.save_scope("synth", "pred", "prediction", {"mode": "taught"})
    before = sorted(str(p) for p in project.rglob("*"))
    assert cli.self_test(b, "synth", "taught", 2)["seeds"] == 2 and before == sorted(str(p) for p in project.rglob("*"))
    for sel, seeds in (("pred", 1), ("taught", 0), ("taught", 10_000)):
        with pytest.raises(BackendError):
            cli.self_test(b, "synth", sel, seeds)
    monkeypatch.setattr(cli, "Backend", lambda: b)
    assert cli.run(argparse.Namespace(xcmd="build", course="synth", label="tc1")) == 2
    assert "declared by the owner" in capsys.readouterr().out and not (store_of(project) / "exams").exists()


# materials -----------------------------------------------------------------------------------------------------------
def test_registered_papers_ask_for_a_decision_and_change_nothing(project):
    b = backend(project)
    doc = {"sha256": "a" * 64, "name": "new.pdf", "role": "practice_exam"}
    known = {"sha256": f"{3:064x}", "name": "X03.pdf", "role": "practice_exam"}
    out = b.register("synth", [doc, known, {"sha256": "b" * 64, "name": "sheet.pdf", "role": "exercise"}])["course"]
    assert out["needs_decision"] == ["new.pdf"] and out["scope_review"] and out["corpus_id"].startswith("crp-")
    (store_of(project) / "corpus/other_versions.yaml").write_text(yaml.safe_dump({"X03": [{"sha256": "a" * 64, "name": "new.pdf"}]}), encoding="utf-8")
    assert b.adapter("synth").materials_registered([doc])["needs_decision"] == []


def test_scan_reads_only_selected_files_of_a_shared_folder(project, tmp_path):
    import pymupdf

    own, shared = tmp_path / "own", tmp_path / "shared"
    for d in (own, shared):
        d.mkdir()
        for name, text in (("theo sheet.pdf", f"{d.name} text"), ("letter.pdf", f"{d.name} private"), ("theo made.pdf", "Inoffizielle Probeklausur")):
            doc = pymupdf.open()
            doc.new_page().insert_text((50, 50), f"{text} {name}")
            doc.save(str(d / name))
            doc.close()
    edit_cfg = {"name": "^theo", "skip": "skip", "roots": [{"path": str(own)}, {"path": str(shared), "depth": 0, "shared": True}]}
    (store_of(project) / "scan.yaml").write_text(yaml.safe_dump(edit_cfg), encoding="utf-8")
    rep = backend(project).scan("synth")
    got = {(f.location.replace("\\", "/").split("/")[-2], f.name): f.status for f in rep.found}
    assert ("shared", "letter.pdf") not in got and got[("own", "letter.pdf")] == "new" and got[("shared", "theo sheet.pdf")] == "new"
    assert got[("own", "theo made.pdf")] == got[("shared", "theo made.pdf")] == "generated"
    edit_cfg["roots"][0]["path"] = "relative/folder"
    (store_of(project) / "scan.yaml").write_text(yaml.safe_dump(edit_cfg), encoding="utf-8")
    with pytest.raises(BackendError, match="absolute"):
        backend(project).scan("synth")


def test_unreadable_folder_is_skipped(tmp_path, monkeypatch):
    from pathlib import Path

    (tmp_path / "bad").mkdir()
    (tmp_path / "bad/x.pdf").write_bytes(b"x")
    (tmp_path / "ok.pdf").write_bytes(b"x")
    real = Path.lstat
    monkeypatch.setattr(Path, "lstat", lambda self: (_ for _ in ()).throw(OSError("bad name")) if self.name == "bad" else real(self))
    assert [p.name for p in M.walk(tmp_path)] == ["ok.pdf"]


def test_rng_is_stable():
    assert rng_for(1, "a").random() == rng_for(1, "a").random() != rng_for(2, "a").random()
