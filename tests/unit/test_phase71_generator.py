# Synthetic example documents and exam records.
"""Phase 7.1 practice-exam generator on SYNTHETIC data (no corpus, no exam text, no target output)."""
from __future__ import annotations

import copy
import datetime as dt
import json

import pytest

from exampredict.generator import latex
from exampredict.generator.blueprint import (
    GenerationError,
    allocate,
    build_tasks,
    concept_problems,
    generate_subtask,
    load_config,
    plan,
)
from exampredict.generator.build import exam_id_for, safe_out_dir, verify_exam
from exampredict.generator.families import BASE_POINTS, FAMILY_KINDS, FINE_OF, GENERATORS, KIND_DE
from exampredict.generator.model import Subtask, rng_for, sub_seed
from exampredict.generator.validators import VALIDATORS, validate

CFG, _ = load_config()
ALLOC = {"MOD": 0.2, "DIV": 0.05, "ALG": 0.15, "POLY": 0.15, "FUNC": 0.15, "PERM": 0.07, "LOGIC": 0.02,
         "SETS": 0.01, "LA": 0.18, "REL": 0.02}
# solution fields for which a different value can be an equally correct answer (checked separately)
ALTERNATIVE_OK = ("witness", "generator")


def _payload(scenario: str = "la_covered_only") -> dict:
    alloc = dict(ALLOC)
    if scenario == "la_excluded":
        alloc.pop("LA")
        tot = sum(alloc.values())
        alloc = {u: v / tot for u, v in alloc.items()}
    return {"scenario": {"id": scenario}, "variant": {"id": "C"},
            "variant_output": {"blueprint_allocation": alloc},
            "historical": {"occurrence_B3": {u: {"p": 0.5} for u in ALLOC}}, "fine_topics": {}}


# --------------------------------------------------------------------------- generators + validators
def test_registry_is_complete_and_consistent():
    assert set(GENERATORS) == set(VALIDATORS) == set(FINE_OF) == set(BASE_POINTS) == set(KIND_DE)
    assert sorted(k for ks in FAMILY_KINDS.values() for k in ks) == sorted(GENERATORS)
    assert set(FAMILY_KINDS) == set(CFG["blueprint"]["families"])


@pytest.mark.parametrize("kind", sorted(GENERATORS))
def test_every_generator_yields_independently_validated_subtasks(kind):
    for seed in range(12):
        st = GENERATORS[kind](rng_for(seed, "test", kind))
        res = validate(kind, st.params, st.solution)
        assert res["ok"], (kind, seed, res["problems"])
        assert res["level"] in ("exhaustive", "exact", "symbolic") and res["checks"]
        assert st.text and st.answer and st.steps and st.fine_topic == FINE_OF[kind]
        json.dumps(st.params), json.dumps(st.solution)            # manifest-safe


def _leaves(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaves(v, path + (k,))
    elif isinstance(obj, list) and obj and not all(isinstance(x, (int, str, bool)) or x is None for x in obj):
        for i, v in enumerate(obj):
            yield from _leaves(v, path + (i,))
    else:
        yield path, obj


def _perturb(v):
    if isinstance(v, bool):
        return [not v]
    if isinstance(v, int):
        return [v + 1]
    if isinstance(v, str):
        return [v + " + 1"]
    if v is None:
        return [1]
    out = []
    if isinstance(v, list):
        out.append(v[:-1] if v else [1])
        if v and isinstance(v[0], int) and not isinstance(v[0], bool):
            out.append([v[0] + 1] + v[1:])
        out += [v[:i] + [not x] + v[i + 1:] for i, x in enumerate(v) if isinstance(x, bool)]
    return out


def _set(sol, path, val):
    s = copy.deepcopy(sol)
    cur = s
    for p in path[:-1]:
        cur = cur[p]
    cur[path[-1]] = val
    return s


@pytest.mark.parametrize("kind", sorted(GENERATORS))
def test_validators_reject_mutated_solutions(kind):
    for seed in range(4):
        st = GENERATORS[kind](rng_for(seed, "mutate", kind))
        n = 0
        for path, v in _leaves(st.solution):
            if any(a in str(p) for p in path for a in ALTERNATIVE_OK):
                continue
            for nv in _perturb(v):
                try:
                    ok = validate(kind, st.params, _set(st.solution, path, nv))["ok"]
                except Exception:          # a crashing validator counts as rejection (generate_subtask)
                    ok = False
                assert not ok, (kind, seed, path, v, nv)
                n += 1
        assert n > 0, kind


def test_invalid_alternative_answers_are_rejected_too():
    for seed in range(6):
        st = GENERATORS["subspace_finite"](rng_for(seed, "w"))
        assert not validate("subspace_finite", st.params, st.solution | {"witness_U3": [[0, 0], [0, 0]]})["ok"]
        st = GENERATORS["units_group"](rng_for(seed, "g"))
        if st.solution["cyclic"] and len(st.solution["units"]) > 1:
            assert not validate("units_group", st.params, st.solution | {"generator": 1})["ok"]


def test_invalid_subtask_is_regenerated_and_never_emitted(monkeypatch):
    calls = {"n": 0}
    real = VALIDATORS["mod_power"]

    def flaky(p, s):
        calls["n"] += 1
        level, checks, probs = real(p, s)
        return level, checks, (["injected failure"] if calls["n"] == 1 else probs)

    monkeypatch.setitem(VALIDATORS, "mod_power", flaky)
    st = generate_subtask("mod_power", 5, 1, "la_excluded", CFG)
    assert st.attempts == 2 and st.validation["ok"] and st.seed == sub_seed(5, "la_excluded", 1, "mod_power", 1)

    def broken(p, s):
        raise ZeroDivisionError("boom")

    monkeypatch.setitem(VALIDATORS, "mod_power", broken)
    with pytest.raises(GenerationError, match="no valid sub-task"):
        generate_subtask("mod_power", 5, 1, "la_excluded", CFG)


# --------------------------------------------------------------------------- linear algebra scope
def test_la_whitelist_and_exclusion():
    ok = Subtask("x", "LA.SPACE", ["subspace_criterion"], "t", "a", [], {}, {}, 4)
    bad = Subtask("x", "LA.SPACE", ["subspace_criterion", "basis"], "t", "a", [], {}, {}, 4)
    unknown = Subtask("x", "LA.VEC", ["eigen_magic"], "t", "a", [], {}, {}, 4)
    assert concept_problems(ok, "la_covered_only", CFG) == []
    assert any("forbidden" in p for p in concept_problems(bad, "la_covered_only", CFG))
    assert any("whitelist" in p for p in concept_problems(unknown, "la_covered_only", CFG))
    assert any("excluded" in p for p in concept_problems(ok, "la_excluded", CFG))
    for kind in FAMILY_KINDS["F"]:                          # every LA generator stays inside the whitelist
        st = GENERATORS[kind](rng_for(1, kind))
        assert concept_problems(st, "la_covered_only", CFG) == [], kind
    tasks, pl = build_tasks(_payload("la_excluded"), CFG, 3)
    assert "F" not in pl["points"] and not any(s.fine_topic.startswith("LA.") for t in tasks for s in t.subtasks)


# --------------------------------------------------------------------------- blueprint
def test_allocate_sums_respects_minimum_and_is_deterministic():
    a = allocate({"x": 0.7, "y": 0.2, "z": 0.01, "w": 0.09}, 100, 4)
    assert sum(a.values()) == 100 and min(a.values()) >= 4 and a["x"] > a["y"] > a["w"] >= a["z"]
    assert allocate({"b": 1.0, "a": 1.0}, 5, 1) == {"a": 3, "b": 2}           # ties broken by key
    assert allocate({}, 100, 4) == {}
    with pytest.raises(GenerationError):
        allocate({"a": 1, "b": 1, "c": 1}, 10, 4)


def test_plan_discloses_gaps_and_design_decisions():
    pl = plan(_payload(), CFG)
    assert pl["total_points"] == CFG["exam"]["total_points"] and min(pl["points"].values()) >= 4
    gap = {g["topic"]: g for g in pl["coverage_gaps"]}
    assert "REL" in gap and gap["REL"]["allocation"] == pytest.approx(0.02) and gap["REL"]["p_b3"] == 0.5
    assert "Generator" in gap["REL"]["reason"]
    assert any("keine Schätzung" in d for d in pl["design_decisions"])
    tiny = _payload() | {"variant_output": {"blueprint_allocation": ALLOC | {"PERM": 0.01, "MOD": 0.26}}}
    pl2 = plan(tiny, CFG)
    assert "C" not in pl2["points"] and any(g["topic"] == "PERM" and "Mindestanteil" in g["reason"]
                                            for g in pl2["coverage_gaps"])


def test_build_is_deterministic_seed_and_scenario_specific():
    meta = {"scenario_label": "Test", "prediction_id": "t__v01__x", "seed": "7"}
    t1, p1 = build_tasks(_payload(), CFG, 7)
    t2, _ = build_tasks(_payload(), CFG, 7)
    assert [t.to_dict() for t in t1] == [t.to_dict() for t in t2]
    assert latex.mock_exam(t1, CFG, meta) == latex.mock_exam(t2, CFG, meta)
    assert sum(t.points for t in t1) == 100 and all(t.points >= 4 for t in t1)
    assert all(s.validation["ok"] for t in t1 for s in t.subtasks)
    other, _ = build_tasks(_payload(), CFG, 8)
    assert [t.to_dict() for t in other] != [t.to_dict() for t in t1]
    ex, _ = build_tasks(_payload("la_excluded"), CFG, 7)
    texts = {s.text for t in t1 for s in t.subtasks}
    assert len(texts & {s.text for t in ex for s in t.subtasks}) <= 2           # scenario enters the seeds


# --------------------------------------------------------------------------- LaTeX safety
def test_escaping_and_forbidden_primitives():
    evil = r"\input{/etc/passwd} \write18{calc} $x$ & # % ~ ^ _ {} \def\x{1}"
    body = latex.esc(evil)
    tex = latex.PREAMBLE + r"\begin{document}" + body + r"\end{document}"
    assert latex.safety_problems(tex) == []
    for raw in (r"\input{x}", r"\immediate\write18{x}", r"\catcode`\@=11", r"\def\a{b}", r"\openin1=x",
                r"\directlua{x}", r"\usepackage{shellesc}", r"\href{http://x}{y}"):
        assert latex.safety_problems(r"\begin{document}" + raw), raw
    assert latex.safety_problems(r"\begin{document}\inputenc") == []          # prefix of a longer name
    with pytest.raises(latex.RenderError, match="unsafe"):
        latex.render_tectonic(r"\begin{document}\input{x}\end{document}", None, None)  # rejected before running


def test_generated_documents_contain_no_forbidden_primitives():
    meta = {"scenario_label": "Test", "prediction_id": "t__v01__x", "seed": "1"}
    for seed in range(5):
        tasks, _ = build_tasks(_payload(), CFG, seed)
        for tex in (latex.mock_exam(tasks, CFG, meta), latex.solutions(tasks, CFG, meta)):
            assert latex.safety_problems(tex) == []
        mock = latex.mock_exam(tasks, CFG, meta)
        assert "Ergebnis" not in mock and "Lösungsweg" not in mock and "Prüfung:" not in mock
        assert all(s.answer not in mock for t in tasks for s in t.subtasks if len(s.answer) > 12)


def test_esc_id_allows_breaks_without_changing_text():
    ident = "hka_math1__v01__20261103T0900Z__la_excluded__C"
    s = latex.esc_id(ident)
    assert s.count(r"\allowbreak{}") == ident.count("_") and s.replace(r"\allowbreak{}", "") == ident.replace("_", r"\_")


# --------------------------------------------------------------------------- output paths
def test_exam_ids_and_output_paths_cannot_escape(tmp_path):
    assert exam_id_for("t__v03__20261210T0800Z", "la_excluded", "C", 42, "pe2") == "pe2_v03_la_excluded_c_s42"
    assert safe_out_dir(tmp_path, "pe1_v01_x") == (tmp_path / "pe1_v01_x").resolve()
    for bad in ("../x", "a/b", "a\\b", "UPPER", "", "x" * 200, ".."):
        with pytest.raises(GenerationError):
            safe_out_dir(tmp_path, bad)


# --------------------------------------------------------------------------- fallback renderer
def test_fallback_renderer_has_page_numbers_and_no_solutions_in_the_exam(tmp_path):
    import pymupdf

    tasks, _ = build_tasks(_payload(), CFG, 2)
    meta = {"scenario_label": "Annahme: Test", "prediction_id": "t__v01__x", "seed": "2"}
    exam, sol = tmp_path / "MockExam.pdf", tmp_path / "Solutions.pdf"
    r = latex.render_fallback(latex.exam_blocks(tasks, CFG, False, meta), exam, "MockExam")
    latex.render_fallback(latex.exam_blocks(tasks, CFG, True, meta), sol, "Solutions")
    assert r["engine"] == "pymupdf_fallback" and "simplified" in r["note"]
    doc = pymupdf.open(exam)
    text = "\n".join(p.get_text() for p in doc)
    assert doc.page_count >= 2 and f"Seite {doc.page_count} von {doc.page_count}" in text
    doc.close()
    assert latex.solution_leaks(exam) == [] and "Ergebnis:" in latex.solution_leaks(sol)
    with pytest.raises(FileExistsError):                                    # never overwritten
        latex.render_fallback([("p", "x")], exam, "MockExam")


# --------------------------------------------------------------------------- end-to-end (synthetic group)
def _frozen_group(tmp_path, monkeypatch):
    from exampredict import prospective as pv
    from tests.unit.test_phase7_predict import TARGET, _group, _roots

    items, group = _group(tmp_path, monkeypatch)
    pv.freeze_group(items, group, TARGET, now=dt.datetime(2026, 12, 8, 20, 5, tzinfo=dt.timezone.utc),
                    **_roots(tmp_path))
    return TARGET["target_id"], {"versions_root": tmp_path / "v", "groups_root": tmp_path / "g"}


def test_build_end_to_end_with_fallback(tmp_path, monkeypatch):
    from exampredict.generator.build import build, list_exams

    tid, roots = _frozen_group(tmp_path, monkeypatch)
    out_root = tmp_path / "exams"
    r = build(tid, "la_covered_only", "C", 11, label="pe1", out_root=out_root, engine="fallback",
              with_previews=False, **roots)
    path = out_root / r["exam_id"]
    m = json.loads((path / "manifest.json").read_text("utf-8"))
    assert {p.name for p in path.glob("*.pdf")} == {"MockExam.pdf", "Solutions.pdf", "PredictionReport.pdf"}
    assert m["status"] == "unofficial_practice_material" and m["prediction"]["status"] == "provisional"
    assert m["validation"]["all_passed"] and m["validation"]["llm_used"] is False
    assert m["checks"]["mock_exam_solution_markers"] == [] and m["renderer"]["engine"] == "pymupdf_fallback"
    assert m["prediction"]["payload_sha256"] and m["generator"]["config_sha256"]
    assert verify_exam(path) == [] and [e["exam_id"] for e in list_exams(out_root)] == [r["exam_id"]]
    assert not (out_root / ".staging").exists()
    with pytest.raises(GenerationError, match="already exists"):                   # never overwritten
        build(tid, "la_covered_only", "C", 11, label="pe1", out_root=out_root, engine="fallback",
              with_previews=False, **roots)
    (path / "Solutions.pdf").write_bytes(b"tampered")
    assert verify_exam(path) == ["hash mismatch Solutions.pdf"]
    # the same prediction + seed reproduces the same sources
    r2 = build(tid, "la_covered_only", "C", 11, label="pe1b", out_root=out_root, engine="fallback",
               with_previews=False, **roots)
    assert r2["manifest"]["files"]["sources/MockExam.tex"] == m["files"]["sources/MockExam.tex"]


def test_failed_build_is_moved_aside_and_publishes_nothing(tmp_path, monkeypatch):
    from exampredict.generator import build as b

    tid, roots = _frozen_group(tmp_path, monkeypatch)
    out_root = tmp_path / "exams"
    monkeypatch.setattr(b.latex, "solution_leaks", lambda pdf: ["Ergebnis:"])
    with pytest.raises(GenerationError, match="solution markers"):
        b.build(tid, "la_excluded", "C", 3, out_root=out_root, engine="fallback", with_previews=False, **roots)
    assert [p.name for p in out_root.iterdir()] == [".failed"]
    assert len(list((out_root / ".failed").iterdir())) == 1


# --------------------------------------------------------------------------- Tectonic (local, offline)
@pytest.mark.skipif(latex.find_tectonic() is None, reason="tectonic not installed")
def test_tectonic_renders_offline_untrusted(tmp_path):
    tasks, _ = build_tasks(_payload(), CFG, 4)
    meta = {"scenario_label": "Test", "prediction_id": "t__v01__x", "seed": "4"}
    try:
        r = latex.render_tectonic(latex.mock_exam(tasks, CFG, meta), tmp_path / "m.pdf", latex.find_tectonic(), 120, 0)
    except latex.RenderError as e:
        if "LaTeX Error" in str(e) or "Undefined control sequence" in str(e):
            raise
        pytest.skip(f"Tectonic cache not warm (exampredict generate warm-cache): {str(e)[:200]}")
    assert r["untrusted"] and r["only_cached"] and latex.solution_leaks(tmp_path / "m.pdf") == []
