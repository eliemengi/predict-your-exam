# Synthetic example documents and exam records.
"""Phase 7.5 generator v3 on SYNTHETIC payloads (no corpus, no exam text, no note content, no target output).

Covers the Stage-2 requirements and the §27 negative regressions that need no renderer: style-profile contract and
consumption, notation registry, method-level evidence and counterfactuals, budget planner, scope, independent
validators with a mutation catalogue (§21.1), true/false balancing, proof-step labels, originality and the
question/solution agreement checks. PDF-level gates and the end-to-end build: test_phase75_layout.py."""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
import random
import re

import pytest
import yaml

from exampredict.generator.v3 import build as v3build
from exampredict.generator.v3 import checks, evidence, gates, notation, originality, planner, proofs, render, statements
from exampredict.generator.v3 import profile as profile_mod
from exampredict.generator.v3.model import LEVELS, GenerationError

CFG, _ = planner.load_config()
REG, _ = planner.load_yaml(CFG["registries"]["grammars"])
GRAMMARS = REG["grammars"]
ALLOC = {"MOD": 0.2, "DIV": 0.05, "ALG": 0.15, "POLY": 0.15, "FUNC": 0.15, "PERM": 0.07, "LOGIC": 0.02,
         "SETS": 0.01, "LA": 0.18, "REL": 0.02}
SCENARIOS = ("la_covered_only", "la_excluded")


def _payload(scenario: str, alloc: dict | None = None, **extra) -> dict:
    a = dict(alloc or ALLOC)
    if scenario == "la_excluded":
        a.pop("LA", None)
        tot = sum(a.values())
        a = {k: v / tot for k, v in a.items()}
    return {"scenario": {"id": scenario}, "variant_output": {"blueprint_allocation": a}} | extra


@functools.lru_cache(maxsize=None)
def _assembled(scenario: str, seed: int):
    return planner.assemble(_payload(scenario), CFG, scenario, seed, profile_mod.load())


def _fresh(scenario: str, seed: int):
    tasks, rec = _assembled(scenario, seed)
    return copy.deepcopy(tasks), copy.deepcopy(rec)


@functools.lru_cache(maxsize=None)
def _seed_of(grammar: str) -> tuple[str, int]:
    for sc in SCENARIOS:
        for s in range(40):
            if any(t.grammar == grammar for t in _assembled(sc, s)[0]):
                return sc, s
    raise AssertionError(f"grammar {grammar} never planned")


def _task(grammar: str):
    sc, s = _seed_of(grammar)
    return next(t for t in _fresh(sc, s)[0] if t.grammar == grammar)


def _item(t, part: str):
    return next(i for i in t.items if i.data.get("part") == part)


# =============================================================================== style profile (§8, §27)
STYLE_SRC = profile_mod.STYLES / "math1_hka_midterm_v2.yaml"


def _write_profile(tmp_path, mutate) -> None:
    raw = yaml.safe_load(STYLE_SRC.read_text("utf-8"))
    mutate(raw)
    (tmp_path / STYLE_SRC.name).write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), "utf-8")


def test_profile_loads_and_every_operational_field_has_a_consumer():
    P = profile_mod.load()
    assert set(P.values) == set(profile_mod.CONSUMERS)
    assert P.unconsumed() == sorted(P.values)                  # nothing read yet
    P.get("page.paper")
    assert "page.paper" not in P.unconsumed()
    with pytest.raises(KeyError):
        P.get("page.unknown_field")


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r["operational"]["page"].__setitem__("watermark", "x"), "without consumer"),
    (lambda r: r["operational"]["footer"].pop("page_number"), "consumers without field"),
    (lambda r: r["operational"]["page"].__setitem__("paper", "letter"), "not supported"),
    (lambda r: r["operational"]["overflow_policy"].__setitem__("action", "shrink"), "not supported"),
    (lambda r: r["operational"]["overflow_policy"]["permitted_resolutions"].append("smaller_font"),
     "unknown overflow resolutions"),
    (lambda r: r["derived_from"].__setitem__("human_verification", True), "human_verification"),
    (lambda r: r["operational"]["pages"].reverse(), "page roles"),
    (lambda r: r["operational"].__setitem__("main_tasks", 7), "do not add up"),
    (lambda r: r.__setitem__("status", "draft"), "not an operational"),
])
def test_profile_contract_violations_are_rejected(tmp_path, mutate, match):
    _write_profile(tmp_path, mutate)
    with pytest.raises(GenerationError, match=match):
        profile_mod.load(root=tmp_path)


def test_rendering_reads_the_profile_and_tracks_consumption():
    P = profile_mod.load()
    tasks, rec = planner.assemble(_payload("la_excluded"), CFG, "la_excluded", 1, P)
    assert {"main_tasks", "true_false.points_per_statement", "proof_critique.steps_max"} <= \
        set(P.values) - set(P.unconsumed())                    # the planner reads the profile, not constants
    render.mock_exam(tasks, rec["page_plan"], CFG, P, ())
    render.solutions(tasks, rec["page_plan"], CFG, P, "la_excluded", ())
    read = set(P.values) - set(P.unconsumed())
    assert {"page.paper", "heading.size", "cover.title", "true_false.lines_per_statement",
            "proof_critique.copy_gap_mm"} <= read
    # the remaining fields are read by the layout gates / overflow policy; build fails if any stays unread
    assert set(P.unconsumed()) <= {k for k, v in profile_mod.CONSUMERS.items() if "layout" in v or "build" in v}


# =============================================================================== notation (§9)
def test_notation_rules_are_exactly_the_registry_ids_and_generated_exams_pass():
    ids = [r["id"] for r in notation.load_registry()["rules"]]
    assert len(ids) == len(set(ids)) == len(notation.RULES) and set(ids) == set(notation.RULES)
    for sc in SCENARIOS:
        for s in range(6):
            assert gates.notation_problems(_fresh(sc, s)[0]) == []


def _lint_after(grammar: str, edit) -> dict[str, list[str]]:
    t = _task(grammar)
    edit(t)
    return {k: v for k, v in notation.lint([t]).items() if v}


@pytest.mark.parametrize("grammar,edit,rule", [
    ("poly_division_zp", lambda t: setattr(t, "intro", t.intro.replace("p(X) :=", "p(X) =")), "N-POLY-NAMES"),
    ("poly_division_zp", lambda t: setattr(_item(t, "division"), "answer", _item(t, "division").answer
                                           + r" $m \odot q \oplus r$"), "N-POLY-OPS"),
    ("poly_division_zp", lambda t: setattr(_item(t, "division"), "answer", _item(t, "division").answer
                                           + " $[3]$"), "N-POLY-COEFF"),
    ("poly_division_zp", lambda t: setattr(t.items[0], "answer", t.items[0].answer + r" Grad(p)"),
     "N-POLY-DEGREE"),
    ("euclid_congruence", lambda t: setattr(_item(t, "euclid"), "answer",
                                            _item(t, "euclid").answer.replace(r"\checkmark", "")), "N-EUCLID-TABLE"),
    ("euclid_congruence", lambda t: setattr(t.items[0], "answer", t.items[0].answer + " (Bézout)"),
     "N-BEZOUT-SPELLING"),
    ("euclid_congruence", lambda t: setattr(t.items[0], "answer", t.items[0].answer + r" $x \equiv 3 \bmod 5$"),
     "N-RESIDUE-CLASS"),
    ("structure_operation", lambda t: setattr(t, "intro", t.intro.replace(r"\bmod", "mod")), "N-MOD-OPERATOR"),
    ("function_mod_formula", lambda t: setattr(t.items[0], "answer", t.items[0].answer + r" $(0\;1)(2\;3)$"),
     "N-CYCLES-CIRC"),
    ("function_mod_formula", lambda t: t.data.__setitem__("g_cycles", [[x] for x in range(t.data["n"])]),
     "N-COMPOSITION-ORDER"),
    ("function_finite_map", lambda t: setattr(t, "intro", t.intro.replace(r"\colon M \to M", "")),
     "N-FUNC-SIGNATURE"),
    ("structure_operation", lambda t: setattr(t.items[0], "answer", t.items[0].answer + " Semigruppe"),
     "N-GROUP-TERMS"),
    ("vector_space_intro", lambda t: setattr(t.items[0], "answer", t.items[0].answer + r" $\vec u = (1, 2)$"),
     "N-VECTOR-COLUMN"),
    ("vector_space_intro", lambda t: setattr(t.items[-1], "answer", t.items[-1].answer + " Teilraum"),
     "N-SUBSPACE"),
    ("structure_operation", lambda t: setattr(t, "intro", t.intro.replace(":=", "=")), "N-DEFINE"),
])
def test_notation_negative_cases_are_flagged_by_their_rule(grammar, edit, rule):
    assert rule in _lint_after(grammar, edit)


def test_heading_rule_rejects_a_wrong_breakdown_and_a_wrapped_form():
    t = _task("poly_division_zp")
    assert notation.heading([t]) == []
    assert notation.heading([t], {t.number: f"Aufgabe: {t.title} (1+2={t.points})"})
    assert notation.heading([t], {t.number: f"Aufgabe {t.title} {t.points} Punkte"})


# =============================================================================== evidence (§14)
POLICY = CFG["evidence"]
SYN_REG = {"methods": {
    "m.strong": {"topic": "MOD", "lecture": [{"doc": "slides.pdf", "pages": [1, 2]}], "exercises": ["E1", "E2"],
                 "solutions": [{"page": 1}], "note_ops": ["op1"]},
    "m.weak": {"topic": "MOD", "lecture": [], "exercises": ["E9"], "solutions": [], "note_ops": []},
    "m.hinted": {"topic": "MOD", "lecture": [], "exercises": [], "solutions": [], "note_ops": ["op2"]},
}}


def _ev_payload(with_notes: bool = True) -> dict:
    p = _payload("la_excluded", fine_topics={"MOD": {"current_exercises": [{"exercise": "E1"}]}})
    if with_notes:
        p["lecture_notes"] = {
            "exam_hints": [{"evidence": "E168", "speaker_recorded": False}],
            "trace": {"MOD": {
                "independent_groups": [
                    {"group": "G1", "kinds": ["worked_example"], "uncertainty": ["low"], "ops": ["op1"],
                     "evidence": ["E5"]},
                    {"group": "G2", "kinds": ["worked_example"], "uncertainty": ["low"], "ops": ["op2"],
                     "evidence": ["E168"]}],
                "copies": [{"group": "G1", "evidence": ["E6"], "ops": ["op2"]}]}}}
    return p


def test_evidence_components_payload_exercises_hints_and_copies():
    ev = evidence.Evidence(_ev_payload(), POLICY, SYN_REG)
    c = ev.components("m.strong")
    assert c["exercises"] == ["E1"] and c["exercises_not_in_payload"] == ["E2"]   # missing ids count 0
    assert c["components"] == {"lecture": 1.0, "exercise": 0.5, "solution": 1.0, "notes": 0.5}
    assert [g["group"] for g in c["note_groups"]] == ["G1"]
    # a group backed by an exam hint without recorded speaker has weight 0; copies never count
    assert ev.components("m.hinted")["components"]["notes"] == 0.0
    assert ev.components("m.weak")["components"] == {"lecture": 0.0, "exercise": 0.0, "solution": 0.0, "notes": 0.0}
    assert ev.index("m.strong") == pytest.approx((0.25 + 0.5 * 0.5 + 0.25 + 0.5 * 0.5) / 1.5)
    with pytest.raises(KeyError):
        ev.components("m.unknown")
    with pytest.raises(ValueError):
        evidence.Evidence(_ev_payload(), POLICY, SYN_REG, drop=["rumours"])


def _discriminates(probs: dict[str, float], priors: dict[str, float]) -> bool:
    """True iff the evidence changes the selection distribution relative to the priors alone."""
    tot = sum(priors.values())
    return any(abs(probs[k] - priors[k] / tot) > 1e-9 for k in probs)


def test_evidence_weighting_discriminates_and_a_constant_multiplier_would_fail(monkeypatch):
    opts = {"a": (["m.strong"], 1.0), "b": (["m.weak"], 1.0)}
    ev = evidence.Evidence(_ev_payload(), POLICY, SYN_REG)
    p = ev.probabilities(opts)
    assert p["a"] > p["b"] and _discriminates(p, {"a": 1.0, "b": 1.0})
    floor = POLICY["floor"]
    assert p["a"] / p["b"] == pytest.approx((floor + (1 - floor) * ev.index("m.strong")) / floor)
    # negative regression: an implementation that multiplies every candidate by the same constant is detected
    monkeypatch.setattr(evidence.Evidence, "candidate_index", lambda self, ms: 0.7)
    assert not _discriminates(ev.probabilities(opts), {"a": 1.0, "b": 1.0})


def test_counterfactual_without_notes_and_chooser_replays_the_same_number():
    opts = {"a": (["m.strong"], 1.0), "b": (["m.weak"], 1.0)}
    cf = evidence.counterfactual(_ev_payload(), POLICY, opts, "notes", SYN_REG)
    assert cf["dropped"] == "notes" and cf["max_abs_delta"] > 0
    assert cf["options"]["a"]["index_without"] > cf["options"]["a"]["index_with"]      # notes were below the mean
    # declared definition (generator_v3.yaml evidence.counterfactual): the component's weight leaves the
    # denominator, so without any note evidence the index is only rescaled (no ranking change for equal priors)
    none = evidence.counterfactual(_ev_payload(with_notes=False), POLICY, opts, "notes", SYN_REG)
    w = POLICY["components"]
    scale = sum(w.values()) / (sum(w.values()) - w["notes"])
    assert not none["ranking_changed"]
    assert none["options"]["a"]["index_without"] == pytest.approx(none["options"]["a"]["index_with"] * scale, abs=1e-3)
    ch = planner.Chooser(_ev_payload(), POLICY, SYN_REG)
    pick = ch.choose("x", opts, random.Random(5))
    rec = ch.log[-1]
    assert pick == rec["selected"] and {"selected_without_notes", "selected_without_exercises", "u"} <= set(rec)
    assert all({"p_full", "p_no_notes", "p_no_exercises"} <= set(o) for o in rec["options"].values())
    uni = ch.choose("y", opts, random.Random(5), uniform=True)
    assert ch.log[-1]["uniform"] and ch.log[-1]["max_abs_delta_notes"] == 0.0 and uni in opts


def test_class_prior_counts_each_historical_item_once():
    g1 = {"historical": [{"item": "MT-2026-06-15/1", "relation": "same_grammar"}]}
    g2 = {"historical": [{"item": "MT-2026-06-15/1", "relation": "related"},
                         {"item": "MT-2024-12-16/2", "relation": "related"}]}
    assert evidence.class_prior([g1, g2], POLICY) == pytest.approx(1 + 1.0 + 0.5 * 0.5)
    assert evidence.historical_prior({}, POLICY) == 1.0


# =============================================================================== planner / budget (§12, §13)
def test_final_seeds_are_predeclared_and_a_regeneration_keeps_the_seed():
    fe = {e["label"]: e for e in CFG["final_exams"]}
    assert (fe["demo5"]["seed"], fe["demo6"]["seed"]) == (3101, 3102)
    assert fe["demo6r1"]["seed"] == fe["demo6"]["seed"] and fe["demo6r1"]["supersedes"] == "demo6"
    assert fe["demo6r1"]["scenario"] == fe["demo6"]["scenario"] and fe["demo6r1"]["variant"] == fe["demo6"]["variant"]


def test_tolerance_rule():
    pol = CFG["budget"]["tolerance"]
    assert [planner.tolerance(x, pol) for x in (0, 5, 15, 15.01, 20, 21)] == [3, 3, 3, 4, 4, 5]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_budget_page_roles_and_totals_across_seeds(scenario):
    for s in range(12):
        tasks, rec = _fresh(scenario, s)
        assert [t.role for t in tasks] == ["compact_tasks"] * 4 + ["true_false", "proof_critique"]
        assert [t.number for t in tasks] == [1, 2, 3, 4, 5, 6] and sum(t.points for t in tasks) == 100
        assert rec["page_plan"] == [{"page": 1, "role": "cover", "tasks": []},
                                    {"page": 2, "role": "compact_tasks", "tasks": [1, 2, 3, 4]},
                                    {"page": 3, "role": "true_false", "tasks": [5]},
                                    {"page": 4, "role": "proof_critique", "tasks": [6]}]
        assert gates.budget_problems(tasks, rec, CFG) == [] and gates.marking_problems(tasks) == []
        assert gates.workload_problems(tasks, CFG) == [] and gates.grammar_problems(tasks, GRAMMARS) == []
        assert all(t.validation["ok"] for t in tasks)


def test_assembly_is_deterministic_and_seed_dependent():
    a = [t.to_dict() for t in planner.assemble(_payload("la_excluded"), CFG, "la_excluded", 3, profile_mod.load())[0]]
    b = [t.to_dict() for t in planner.assemble(_payload("la_excluded"), CFG, "la_excluded", 3, profile_mod.load())[0]]
    c = [t.to_dict() for t in planner.assemble(_payload("la_excluded"), CFG, "la_excluded", 4, profile_mod.load())[0]]
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
    assert json.dumps(a, sort_keys=True, default=str) != json.dumps(c, sort_keys=True, default=str)


def test_infeasible_budget_scenario_mismatch_and_la_in_excluded_raise():
    with pytest.raises(GenerationError, match="no plan satisfies"):
        planner.assemble(_payload("la_excluded", {"REL": 0.9, "MOD": 0.1}), CFG, "la_excluded", 1, profile_mod.load())
    with pytest.raises(GenerationError, match="scenario mismatch"):
        planner.assemble(_payload("la_excluded"), CFG, "la_covered_only", 1, profile_mod.load())
    bad = _payload("la_excluded")
    bad["variant_output"]["blueprint_allocation"]["LA"] = 0.1
    with pytest.raises(GenerationError, match="LA allocation"):
        planner.assemble(bad, CFG, "la_excluded", 1, profile_mod.load())


def test_zero_target_topics_receive_no_points():
    alloc = {k: v for k, v in ALLOC.items() if k not in ("SETS", "LOGIC", "REL")}
    tot = sum(alloc.values())
    alloc = {k: v / tot for k, v in alloc.items()}
    for s in range(6):
        tasks, rec = planner.assemble(_payload("la_covered_only", alloc), CFG, "la_covered_only", s, profile_mod.load())
        realized = {k for t in tasks for k, v in t.topic_points().items() if v}
        assert not realized & {"SETS", "LOGIC", "REL"}
        assert gates.budget_problems(tasks, rec, CFG) == []


def test_page_roles_rejects_wrong_task_count_and_role_order():
    tasks, _ = _fresh("la_excluded", 2)
    P = profile_mod.load()
    with pytest.raises(GenerationError, match="main tasks"):
        planner.page_roles(tasks[:5], P)
    swapped = tasks[:3] + [tasks[4], tasks[3], tasks[5]]
    with pytest.raises(GenerationError, match="does not receive"):
        planner.page_roles(swapped, P)


def test_budget_gate_detects_a_changed_point_total():
    tasks, rec = _fresh("la_covered_only", 5)
    tasks[0].items[0].points += 1
    probs = gates.budget_problems(tasks, rec, CFG) + gates.marking_problems(tasks)
    assert any("total 101" in p for p in probs) and any("marking guide" in p for p in probs)


# =============================================================================== scope (§11)
def test_la_excluded_has_no_linear_algebra_and_covered_respects_limits():
    for s in range(12):
        tasks, _ = _fresh("la_excluded", s)
        assert gates.scope_problems(tasks, CFG, "la_excluded") == []
        assert not any(i.topic == "LA" for t in tasks for i in t.items)
        assert not any(t.grammar == "vector_space_intro" for t in tasks)
        tasks, _ = _fresh("la_covered_only", s)
        assert gates.scope_problems(tasks, CFG, "la_covered_only") == []


@pytest.mark.parametrize("term", CFG["linear_algebra"]["forbidden_terms"])
def test_every_excluded_concept_term_is_detected(term):
    tasks, _ = _fresh("la_covered_only", 0)
    tasks[2].items[0].answer += f" ({term})"
    assert any(repr(term) in p for p in gates.scope_problems(tasks, CFG, "la_covered_only"))


def test_vector_content_in_la_excluded_is_detected_but_word_parts_are_not():
    tasks, _ = _fresh("la_excluded", 0)
    tasks[0].items[0].answer += r" $\vec u$"
    assert any("vector-space content" in p for p in gates.scope_problems(tasks, CFG, "la_excluded"))
    tasks, _ = _fresh("la_excluded", 0)
    tasks[0].items[0].answer += " Normalform, Basisfall"           # 'Norm'/'Basis' only as word parts
    assert gates.scope_problems(tasks, CFG, "la_excluded") == []


# =============================================================================== validators + mutations (§20, §21)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_validators_pass_generated_exams(scenario):
    for s in range(15):
        tasks, _ = _fresh(scenario, s)
        for t in tasks:
            assert checks.validate_task(t) == [], (scenario, s, t.grammar)
            assert all(i.verification in LEVELS for i in t.items)


def _mod(lst, i, p):
    lst[i] = (lst[i] + 1) % p


def _first_long_cycle(t):
    return next(c for c in t.data["g_cycles"] if len(c) >= 3) if any(len(c) >= 3 for c in t.data["g_cycles"]) else None


def _mut_cycles(t):
    c = _first_long_cycle(t)
    if c is None:                                            # only fixed points/transpositions: merge two cycles
        t.data["g_cycles"] = [t.data["g_cycles"][0] + t.data["g_cycles"][1]] + t.data["g_cycles"][2:]
    else:
        c[1], c[2] = c[2], c[1]


def _mut_euclid_solutions(t):
    sols = t.data["solutions"]
    if sols:
        sols.pop()
    else:
        sols.append(0)


def _mut_text(part, old_new):
    def f(t):
        it = _item(t, part)
        old, new = old_new(t)
        assert old in it.answer, (part, old)
        it.answer = it.answer.replace(old, new)
    return f


# §21.1 mutation catalogue: (id, grammar, mutation) -> every entry must be DETECTED by checks.validate_task
MUTATIONS = [
    ("quotient", "poly_division_zp", lambda t: _mod(t.data["q"], 0, t.data["p"])),
    ("remainder", "poly_division_zp", lambda t: _mod(t.data["r"], len(t.data["r"]) - 1, t.data["p"])),
    ("quotient_text", "poly_division_zp", _mut_text("written_out", lambda t: (
        "q(X) = ", "q(X) = X + "))),
    ("roots_claim", "poly_division_zp", lambda t: t.data.__setitem__("roots", t.data["roots"] + [t.data["p"] - 1]
                                                                      if t.data["p"] - 1 not in t.data["roots"]
                                                                      else t.data["roots"][:-1])),
    ("residue_class_inverse", "euclid_congruence", lambda t: t.data.__setitem__(
        "inverse", (t.data["inverse"] + 1) % t.data["m"])),
    ("residue_class_inverse_text", "euclid_congruence", _mut_text("inverse", lambda t: (
        f"^{{-1}} = [{t.data['inverse']}]", f"^{{-1}} = [{t.data['inverse'] + 1}]"))),
    ("congruence_solution", "euclid_congruence", lambda t: t.data.__setitem__("x", (t.data["x"] + 1) % t.data["m"])),
    ("missing_congruence_solution", "euclid_congruence", _mut_euclid_solutions),
    ("bezout", "euclid_congruence", lambda t: t.data.__setitem__("beta", t.data["beta"] + 1)),
    ("inverse_function", "function_mod_formula", lambda t: _mod(t.data["g_inverse"], 1, t.data["n"])),
    ("function_classification", "function_mod_formula", lambda t: t.data.__setitem__("f_injective", True)),
    ("permutation_composition", "function_mod_formula", _mut_cycles),
    ("order", "function_mod_formula", lambda t: t.data.__setitem__("order", t.data["order"] + 1)),
    ("finite_map_classification", "function_finite_map", lambda t: t.data.__setitem__("injective", True)),
    ("finite_map_modifications", "function_finite_map", lambda t: t.data["modifications"].pop()),
    ("algebraic_property", "structure_operation", lambda t: t.data.__setitem__("associative",
                                                                                not t.data["associative"])),
    ("commutativity", "structure_operation", lambda t: t.data.__setitem__("commutative", not t.data["commutative"])),
    ("classification", "structure_operation", lambda t: t.data.__setitem__("classification", "Halbgruppe")),
    ("classification_text", "structure_operation", lambda t: setattr(
        _item(t, "hierarchy"), "answer", re.sub(r"ist eine? [^$]*\.$", "ist eine Halbgruppe.",
                                                _item(t, "hierarchy").answer))),
    ("structure_equation", "structure_operation", lambda t: t.data.__setitem__(
        "solution", (t.data["solution"] + 1) % t.data["n"] if t.data["family"] != "scaled_mult"
        else t.data["solution"] % (t.data["n"] - 1) + 1)),
    ("degenerate_structure_equation", "structure_operation", lambda t: t.data.__setitem__(
        "k", t.data["neutral"] if t.data["neutral"] is not None else t.data["l"])),
    ("vector_result", "vector_space_intro", lambda t: _mod(t.data["w"], 0, t.data["p"])),
    ("opposite_vector", "vector_space_intro", lambda t: _mod(t.data["neg"], 0, t.data["p"])),
    ("subspace_judgment", "vector_space_intro", lambda t: t.data.__setitem__("W_is_subspace",
                                                                              not t.data["W_is_subspace"])),
    ("subspace_judgment_text", "vector_space_intro", lambda t: setattr(
        _item(t, "subset"), "answer", ("Nein" + _item(t, "subset").answer[2:]) if _item(t, "subset").answer
        .startswith("Ja") else "Ja" + _item(t, "subset").answer[4:])),
]


@pytest.mark.parametrize("mid,grammar,mutate", MUTATIONS, ids=[m[0] for m in MUTATIONS])
def test_mutation_is_detected(mid, grammar, mutate):
    t = _task(grammar)
    assert checks.validate_task(t) == []
    mutate(t)
    assert checks.validate_task(t), f"surviving mutant {mid}"


def test_degenerate_structure_equation_is_never_generated_and_is_rejected():
    seen = 0
    for sc in SCENARIOS:
        for s in range(40):
            t = next((x for x in _fresh(sc, s)[0] if x.grammar == "structure_operation"), None)
            if t is None or t.data["neutral"] is None:
                continue
            seen += 1
            assert t.data["k"] not in (t.data["neutral"], t.data["l"])
            bad = copy.deepcopy(t)
            e = bad.data["neutral"]
            y = next(v for v in bad.data["G"] if v != e)
            bad.data.update(k=e, l=y, solution=y)                 # consistent, but trivial: e * x = y
            assert any("degenerate" in p for p in checks.validate_task(bad))
    assert seen >= 10


def test_equivalent_mutant_is_not_flagged():
    t = _task("structure_operation")
    t.data["inverses"] = dict(reversed(list(t.data["inverses"].items())))     # same mapping, other order
    assert checks.validate_task(t) == []


# ---------------------------------------------------------------- true/false
NUMERIC_JUSTIFICATION = {"mod_power", "mod_solution_count", "mod_invertible", "perm_power_id",
                         "perm_self_inverse", "perm_commute", "div_sum_rule", "div_product_prime"}


@pytest.mark.parametrize("family", sorted(statements.FAMILIES))
def test_statement_families_truth_and_justification(family):
    for truth in (True, False):
        for s in range(25):
            st = statements.FAMILIES[family](random.Random(1000 * s + truth), truth)
            assert checks.statement_truth(family, st["data"]) == truth
            assert checks.justification_problems(family, st["data"], st["justification"], truth) == []
            assert st["justification"].startswith("Wahr" if truth else "Falsch")


def _bump_last_number(s: str, pattern: str) -> str:
    m = list(re.finditer(pattern, s))[-1]
    v = int(m.group(1))
    return s[:m.start(1)] + str(v + 1) + s[m.end(1):]


JUST_MUTATIONS = {
    ("mod_power", True): r"= \[(\d+)\]\$", ("mod_power", False): r"= \[(\d+)\]\$",
    ("mod_solution_count", True): r"genau \$(\d+)\$", ("mod_solution_count", False): r"genau \$(\d+)\$",
    ("mod_invertible", True): r"\^\{-1\} = \[(\d+)\]", ("mod_invertible", False): r"\\odot \[(\d+)\] =",
    ("perm_power_id", True): r"= (\d+)\$", ("perm_power_id", False): r"= (\d+)\$",
    ("perm_self_inverse", False): r"= (\d+) \\neq", ("perm_commute", False): r"\(\\tau \\circ \\sigma\)\(\d+\) = (\d+)",
    ("div_sum_rule", False): r"\+ (\d+)\$", ("div_product_prime", False): r"= (\d+)\$",
}


@pytest.mark.parametrize("key", sorted(JUST_MUTATIONS), ids=lambda k: f"{k[0]}-{k[1]}")
def test_incorrect_counterexample_or_value_in_justification_is_detected(key):
    family, truth = key
    assert family in NUMERIC_JUSTIFICATION
    hits = 0
    for s in range(15):
        st = statements.FAMILIES[family](random.Random(77 * s + truth), truth)
        if not re.search(JUST_MUTATIONS[key], st["justification"]):
            continue
        bad = _bump_last_number(st["justification"], JUST_MUTATIONS[key])
        assert checks.justification_problems(family, st["data"], bad, truth), (family, truth, bad)
        hits += 1
    assert hits >= 5


def test_flipped_truth_and_flipped_label_are_detected():
    tasks, _ = _fresh("la_covered_only", 3)
    tf = copy.deepcopy(tasks[4])
    tf.items[0].data["truth"] = not tf.items[0].data["truth"]
    assert any("truth value wrong" in p for p in checks.validate_task(tf))
    tf = copy.deepcopy(tasks[4])
    a = tf.items[1].answer
    tf.items[1].answer = ("Falsch" + a[4:]) if a.startswith("Wahr") else ("Wahr" + a[6:])
    assert any("contradicts" in p for p in checks.validate_task(tf))


def test_true_false_balancing_rule():
    tfp = CFG["true_false"]
    for sc in SCENARIOS:
        for s in range(15):
            tf = _fresh(sc, s)[0][4]
            v = tf.data["truth_vector"]
            assert len(v) == profile_mod.load().get("true_false.statements")
            assert tfp["min_true"] <= sum(v) <= tfp["max_true"]
            assert not all(v[i] != v[i + 1] for i in range(len(v) - 1))
            assert [i.data["truth"] for i in tf.items] == v
            assert len({i.data["family"] for i in tf.items}) == len(v)
            if sc == "la_excluded":
                assert not any(i.data["family"].startswith("la_") for i in tf.items)


# ---------------------------------------------------------------- proofs
@pytest.mark.parametrize("claim", sorted(proofs.CLAIMS))
def test_proof_claims_labels_and_mutated_labels(claim):
    for s in range(20):
        pd = proofs.build(claim, random.Random(s))
        assert checks.proof_problems(pd) == []
        assert any(not st["valid"] for st in pd["steps"]) and all(bool(st["reason"]) != st["valid"] for st in pd["steps"])
        for k in range(len(pd["steps"])):
            bad = copy.deepcopy(pd)
            bad["steps"][k]["valid"] = not bad["steps"][k]["valid"]
            assert checks.proof_problems(bad), (claim, s, k)
        flawless = copy.deepcopy(pd)
        flawless["steps"] = [st | {"valid": True} for st in flawless["steps"]]
        assert any("no defect" in p or "contradicts" in p for p in checks.proof_problems(flawless))


def test_proof_instruction_names_the_actual_last_step():
    for s in range(8):
        t = _fresh("la_excluded", s)[0][5]
        n = len(t.data["proof"]["steps"])
        assert rf"i.\ bis {planner.ROMAN[n - 1]}." in t.intro


# =============================================================================== originality (§19)
def test_synthetic_registry_links_and_originality_examples():
    papers = set(REG["historical_exams"])
    assert papers == set(POLICY["historical"]["recency"])
    records = [*GRAMMARS.values(), REG["true_false"], REG["proof_critique"]]
    items = [h["item"] for rec in records for h in rec["historical"]]
    assert len(items) == len(set(items))
    assert {item.split("/")[0] for item in items} == papers
    samples = [("polynomial", 11, [3, 1, 7, 0, 9, 5]), ("affine_map", 13, 7, 8),
               ("finite_map", 5, [4, 2, 2, 1, 5]), ("permutation", 5, [4, 1, 5, 3, 2]),
               ("euclid_pair", 43, 89)]
    assert set(originality.Originality().hashes) == {originality.fingerprint(*row) for row in samples}


def test_fingerprint_canonical_form_and_registry_hits():
    assert originality.fingerprint("k", 1, [2, 3]) == hashlib.sha256(b'k|[1,[2,3]]').hexdigest()
    orig = originality.Originality()
    known = next(iter(orig.hashes))
    assert orig.problems([known]) and orig.problems([originality.fingerprint("k", 1)]) == []
    assert orig.reused("operation", "a_plus_kb", 5, [1]) and orig.hits
    for sc in SCENARIOS:
        for s in range(6):
            assert gates.originality_problems(_fresh(sc, s)[0]) == []


# =============================================================================== agreement / leaks (§22)
def _sources(scenario="la_covered_only", seed=4):
    tasks, rec = _fresh(scenario, seed)
    P = profile_mod.load()
    return tasks, render.mock_exam(tasks, rec["page_plan"], CFG, P, ()), \
        render.solutions(tasks, rec["page_plan"], CFG, P, scenario, ())


def test_question_solution_agreement_holds_and_mutations_are_caught():
    tasks, mock, sol = _sources()
    assert v3build.agreement_problems(tasks, mock, sol, ()) == []
    assert not any(m in mock for m in v3build.SOLUTION_MARKERS_V3)
    long_answer = next(i.answer for i in tasks[0].items if len(i.answer) > v3build.ANSWER_MIN_LEN)
    assert any("answer appears in the exam" in p for p in v3build.agreement_problems(
        tasks, mock + long_answer, sol, ()))
    just = tasks[4].items[0].answer.partition(":")[2].strip()
    assert any("justification appears" in p for p in v3build.agreement_problems(tasks, mock + just, sol, ()))
    reason = next(s["reason"] for s in tasks[5].data["proof"]["steps"] if s["reason"])
    assert any("defect reason" in p for p in v3build.agreement_problems(tasks, mock + reason, sol, ()))
    t2 = copy.deepcopy(tasks)
    t2[1].items[0].text += " (geändert)"
    assert any("differs between exam and solutions" in p for p in v3build.agreement_problems(t2, mock, sol, ()))


def test_sources_are_safe_and_carry_no_technical_metadata_on_the_exam():
    from exampredict.generator import latex

    for sc in SCENARIOS:
        tasks, mock, sol = _sources(sc, 6)
        assert latex.safety_problems(mock) == [] and latex.safety_problems(sol) == []
        body = mock.split(r"\begin{document}")[1]
        for bad in ("seed", "sha256", "Workflow", "payload", "Prognose"):
            assert bad not in body
        assert "Inoffizielle Probeklausur" in mock
        for t in tasks:
            assert f"({t.breakdown()}={t.points})" in mock


def test_solutions_state_marking_and_verification_level_without_claiming_verified_proofs():
    tasks, _, sol = _sources("la_excluded", 7)
    assert "Bewertungsvorschlag" in sol and "Prüfstufe" in sol
    assert "verifiziert" not in sol.replace("nicht formal verifiziert", "")
    assert math.isclose(sum(t.points for t in tasks), 100)
