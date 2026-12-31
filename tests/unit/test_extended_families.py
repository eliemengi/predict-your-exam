"""Task families added for the complete curriculum of theoretical computer science: many seeds, point scaling, independent
checks, mutations that a checker has to notice, and the independent algorithms against each other."""
from __future__ import annotations

import copy
import random

import pytest

from exampredict.capabilities import cfg as C
from exampredict.capabilities import cfg_verify as CV
from exampredict.capabilities import extended as X
from exampredict.capabilities import fam_contextfree as CF
from exampredict.capabilities import fam_theory as TH
from exampredict.capabilities.fa import words
from exampredict.capabilities.families import FAMILIES
from exampredict.capabilities.tasks import GenerationError, Notation
from exampredict.course.practice.exam import _roundtrip

NT = Notation()


def _make(name: str, seed: int, points: int | None = None, avoid: set | None = None):
    return _roundtrip(X.EXTENDED[name].build(random.Random(seed), {"points": points} if points else {}, NT, avoid or set()))


def _failed(name: str, ti) -> list[str]:
    return [c["check"] for c in X.EXTENDED[name].check(ti)["checks"] if not c["ok"]]


@pytest.mark.parametrize("name", sorted(X.EXTENDED))
def test_many_seeds_pass_the_independent_check(name):
    fam, texts = X.EXTENDED[name], set()
    for seed in range(25):
        pts = round(fam.default_points * (0.8, 1.0, 1.4)[seed % 3])
        ti = _make(name, seed, pts)
        rec = fam.check(ti)
        assert rec["ok"] and rec["level"] == fam.level and rec["level"] in X.ADMISSIBLE, (seed, _failed(name, ti))
        assert ti.points == pts and {p.method for p in ti.parts} == set(fam.methods)
        assert "None" not in ti.intro + "".join(p.prompt + p.solution for p in ti.parts) and "_1_" not in ti.intro + "".join(p.prompt for p in ti.parts)
        assert X.fingerprints(name, ti.semantic)
        texts.add(ti.intro + ti.figure + "".join(p.prompt for p in ti.parts))
    assert len(texts) >= 6                                                # finite template pools repeat over 25 seeds
    a, b = _make(name, 3), _make(name, 3)
    assert a.to_dict() == b.to_dict()                                     # reproducible


@pytest.mark.parametrize("name", sorted(X.EXTENDED))
def test_used_instances_are_avoided(name):
    used: set = set()
    n = 0
    try:
        for seed in range(3):
            ti = _make(name, seed, avoid=used)
            fps = X.fingerprints(name, ti.semantic)
            assert not fps & used
            used |= fps
            n += 1
    except GenerationError:                                               # an exhausted bank refuses, it does not repeat
        assert name in ("closure_regular", "closure_contextfree", "closure_nonregular", "relation_classes")
    assert n >= 2


@pytest.mark.parametrize("name", sorted(X.EXTENDED))
def test_swapped_solutions_and_statements_are_noticed(name):
    a = _make(name, 1)
    b = next(x for x in (_make(name, s) for s in range(2, 30)) if x.parts[0].solution != a.parts[0].solution)
    ti = copy.deepcopy(a)
    for p, q in zip(ti.parts, b.parts):
        p.solution = q.solution
    assert _failed(name, ti)
    m = copy.deepcopy(a)
    m.parts[0].rubric = [("x", m.parts[0].points + 1)]
    assert _failed(name, m)


def _mutate(name: str, change) -> None:
    ti = _make(name, 1)
    assert not _failed(name, ti)
    change(ti)
    assert _failed(name, ti), name


def test_semantic_mutations_are_noticed():
    def cell(ti):
        ti.semantic["tables"][0][-1][2] = [] if ti.semantic["tables"][0][-1][2] else ["S"]
    _mutate("cyk_table", cell)
    _mutate("cyk_pda", lambda ti: ti.semantic["pda"]["delta"].pop())
    _mutate("cyk_pda", lambda ti: ti.semantic["run"].pop(1))
    _mutate("cfg_to_cnf", lambda ti: ti.semantic["cnf"]["rules"].pop())
    _mutate("cfg_design_pda", lambda ti: ti.semantic["grammar"]["rules"].pop())
    _mutate("dpda_design", lambda ti: ti.semantic["pda"]["delta"].append(["z1", "", "A", "z1", []]))
    _mutate("cfg_ambiguity", lambda ti: ti.semantic["derivations"].__setitem__(1, ti.semantic["derivations"][0]))
    _mutate("pumping_cf", lambda ti: ti.semantic["triple"]["coeff"].__setitem__(1, [0, 1]))
    _mutate("closure_regular", lambda ti: ti.semantic["statements"].reverse())
    _mutate("product_automaton", lambda ti: ti.semantic["dfa"]["finals"].pop())
    _mutate("decision_problems", lambda ti: ti.semantic.__setitem__("infinite", not ti.semantic["infinite"]))
    _mutate("dfa_analysis", lambda ti: ti.semantic["accepted"].__setitem__(0, ti.semantic["rejected"][0]))
    _mutate("pumping_satisfy", lambda ti: ti.semantic["split"].reverse())
    _mutate("language_classify", lambda ti: ti.semantic["entries"].reverse())
    _mutate("relation_classes", lambda ti: ti.semantic["classes"].pop())
    _mutate("function_properties", lambda ti: ti.semantic["functions"][0][3].__setitem__("injective", not ti.semantic["functions"][0][3]["injective"]))
    _mutate("quantified_statements", lambda ti: ti.semantic["values"].__setitem__(0, not ti.semantic["values"][0]))


def test_cyk_and_span_fixed_point_agree_on_random_grammars():
    rng = random.Random(5)
    for _ in range(60):
        g = CF.random_cnf(rng, ("a", "b"))
        lang = CV.language(g, 5)["S"]
        for w in (x for x in words(("a", "b"), 5) if x):
            t = C.cyk(g, w)
            assert ("S" in t[1, len(w) - 1]) == ("S" in CV.spans(g, w)[0, len(w)]) == (w in lang)


def test_pushdown_simulation_agrees_with_the_grammar():
    rng = random.Random(11)
    for _ in range(15):
        g = CF.random_cnf(rng, ("a", "b"))
        m, lang = C.one_state_pda(g), CV.language(g, 4)["S"]
        for w in words(("a", "b"), 4):
            assert CV.accepts(m, w, slack=1) == (w in lang), (g, w)


def test_every_template_language_matches_its_grammar_and_automaton():
    for kind, params in CF.KINDS.items():
        for k, m in params:
            s, g = CF._spec({"kind": kind, "k": k, "m": m, "letters": ["a", "b", "c"]})
            assert CV.compare(g, s["member"], 8)[0], (kind, k, m)
            if kind in ("power", "middle", "mirror"):
                d = CF._dpda({"kind": kind, "k": k, "m": m, "letters": ["a", "b", "c"]})
                assert not CV.conflicts(d)
                assert all(CV.accepts(d, w, slack=30) == bool(s["member"](w)) for w in words(s["ab"], 7)), (kind, k, m)


def test_normal_form_checker_rejects_wrong_conversions():
    g = C.make([("S", "aSb"), ("S", "A"), ("A", "ab")], "ab")
    good = C.to_cnf(g)["cnf"]
    assert CV.cnf_problems(g, good) == []
    assert CV.cnf_problems(g, g)                                         # not in normal form
    assert CV.cnf_problems(g, C.CFG(good.variables, good.terminals, "S", good.rules[1:]))
    extra = C.CFG(good.variables, good.terminals, "S", (*good.rules, ("S", ("a",))))
    assert CV.cnf_problems(g, extra)
    with pytest.raises(C.GrammarError):
        C.make([("S", ""), ("S", "a")], "ab")


def test_all_statement_facts_hold_and_wrong_facts_fail():
    for sid, s in TH.STATEMENTS.items():
        assert s[4], sid
        assert all(TH.fact_ok(f) for f in s[4]), sid
    assert not TH.fact_ok(("class", "a*b*", "nonreg"))
    assert not TH.fact_ok(("equal", "inter", "anbn", "bnan", "all"))
    assert not TH.fact_ok(("subset", "all", "anbn"))
    assert {s[1] for s in TH.STATEMENTS.values() if s[0] == "cf"} == {True, False}


def test_registry_keeps_the_practice_engine_closed():
    assert not set(FAMILIES) & set(X.EXTENDED) and set(X.CONCEPTS) == set(X.ALL)
    assert all(X.CONCEPTS[f] for f in X.ALL)
    g = {"kind": "grammar", "grammar": C.make([("S", "aSb"), ("S", "ab")], "ab").to_dict()}
    assert X.language_words(g) & X.language_words({"kind": "language", "language": "power", "k": 1, "m": 0})
