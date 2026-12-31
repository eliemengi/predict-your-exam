"""Task families for digital logic and simple processors: seeds and points, mutations of the printed solution, the separation of
construction and checking, and the drawing language read back into circuits, maps and signals."""
from __future__ import annotations

import ast
import copy
import itertools
import random
import re
from pathlib import Path

import pytest

from exampredict.capabilities import digital as D
from exampredict.capabilities import extended, libraries
from exampredict.capabilities.digital import draw, expr, laws, reader, verify
from exampredict.capabilities.families import FAMILIES
from exampredict.capabilities.tasks import GenerationError, Notation, rng_for
from exampredict.course.practice.exam import _roundtrip

NT, PKG = Notation(), Path(D.__file__).parent


def _make(name: str, seed: int, points: int | None = None, avoid: set | None = None):
    return _roundtrip(D.ALL[name].build(rng_for(seed, name), {"points": points} if points else {}, NT, avoid or set()))


def _failed(name: str, ti) -> list[str]:
    return [c["check"] for c in D.ALL[name].check(ti)["checks"] if not c["ok"]]


@pytest.mark.parametrize("name", sorted(D.ALL))
def test_many_seeds_pass_the_independent_check(name):
    fam, texts = D.ALL[name], set()
    for seed in range(12):
        pts = round(fam.default_points * (0.8, 1.0, 1.5)[seed % 3])
        ti = _make(name, seed, pts)
        rec = fam.check(ti)
        assert rec["ok"] and rec["level"] == "exact", (seed, _failed(name, ti))
        assert ti.points == pts and {p.method for p in ti.parts} <= set(fam.methods) and ti.intro.strip()
        assert D.fingerprints(name, ti.semantic) and all(p.solution.strip() for p in ti.parts)
        assert "None" not in ti.intro + ti.figure + "".join(p.prompt + p.solution for p in ti.parts)
        texts.add(ti.intro + ti.figure + "".join(p.prompt for p in ti.parts))
    assert len(texts) >= 4                                                 # small families have few statements
    assert _make(name, 3).to_dict() == _make(name, 3).to_dict()


@pytest.mark.parametrize("name", sorted(D.ALL))
def test_a_changed_solution_is_noticed(name):
    """One changed bit in a table cell or one exchanged operator in a formula of the solution. General formulas inside fixed
    explanatory sentences are not machine checked; therefore most, not all, changes have to be found."""
    ti, found, n = _make(name, 1), 0, 0
    r = random.Random(1)
    for p in ti.parts:
        sol = p.solution
        body = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", lambda m: " " * len(m[0]), sol, flags=re.S)
        spots = [(m.start() + 1 + i, m.start() + 2 + i, "1" if x == "0" else "0")
                 for m in re.finditer(r"(?<=[ &])\$([01]+)\$(?= *(?:&|\\\\))", body) for i, x in enumerate(m[1])]
        spots += [(m.start(), m.end(), {r"\vee": r"\wedge", r"\wedge": r"\vee"}[m[0]]) for m in re.finditer(r"\\(?:vee|wedge)(?![a-z])", body)]
        for a, b, new in r.sample(spots, min(4, len(spots))):
            m = copy.deepcopy(ti)
            next(q for q in m.parts if q.label == p.label).solution = sol[:a] + new + sol[b:]
            n, found = n + 1, found + bool(_failed(name, m))
        m = copy.deepcopy(ti)
        next(q for q in m.parts if q.label == p.label).rubric = [("x", p.points + 1)]
        assert _failed(name, m)
    assert found >= 0.85 * n, (found, n)


@pytest.mark.parametrize("name", sorted(D.ALL))
def test_solution_of_another_instance_is_noticed(name):
    a = _make(name, 1)
    b = next(x for x in (_make(name, s) for s in range(2, 40)) if [p.solution for p in x.parts] != [p.solution for p in a.parts]
             and len(x.parts) == len(a.parts))
    m = copy.deepcopy(a)
    for p, q in zip(m.parts, b.parts):
        p.solution = q.solution
    assert _failed(name, m)


def test_known_tasks_are_avoided():
    for name in ("kv_minimize", "ieee_decode", "cpu_trace", "counter_design", "simplify_term", "decoder_pla"):
        used: set = set()
        for seed in range(6):
            ti = _make(name, seed, avoid=used)
            fps = D.fingerprints(name, ti.semantic)
            assert not fps & used
            used |= fps


def test_a_known_function_of_four_variables_is_known_under_other_names():
    t = [1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1]
    swapped = [t[int(f"{b}{a}{d}{c}", 2)] for a, b, c, d in itertools.product((0, 1), repeat=4)]
    assert t != swapped and expr.func_key(t, 4) == expr.func_key(swapped, 4) != expr.func_key([1 - x for x in t], 4)
    known = D.corpus_entries({"entries": [{"id": "p1", "kind": "function", "variables": 4, "table": t}, {"id": "p2", "kind": "ieee", "word": "41200000"}]}, [])
    assert known[expr.func_key(swapped, 4)] == "p1" and known["ieee", 0x41200000] == "p2"
    with pytest.raises(ValueError, match="unknown kind"):
        D.corpus_entries({"entries": [{"id": "x", "kind": "other"}]}, [])


# separation of the layers --------------------------------------------------------------------------------------------
def test_checkers_import_nothing_from_the_construction():
    construct = {"expr", "laws", "draw", "base"} | {f"fam_{x}" for x in ("numbers", "boolean", "networks", "sequential", "processor")}
    files = [*PKG.glob("check_*.py"), PKG / "verify.py", PKG / "reader.py"]
    assert len(files) == 7
    for f in files:
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.ImportFrom):
                got = {(n.module or "").rsplit(".", 1)[-1], *(a.name for a in n.names)}
                assert not got & construct, f"{f.name}: {got & construct}"
            assert not (isinstance(n, ast.Attribute) and n.attr == "semantic"), f"{f.name} reads the data of the construction"


def test_registries_are_closed_and_selected_by_name():
    assert libraries.load() is extended and libraries.load("digital") is D
    for bad in ("os", "exampredict.capabilities.digital", "../digital"):
        with pytest.raises(ValueError, match="unknown task-family registry"):
            libraries.load(bad)
    assert not set(D.ALL) & (set(extended.ALL) | set(FAMILIES)) and set(D.CONCEPTS) == set(D.ALL) and all(D.CONCEPTS.values())
    assert {f.level for f in D.ALL.values()} == set(D.ADMISSIBLE)
    for lib in (extended, D):
        assert all(hasattr(lib, x) for x in ("ALL", "CONCEPTS", "ADMISSIBLE", "VARIABLE_PARTS", "fingerprints", "corpus_entries", "all_concepts"))


# independent algorithms against each other ---------------------------------------------------------------------------
def test_formulas_survive_printing_and_reading():
    rng = random.Random(3)
    for _ in range(300):
        e = expr.random_expr(rng, ["x", "y", "z"], 3)
        assert tuple(reader.column(reader.formula(expr.tex(e)), ["x", "y", "z"])) == expr.table(e, ["x", "y", "z"])


def test_minimal_covers_agree_with_the_independent_optimum():
    rng = random.Random(8)
    for _ in range(80):
        tab = [rng.choice((0, 1, 1, None)) for _ in range(8)]
        ones, zeros, free = expr.split(3, tab)
        if not ones or not zeros:
            continue
        best = min((len(c), sum(x is not None for q in c for x in q)) for c in expr.minimal_covers(3, ones, free))
        assert best == verify.optimum(3, frozenset(ones), frozenset(free))[:2]


def test_every_simplification_step_keeps_the_function():
    rng, n = random.Random(4), 0
    for _ in range(120):
        e = expr.random_expr(rng, ["a", "b", "c"], 3)
        for s in laws.simplify(e, max(1, expr.literals(e) // 2)) or []:
            assert tuple(reader.column(reader.formula(s["term"]), ["a", "b", "c"])) == expr.table(e, ["a", "b", "c"]), s["law"]
            assert reader.column(reader.formula(s["left"]), ["a", "b", "c"]) == reader.column(reader.formula(s["right"]), ["a", "b", "c"])
            n += 1
    assert n > 50


def test_printed_arithmetic_is_evaluated_exactly():
    a = verify.arithmetic
    assert a(r"1010_2") == 10 and a(r"\mathrm{x}") is None and a(r"2^{-3} \cdot 8") == 1
    assert a(r"12_{2}") == "invalid"


# drawings ------------------------------------------------------------------------------------------------------------
def test_maps_and_signals_are_read_back_from_the_drawing():
    rng = random.Random(2)
    for names in (["x", "y", "z"], ["a", "b", "c", "d"]):
        for _ in range(10):
            tab = [rng.choice((0, 1, None)) for _ in range(2 ** len(names))]
            got = verify.map_table(draw.kv_tex(names, tab), names)
            assert [got[r] for r in expr.rows(len(names))] == tab


@pytest.mark.parametrize("name", ["circuit_analysis", "circuit_equivalence", "sequential_analysis"])
def test_a_damaged_drawing_is_noticed(name):
    """Removing one wire, dot or inversion ring of the printed circuit changes or breaks what the checker reads."""
    ti = _make(name, 1)
    src = "figure" if "tikzpicture" in ti.figure else "intro"
    lines, noticed, n = getattr(ti, src).split("\n"), 0, 0
    for i, ln in enumerate(lines):
        if re.search(r"\\(?:draw|fill)\b", ln):
            m = copy.deepcopy(ti)
            setattr(m, src, "\n".join(lines[:i] + lines[i + 1:]))
            n, noticed = n + 1, noticed + bool(_failed(name, m))
    assert n >= 5 and noticed >= 0.8 * n


def test_unknown_drawing_commands_are_refused():
    ti = _make("circuit_analysis", 1)
    src = "figure" if "tikzpicture" in ti.figure else "intro"
    setattr(ti, src, getattr(ti, src).replace(r"\end{tikzpicture}", r"\node at (0,0) {hidden};" + "\n" + r"\end{tikzpicture}"))
    assert _failed("circuit_analysis", ti)


def test_statements_hold_no_unsafe_latex():
    bad = re.compile(r"\\(?:input|include|write|openout|openin|immediate|catcode|csname|directlua|special|usepackage|def|let|read)\b")
    for name in D.ALL:
        ti = _make(name, 2)
        assert not bad.search(ti.intro + ti.figure + "".join(p.prompt + p.solution for p in ti.parts)), name


def test_an_impossible_point_value_never_passes():
    for name in ("cpu_trace", "kv_minimize", "adder_cell"):
        try:
            assert any(x.startswith("rubric") for x in _failed(name, _make(name, 1, 1)))
        except GenerationError:
            pass
