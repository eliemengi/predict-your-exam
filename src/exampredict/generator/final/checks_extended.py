"""Independent validators of the families in ``extended``: exhaustion, substitution, minors and probing with points.
As in ``checks``, nothing of the construction code is imported."""
from __future__ import annotations

import itertools
from fractions import Fraction
from typing import Any

from exampredict.generator.final.checks import _ans, _need, check, leibniz, prod, rank, times
from exampredict.generator.final.core import FinalTask

UNIT3 = [[int(i == j) for j in range(3)] for i in range(3)]


def dot(a: list, b: list) -> Any:
    return sum(x * y for x, y in zip(a, b))


@check("congruence")
def _congruence(t: FinalTask) -> list[str]:
    out: list[str] = []
    a, b, m = (t.facts[k] for k in "abm")
    _need([x for x in range(m) if (a * x - b) % m == 0] == _ans(t, "solutions")["solutions"], "solutions", out)
    n = _ans(t, "unsolvable")
    _need(all((a * x - n["unsolvable"]) % m for x in range(m)), "the second congruence is solvable", out)
    _need(a % n["divisor"] == 0 == m % n["divisor"] and n["unsolvable"] % n["divisor"] != 0, "divisor argument", out)
    u = _ans(t, "unit")
    _need([x for x in range(m) if u["unit"] * x % m == 1] == [u["unit_inverse"]], "inverse", out)
    _need([x for x in range(m) if (u["unit"] * x - u["rhs"]) % m == 0] == [u["x"]], "linear equation", out)
    return out


@check("finite_function")
def _finite_function(t: FinalTask) -> list[str]:
    out: list[str] = []
    q = t.facts
    f = [(q["a"] * x + q["b"]) % q["p"] for x in range(q["p"])]
    g = [(q["c"] * x + q["d"]) % q["n"] for x in range(q["n"])]
    tab, dec, inv = _ans(t, "f"), _ans(t, "f_bijective"), _ans(t, "r")
    _need(tab["f"] == f and tab["g"] == g, "tables", out)
    _need(dec["f_bijective"] == (sorted(f) == list(range(q["p"]))), "bijectivity of f", out)
    _need(dec["g_injective"] == all(g[i] != g[j] for i, j in itertools.combinations(range(q["n"]), 2)), "injectivity of g", out)
    _need(dec["g_surjective"] == all(y in g for y in range(q["n"])), "surjectivity of g", out)
    i, j = dec["collision"]
    _need(i != j and g[i] == g[j] and dec["missed"] not in g and 0 <= dec["missed"] < q["n"], "counterexamples", out)
    _need(all((inv["r"] * f[x] + inv["s"]) % q["p"] == x for x in range(q["p"])), "inverse function", out)
    _need(all(0 <= inv[k] < q["p"] for k in "rs"), "representatives", out)
    return out


@check("real_function")
def _real_function(t: FinalTask) -> list[str]:
    out: list[str] = []
    a, b, c, d = t.facts["f"]
    pole, gap = Fraction(*_ans(t, "pole")["pole"]), _ans(t, "gap")
    _need(c * pole + d == 0 and a * pole + b != 0, "pole", out)
    w, (p, q, r, s) = Fraction(*gap["gap"]), gap["inverse"]
    _need(r * w + s == 0 and p * w + q != 0, "gap of the range", out)
    pts = [Fraction(x, 3) for x in range(-20, 21) if c * Fraction(x, 3) + d != 0]
    val = [(a * x + b) / (c * x + d) for x in pts]
    _need(w not in val and len(set(val)) == len(pts), "not injective or the gap is attained", out)
    _need(all(r * y + s != 0 and (p * y + q) / (r * y + s) == x for x, y in zip(pts, val)), "inverse function", out)
    e = _ans(t, "x0")
    _need(c * e["x0"] + d != 0 and Fraction(*e["y0"]) * (c * e["x0"] + d) == a * e["x0"] + b, "function value", out)
    return out


@check("relation_classes")
def _relation_classes(t: FinalTask) -> list[str]:
    out: list[str] = []
    m, k, el = t.facts["m"], t.facts["k"], t.facts["elements"]
    rel = {(x, y) for x in el for y in el if (x ** k - y ** k) % m == 0}
    cl = _ans(t, "classes")["classes"]
    _need(sorted(x for c in cl for x in c) == sorted(el) and all(cl), "classes do not partition the set", out)
    _need({(x, y) for c in cl for x in c for y in c} == rel, "classes do not give the relation", out)
    _need(_ans(t, "pairs")["pairs"] == len(rel), "number of pairs", out)
    _need(_ans(t, "equivalence")["equivalence"] is True, "decision", out)
    return out


@check("field_extension")
def _field_extension(t: FinalTask) -> list[str]:
    out: list[str] = []
    d, a, b = t.facts["d"], t.facts["a"], t.facts["b"]

    def mat(x: list) -> list[list]:                      # multiplication by a + b*sqrt(d) as a matrix over Q
        return [[x[0], d * x[1]], [x[1], x[0]]]
    _need(all(k * k != d for k in range(d + 1)), "d is a square", out)
    p, i, x = _ans(t, "product"), _ans(t, "inverse"), _ans(t, "x")
    _need(prod(mat(a), mat(b)) == mat(p["product"]), "product", out)
    _need(times(mat(a), p["one"]) == list(a) and times(mat(b), p["one"]) == list(b), "neutral element", out)
    _need(times(mat(a), [Fraction(*z) for z in i["inverse"]]) == [1, 0], "inverse", out)
    _need(times(mat(a), [Fraction(*z) for z in x["x"]]) == list(b), "equation", out)
    _need(_ans(t, "field")["field"] is True, "decision", out)
    return out


@check("power_permutation")
def _power_permutation(t: FinalTask) -> list[str]:
    out: list[str] = []
    g, p = t.facts["g"], t.facts["p"]
    s, acc = [], 1
    for _ in range(p - 1):
        acc = acc * g % p
        s.append(acc)
    _need(sorted(s) == list(range(1, p)), "not a permutation", out)
    _need(_ans(t, "sigma")["sigma"] == s, "table", out)
    cyc = _ans(t, "cycles")["cycles"]
    _need(sorted(x for c in cyc for x in c) == list(range(1, p)), "cycles do not partition the set", out)
    _need(all(s[c[i] - 1] == c[(i + 1) % len(c)] for c in cyc for i in range(len(c))), "wrong cycle", out)
    inv = sum(x > y for x, y in itertools.combinations(s, 2))
    _need(_ans(t, "sign")["sign"] == (-1) ** inv, "sign", out)
    v, acc = _ans(t, "value"), 1
    for _ in range(v["e"]):
        acc = acc * g % p
    _need(v["value"] == acc, "power", out)
    return out


@check("subspaces")
def _subspaces(t: FinalTask) -> list[str]:
    out: list[str] = []
    a, c = t.facts["a"], t.facts["c"]
    d = _ans(t, "directions")["directions"]
    _need(all(dot(a, v) == 0 for v in d) and len(d) == 2 and rank(d) == 2, "directions of U", out)
    e = _ans(t, "kind")
    _need(_ans(t, "subspace")["subspace"] is True and e["v_subspace"] == (c == 0), "decision", out)
    inside = {"product": lambda v: v[0] * v[1] == 0, "square": lambda v: v[0] ** 2 == v[1] ** 2, "sign": lambda v: v[0] >= 0}[e["kind"]]
    _need(all(inside(v) for v in e["members"]) and not inside(e["outside"]) and e["m_subspace"] is False, "counterexample", out)
    made = [sum(x) for x in zip(*e["members"])] if len(e["members"]) == 2 else [-x for x in e["members"][0]]
    _need(made == e["outside"], "counterexample does not follow from the members", out)
    return out


@check("plane")
def _plane(t: FinalTask) -> list[str]:
    out: list[str] = []
    a, b, c = (t.facts[k] for k in "abc")
    d, n, e, q, ar = (_ans(t, k) for k in ("u", "normal", "equation", "q", "area"))
    _need([x + y for x, y in zip(a, d["u"])] == b and [x + y for x, y in zip(a, d["v"])] == c, "direction vectors", out)
    _need(all(leibniz([d["u"], d["v"], UNIT3[i]]) == n["normal"][i] for i in range(3)) and any(n["normal"]), "normal vector", out)
    _need(any(e["equation"]) and all(dot(e["equation"], p) == e["rhs"] for p in (a, b, c)), "equation", out)
    pt = [*q["q"], q["t"]]
    _need(leibniz([[x - y for x, y in zip(p, a)] for p in (b, c, pt)]) == 0 and n["normal"][2] != 0, "point parameter", out)
    # Lagrange: |u x v|^2 = |u|^2 |v|^2 - (u.v)^2
    sq = dot(d["u"], d["u"]) * dot(d["v"], d["v"]) - dot(d["u"], d["v"]) ** 2
    _need((2 * Fraction(*ar["area"])) ** 2 == sq and Fraction(*ar["area"]) > 0, "area", out)
    return out


@check("span")
def _span(t: FinalTask) -> list[str]:
    out: list[str] = []
    v = t.facts["v"]
    r, m = _ans(t, "rank"), _ans(t, "combination")
    _need(rank(v) == r["rank"] and r["whole_space"] == (rank(v) == 3), "rank", out)
    c = m["combination"]
    _need([c[0] * x + c[1] * y for x, y in zip(v[0], v[1])] == m["w"], "linear combination", out)
    _need((rank([*v, m["z"]]) == rank(v)) == m["z_inside"], "second vector", out)
    return out


@check("basis")
def _basis(t: FinalTask) -> list[str]:
    out: list[str] = []
    b, w = t.facts["b"], t.facts["w"]
    x, d, q = _ans(t, "coordinates"), _ans(t, "dimension"), _ans(t, "q")
    _need(x["independent"] == (leibniz(b) != 0), "independence", out)
    _need([sum(c * v[i] for c, v in zip(x["coordinates"], b)) for i in range(3)] == w, "coordinates", out)
    _need(d["dimension"] == rank(b) and d["four_independent"] is False, "dimension", out)
    dep = [s for s in range(-60, 61) if leibniz([b[0], b[1], [*q["q"], s]]) == 0]
    _need(dep == [q["t"]], "parameter", out)
    return out


@check("affine_map")
def _affine_map(t: FinalTask) -> list[str]:
    out: list[str] = []
    A, a, B, b = (t.facts[k] for k in ("A", "a", "B", "b"))

    def f(x: list) -> list:
        return [y + s for y, s in zip(times(A, x), a)]

    def g(x: list) -> list:
        return [y + s for y, s in zip(times(B, x), b)]
    pts = [[0, 0], [1, 0], [0, 1]]                       # three points determine an affine map
    p, c, k, h = (_ans(t, x) for x in ("fp", "shift", "commute", "hom_f"))
    _need(f(p["p"]) == p["fp"] and p["linear"] == (f([0, 0]) == [0, 0]), "image or linearity", out)
    _need(all([y + s for y, s in zip(times(c["c"], x), c["shift"])] == f(g(x)) for x in pts), "composition", out)
    _need(all([y + s for y, s in zip(times(k["ba"], x), k["shift_gf"])] == g(f(x)) for x in pts), "reverse composition", out)
    _need(k["commute"] == all(f(g(x)) == g(f(x)) for x in pts), "commutativity", out)
    _need(k["ba"] != c["c"], "the given reason does not hold", out)
    for M, fn in ((h["hom_f"], f), (h["hom_fg"], lambda x: f(g(x)))):
        _need(all(times(M, [*x, 1]) == [*fn(x), 1] for x in pts), "homogeneous matrix", out)
    return out


@check("matrix_product")
def _matrix_product(t: FinalTask) -> list[str]:
    out: list[str] = []
    a, b = t.facts["a"], t.facts["b"]
    p, tr, d = _ans(t, "ab"), _ans(t, "abt")["abt"], _ans(t, "defined")
    unit = [[1, 0], [0, 1]]
    _need(all(times(p["ab"], e) == times(a, times(b, e)) for e in unit) and len(p["ab"][0]) == 2, "A B", out)
    _need(all(times(p["ba"], e) == times(b, times(a, e)) for e in UNIT3) and len(p["ba"][0]) == 3, "B A", out)
    bt, at = ([list(c) for c in zip(*m)] for m in (b, a))
    _need(prod(bt, at) == tr, "transpose rule", out)
    shapes = {"a": (len(a), len(a[0])), "at": (len(a[0]), len(a)), "b": (len(b), len(b[0]))}
    pairs = [("a", "a"), ("a", "at"), ("b", "at")]
    _need(d["defined"] == [shapes[x][1] == shapes[y][0] for x, y in pairs], "defined products", out)
    _need(d["shape"] == [shapes["a"][0], shapes["at"][1]], "shape", out)
    return out
