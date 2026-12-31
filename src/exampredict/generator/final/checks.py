"""Independent validators of the final-exam tasks.

Every validator recomputes the results from the given data on a different path than the generator: determinants by the
Leibniz formula, eigenvalues by trying all integers in a bound and by exact traces of powers, solution sets by
substitution and by ranks over minors, residue classes and permutations by exhaustion. This module must not import
``exact`` (a test enforces it). It returns problems; an empty list means that every machine-checkable result is right.
Parts of level ``template`` contain reasoning text that no validator reads."""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from fractions import Fraction
from typing import Any

from exampredict.generator.final.core import FinalTask

Check = Callable[[FinalTask], list[str]]
CHECKS: dict[str, Check] = {}


def check(name: str) -> Callable[[Check], Check]:
    def deco(fn: Check) -> Check:
        CHECKS[name] = fn
        return fn
    return deco


def _need(ok: bool, what: str, out: list[str]) -> None:
    if not ok:
        out.append(what)


def _ans(t: FinalTask, key: str) -> dict[str, Any]:
    return next(p.answer for p in t.parts if key in p.answer)


def leibniz(a: list[list]) -> Fraction:
    n, tot = len(a), Fraction(0)
    for perm in itertools.permutations(range(n)):
        inv = sum(perm[i] > perm[j] for i in range(n) for j in range(i + 1, n))
        term = Fraction((-1) ** inv)
        for i, j in enumerate(perm):
            term *= a[i][j]
        tot += term
    return tot


def rank(a: list[list]) -> int:
    """Largest order of a non-vanishing minor."""
    m, n = len(a), len(a[0])
    for k in range(min(m, n), 0, -1):
        for rows in itertools.combinations(range(m), k):
            for cols in itertools.combinations(range(n), k):
                if leibniz([[a[i][j] for j in cols] for i in rows]) != 0:
                    return k
    return 0


def times(a: list[list], v: list) -> list:
    return [sum(x * y for x, y in zip(r, v)) for r in a]


def prod(a: list[list], b: list[list]) -> list[list]:
    cols = [times(a, list(c)) for c in zip(*b)]
    return [list(r) for r in zip(*cols)]


def shifted(a: list[list], lam: int) -> list[list]:
    return [[x - (lam if i == j else 0) for j, x in enumerate(r)] for i, r in enumerate(a)]


def value(desc: list, x: Any) -> Any:
    v = 0
    for c in desc:
        v = v * x + c
    return v


# --------------------------------------------------------------------------- foundations
@check("permutation")
def _permutation(t: FinalTask) -> list[str]:
    out: list[str] = []
    s, n = t.facts["sigma"], t.facts["n"]
    dom = range(1, n + 1)
    _need(sorted(s) == list(dom), "sigma is not a permutation", out)
    cyc = _ans(t, "cycles")["cycles"]
    _need(sorted(x for c in cyc for x in c) == list(dom), "cycles do not partition the set", out)
    _need(all(s[c[i] - 1] == c[(i + 1) % len(c)] for c in cyc for i in range(len(c))), "wrong cycle", out)
    _need(all(c[0] == min(c) for c in cyc) and [c[0] for c in cyc] == sorted(c[0] for c in cyc), "not canonical", out)
    inv = sum(s[i] > s[j] for i in range(n) for j in range(i + 1, n))
    _need(_ans(t, "sign")["sign"] == (-1) ** inv, "wrong sign", out)
    img = []
    for x in dom:
        for a, b in reversed(_ans(t, "transpositions")["transpositions"]):
            x = b if x == a else a if x == b else x
        img.append(x)
    _need(img == s, "transpositions do not give sigma", out)
    cur, k = list(s), 1
    while cur != list(dom):
        cur, k = [s[x - 1] for x in cur], k + 1
    _need(_ans(t, "order")["order"] == k, "wrong order", out)
    if t.form == "compose14":
        a = _ans(t, "composition")
        _need(all(a["inverse"][s[x - 1] - 1] == x for x in dom), "wrong inverse", out)
        _need(all(a["composition"][x - 1] == s[a["tau"][x - 1] - 1] for x in dom), "wrong composition", out)
        _need(sorted(a["tau"]) == list(dom), "tau is not a permutation", out)
    if t.form == "matrix13":
        _need(_ans(t, "columns")["columns"] == s, "wrong permutation matrix", out)
    return out


@check("residue")
def _residue(t: FinalTask) -> list[str]:
    out: list[str] = []
    f = t.facts["power"]
    acc = 1
    for _ in range(f["e"]):                              # plain repeated multiplication, no Fermat
        acc = acc * f["base"] % f["p"]
    _need(_ans(t, "value")["value"] == acc, "wrong power", out)
    i = t.facts["inverse"]
    sols = [x for x in range(i["m"]) if i["a"] * x % i["m"] == 1]
    _need(sols == [_ans(t, "inverse")["inverse"]], "wrong inverse", out)
    if "linear" in t.facts:
        q = t.facts["linear"]
        _need([x for x in range(q["m"]) if (q["a"] * x + q["b"]) % q["m"] == q["c"]] == [_ans(t, "x")["x"]],
              "wrong solution of the linear equation", out)
    if "zero_divisors" in t.facts:
        n = t.facts["zero_divisors"]["n"]
        zd = [k for k in range(1, n) if any(k * j % n == 0 for j in range(1, n))]
        a = _ans(t, "zero_divisors")
        _need(a["zero_divisors"] == zd, "wrong zero divisors", out)
        _need(a["units"] == [k for k in range(1, n) if k not in zd], "wrong units", out)
        _need(a["field"] == all(any(k * j % n == 1 for j in range(n)) for k in range(1, n)), "wrong field decision", out)
    return out


@check("structure")
def _structure(t: FinalTask) -> list[str]:
    import sympy as sp

    out: list[str] = []
    k = t.facts["k"]
    a, b, c = sp.symbols("a b c")

    def op(x: Any, y: Any) -> Any:
        return x + y + k * x * y

    e = _ans(t, "neutral")["neutral"]
    _need(sp.expand(op(a, e) - a) == 0 and sp.expand(op(e, a) - a) == 0, "wrong neutral element", out)
    _need(sp.solve(sp.Eq(op(a, b), e), b) == [sp.factor(-a / (1 + k * a))] or
          sp.simplify(sp.solve(sp.Eq(op(a, b), e), b)[0] + a / (1 + k * a)) == 0, "wrong inverse formula", out)
    ans = _ans(t, "inverse_of")
    v = Fraction(*ans["value"])
    _need(op(Fraction(ans["inverse_of"]), v) == e and v != Fraction(-1, k), "wrong concrete inverse", out)
    assoc = sp.expand(op(op(a, b), c) - op(a, op(b, c))) == 0
    _need(assoc and all(p.answer.get("associative", True) for p in t.parts), "not associative", out)
    _need(sp.expand(op(a, b) - op(b, a)) == 0, "not commutative", out)
    # closed: (1 + kx)(1 + ky) = 1 + k(x*y) is never zero on M
    _need(sp.expand((1 + k * a) * (1 + k * b) - 1 - k * op(a, b)) == 0, "not closed", out)
    return out


@check("unit_group")
def _unit_group(t: FinalTask) -> list[str]:
    out: list[str] = []
    n = t.facts["n"]
    el = [x for x in range(n) if any(x * y % n == 1 for y in range(n))]
    _need(_ans(t, "elements")["elements"] == el, "wrong elements", out)
    tab = _ans(t, "table")["table"]
    _need(all(tab[i][j] == (el[i] * el[j]) % n for i in range(len(el)) for j in range(len(el))), "wrong table", out)
    _need(all(x * y % n == 1 for x, y in zip(el, _ans(t, "inverses")["inverses"])), "wrong inverses", out)
    return out


@check("poly_z2")
def _poly_z2(t: FinalTask) -> list[str]:
    out: list[str] = []
    p, m = t.facts["p"], t.facts["m"]
    a = _ans(t, "check")
    q, r = _ans(t, "q")["q"], _ans(t, "r")["r"]

    def as_int(c: list[int]) -> int:                     # polynomials over Z_2 as bit masks
        return int("".join(map(str, c)), 2)

    acc, x, y = 0, as_int(m), as_int(q)
    while y:
        if y & 1:
            acc ^= x
        x, y = x << 1, y >> 1
    _need(acc ^ as_int(r) == as_int(p) == as_int(a["check"]), "p != m*q + r", out)
    _need(as_int(r).bit_length() < as_int(m).bit_length(), "degree of r too large", out)
    _need(all(pt.answer["q"] == q and pt.answer["r"] == r for pt in t.parts if "q" in pt.answer), "q, r differ", out)
    if t.form == "division16":
        _need(_ans(t, "roots")["roots"] == [x for x in (0, 1) if value(p, x) % 2 == 0], "wrong roots", out)
    return out


@check("poly_real")
def _poly_real(t: FinalTask) -> list[str]:
    out: list[str] = []
    p = t.facts["p"]
    roots = [x for x in range(-60, 61) if value(p, x) == 0]
    fac = _ans(t, "scale")
    _need(len(roots) == 3 and roots == fac["roots"], "wrong roots", out)
    others = next(q.answer["roots"] for q in t.parts if "quotient" in q.answer)
    _need(_ans(t, "factor_root")["factor_root"] == t.facts["given_root"] in roots, "wrong linear factor", out)
    _need(sorted([t.facts["given_root"], *others]) == roots, "wrong remaining roots", out)
    _need(all(fac["scale"] * math.prod(x - r for r in roots) == value(p, x) for x in range(5)), "wrong factors", out)
    quo = next(q.answer["quotient"] for q in t.parts if "quotient" in q.answer)
    _need(all(value(quo, x) * (x - t.facts["given_root"]) == value(p, x) for x in range(5)), "wrong quotient", out)
    last = t.parts[-1].answer
    _need(last["scale"] * math.prod(0 - r for r in roots) == last["value"], "wrong scaled value", out)
    return out


def _truth(expr: str, a: bool, b: bool) -> bool:
    e = expr.replace("\\neg", " not ").replace("\\wedge", " and ").replace("\\vee", " or ")
    if "\\Rightarrow" in e:
        x, y = e.split("\\Rightarrow")
        return (not _truth(x, a, b)) or _truth(y, a, b)
    table = {"A": a, "B": b}
    val, op, neg = None, None, False
    for tok in e.split():
        if tok in ("and", "or"):
            op = tok
        elif tok == "not":
            neg = not neg
        else:
            v = table[tok] != neg
            neg = False
            val = v if val is None else (val and v if op == "and" else val or v)
    return bool(val)


def _sc_truths(q: dict[str, Any]) -> list[bool]:
    k, o = q["kind"], q["options"]
    if k == "negation":
        g = [(a, b) for a in (True, False) for b in (True, False)]
        return [all(_truth(x, *v) != _truth(q["statement"], *v) for v in g) for x in o]
    if k == "quantifier":
        rel = {"x < y": lambda x, y: x < y, "x \\geq y": lambda x, y: x >= y, "x \\leq y": lambda x, y: x <= y,
               "x > y": lambda x, y: x > y, "x = y": lambda x, y: x == y, "x \\neq y": lambda x, y: x != y}
        # truth over all binary relations on a 2- and 3-element set decides logical equivalence of the prefix; the
        # matrix must be the pointwise negation of the relation
        def holds(q1: str, q2: str, r: set, n: int, negated: bool) -> bool:
            f1, f2 = (all if x == "\\forall" else any for x in (q1, q2))
            return f1(f2(((x, y) in r) != negated for y in range(n)) for x in range(n))
        neg = all(rel[o[0][2]](x, y) != rel[q["rel"]](x, y) for x in range(4) for y in range(4))
        out = []
        for a, b, r in o:
            is_neg = r != q["rel"]
            same = all(holds(a, b, set(rs), n, is_neg) != holds(*q["q"], set(rs), n, False)
                       for n in (2, 3) for size in range(n * n + 1)
                       for rs in itertools.combinations(list(itertools.product(range(n), repeat=2)), size))
            out.append(same and neg)
        return out
    if k == "relation":
        d = range(-6, 7)
        rel = {"mod": lambda x, y: (x - y) % 3 == 0, "abs": lambda x, y: abs(x) == abs(y),
               "square": lambda x, y: x * x == y * y, "eq": lambda x, y: x == y,
               "parity": lambda x, y: (x + y) % 2 == 0, "leq": lambda x, y: x <= y,
               "close": lambda x, y: abs(x - y) <= 1, "prod": lambda x, y: x * y > 0,
               "divides": lambda x, y: (x + y) % 2 == 1}

        def equivalence(r: Callable[[int, int], bool]) -> bool:
            return (all(r(x, x) for x in d) and all(r(y, x) for x in d for y in d if r(x, y))
                    and all(r(x, z) for x in d for y in d if r(x, y) for z in d if r(y, z)))
        return [not equivalence(rel[x]) for x in o]
    if k == "function":
        img = [(q["a"] * x + q["b"]) % q["n"] for x in range(q["n"])]
        inj, sur = len(set(img)) == q["n"], set(img) == set(range(q["n"]))
        t = {"bij": inj and sur, "inj_not_surj": inj and not sur, "surj_not_inj": sur and not inj,
             "none": not inj and not sur, "const": len(set(img)) == 1}
        return [t[x] for x in o]
    if k == "group":
        def finite(n: int, zero: bool) -> bool:
            el = [x for x in range(n) if zero or x]
            return (all(x * y % n in el for x in el for y in el)
                    and all(any(x * y % n == 1 for y in el) for x in el))
        # N with + lacks the inverse of 1; Z \ {0} with * lacks the inverse of 2
        t = {"zp_mult": finite(q["p"], False), "zm_mult": finite(q["m"], False), "zm_all": finite(q["m"], True),
             "n_add": False, "z_mult": False}
        return [t[x] for x in o]
    if k == "subspace":
        F = Fraction
        inside = {"plane": lambda v: 2 * v[0] - v[1] + v[2] == 0, "line": lambda v: v[0] == 2 * v[1] == 3 * v[2],
                  "affine": lambda v: sum(v) == 1, "halfspace": lambda v: v[0] >= 0,
                  "product": lambda v: v[0] * v[1] == 0, "sphere": lambda v: sum(x * x for x in v) <= 1,
                  "integers": lambda v: all(F(x).denominator == 1 for x in v)}
        grid = [v for v in itertools.product([F(-6), F(-3), F(-2), F(-1), F(0), F(1, 2), F(1), F(2), F(3), F(6)], repeat=3)]
        res = []
        for x in o:
            pts = [v for v in grid if inside[x](v)][::3][:60] + [v for v in grid if inside[x](v)][:20]
            ok = inside[x]((F(0), F(0), F(0))) and all(
                inside[x](tuple(p + w for p, w in zip(u, v))) for u in pts for v in pts) and all(
                inside[x](tuple(s * p for p in u)) for u in pts for s in (F(-1), F(1, 2), F(3)))
            res.append(bool(ok))
        return res
    if k == "shape":
        t = {"true": True, "swapped": q["m"] == q["n"], "rows": False, "zero": False, "count": q["m"] == q["n"]}
        return [t[x] for x in o]
    raise ValueError(k)


@check("single_choice")
def _single_choice(t: FinalTask) -> list[str]:
    out: list[str] = []
    for i, (q, p) in enumerate(zip(t.facts["questions"], t.parts), 1):
        truths = _sc_truths(q)
        _need(sum(truths) == 1, f"question {i}: {sum(truths)} correct options", out)
        shown = [truths[j] for j in q["order"]]
        _need(shown.index(True) == "ABCDE".index(p.answer["correct"]), f"question {i}: wrong letter", out)
    return out


# --------------------------------------------------------------------------- linear algebra
@check("vectors")
def _vectors(t: FinalTask) -> list[str]:
    out: list[str] = []
    a, b = t.facts["a"], t.facts["b"]
    d = sum(x * y for x, y in zip(a, b))
    x = _ans(t, "norms")
    _need(x["dot"] == d and [n * n for n in x["norms"]] == [sum(k * k for k in v) for v in (a, b)], "dot/norm", out)
    c = _ans(t, "cos")
    _need(Fraction(*c["cos"]) * x["norms"][0] * x["norms"][1] == d and c["acute"] == (d > 0), "angle", out)
    o = _ans(t, "t")
    _need(sum(p * q for p, q in zip(a, [*o["c"], o["t"]])) == 0 and a[2] != 0, "orthogonality parameter", out)
    # a x b is characterised by det(a, b, z) = (a x b) . z for the basis vectors z
    cr = _ans(t, "cross")["cross"]
    _need(all(leibniz([a, b, [int(i == j) for j in range(3)]]) == cr[i] for i in range(3)), "cross product", out)
    return out


@check("linear_map")
def _linear_map(t: FinalTask) -> list[str]:
    out: list[str] = []
    f = t.facts["f"]
    _need(_ans(t, "matrix")["matrix"] == f, "wrong matrix", out)
    _need(t.parts[0].answer["linear"] is True, "f is given by a matrix, hence linear", out)
    im = _ans(t, "images")
    _need([times(f, im["v"]), times(f, im["w"])] == im["images"], "wrong images", out)
    g = _ans(t, "kind")
    c = g["c"]
    fn = {"shift": lambda x, y: (x + c, y), "square": lambda x, y: (x * x, c * y), "product": lambda x, y: (x * y, x)}[g["kind"]]
    pts = list(itertools.product(range(-2, 3), repeat=2))
    lin = all(fn(2 * x, 2 * y) == tuple(2 * z for z in fn(x, y)) for x, y in pts)
    _need(lin == g["linear"], "linearity of g", out)
    if t.form == "show20":
        a = _ans(t, "alpha")
        _need(times(f, [a["alpha"] * x + a["beta"] * y for x, y in zip(im["v"], im["w"])]) == a["image"], "combination", out)
    if t.form == "compose24":
        a = _ans(t, "h")
        for M, first, second in ((a["fh"], a["h"], f), (a["hf"], f, a["h"])):
            n = len(first[0])
            for j in range(n):                            # columns = images of the basis vectors
                e = [int(i == j) for i in range(n)]
                _need([r[j] for r in M] == times(second, times(first, e)), "composition", out)
    return out


@check("matrices")
def _matrices(t: FinalTask) -> list[str]:
    out: list[str] = []
    a = t.facts["a"]
    if t.form == "sum8":
        s = _ans(t, "c")
        b = t.facts["b"]
        probe = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [2, -3, 5]]
        _need(all(times(s["c"], v) == [s["alpha"] * x + s["beta"] * y for x, y in zip(times(a, v), times(b, v))]
                  for v in probe), "sum", out)
        w = _ans(t, "cv")
        _need(w["cv"] == [s["alpha"] * x + s["beta"] * y for x, y in zip(times(a, w["v"]), times(b, w["v"]))], "C v", out)
        c = _ans(t, "column")
        _need(c["column"] == times(a, [int(i + 1 == c["j"]) for i in range(3)]), "column", out)
        return out
    p, i, x = _ans(t, "ab"), _ans(t, "inverse")["inverse"], _ans(t, "x")
    _need(prod(a, p["b"]) == p["ab"], "product", out)
    one = [[int(r == c) for c in range(3)] for r in range(3)]
    _need(prod(a, i) == one and prod(i, a) == one, "inverse", out)
    _need(times(a, x["x"]) == x["y"], "solution", out)
    return out


@check("lgs_parameter")
def _lgs_parameter(t: FinalTask) -> list[str]:
    out: list[str] = []
    f = t.facts

    def at(a: int) -> tuple[list[list[int]], list[int]]:
        return ([f["a"][0], f["a"][1], [*f["a"][2], value(f["a33"], a)]], [*f["y"], value(f["y3"], a)])

    kinds = {}
    for a in range(-12, 13):
        A, y = at(a)
        r, ra = rank(A), rank([[*row, b] for row, b in zip(A, y)])
        kinds[a] = "none" if ra > r else "one" if r == 3 else "infinite"
    none, inf = _ans(t, "none")["none"], _ans(t, "infinite")
    _need([a for a, k in kinds.items() if k == "none"] == [none], "value without solution", out)
    _need([a for a, k in kinds.items() if k == "infinite"] == [inf["infinite"]], "value with infinitely many", out)
    # the determinant is a quadratic polynomial in a: its zeros are exactly the two special values
    det = {a: leibniz(at(a)[0]) for a in range(-12, 13)}
    _need(sorted(a for a, d in det.items() if d == 0) == _ans(t, "excluded")["excluded"], "excluded values", out)
    _need(det[2] - 2 * det[1] + det[0] != 0, "determinant is not quadratic", out)
    A, y = at(inf["infinite"])
    _need(times(A, inf["p"]) == y and times(A, inf["d"]) == [0, 0, 0] and any(inf["d"]) and rank(A) == 2,
          "general solution", out)
    ech = _ans(t, "echelon")["echelon"]
    for a in range(-6, 7):                               # equivalent systems have the same rank and solutions
        E = [r[:3] for r in ech["rows"]] + [[0, 0, value(ech["last"], a)]]
        b = [r[3] for r in ech["rows"]] + [value(ech["last_rhs"], a)]
        A, y = at(a)
        stacked = [[*r, s] for r, s in zip(A + E, y + b)]
        _need(rank([[*r, s] for r, s in zip(A, y)]) == rank(stacked) == rank([[*r, s] for r, s in zip(E, b)]),
              f"echelon form not equivalent for a={a}", out)
    if t.form == "cases22":
        s = _ans(t, "a0")
        A, y = at(s["a0"])
        _need(times(A, s["x"]) == y and kinds[s["a0"]] == "one", "unique solution", out)
    return out


@check("lgs_solve")
def _lgs_solve(t: FinalTask) -> list[str]:
    out: list[str] = []
    m, n = t.facts["matrix"], t.facts["n"]
    A, y = [r[:n] for r in m], [r[n] for r in m]
    s, v, r = _ans(t, "dirs"), _ans(t, "dependent"), _ans(t, "rank")
    rk = rank(A)
    _need(times(A, s["p"]) == y, "special solution", out)
    _need(all(times(A, d) == [0] * len(m) for d in s["dirs"]), "homogeneous solution", out)
    _need(len(s["dirs"]) == n - rk and rank(s["dirs"]) == n - rk, "kernel not complete", out)
    _need(r["rank"] == rk and r["free"] == n - rk and r["n"] == n, "rank", out)
    # column j is a pivot column iff it raises the rank of the columns before it
    dep = [j + 1 for j in range(n) if rank([row[:j + 1] for row in A]) > (rank([row[:j] for row in A]) if j else 0)]
    _need(v["dependent"] == dep and v["free"] == [j for j in range(1, n + 1) if j not in dep], "variables", out)
    if t.form == "jordan18":
        R = _ans(t, "rref")["rref"]
        piv = [next((j for j, x in enumerate(row) if x), None) for row in R]
        lead = [p for p in piv if p is not None]
        _need(lead == sorted(set(lead)) and all(R[i][p] == 1 and sum(row[p] != 0 for row in R) == 1
                                                for i, p in enumerate(lead)), "not reduced", out)
        _need(rank(m) == rank(R) == rank(m + R), "row space changed", out)
    return out


@check("determinants")
def _determinants(t: FinalTask) -> list[str]:
    out: list[str] = []
    if t.form == "laplace12":
        _need(leibniz(t.facts["a"]) == t.parts[0].answer["det"], "determinant", out)
        return out
    for p in t.parts:
        for k in ("a", "b", "c"):
            if k in p.answer:
                _need(leibniz(p.answer[k]) == p.answer["det"], f"determinant of {k.upper()}", out)
    b = _ans(t, "column")
    zeros = [sum(row[j] == 0 for row in b["b"]) for j in range(3)]
    _need(0 <= b["column"] < 3 and zeros[b["column"]] == max(zeros), "unfavourable or invalid expansion column", out)
    r = _ans(t, "scaled")
    n, d, e = r["n"], r["d"], r["e"]
    D = [[(d if i == 0 else 1) if i == j else (i + 2 * j if j > i else 0) for j in range(n)] for i in range(n)]
    _need(leibniz(D) == d, "test matrix", out)
    _need(leibniz([[r["alpha"] * x for x in row] for row in D]) == r["scaled"], "scaling rule", out)
    _need(leibniz([list(c) for c in zip(*D)]) == r["transpose"], "transpose rule", out)
    P = D
    for _ in range(e - 1):
        P = prod(P, D)
    _need(leibniz(P) == r["power"] and Fraction(*r["inverse"]) * d == 1, "power/inverse rule", out)
    return out


def _spectrum(a: list[list[int]], bound: int = 40) -> dict[int, int]:
    """Integer eigenvalues with algebraic multiplicity, found by trying every integer and by power traces."""
    n = len(a)
    ev = [x for x in range(-bound, bound + 1) if leibniz(shifted(a, x)) == 0]
    for mult in itertools.product(range(1, n + 1), repeat=len(ev)):
        if sum(mult) != n:
            continue
        P, ok = a, True
        for k in range(1, n + 1):
            ok = ok and sum(P[i][i] for i in range(n)) == sum(m * x ** k for m, x in zip(mult, ev))
            P = prod(P, a)
        if ok:
            return dict(zip(ev, mult))
    return {}


def _chi_ok(a: list[list[int]], chi: list[int]) -> bool:
    return all(leibniz(shifted(a, x)) == value(chi, x) for x in range(len(a) + 2)) and len(chi) == len(a) + 1


@check("eigen2")
def _eigen2(t: FinalTask) -> list[str]:
    out: list[str] = []
    a = t.facts["a"]
    _need(_chi_ok(a, _ans(t, "chi")["chi"]), "characteristic polynomial", out)
    ev = _ans(t, "eigenvalues")["eigenvalues"]
    _need(_spectrum(a) == dict.fromkeys(ev, 1) and len(ev) == 2, "eigenvalues", out)
    vs = _ans(t, "vectors")["vectors"]
    _need(all(any(v) and times(a, v) == [x * c for c in v] for x, v in zip(ev, vs)), "eigenvectors", out)
    _need(_ans(t, "diagonalisable")["diagonalisable"] == (leibniz([list(c) for c in zip(*vs)]) != 0), "decision", out)
    if t.form == "full25":
        r = _ans(t, "s_inv")
        S, Si = r["s"], [[Fraction(*x) for x in row] for row in r["s_inv"]]
        _need(prod(S, Si) == [[1, 0], [0, 1]], "inverse of S", out)
        _need(prod(prod(Si, a), S) == [[r["diag"][0], 0], [0, r["diag"][1]]], "diagonal form", out)
    return out


@check("eigen3")
def _eigen3(t: FinalTask) -> list[str]:
    out: list[str] = []
    a = t.facts["a"]
    g, o, d = _ans(t, "lambda1"), _ans(t, "others")["others"], _ans(t, "det")
    _need(any(g["v"]) and times(a, g["v"]) == [g["lambda1"] * x for x in g["v"]], "given eigenvector", out)
    _need(_chi_ok(a, _ans(t, "chi")["chi"]), "characteristic polynomial", out)
    _need(_spectrum(a) == dict.fromkeys([g["lambda1"], *o], 1), "eigenvalues", out)
    _need(leibniz(a) == d["det"] and d["invertible"] == (d["det"] != 0), "determinant", out)
    return out


@check("diagonal_critique")
def _diagonal_critique(t: FinalTask) -> list[str]:
    out: list[str] = []
    a = t.facts["a"]
    l1, l2 = t.facts["claimed"]
    _need(_spectrum(a) == {l1: 2, l2: 1} and _chi_ok(a, t.facts["chi"]), "claimed spectrum", out)
    s, r = _ans(t, "trace"), _ans(t, "double")
    _need(s["trace"] == sum(a[i][i] for i in range(3)) == 2 * l1 + l2 and s["det"] == leibniz(a), "trace/determinant", out)
    _need(r["double"] == l1 and any(r["vector"]) and times(a, r["vector"]) == [l1 * x for x in r["vector"]], "eigenvector", out)
    _need(r["diagonalisable"] == (3 - rank(shifted(a, l1)) == 2), "diagonalisability", out)
    return out


def validate(t: FinalTask) -> list[str]:
    if t.family not in CHECKS:
        return [f"no validator for {t.family}"]
    try:
        problems = CHECKS[t.family](t)
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as e:      # a malformed answer is a wrong answer
        problems = [f"answer cannot be checked ({type(e).__name__}: {e})"]
    return [f"{t.family}/{t.form}: {p}" for p in problems]


# registers the validators of ``extended``; at the end because that module uses the helpers above
from exampredict.generator.final import checks_extended  # noqa: E402,F401
