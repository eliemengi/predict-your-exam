"""Independent validation of generated sub-tasks.

Every validator re-derives the answer from ``params`` on a computational path that does NOT reuse
the generator code (brute force over finite domains, Python built-ins such as ``math.gcd`` and
``pow``, SymPy for polynomials, permutations and symbolic identities) and compares it with the
generator's ``solution``. A sub-task with any problem is rejected and regenerated."""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from typing import Any

Result = tuple[str, list[str], list[str]]      # (level, checks performed, problems)


def _brute_solutions(a: int, b: int, n: int) -> list[int]:
    return [x for x in range(n) if (a * x - b) % n == 0]


# --------------------------------------------------------------------------- family A
def v_div_basic(p: dict, s: dict) -> Result:
    a, b, n = p["a"], p["b"], p["n"]
    probs = []
    if not (a == s["q"] * b + s["r"] and 0 <= s["r"] < b):
        probs.append("division with remainder wrong")
    if s["divisors"] != [d for d in range(1, n + 1) if n % d == 0]:
        probs.append("divisor set wrong")
    return "exhaustive", ["a = q*b + r, 0 <= r < b", f"all d in 1..{n} tested"], probs


def v_gcd_bezout(p: dict, s: dict) -> Result:
    a, b = p["a"], p["b"]
    probs = []
    if s["gcd"] != math.gcd(a, b):
        probs.append("gcd wrong")
    if s["s"] * a + s["t"] * b != s["gcd"]:
        probs.append("Bezout identity fails")
    common = [d for d in range(1, b + 1) if a % d == 0 and b % d == 0]
    if max(common) != s["gcd"]:
        probs.append("not the greatest common divisor (brute force)")
    x, y = a, b
    for row in s["rows"]:
        if list(row[:2]) != [x, y] or row[0] != row[2] * row[1] + row[3] or not 0 <= row[3] < row[1]:
            probs.append(f"Euclid row {row} inconsistent")
            break
        x, y = row[1], row[3]
    if s["rows"] and (s["rows"][-1][3] != 0 or s["rows"][-1][1] != s["gcd"]):
        probs.append("Euclid chain does not end with the gcd")
    return "exact", ["math.gcd", "brute-force common divisors", "Bezout identity", "Euclid rows"], probs


def v_mod_inverse(p: dict, s: dict) -> Result:
    a, c, n = p["a"], p["c"], p["n"]
    probs = []
    inv = [x for x in range(n) if a * x % n == 1]
    if inv != [s["inverse"]]:
        probs.append(f"inverse wrong (brute force {inv})")
    if any(c * x % n == 1 for x in range(n)):
        probs.append("c is invertible")
    if s["c_gcd"] != max(d for d in range(1, n + 1) if c % d == 0 and n % d == 0):
        probs.append("gcd(c, n) wrong (brute force over divisors)")
    w = s["c_witness"]
    if not (w % n and c * w % n == 0):
        probs.append("zero-divisor witness wrong")
    return "exhaustive", [f"all x in Z_{n} tested"], probs


def v_lin_congruence(p: dict, s: dict) -> Result:
    probs = []
    if not len(s["solutions"]) == len(p["equations"]) == len(p["cases"]):
        probs.append("one solution set per congruence required")
    for (a, b, n), sol, case in zip(p["equations"], s["solutions"], p["cases"]):
        brute = _brute_solutions(a, b, n)
        if brute != sol:
            probs.append(f"{a}x={b} mod {n}: brute force {brute} vs {sol}")
        if {"unique": len(brute) == 1, "multiple": len(brute) > 1, "none": not brute}[case] is False:
            probs.append(f"case {case} not realised")
    return "exhaustive", ["all residues tested per congruence", "case realised"], probs


def v_mod_power(p: dict, s: dict) -> Result:
    ok = pow(p["a"], p["k"], p["p"]) == s["result"]
    return "exact", ["built-in modular exponentiation"], [] if ok else ["power wrong"]


def v_zero_divisors(p: dict, s: dict) -> Result:
    n = p["n"]
    units = [x for x in range(1, n) if any(x * y % n == 1 for y in range(n))]
    zd = [x for x in range(1, n) if any(x * y % n == 0 for y in range(1, n))]
    fields = [m for m in p["candidates"] if all(any(x * y % m == 1 for y in range(m)) for x in range(1, m))]
    probs = [msg for ok, msg in ((units == s["units"], "units wrong"), (zd == s["zero_divisors"], "zero divisors wrong"),
                                 (fields == s["fields"], "field list wrong")) if not ok]
    return "exhaustive", [f"all products in Z_{n}", "field test by inverses"], probs


# --------------------------------------------------------------------------- family B
def v_finite_function(p: dict, s: dict) -> Result:
    f = dict(zip(p["domain"], p["values"]))
    img = {f[x] for x in p["domain"]}
    inj = all(f[x] != f[y] for x, y in itertools.combinations(p["domain"], 2))
    surj = img == set(p["codomain"])
    probs = []
    if set(s["image"]) != img or s["preimage"] != sorted(x for x in p["domain"] if f[x] == p["b"]):
        probs.append("image/preimage wrong")
    if (s["injective"], s["surjective"]) != (inj, surj):
        probs.append("properties wrong")
    if "inverse" in s and any(f[s["inverse"][y]] != y for y in p["codomain"]):
        probs.append("inverse wrong")
    if inj and surj and "inverse" not in s:
        probs.append("inverse missing")
    return "exhaustive", ["all pairs of arguments", "all codomain elements"], probs


def v_composition_finite(p: dict, s: dict) -> Result:
    f = dict(zip(p["A"], p["f"]))
    g = dict(zip(p["B"], p["g"]))
    gf = [g[f[x]] for x in p["A"]]
    probs = []
    if gf != s["gf"]:
        probs.append("composition wrong")
    if (set(gf) == set(p["C"])) != s["surjective"]:
        probs.append("surjectivity wrong")
    if set(p["C"]) <= set(p["A"]) or s["fg_defined"]:
        probs.append("f o g definedness wrong")
    return "exhaustive", ["all arguments"], probs


def v_real_inverse(p: dict, s: dict) -> Result:
    import sympy as sp

    x, y = sp.symbols("x y", real=True)
    u, v = sp.symbols("u v", nonnegative=True)
    g = sp.sympify(s["inverse"], locals={"y": y})
    if p["type"] == "affine":
        f = sp.Rational(p["p"]) * x + p["q"]
        ok = sp.simplify(f.subs(x, g) - y) == 0 and sp.simplify(g.subs(y, f) - x) == 0
        return "symbolic", ["f(g(y)) = y and g(f(x)) = x (SymPy)"], [] if ok else ["inverse wrong"]
    c, d = p["c"], p["d"]
    f = (x - c) ** 2 + d
    # restrict to the domain x = c + u (u >= 0) and the codomain y = d + v (v >= 0)
    ok1 = sp.simplify(f.subs(x, g.subs(y, d + v)) - (d + v)) == 0
    ok2 = sp.simplify(g.subs(y, f.subs(x, c + u)) - (c + u)) == 0
    ok3 = sp.simplify(g.subs(y, d + v) - c) == sp.sqrt(v)          # g maps into [c, inf)
    return "symbolic", ["f(g(y)) = y on [d, inf)", "g(f(x)) = x on [c, inf)", "g(y) >= c (SymPy)"], \
        [] if (ok1 and ok2 and ok3) else ["inverse wrong on the restricted domain"]


def v_image_codomain(p: dict, s: dict) -> Result:
    import sympy as sp

    x = sp.symbols("x", real=True)
    c, d, b, e = p["c"], p["d"], p["b"], p["e"]
    f = x ** 2 + b * x + e
    probs = []
    if sp.expand((x - c) ** 2 + d - f) != 0:
        probs.append("completing the square wrong")
    crit = sp.solve(sp.diff(f, x), x)
    if crit != [c] or f.subs(x, c) != s["image_min"] or sp.diff(f, x, 2) <= 0:
        probs.append("minimum wrong")
    w1, w2 = s["witness"]
    if w1 == w2 or f.subs(x, w1) != f.subs(x, w2):
        probs.append("injectivity witness wrong")
    if sp.solveset(sp.Eq(f, s["not_hit"]), x, sp.S.Reals) != sp.S.EmptySet:
        probs.append("not_hit value is attained")
    if (s["D_min"], s["W_min"]) != (c, d):
        probs.append("restriction wrong")
    return "symbolic", ["SymPy expansion, critical point, solveset over R"], probs


# --------------------------------------------------------------------------- family C (SymPy combinatorics)
def _P(arr: list[int]):
    from sympy.combinatorics import Permutation

    return Permutation([a - 1 for a in arr])


def _from_cycles(cycles: list[list[int]], n: int):
    from sympy.combinatorics import Permutation

    return Permutation([[a - 1 for a in c] for c in cycles], size=n)


def _circ(s, t):
    """sigma o tau (apply tau first). SymPy's p*q applies p first, so sigma o tau = tau*sigma."""
    return t * s


def v_perm_cycles(p: dict, s: dict) -> Result:
    P = _P(p["sigma"])
    n = len(p["sigma"])
    probs = []
    if _from_cycles(s["cycles"], n) != P:
        probs.append("cycles wrong")
    if P.order() != s["order"] or P.signature() != s["sign"]:
        probs.append("order/sign wrong")
    return "exact", ["SymPy Permutation: cycles, order, signature"], probs


def v_perm_compose(p: dict, s: dict) -> Result:
    S, T_ = _P(p["sigma"]), _P(p["tau"])
    probs = []
    if _circ(S, T_) != _P(s["sigma_tau"]):
        probs.append("sigma o tau wrong")
    if _circ(T_, S) != _P(s["tau_sigma"]):
        probs.append("tau o sigma wrong")
    if ~S != _P(s["sigma_inv"]):
        probs.append("inverse wrong")
    # convention cross-check by direct evaluation
    if any(s["sigma_tau"][i - 1] != p["sigma"][p["tau"][i - 1] - 1] for i in range(1, len(p["sigma"]) + 1)):
        probs.append("convention violated")
    return "exact", ["SymPy Permutation products/inverse", "pointwise convention check"], probs


def v_perm_sign(p: dict, s: dict) -> Result:
    from sympy.combinatorics import Permutation

    n = len(p["sigma"])
    prod = Permutation(list(range(n)))
    for a, b in s["transpositions"]:            # sigma = t1 o t2 o ... (rightmost first)
        prod = _circ(prod, Permutation([[a - 1, b - 1]], size=n))
    probs = []
    if prod != _P(p["sigma"]):
        probs.append("transposition product does not give sigma")
    if _P(p["sigma"]).signature() != s["sign"] or (-1) ** len(s["transpositions"]) != s["sign"]:
        probs.append("sign wrong")
    return "exact", ["SymPy product of transpositions", "signature"], probs


# --------------------------------------------------------------------------- family D
def v_group_table(p: dict, s: dict) -> Result:
    E = p["elements"]
    op = {(a, b): c for a, b, c in p["table"]}
    probs = []
    if not all(op[(op[(a, b)], c)] == op[(a, op[(b, c)])] for a in E for b in E for c in E):
        probs.append("table not associative (the task states associativity may be assumed)")
    ids = [e for e in E if all(op[(e, x)] == x == op[(x, e)] for x in E)]
    ident = ids[0] if ids else None
    if ident != s["identity"]:
        probs.append("identity wrong")
    for x in E:
        inv = [y for y in E if ident is not None and op[(x, y)] == ident == op[(y, x)]]
        if (inv[0] if inv else None) != s["inverses"][x]:
            probs.append(f"inverse of {x} wrong")
    comm = all(op[(a, b)] == op[(b, a)] for a in E for b in E)
    group = ident is not None and all(s["inverses"][x] is not None for x in E)
    if comm != s["commutative"] or group != s["group"]:
        probs.append("commutativity/group wrong")
    return "exhaustive", [f"associativity on all {len(E) ** 3} triples", "identity", "inverses", "commutativity"], probs


def v_operation_on_z(p: dict, s: dict) -> Result:
    import sympy as sp

    a, b, c = sp.symbols("a b c", integer=True)
    if p["variant"] == "add_k":
        def op(u, v):
            return u + v + p["k"]
    else:
        def op(u, v):
            return u + v + u * v
    probs = []
    if sp.expand(op(op(a, b), c) - op(a, op(b, c))) != 0:
        probs.append("not associative")
    if (sp.expand(op(a, b) - op(b, a)) == 0) != s["commutative"]:
        probs.append("commutativity claim wrong")
    e = s["identity"]
    if sp.expand(op(a, e) - a) != 0 or sp.expand(op(e, a) - a) != 0:
        probs.append("identity wrong")
    if p["variant"] == "add_k":
        inv = sp.sympify(s["inverse"], locals={"a": a})
        if sp.expand(op(a, inv) - e) != 0 or not s["group"]:
            probs.append("inverse wrong")
    else:
        z = s["absorbing"]
        if sp.expand(op(z, b) - z) != 0 or z == e or s["group"]:
            probs.append("absorbing-element argument wrong")
    rng = range(-15, 16)
    if any(op(u, v) != op(v, u) for u in rng for v in rng) and s["commutative"]:
        probs.append("commutativity fails on integers")
    return "symbolic", ["SymPy identities for associativity/identity/inverse", "integer range -15..15"], probs


def v_units_group(p: dict, s: dict) -> Result:
    n = p["n"]
    units = [x for x in range(1, n) if math.gcd(x, n) == 1 and any(x * y % n == 1 for y in range(n))]
    orders = {}
    for x in units:
        powers = [pow(x, k, n) for k in range(1, len(units) + 1)]
        orders[str(x)] = powers.index(1) + 1
    cyc = any(o == len(units) for o in orders.values())
    probs = []
    if units != s["units"] or orders != s["orders"] or cyc != s["cyclic"]:
        probs.append("units/orders/cyclicity wrong")
    if cyc and len({pow(s["generator"], k, n) for k in range(len(units))}) != len(units):
        probs.append("generator does not generate")
    return "exhaustive", ["all powers of all units"], probs


def v_subgroup_check(p: dict, s: dict) -> Result:
    n = p["n"]

    def is_subgroup(H: list[int]) -> bool:
        Hs = set(H)
        return 0 in Hs and all((a + b) % n in Hs for a in Hs for b in Hs) and all((-a) % n in Hs for a in Hs)

    probs = []
    if is_subgroup(p["H1"]) != s["H1"] or is_subgroup(p["H2"]) != s["H2"]:
        probs.append("subgroup decision wrong")
    a, b = s["witness"]
    if not (a in p["H2"] and b in p["H2"] and (a + b) % n not in p["H2"]):
        probs.append("witness wrong")
    return "exhaustive", ["closure, identity, inverses on all pairs"], probs


# --------------------------------------------------------------------------- family E (SymPy over GF(p))
def _sp_poly(coeffs: list[int], p: int):
    import sympy as sp

    X = sp.symbols("X")
    return sp.Poly(sum(int(c) * X ** i for i, c in enumerate(coeffs)), X, modulus=p)


def _coeffs(poly, p: int) -> list[int]:
    c = [int(x) % p for x in reversed(poly.all_coeffs())]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    return c


def v_poly_add_mul(p: dict, s: dict) -> Result:
    m = p["p"]
    f, g = _sp_poly(p["f"], m), _sp_poly(p["g"], m)
    ok = _coeffs(f + g, m) == s["sum"] and _coeffs(f * g, m) == s["product"]
    return "exact", [f"SymPy Poly over GF({m})"], [] if ok else ["sum/product wrong"]


def v_poly_div(p: dict, s: dict) -> Result:
    m = p["p"]
    f, g = _sp_poly(p["f"], m), _sp_poly(p["g"], m)
    q, r = f.div(g)
    probs = []
    if _coeffs(q, m) != s["q"] or _coeffs(r, m) != s["r"]:
        probs.append("quotient/remainder differ from SymPy")
    if _coeffs(_sp_poly(s["q"], m) * g + _sp_poly(s["r"], m), m) != _coeffs(f, m):
        probs.append("f != q*g + r")
    if len(s["r"]) >= len(p["g"]) and s["r"] != [0]:
        probs.append("deg r >= deg g")
    return "exact", [f"SymPy division over GF({m})", "f = q*g + r", "deg r < deg g"], probs


def v_poly_roots(p: dict, s: dict) -> Result:
    m = p["p"]
    f = p["f"]
    roots = [x for x in range(m) if sum(c * x ** i for i, c in enumerate(f)) % m == 0]
    probs = []
    if roots != s["roots"]:
        probs.append(f"roots wrong (brute force {roots})")
    rest = s["rest"]
    if any(sum(c * x ** i for i, c in enumerate(rest)) % m == 0 for x in range(m)):
        probs.append("rest factor has a root")
    prod = _sp_poly([(-s["roots"][0]) % m, 1], m) * _sp_poly([(-s["roots"][1]) % m, 1], m) * _sp_poly(rest, m)
    if _coeffs(prod, m) != _coeffs(_sp_poly(f, m), m):
        probs.append("factorisation does not multiply back")
    return "exhaustive", [f"all x in Z_{m} evaluated", "SymPy product check"], probs


def v_poly_lc_unit(p: dict, s: dict) -> Result:
    n = p["n"]
    probs = []
    if math.gcd(p["g1"][-1], n) != 1 or math.gcd(p["g2"][-1], n) == 1 or s["divisible_by"] != "g1":
        probs.append("leading-coefficient classification wrong")
    a, b = p["a"], p["b"]
    prod = [0, b % n, (a * b) % n]
    while len(prod) > 1 and prod[-1] == 0:
        prod.pop()
    if prod != s["product"] or len(prod) - 1 != 1:
        probs.append("product/degree wrong")
    return "exact", ["gcd of leading coefficients", "product mod n"], probs


# --------------------------------------------------------------------------- family F
def v_vec_arith_zp(p: dict, s: dict) -> Result:
    import numpy as np

    m = p["p"]
    u, v = np.array(p["u"]), np.array(p["v"])
    probs = []
    if list((u + v) % m) != s["sum"] or list((p["lambda"] * u) % m) != s["scaled"]:
        probs.append("sum/scaled wrong")
    if list((u + np.array(s["neg"])) % m) != [0, 0, 0] or list((u + np.array(s["x"])) % m) != list(v % m):
        probs.append("opposite / solution wrong")
    return "exact", ["NumPy recomputation modulo p", "u + (-u) = 0", "u + x = v"], probs


def v_subspace_finite(p: dict, s: dict) -> Result:
    m = p["p"]
    vecs = [(a, b) for a in range(m) for b in range(m)]
    v, w = p["v"], p["w"]
    U1 = {x for x in vecs if any(((t * v[0]) % m, (t * v[1]) % m) == x for t in range(m))}
    U2 = {((a + w[0]) % m, (b + w[1]) % m) for a, b in U1}
    L2 = {x for x in vecs if any(((t * w[0]) % m, (t * w[1]) % m) == x for t in range(m))}
    U3 = U1 | L2

    def is_sub(U: set) -> bool:
        return (0, 0) in U and all(((a[0] + b[0]) % m, (a[1] + b[1]) % m) in U for a in U for b in U) and \
            all(((t * a[0]) % m, (t * a[1]) % m) in U for a in U for t in range(m))

    probs = []
    for name, U in (("U1", U1), ("U2", U2), ("U3", U3)):
        if {tuple(x) for x in s[name]} != U:
            probs.append(f"{name} elements wrong")
        if is_sub(U) != s["subspace"][name]:
            probs.append(f"{name} decision wrong")
    a, b = (tuple(x) for x in s["witness_U3"])
    if not (a in U3 and b in U3 and ((a[0] + b[0]) % m, (a[1] + b[1]) % m) not in U3):
        probs.append("U3 witness wrong")
    return "exhaustive", [f"all pairs and scalars in Z_{m}^2"], probs


def v_subspace_r3(p: dict, s: dict) -> Result:
    import sympy as sp

    x, y, z, lam = sp.symbols("x y z lam", real=True)
    x1, y1, z1, x2, y2, z2 = sp.symbols("x1 y1 z1 x2 y2 z2", real=True)
    probs = []
    if len(s["subspace"]) != len(p["cases"]):
        probs.append("one decision per set required")
    for case, claim in zip(p["cases"], s["subspace"]):
        if case["subspace"] != claim:
            probs.append(f"{case['name']}: claim mismatch")
        if claim:
            cond = sp.sympify(case["cond"], locals={"x": x, "y": y, "z": z})
            var = {"x": x, "y": y, "z": z}[case["solve_for"]]
            sols = sp.solve(cond, var)
            if len(sols) != 1:
                probs.append(f"{case['name']}: no unique parametrisation")
                continue
            par = {var: sols[0]}

            def pt(a, b, c):
                return {x: a, y: b, z: c}

            v1 = {k: e.subs(pt(x1, y1, z1)) for k, e in par.items()}
            v2 = {k: e.subs(pt(x2, y2, z2)) for k, e in par.items()}
            P1 = [v1.get(x, x1), v1.get(y, y1), v1.get(z, z1)]
            P2 = [v2.get(x, x2), v2.get(y, y2), v2.get(z, z2)]
            checks = [cond.subs(pt(0, 0, 0)),
                      cond.subs(pt(*(a + b for a, b in zip(P1, P2)))),
                      cond.subs(pt(*(lam * a for a in P1)))]
            if any(sp.simplify(c) != 0 for c in checks):
                probs.append(f"{case['name']}: closure fails symbolically")
        else:
            w = case["witness"]
            if w["type"] == "zero_missing":
                if sp.sympify(case["cond"], locals={"x": x, "y": y, "z": z}).subs({x: 0, y: 0, z: 0}) == 0:
                    probs.append("zero vector satisfies the affine condition")
            elif w["type"] == "sum":
                c = case["cond"]

                def inside(vv):
                    return sp.sympify(c, locals={"x": x, "y": y, "z": z}).subs(dict(zip((x, y, z), vv))) == 0
                if not (inside(w["u"]) and inside(w["v"]) and not inside([a + b for a, b in zip(w["u"], w["v"])])):
                    probs.append("sum witness wrong")
            else:
                def inside_ineq(vv):
                    return vv[0] >= 0
                if not (inside_ineq(w["u"]) and not inside_ineq([w["lambda"] * a for a in w["u"]])):
                    probs.append("scalar witness wrong")
    return "symbolic", ["SymPy parametrisation + closure identities", "exact counterexamples"], probs


def v_vs_field(p: dict, s: dict) -> Result:
    n, q = p["n"], p["p"]
    probs = []
    if all(any(x * y % n == 1 for y in range(n)) for x in range(1, n)):
        probs.append("Z_n is a field")
    lam, v = s["lambda"], s["v"]
    if len(v) != 2 or not all(0 <= c < n for c in v) or not 0 < lam < n:
        probs.append("lambda / v not in Z_n and Z_n^2")
    if lam % n == 0 or all(c % n == 0 for c in v) or any(lam * c % n for c in v):
        probs.append("lambda * v = 0 witness wrong")
    exists = any(all(l2 * c % q == 0 for c in vv) for l2 in range(1, q)
                 for vv in itertools.product(range(q), repeat=2) if any(vv))
    if exists != s["possible_in_p"]:
        probs.append("Z_p claim wrong")
    return "exhaustive", [f"all lambda, v in Z_{q} x Z_{q}^2", f"field test of Z_{n}"], probs


# --------------------------------------------------------------------------- family G
def _eval(quants: list, pred: str, n: int, c: int, negate: bool) -> bool:
    """Independent evaluator: enumerate all assignments with itertools.product, then fold quantifiers."""
    def P(x: int, y: int) -> bool:
        val = {"sum_c": (x + y - c) % n == 0, "prod_one": x * y % n == 1, "prod_zero": x * y % n == 0,
               "self_zero": x * x % n == 0, "square": (y * y - x) % n == 0}[pred]
        return not val if negate else val

    def fold(i: int, env: dict) -> bool:
        if i == len(quants):
            return P(env.get("x", 0), env.get("y", 0))
        q, var, restr = quants[i]
        dom = [v for v in range(n) if not (restr == "nz" and v == 0)]
        res = [fold(i + 1, {**env, var: v}) for v in dom]
        return all(res) if q == "forall" else any(res)

    return fold(0, {})


def v_pred_logic(p: dict, s: dict) -> Result:
    n, c = p["n"], p["c"]
    val = _eval(p["quantifiers"], p["pred"], n, c, False)
    neg = _eval(s["negation"], p["pred"], n, c, True)
    probs = []
    if val != s["value"]:
        probs.append("truth value wrong")
    if neg == val:
        probs.append("negation does not have the opposite truth value")
    flipped = [["exists" if q == "forall" else "forall", v, r] for q, v, r in p["quantifiers"]]
    if [list(q) for q in s["negation"]] != flipped:
        probs.append("quantifiers not swapped")
    return "exhaustive", [f"all assignments over Z_{n}", "negation evaluated separately"], probs


def v_set_ops(p: dict, s: dict) -> Result:
    U, A, B, C = (set(p[k]) for k in ("U", "A", "B", "C"))
    exp = {"A_cap_B": A & B, "A_cup_C": A | C, "A_minus_B": A - B, "complement_B": U - B, "AuB_cap_C": (A | B) & C}
    probs = [k for k, v in exp.items() if set(s[k]) != v]
    if s["AxB"] != len(list(itertools.product(A, B))):
        probs.append("|A x B| wrong")
    AC = sorted(A & C)
    if s["P_AcapC"] != sum(1 for r in range(len(AC) + 1) for _ in itertools.combinations(AC, r)):
        probs.append("|P(A n C)| wrong")
    return "exhaustive", ["Python set algebra", "enumerated product and power set"], probs


VALIDATORS: dict[str, Callable[[dict, dict], Result]] = {
    "div_basic": v_div_basic, "gcd_bezout": v_gcd_bezout, "mod_inverse": v_mod_inverse,
    "lin_congruence": v_lin_congruence, "mod_power": v_mod_power, "zero_divisors": v_zero_divisors,
    "finite_function": v_finite_function, "composition_finite": v_composition_finite,
    "real_inverse": v_real_inverse, "image_codomain": v_image_codomain,
    "perm_cycles": v_perm_cycles, "perm_compose": v_perm_compose, "perm_sign": v_perm_sign,
    "group_table": v_group_table, "operation_on_z": v_operation_on_z, "units_group": v_units_group,
    "subgroup_check": v_subgroup_check,
    "poly_add_mul": v_poly_add_mul, "poly_div": v_poly_div, "poly_roots": v_poly_roots, "poly_lc_unit": v_poly_lc_unit,
    "vec_arith_zp": v_vec_arith_zp, "subspace_finite": v_subspace_finite, "subspace_r3": v_subspace_r3,
    "vs_field": v_vs_field,
    "pred_logic": v_pred_logic, "set_ops": v_set_ops,
}


def validate(kind: str, params: dict[str, Any], solution: dict[str, Any]) -> dict[str, Any]:
    level, checks, probs = VALIDATORS[kind](params, solution)
    return {"level": level, "checks": checks, "problems": probs, "ok": not probs}
