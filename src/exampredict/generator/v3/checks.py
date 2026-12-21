"""Independent validators of generator v3 (Phase 7.5 §21). Separate code path: brute force, recomposition and
convolution instead of the generation algorithms in ``mathx``/``compact``/``statements``. Every function returns
a list of problems (empty = passed). No language model is involved."""
from __future__ import annotations

import itertools
import re
import math
from typing import Any

from exampredict.generator.v3 import proofs
from exampredict.generator.v3.model import MainTask

# ============================================================================================ helpers
def _conv(a: list[int], b: list[int], mod: int) -> dict[int, int]:
    """Product of descending coefficient lists as {exponent: coefficient}."""
    da, db = len(a) - 1, len(b) - 1
    out: dict[int, int] = {}
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            e = (da - i) + (db - j)
            out[e] = (out.get(e, 0) + x * y) % mod
    return out


def _as_dict(c: list[int], mod: int) -> dict[int, int]:
    d = len(c) - 1
    return {d - i: x % mod for i, x in enumerate(c)}


def _deg(c: list[int]) -> int:
    nz = [i for i, x in enumerate(c) if x]
    return len(c) - 1 - nz[0] if nz else -1


def _is_prime(n: int) -> bool:
    return n >= 2 and all(n % d for d in range(2, int(n ** 0.5) + 1))


def _compose_cycles(cycles: list[list[int]], elems: list[int]) -> dict[int, int]:
    """Product of disjoint cycles as a map (each cycle maps x -> next)."""
    img = {x: x for x in elems}
    for c in cycles:
        for i, x in enumerate(c):
            img[x] = c[(i + 1) % len(c)]
    return img


def _canonical(cycles: list[list[int]], elems: list[int]) -> bool:
    flat = [x for c in cycles for x in c]
    return (sorted(flat) == sorted(elems) and all(c[0] == min(c) for c in cycles)
            and [c[0] for c in cycles] == sorted(c[0] for c in cycles))


def _contains(text: str, *needles: str) -> list[str]:
    return [f"answer text lacks {n!r}" for n in needles if n not in text]


# ============================================================================================ page-2 grammars
def _poly(t: MainTask) -> list[str]:
    d, out = t.data, []
    p, pc, m, q, r = d["p"], d["pc"], d["m"], d["q"], d["r"]
    if not _is_prime(p):
        out.append("modulus not prime")
    if m[0] % p == 0 or not any((m[0] * x) % p == 1 for x in range(p)):
        out.append("leading coefficient of m not invertible")
    lhs = _conv(m, q, p)
    for e, c in _as_dict(r, p).items():
        lhs[e] = (lhs.get(e, 0) + c) % p
    rhs = _as_dict(pc, p)
    if any(lhs.get(e, 0) != rhs.get(e, 0) for e in set(lhs) | set(rhs)):
        out.append("division identity p = m*q + r fails")
    if _deg(r) >= _deg(m):
        out.append("deg r >= deg m")
    for a, inv in d["inverses"].items():
        if (int(a) * inv) % p != 1:
            out.append(f"inverse of {a} wrong")
    roots = [x for x in range(p) if sum(c * pow(x, len(m) - 1 - i, p) for i, c in enumerate(m)) % p == 0]
    if roots != d["roots"]:
        out.append("roots of m wrong")
    work = list(pc[:len(m)])
    for st, f in zip(d["steps"], q):
        if [(f * c) % p for c in m] != st["sub"]:
            out.append(f"scheme step {st['pos']}: subtracted tuple wrong")
        if (work[0] - st["sub"][0]) % p:
            out.append(f"scheme step {st['pos']}: leading term not eliminated")
        nxt = [(w - s) % p for w, s in zip(work, st["sub"])][1:]
        if st["pos"] + len(m) < len(pc):
            nxt.append(pc[st["pos"] + len(m)] % p)
        if nxt != st["rest"]:
            out.append(f"scheme step {st['pos']}: next tuple wrong")
        work = nxt
    texts = {i.data["part"]: i.answer for i in t.items}
    if "division" in texts:
        out += _contains(texts["division"], "(" + ", ".join(map(str, q)) + ")", "(" + ", ".join(map(str, r)) + ")")
    if "remainder_critique" in texts or "critique" in d:
        out += _remainder_critique(d)
    return out


def _poly_add(*terms: dict[int, int], mod: int) -> dict[int, int]:
    out: dict[int, int] = {}
    for tm in terms:
        for e, c in tm.items():
            out[e] = (out.get(e, 0) + c) % mod
    return {e: c for e, c in out.items() if c}


def _remainder_critique(d: dict[str, Any]) -> list[str]:
    """v3.1 error finding: the claimed identity m*(q - c) + (r + c*m) = p must hold (computed with dictionaries,
    not with the generator's tuple code), r~ must equal r + c*m, and r~ must violate the remainder condition
    deg r~ < deg m (otherwise the 'error' would not be one)."""
    cr = d.get("critique")
    if not cr:
        return ["error-finding part without its data"]
    p, c = d["p"], cr["c"]
    out = []
    if c % p == 0:
        out.append("error-finding constant c is 0 in Z_p (no modification)")
    m, q, r = _as_dict(d["m"], p), _as_dict(d["q"], p), _as_dict(d["r"], p)
    r_t = _poly_add(r, {e: c * v for e, v in m.items()}, mod=p)
    if r_t != _poly_add(_as_dict(cr["r_tilde"], p), mod=p):
        out.append("r~ = r + c*m wrong")
    q_t = _poly_add(q, {0: -c}, mod=p)
    lhs = _poly_add({e: v for e, v in _conv([m.get(i, 0) for i in range(max(m), -1, -1)],
                                            [q_t.get(i, 0) for i in range(max(q_t, default=0), -1, -1)], p).items()},
                    r_t, mod=p)
    if lhs != _poly_add(_as_dict(d["pc"], p), mod=p):
        out.append("identity m*q~ + r~ = p fails")
    if max(r_t, default=-1) < _deg(d["m"]):
        out.append("r~ satisfies deg r~ < deg m: the stated error is no error")
    return out


def _finite_map(t: MainTask) -> list[str]:
    d, out = t.data, []
    n, img = d["n"], d["images"]
    M = list(range(1, n + 1))
    if (len(set(img)) == n) != d["injective"] or (set(img) == set(M)) != d["surjective"]:
        out.append("injective/surjective classification wrong")
    x1, x2 = d["collision"]
    if img[x1 - 1] != img[x2 - 1] or x1 == x2 or d["missed"] in img:
        out.append("collision / missed value wrong")
    valid = []
    for x in M:
        for y in M:
            f2 = img[:]
            f2[x - 1] = y
            if f2 != img and len(set(f2)) == n:
                valid.append((x, y))
    claimed = sorted((md["changed"], md["images"][md["changed"] - 1]) for md in d["modifications"])
    if sorted(valid) != claimed:
        out.append("set of admissible modifications wrong")
    for md in d["modifications"]:
        if _compose_cycles(md["cycles"], M) != {x: md["images"][x - 1] for x in M} or not _canonical(md["cycles"], M):
            out.append("cycle decomposition of a modification wrong")
        inv = _compose_cycles(md["inverse_cycles"], M)
        if any(inv[md["images"][x - 1]] != x for x in M) or not _canonical(md["inverse_cycles"], M):
            out.append("inverse cycles wrong")
    return out


def _mod_formula(t: MainTask) -> list[str]:
    d, out = t.data, []
    n, (a, b), (c, e) = d["n"], d["f"], d["g"]
    M = list(range(n))
    f = [(a * x + b) % n for x in M]
    g = [(c * x + e) % n for x in M]
    if f != d["f_values"] or g != d["g_values"]:
        out.append("value table wrong")
    if (len(set(f)) == n) != d["f_injective"] or (set(f) == set(M)) != d["f_surjective"]:
        out.append("properties of f wrong")
    if (len(set(g)) == n) != d["g_bijective"]:
        out.append("properties of g wrong")
    cyc = d["g_cycles"]
    if _compose_cycles(cyc, M) != dict(zip(M, g)) or not _canonical(cyc, M):
        out.append("cycles of g wrong")
    u, v = d["g_inverse"]
    if any((u * g[x] + v) % n != x for x in M) or not (0 <= u < n and 0 <= v < n):
        out.append("inverse function wrong")
    k, cur = 1, g[:]
    while cur != M and k <= math.factorial(min(n, 10)):
        cur = [g[y] for y in cur]
        k += 1
    if k != d["order"]:
        out.append("order of g wrong")
    return out


def _structure(t: MainTask) -> list[str]:
    d, out = t.data, []
    fam, n, s, G = d["family"], d["n"], d["s"], d["G"]
    table = {"add_shift": lambda x, y: (x + y + s) % n, "add_mult": lambda x, y: (x + y + x * y) % n,
             "difference": lambda x, y: (x - y) % n, "scaled_mult": lambda x, y: (s * x * y) % n}
    if fam not in table:
        return [f"unknown family {fam}"]
    op = {(x, y): table[fam](x, y) for x in G for y in G}
    closed = all(v in G for v in op.values())
    assoc = all(op[op[x, y], z] == op[x, op[y, z]] for x in G for y in G for z in G) if closed else False
    neutral = [e for e in G if all(op[e, x] == x == op[x, e] for x in G)]
    comm = all(op[x, y] == op[y, x] for x in G for y in G)
    if not closed:
        out.append("operation not closed")
    if assoc != d["associative"] or comm != d["commutative"]:
        out.append("associativity/commutativity wrong")
    if (neutral[0] if neutral else None) != d["neutral"]:
        out.append("neutral element wrong")
    inv = {x: next((y for y in G if neutral and op[x, y] == neutral[0] == op[y, x]), None) for x in G} if neutral else {}
    if {str(x): y for x, y in inv.items()} != d["inverses"]:
        out.append("inverse elements wrong")
    group = closed and assoc and bool(neutral) and all(v is not None for v in inv.values())
    expected = ("abelsche Gruppe" if group and comm else "Gruppe" if group else
                "kommutatives Monoid, aber keine Gruppe" if closed and assoc and neutral and comm else
                "Monoid, aber keine Gruppe" if closed and assoc and neutral else
                "Halbgruppe" if closed and assoc else "Magma (weder Halbgruppe noch Monoid oder Gruppe)")
    if expected != d["classification"]:
        out.append(f"classification wrong (expected {expected})")
    sols = [x for x in G if op[d["k"], x] == d["l"]]
    if sols != [d["solution"]]:
        out.append("equation solution wrong")
    if (neutral and d["k"] == neutral[0]) or d["k"] == d["l"]:
        out.append("equation is degenerate (left operand is the neutral element or equals the right-hand side)")
    return out


def _euclid(t: MainTask) -> list[str]:
    d, out = t.data, []
    m, a = d["m"], d["a"]
    prev = (m, a)
    for i, rw in enumerate(d["rows"]):
        if (rw["M"], rw["m"]) != prev or rw["M"] != rw["q"] * rw["m"] + rw["r"] or not 0 <= rw["r"] < rw["m"]:
            out.append(f"Euclid row {i + 1} wrong")
        if rw["alpha"] is not None and rw["alpha"] * m + rw["beta"] * a != rw["r"]:
            out.append(f"alpha/beta in row {i + 1} wrong")
        prev = (rw["m"], rw["r"])
    if d["rows"][-1]["r"] != 0:
        out.append("Euclid chain does not end with remainder 0")
    if d["gcd"] != math.gcd(m, a) or d["alpha"] * m + d["beta"] * a != d["gcd"]:
        out.append("ggT / Bezout coefficients wrong")
    if (a * d["inverse"]) % m != 1 or not 0 <= d["inverse"] < m:
        out.append("inverse wrong")
    if [x for x in range(m) if (a * x - d["c"]) % m == 0] != [d["x"]]:
        out.append("congruence solution wrong")
    if [x for x in range(m) if (d["k"] * x - d["d"]) % m == 0] != d["solutions"] or math.gcd(d["k"], m) != d["t"]:
        out.append("solution set of the second congruence wrong")
    if "parameter_values" in d or any(i.data.get("part") == "parameter" for i in t.items):
        counts = {s: sum((d["k"] * x - s) % m == 0 for x in range(m)) for s in range(m)}   # exhaustive over all s
        if [s for s in range(m) if counts[s]] != d.get("parameter_values"):
            out.append("solvable parameter values wrong")
        if {counts[s] for s in range(m) if counts[s]} != {d.get("parameter_count")}:
            out.append("number of solutions per solvable parameter value wrong")
        if d["d"] == 0 or not counts.get(d["d"]):
            out.append("parameter example value is 0 or not solvable")
    return out


def _vectors(t: MainTask) -> list[str]:
    d, out = t.data, []
    p, dim, u, v = d["p"], d["dim"], d["u"], d["v"]
    if [(d["lam"] * x + d["mu"] * y) % p for x, y in zip(u, v)] != d["w"]:
        out.append("vector arithmetic wrong")
    if any((x + y) % p for x, y in zip(u, d["neg"])) or any(not 0 <= y < p for y in d["neg"]):
        out.append("opposite vector wrong")
    mult = {tuple((s * x) % p for x in u) for s in range(p)}
    if {tuple(x) for x in d["U"]} != mult or len(d["U"]) != p:
        out.append("set of multiples wrong")
    form, cst = d["form"], d["cst"]
    mem = {"affine": lambda x: (x[0] + x[1]) % p == cst, "product": lambda x: (x[0] * x[1]) % p == 0,
           "homogeneous": lambda x: (x[0] + x[1]) % p == 0}[form]
    W = [x for x in itertools.product(range(p), repeat=dim) if mem(x)]
    Ws = set(W)
    sub = bool(W) and tuple([0] * dim) in Ws and all(
        tuple((a + b) % p for a, b in zip(x, y)) in Ws for x in W for y in W) and all(
        tuple((s * a) % p for a in x) in Ws for x in W for s in range(p))
    if sub != d["W_is_subspace"]:
        out.append("subspace decision wrong")
    return out


GRAMMAR_CHECKS = {"poly_division_zp": _poly, "function_finite_map": _finite_map,
                  "function_mod_formula": _mod_formula, "structure_operation": _structure,
                  "euclid_congruence": _euclid, "vector_space_intro": _vectors}


# ============================================================================================ answer texts
def answer_text_problems(t: MainTask) -> list[str]:
    """Presentation correctness (Phase 7.5 §20): the solution text states the results that the structured checks
    above verified (a correct data record with a wrong sentence would otherwise pass). Values are formatted with
    the shared formatting helpers; the values themselves come from the verified data."""
    from exampredict.generator.v3 import fmt3

    d, out = t.data, []
    ans = {i.data.get("part"): i.answer for i in t.items}

    def need(part: str, *needles: str) -> None:
        if part in ans:
            out.extend(f"({part}) {p}" for p in _contains(ans[part], *needles))

    if t.grammar == "poly_division_zp":
        need("written_out", f"q(X) = {fmt3.poly_x(d['q'])}", f"r(X) = {fmt3.poly_x(d['r'])}")
        need("check", fmt3.tup(d["pc"]))
        if "roots" in ans and (("keine Nullstelle" in ans["roots"]) != (not d["roots"])):
            out.append("(roots) statement about the existence of roots contradicts the data")
        if "remainder_critique" in ans:
            cr = d.get("critique") or {}
            dm = _deg(d["m"])
            need("remainder_critique", "Die Gleichung stimmt", "Die Folgerung ist falsch",
                 f"\\deg(\\tilde r) = {dm} = \\deg(m)", f"Leitkoeffizient von ${cr.get('c')} \\cdot m(X)$ ist "
                 f"${cr.get('c')} \\cdot {d['m'][0]} = ")
            lead = (int(cr.get("c") or 0) * d["m"][0]) % d["p"]
            if not re.search(rf"= {lead}\$ in ", ans["remainder_critique"]):
                out.append("(remainder_critique) leading coefficient of c*m not stated correctly")
    elif t.grammar == "function_finite_map":
        x1, x2 = d["collision"]
        need("properties", f"f({x1}) = f({x2})", f"${d['missed']} \\in M$")
    elif t.grammar == "function_mod_formula":
        u, v = d["g_inverse"]
        need("inverse_fn", f"({u} \\cdot x + {v}) \\bmod {d['n']}")
        need("cycles", fmt3.cycles_tex(d["g_cycles"]))
        need("order", f"= {d['order']}$")
        if "properties" in ans and ("$f$ ist nicht injektiv" in ans["properties"]) == d["f_injective"]:
            out.append("(properties) injectivity statement about f contradicts the data")
    elif t.grammar == "structure_operation":
        if "hierarchy" in ans and not re.search(r"Ergebnis: \$\(G, \\ast\)\$ ist eine? " + re.escape(d["classification"])
                                                + r"\.$", ans["hierarchy"]):
            out.append(f"(hierarchy) result sentence does not state '{d['classification']}'")
        need("equation", f"= {d['solution']}$", f"{d['k']} \\ast {d['solution']} = {d['l']}$")
        if "commutative" in ans and ans["commutative"].startswith("Nicht") == d["commutative"]:
            out.append("(commutative) decision contradicts the data")
        need("inverses", *[f"{x}' = {y}" for x, y in d["inverses"].items() if y is not None])
    elif t.grammar == "euclid_congruence":
        need("euclid", f"= {d['gcd']} =")
        need("inverse", f"[{d['a']}]^{{-1}} = [{d['inverse']}]")
        need("congruence", f"= [{d['x']}]$")
        need("several", *([f"[{s}]" for s in d["solutions"]] or ["keine Lösung"]))
        need("parameter", f"\\mathrm{{ggT}}({d['k']}, {d['m']}) = {d['t']}$", f"genau ${d['t']}$ Lösungen in",
             f"\\dots, {d['m'] - d['t']}\\}}$", f"Für $s = {d['d']}$", *[f"[{s}]" for s in d["solutions"]])
    elif t.grammar == "vector_space_intro":
        need("arithmetic", f"= {fmt3.vec(d['w'])}$")
        need("opposite", f"-\\vec u = {fmt3.vec(d['neg'])}")
        need("multiples", *[fmt3.vec(x) for x in d["U"]])
        if "subset" in ans and ans["subset"].startswith("Ja") != d["W_is_subspace"]:
            out.append("(subset) subspace decision in the text contradicts the data")
    return out


# ============================================================================================ true/false
def _funcs(A: int, B: int) -> list[tuple[int, ...]]:
    return list(itertools.product(range(B), repeat=A))


def statement_truth(family: str, d: dict[str, Any]) -> bool:
    if family == "func_affine_bijective":
        return len({(d["a"] * x + d["b"]) % d["n"] for x in range(d["n"])}) == d["n"]
    if family in ("func_comp_surjective", "func_comp_injective"):
        surj = lambda h, k: set(h) == set(range(k))  # noqa: E731
        inj = lambda h: len(set(h)) == len(h)  # noqa: E731
        for A, B, C in itertools.product(range(1, 4), repeat=3):
            for f in _funcs(A, B):
                for g in _funcs(B, C):
                    gf = tuple(g[x] for x in f)
                    if family == "func_comp_surjective" and surj(gf, C):
                        if not (surj(g, C) if d["conclusion"] == "g" else surj(f, B)):
                            return False
                    if family == "func_comp_injective" and inj(gf):
                        if not (inj(f) if d["conclusion"] == "f" else inj(g)):
                            return False
        return True
    if family == "perm_power_id":
        img, cur = d["images"], list(range(1, d["n"] + 1))
        for _ in range(d["k"]):
            cur = [img[x - 1] for x in cur]
        return cur == list(range(1, d["n"] + 1))
    if family == "perm_self_inverse":
        img = d["images"]
        return all(img[img[x] - 1] == x + 1 for x in range(d["n"]))
    if family == "perm_commute":
        s, t = d["sigma"], d["tau"]
        return all(s[t[x] - 1] == t[s[x] - 1] for x in range(d["n"]))
    if family == "poly_root_exists":
        p, c = d["p"], d["coeffs"]
        return any(sum(a * pow(x, len(c) - 1 - i, p) for i, a in enumerate(c)) % p == 0 for x in range(p))
    if family == "poly_degree_product":
        m = d["m"]
        polys = [c for c in itertools.product(range(m), repeat=2) if c[0]]       # degree exactly 1
        return all(_deg([v for _, v in sorted(_conv(list(a), list(b), m).items(), reverse=True)]) == 2
                   for a in polys for b in polys)
    if family == "poly_divisible_by_linear":
        n, a, b = d["n"], d["a"], d["b"]
        for p1, p0 in itertools.product(range(n), repeat=2):         # all p of degree <= 1
            if not any((a * c) % n == p1 and (b * c + r) % n == p0 for c in range(n) for r in range(n)):
                return False
        return True
    if family == "div_bezout_exists":
        a, b, c = d["a"], d["b"], d["c"]
        return any((c - al * a) % b == 0 for al in range(b))
    if family == "div_product_prime":
        n = d["n"]
        return all((x * y) % n != 0 or x % n == 0 or y % n == 0 for x in range(2 * n) for y in range(2 * n))
    if family == "div_sum_rule":
        k = d["d"]
        rng = range(-2 * k, 2 * k + 1)
        if d["form"] == "and_x":
            return all(y % k == 0 for x in rng for y in rng if (x + y) % k == 0 and x % k == 0)
        return all(x % k == 0 and y % k == 0 for x in rng for y in rng if (x + y) % k == 0)
    if family == "mod_invertible":
        return any((d["a"] * x) % d["m"] == 1 for x in range(d["m"]))
    if family == "mod_solution_count":
        return sum((d["a"] * x - d["b"]) % d["m"] == 0 for x in range(d["m"])) == d["claim"]
    if family == "mod_power":
        v = 1
        for _ in range(d["k"]):
            v = (v * d["a"]) % d["p"]
        return v == d["claim"]
    if family == "alg_units_group":
        m = d["m"]
        G = range(1, m)
        return all((x * y) % m in G for x in G for y in G) and all(any((x * y) % m == 1 for y in G) for x in G)
    if family == "alg_functions_monoid":
        k = d["k"]
        F = [f for f in _funcs(k, k) if d["kind"] == "all" or len(set(f)) == k]
        ident = tuple(range(k))
        comp = lambda f, g: tuple(f[g[x]] for x in range(k))  # noqa: E731
        return (all(comp(f, g) in F for f in F for g in F) and ident in F
                and all(any(comp(f, g) == ident == comp(g, f) for g in F) for f in F))
    if family == "alg_neutral_unique":
        ops = [dict(zip(itertools.product(range(2), repeat=2), vals)) for vals in itertools.product(range(2), repeat=4)]
        semis = [o for o in ops if all(o[o[x, y], z] == o[x, o[y, z]] for x, y, z in itertools.product(range(2), repeat=3))]
        neutrals = [[e for e in range(2) if all(o[e, x] == x == o[x, e] for x in range(2))] for o in semis]
        if d["form"] == "monoid_unique":
            return all(len(ns) <= 1 for ns in neutrals)
        return all(ns for ns in neutrals)
    if family == "logic_negation":
        M = range(2)
        for vals in itertools.product([False, True], repeat=4):
            P = dict(zip(itertools.product(M, repeat=2), vals))
            if d["form"] == "AE":
                neg = not all(any(P[x, y] for y in M) for x in M)
                cand = ({True: any(all(not P[x, y] for y in M) for x in M),
                         False: all(any(not P[x, y] for y in M) for x in M)})[d["candidate"]]
            else:
                neg = not any(all(P[x, y] for y in M) for x in M)
                cand = ({True: all(any(not P[x, y] for y in M) for x in M),
                         False: any(any(not P[x, y] for y in M) for x in M)})[d["candidate"]]
            if neg != cand:
                return False
        return True
    if family == "logic_tautology":
        imp = lambda a, b: (not a) or b  # noqa: E731
        F = {"contraposition": lambda A, B: imp(A, B) == imp(not B, not A),
             "implication_or": lambda A, B: imp(A, B) == ((not A) or B),
             "de_morgan_or": lambda A, B: (not (A or B)) == ((not A) and (not B)),
             "converse": lambda A, B: imp(A, B) == imp(B, A),
             "wrong_de_morgan": lambda A, B: (not (A and B)) == ((not A) and (not B)),
             "inverse": lambda A, B: imp(A, B) == imp(not A, not B)}[d["formula"]]
        return all(F(A, B) for A in (False, True) for B in (False, True))
    if family == "sets_element_subset":
        a, b = d["a"], d["b"]
        M = {a, frozenset({a}), frozenset({a, b})}
        rel = [lambda: {a} <= M, lambda: frozenset({a, b}) in M, lambda: {frozenset({a})} <= M,
               lambda: {a, b} <= M, lambda: b in M, lambda: frozenset({b}) in M][d["relation"]]
        return bool(rel())
    if family == "sets_identity":
        U = [frozenset(s) for r in range(4) for s in itertools.combinations([1, 2, 3], r)]
        f = {"diff_union": lambda A, B, C: A - (B | C) == (A - B) & (A - C),
             "distributive": lambda A, B, C: A & (B | C) == (A & B) | (A & C),
             "diff_inter_wrong": lambda A, B, C: A - (B & C) == (A - B) & (A - C),
             "assoc_wrong": lambda A, B, C: (A | B) - C == A | (B - C)}[d["identity"]]
        return all(f(A, B, C) for A in U for B in U for C in U)
    if family == "la_affine_line":
        p = d["p"]
        U = [x for x in itertools.product(range(p), repeat=2) if (d["a"] * x[0] + d["b"] * x[1]) % p == d["c"]]
        S = set(U)
        return (0, 0) in S and all(((x[0] + y[0]) % p, (x[1] + y[1]) % p) in S for x in U for y in U)
    if family == "la_scalar_zero":
        for p in (2, 3, 5):
            for v in itertools.product(range(p), repeat=2):
                for lam in range(p):
                    if d["form"] == "zero_times" and any((0 * x) % p for x in v):
                        return False
                    if d["form"] == "lambda_zero" and all((lam * x) % p == 0 for x in v) and lam != 0:
                        return False
        return True
    if family == "la_multiples_count":
        p, v = d["p"], d["v"]
        return len({tuple((t * x) % p for x in v) for t in range(p)}) == d["claim"]
    if family == "la_union":
        p = d["p"]
        V = list(itertools.product(range(p), repeat=2))
        lines = {frozenset(((t * v[0]) % p, (t * v[1]) % p) for t in range(p)) for v in V if v != (0, 0)}
        subs = lines | {frozenset({(0, 0)}), frozenset(V)}
        closed = lambda S: all(((x[0] + y[0]) % p, (x[1] + y[1]) % p) in S for x in S for y in S)  # noqa: E731
        return all(closed(A & B) if d["op"] == "cap" else closed(A | B) for A in subs for B in subs)
    raise KeyError(f"no truth check for statement family {family!r}")


def _perm_pow_order(img: list[int]) -> int:
    n, cur, k = len(img), list(range(1, len(img) + 1)), 0
    while True:
        cur = [img[x - 1] for x in cur]
        k += 1
        if cur == list(range(1, n + 1)):
            return k


def justification_problems(family: str, d: dict[str, Any], just: str, truth: bool) -> list[str]:
    """The numbers a justification relies on (counterexample, computed value, inverse, count) are recomputed
    independently and must appear in the text; a refuting counterexample must really refute. Families whose
    justification is a fixed argument pattern (no instance-specific numbers) return [] here: their reasoning is
    template-level (Phase 7.5 §21.2) and is reported as such, never as verified."""
    out: list[str] = []
    if just.startswith("Wahr") != truth:
        return ["justification label contradicts the truth value"]
    if family == "mod_power":
        a, k, p = d["a"], d["k"], d["p"]
        r = 1
        for _ in range(k):
            r = (r * a) % p
        e = k - (p - 1) * (k // (p - 1))
        if f"$[{a}]^{{{k}}} = [{a}]^{{{e}}} = [{r}]$" not in just:
            out.append(f"reduction chain to the computed power [{r}] missing in the justification")
        if f"${k} = {k // (p - 1)} \\cdot {p - 1} + {e}$" not in just:
            out.append("exponent reduction in the justification wrong")
    elif family == "mod_solution_count":
        n = sum((d["a"] * x - d["b"]) % d["m"] == 0 for x in range(d["m"]))
        if f"genau ${n}$ Lösungen" not in just:
            out.append(f"actual solution count {n} missing in the justification")
    elif family == "mod_invertible":
        g = math.gcd(d["a"], d["m"])
        if f"({d['a']}, {d['m']}) = {g}$" not in just:
            out.append("ggT in the justification wrong")
        if truth:
            inv = next(x for x in range(d["m"]) if (d["a"] * x) % d["m"] == 1)
            if f"^{{-1}} = [{inv}]$" not in just:
                out.append("inverse in the justification wrong")
        else:
            m_ = re.search(r"\[(\d+)\] \\odot \[(\d+)\] = \[(\d+)\] = \[0\]", just)
            if not m_ or int(m_.group(1)) != d["a"] or (d["a"] * int(m_.group(2))) % d["m"] or int(m_.group(2)) % d["m"] == 0:
                out.append("zero-divisor witness wrong")
    elif family == "perm_power_id":
        if f"= {_perm_pow_order(d['images'])}$" not in just:
            out.append("order of sigma in the justification wrong")
    elif family == "perm_self_inverse" and not truth:
        m_ = re.search(r"\(\\sigma \\circ \\sigma\)\((\d+)\) = \\sigma\((\d+)\) = (\d+) \\neq", just)
        img = d["images"]
        if not m_ or img[int(m_.group(1)) - 1] != int(m_.group(2)) or img[int(m_.group(2)) - 1] != int(m_.group(3)) \
                or int(m_.group(3)) == int(m_.group(1)):
            out.append("counterexample for sigma o sigma = id wrong")
    elif family == "perm_commute" and not truth:
        m_ = re.search(r"\(\\sigma \\circ \\tau\)\((\d+)\) = (\d+)\$, aber \$\(\\tau \\circ \\sigma\)\((\d+)\) = (\d+)", just)
        s, t = d["sigma"], d["tau"]
        if not m_:
            out.append("non-commutation witness missing")
        else:
            x, v1, x2, v2 = (int(g) for g in m_.groups())
            if x != x2 or s[t[x - 1] - 1] != v1 or t[s[x - 1] - 1] != v2 or v1 == v2:
                out.append("non-commutation witness wrong")
    elif family == "div_sum_rule" and not truth:
        m_ = re.search(r"\$(\d+) \\mid (\d+) \+ (\d+)\$, aber \$(\d+) \\nmid (\d+)\$", just)
        if not m_:
            out.append("counterexample missing")
        else:
            k, x, y, k2, x2 = (int(g) for g in m_.groups())
            if k != d["d"] or k2 != k or x2 != x or (x + y) % k or x % k == 0:
                out.append("counterexample does not refute the statement")
    elif family == "div_product_prime" and not truth:
        m_ = re.search(r"\$(\d+) \\mid (\d+) \\cdot (\d+) = (\d+)\$", just)
        if not m_:
            out.append("counterexample missing")
        else:
            n, x, y, prod = (int(g) for g in m_.groups())
            if n != d["n"] or x * y != prod or prod % n or x % n == 0 or y % n == 0:
                out.append("counterexample does not refute the statement")
    return out


# ============================================================================================ proofs
def proof_problems(pdata: dict[str, Any]) -> list[str]:
    spec = proofs.CLAIMS[pdata["claim_id"]](pdata["params"])
    out = []
    envs = list(spec["domain"]())
    hyp = spec["hyp"]
    if any(all(hyp[h](e) for h in spec["hyp_all"]) and not spec["conclusion"](e) for e in envs):
        out.append("claim itself has a counterexample in the finite domain")

    def check(script: list[str], labels: dict[str, bool] | None) -> None:
        at = {proofs.BASE(s): s for s in script}
        for sid in script:
            _, cites, pred = spec["steps"][sid]
            prem = [hyp[c] if c in hyp else spec["steps"][at[proofs.BASE(c)]][2] for c in cites]
            refuted = any(all(f(e) for f in prem) and not pred(e) for e in envs)
            want = labels[sid] if labels is not None else True
            if refuted == want:
                out.append(f"step {sid}: label {'valid' if want else 'invalid'} contradicts the finite-domain check")

    check(pdata["script"], {s["id"]: s["valid"] for s in pdata["steps"]})
    check(spec["correct"], None)
    if all(s["valid"] for s in pdata["steps"]):
        out.append("proposed proof contains no defect")
    return out


# ============================================================================================ dispatcher
def validate_task(t: MainTask) -> list[str]:
    if t.role == "compact_tasks":
        return GRAMMAR_CHECKS[t.grammar](t) + answer_text_problems(t)
    if t.role == "true_false":
        out = []
        for it in t.items:
            fam, d = it.data["family"], it.data["params"]
            if statement_truth(fam, d) != it.data["truth"]:
                out.append(f"statement {it.label} ({fam}): truth value wrong")
            out += [f"statement {it.label} ({fam}): {p}"
                    for p in justification_problems(fam, d, it.answer, it.data["truth"])]
        return out
    if t.role == "proof_critique":
        return proof_problems(t.data["proof"])
    return [f"unknown role {t.role}"]
