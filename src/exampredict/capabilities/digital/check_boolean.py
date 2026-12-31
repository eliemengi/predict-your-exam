"""Independent checks of Boolean tasks: formulas and maps are read from the text; every claim is decided by enumeration."""
from __future__ import annotations

import hashlib
import itertools
import re

from exampredict.capabilities.digital import reader as R
from exampredict.capabilities.digital.verify import (Checks, assignments, checker, cost, cubes_of, find, grid, map_table, math, names, normal_form,
                                                     optimum, pictures, plain, subst, terms, truth_rows)

FUNC = r"f\(([^)]*)\)"


def _tab(e: tuple, ns: list[str]) -> dict[tuple[int, ...], int]:
    return dict(zip(grid(len(ns)), R.column(e, ns)))


def _same(a: tuple, b: tuple, ns: list[str]) -> bool:
    return R.names_in(a) | R.names_in(b) <= set(ns) and _tab(a, ns) == _tab(b, ns)


def truth_table(c: Checks) -> None:
    p, q = c.part("truth_table"), c.part("tautology")
    m = find(r"\$" + FUNC + r" = ([^$]+)\$", p.prompt)
    ns, e = names(m[1]), R.formula(m[2])
    c.eq("variables", R.names_in(e), set(ns))
    for head, col in truth_rows(p.solution, ns).items():
        c.eq(f"column {head}", col, _tab(e if head == "f" else R.formula(head), ns))
    g = R.formula(find(r"Ist der Term \$([^$]+)\$", q.prompt)[1])
    gs = sorted(R.names_in(g))
    col = truth_rows(q.solution, gs)["g"]
    c.eq("column of the statement", col, _tab(g, gs))
    s = sum(R.column(g, gs))
    want = "allgemeingültig (und damit erfüllbar)" if s == 2 ** len(gs) else "unerfüllbar" if s == 0 else "erfüllbar, aber nicht allgemeingültig"
    c.ok("decision", q.solution.endswith(f"Der Term ist {want}."))


def bitmask(c: Checks) -> None:
    p, q = c.part("bitmask"), c.part("bitwise_evaluate")
    do = {"setzen": lambda b: "1", "löschen": lambda b: "0", "invertieren": lambda b: "10"[int(b)]}
    want = re.findall(r"\d\) die Bits (\d) und (\d) (\w+)", p.prompt)
    rows = R.tables(p.solution)[0][1:]
    c.eq("tasks", [r[0] for r in rows], [f"Bits {a} und {b} {k}" for a, b, k in want])
    ops = {r"\wedge": lambda a, b: a * b, r"\vee": max, r"\oplus": lambda a, b: (a + b) % 2}

    def bitwise(op: str, u: str, v: str) -> str:
        return "".join(str(ops[op](int(a), int(b))) for a, b in zip(u, v))
    for (a, b, k), r in zip(want, rows):
        op = find(r"x (\\\w+) m", r[1])[1]
        for u in range(256):
            x = format(u, "08b")
            t = "".join(do[k](ch) if 7 - i in (int(a), int(b)) else ch for i, ch in enumerate(x))
            if bitwise(op, x, r[2]) != t:
                c.ok(f"mask for {k}", False)
                break
        else:
            c.ok(f"mask for {k}", int(r[2], 2) == int(find(r"\\mathrm\{(\w+)\}", r[3])[1], 16))
    m = find(r"y = \(x (\\\w+) \\mathrm\{(\w\w)\}\) (\\\w+) \\mathrm\{(\w\w)\}\$ für \$x = \\mathrm\{(\w\w)\}", q.prompt)
    x, m1, m2 = (format(int(m[i], 16), "08b") for i in (5, 2, 4))
    y = bitwise(m[1], x, m1)
    z = bitwise(m[3], y, m2)
    s = re.findall(r"\$(?:x = )?([01]{8})\$", q.solution)
    c.eq("steps", s, [x, y, z])
    c.eq("result", find(r"y = \\mathrm\{(\w\w)\}", q.solution)[1], format(int(z, 2), "02X"))


def _operator(tex: str) -> tuple[str, tuple[int, ...]]:
    m = find(r"definiert durch \$a (\\\w+) b = ([^$]+)\$", tex)
    return m[1], tuple(R.column(R.formula(m[2]), ["a", "b"]))


def _user(tex: str, sym: str) -> tuple:
    """Term with the user operator: fully parenthesised, both operands atoms or parentheses."""
    s = re.sub(r"\\,|\s", "", tex).replace(sym, "o")
    pos = 0

    def atom() -> tuple:
        nonlocal pos
        ch = s[pos]
        pos += 1
        if ch == "(":
            x = chain()
            if s[pos] != ")":
                raise R.ReadError("parenthesis")
            pos += 1
            return x
        if ch in "01":
            return ("const", int(ch))
        if ch in "abc":
            return ("var", ch)
        raise R.ReadError(f"unexpected {ch}")

    def chain() -> tuple:
        nonlocal pos
        x = atom()
        if pos < len(s) and s[pos] == "o":
            pos += 1
            return ("op", x, atom())
        return x
    out = chain()
    if pos != len(s):
        raise R.ReadError("rest of a term")
    return out


def operator_properties(c: Checks) -> None:
    sym, op = _operator(c.text)
    p, q = c.part("op_commutative"), c.part("op_associative")
    com = all(op[2 * a + b] == op[2 * b + a] for a, b in grid(2))
    c.ok("commutative", p.solution.endswith("Der Operator ist kommutativ." if com else "Der Operator ist nicht kommutativ."))
    for head, col in truth_rows(p.solution, ["a", "b"]).items():
        f = subst(_user(head, sym), op)
        c.ok(f"column {head}", all(f(dict(zip("ab", r))) == v for r, v in col.items()))
    if not com:
        a = assignments(p.solution)
        c.ok("witness", op[2 * a["a"] + a["b"]] != op[2 * a["b"] + a["a"]])
    left, right = subst(("op", ("op", ("var", "a"), ("var", "b")), ("var", "c")), op), subst(("op", ("var", "a"), ("op", ("var", "b"), ("var", "c"))), op)
    asso = all(left(dict(zip("abc", r))) == right(dict(zip("abc", r))) for r in grid(3))
    c.ok("associative", q.solution.endswith("Der Operator ist assoziativ." if asso else "Der Operator ist nicht assoziativ."))
    if asso:
        cols = truth_rows(q.solution, ["a", "b", "c"])
        c.eq("two columns", len(cols), 2)
        for head, col in cols.items():
            f = subst(_user(head, sym), op)
            c.ok(f"column {head}", all(f(dict(zip("abc", r))) == v for r, v in col.items()))
    else:
        env = assignments(q.solution)
        vals = re.findall(r"\$([^$=]+) = ([01])\$", q.solution)[-2:]
        c.ok("counterexample", len(env) == 3 and int(vals[0][1]) != int(vals[1][1]) and all(subst(_user(t, sym), op)(env) == int(v) for t, v in vals) and
             left(env) == int(vals[0][1]) and right(env) == int(vals[1][1]))


def _law(law: str, a: tuple, b: tuple) -> bool:
    """Is ``a = b`` an instance of the law, by shape? (The equality itself is checked by evaluation.)"""
    zero, one = ("const", 0), ("const", 1)

    def inv(x: tuple, y: tuple) -> bool:
        return y == ("not", x) or x == ("not", y)

    def members(e: tuple, op: str) -> list[tuple]:
        return list(e[1:]) if e[0] == op else [e]
    op, xs = a[0], list(a[1:])
    if law == "Negation der Konstanten":
        return op == "not" and {a[1], b} == {zero, one}
    if law == "Doppelte Negation":
        return op == "not" and a[1] == ("not", b)
    if law == "De Morgan":
        x = a[1]
        return op == "not" and x[0] in ("and", "or") and b == ({"and": "or", "or": "and"}[x[0]], *(("not", y) for y in x[1:]))
    if law.startswith("Definition"):
        want = {"imp": "Implikation", "xor": "Antivalenz", "eqv": "Äquivalenz"}.get(op)
        return want is not None and law.endswith(want) and b[0] == "or"
    if op not in ("and", "or"):
        return False
    du = {"and": "or", "or": "and"}[op]
    if law in ("Nullelement", "Einselement"):
        k = zero if law == "Nullelement" else one
        return op == ("and" if law == "Nullelement" else "or") and k in xs and b == k
    if law == "Neutrales Element":
        return len(xs) == 2 and xs[1] == (one if op == "and" else zero) and b == xs[0]
    if law == "Idempotenz":
        n = len(members(b, op))
        return xs[:n] == xs[n:] == members(b, op) or len(xs) == 2 and xs[0] == xs[1] == b
    if law == "Komplementgesetz":
        return len(xs) == 2 and inv(*xs) and b == (zero if op == "and" else one)
    if law in ("Absorption", "Erweiterte Absorption"):
        x, y = xs if len(xs) == 2 else (None, None)
        if y is None or y[0] != du:
            return False
        if law == "Absorption":
            return set(members(x, du)) < set(y[1:]) and b == x
        rest = [t for t in y[1:] if not inv(x, t)]
        return len(rest) == len(y) - 2 and b == _flat((op, x, rest[0] if len(rest) == 1 else (du, *rest)))
    if law == "Distributivgesetz":
        return len(xs) == 2 and all(x[0] == du for x in xs) and b[0] == du and any(t[0] == op for t in b[1:])
    return False


def _flat(e: tuple) -> tuple:
    if e[0] in ("var", "const"):
        return e
    xs: list[tuple] = []
    for x in map(_flat, e[1:]):
        xs += x[1:] if e[0] in ("and", "or") and x[0] == e[0] else [x]
    return (e[0], *xs)


def _derivation(c: Checks, tex: str, start: tuple, ns: list[str]) -> tuple:
    rows = [t for t in R.tables(tex) if t[0] == ["Term", "Gesetz"]][0][1:]
    prev = R.formula(rows[0][0])
    c.eq("first line", prev, start)
    for r in rows[1:]:
        cur = R.formula(r[0].removeprefix("="))
        c.ok("step keeps the function", _same(prev, cur, ns))
        law, inst = r[1].split(": $")
        a, b = (R.formula(x) for x in inst.strip("$").split(" = "))
        c.ok(f"law {law}", _same(a, b, ns) and _law(law, _flat(a), _flat(b)), inst)
        prev = cur
    return prev


def simplify_term(c: Checks) -> None:
    p = c.part("simplify")
    e = R.formula(find(r"den Term \$([^$]+)\$", p.prompt)[1])
    ns = sorted(R.names_in(e))
    last = _derivation(c, p.solution, e, ns)
    tab = _tab(e, ns)
    best = []
    for v in (1, 0):
        a, b, _ = optimum(len(ns), frozenset(r for r, x in tab.items() if x == v), frozenset())
        best.append(b)
    n = len(re.findall(r"'var'", repr(last)))
    c.ok("result is as short as the shortest normal form", n <= min(best), f"{n} > {min(best)}")


def prove_identity(c: Checks) -> None:
    p, q = c.part("identity_proof"), c.part("identity_refute")
    a, b = (R.formula(x) for x in find(r"^\$([^$]+)\$$", p.prompt)[1].split(" = "))
    ns = sorted(R.names_in(a) | R.names_in(b))
    c.eq("end of the proof", _derivation(c, p.solution, a, ns), b)
    c.ok("the equation holds", _same(a, b, ns) and p.solution.startswith("Die Gleichung gilt."))
    a, b = (R.formula(x) for x in find(r"^\$([^$]+)\$$", q.prompt)[1].split(" = "))
    env = assignments(q.solution)
    m = find(r"linke Seite hat den Wert \$([01])\$, die rechte den Wert \$([01])\$", q.solution)
    c.ok("counterexample", set(env) >= R.names_in(a) | R.names_in(b) and R.truth(a, env) == int(m[1]) != int(m[2]) == R.truth(b, env))


def _ops(e: tuple) -> set[str]:
    return set() if e[0] in ("var", "const") else {e[0]}.union(*(_ops(x) for x in e[1:]))


def _gates(e: tuple, op: str) -> bool:
    """Only variables and two-input gates ``not(op(x, y))``."""
    return e[0] == "var" or e[0] == "not" and e[1][0] == op and len(e[1]) == 3 and all(_gates(x, op) for x in e[1][1:])


def rewrite_operators(c: Checks) -> None:
    p, q = c.part("rewrite_nand_nor"), c.part("rewrite_implication")
    m = find(r"Formen Sie \$([^$]+)\$ so um, dass der Term nur noch (NAND|NOR)-Verknüpfungen mit zwei Operanden", p.prompt)
    e, r = R.formula(m[1]), R.formula(math(p.solution)[-1])
    ns = sorted(R.names_in(e))
    c.ok("only the allowed gate", _gates(r, "and" if m[2] == "NAND" else "or"))
    c.ok("same function", _same(e, r, ns))
    chain = [R.formula(x) for x in math(p.solution)[0].split(" = ")]
    c.ok("steps", chain[0] == e and all(_same(e, x, ns) for x in chain))
    e = R.formula(find(r"Stellen Sie \$([^$]+)\$ nur mit Implikation und Negation", q.prompt)[1])
    a, r = (R.formula(x) for x in math(q.solution)[-1].split(" = "))
    rules = [x.split(" = ") for x in math(q.solution)[:2]]
    c.ok("rules", all(len(x) == 2 and _same(R.formula(x[0]), R.formula(x[1]), ["x", "y"]) for x in rules))
    c.ok("implication form", a == e and _same(e, r, sorted(R.names_in(e))) and _ops(r) <= {"imp", "not"})


def operator_system(c: Checks) -> None:
    p, q = c.part("operator_complete"), c.part("operator_incomplete")
    sym, op = _operator(p.prompt)
    const = re.search(r"zusammen mit der Konstanten ([01])", p.prompt)
    want = {r"\overline{a}": (1, 1, 0, 0), r"a\,b": (0, 0, 0, 1), r"a \vee b": (0, 1, 1, 1)}
    body = find(r"Zum Beispiel: (.*?)\. Da ", p.solution)[1]
    c.eq("conclusion", p.solution.split(". Da ", 1)[1].strip(), r"$\{\wedge, \vee, \overline{\phantom{a}}\}$ vollständig ist, ist es auch dieses System.")
    got = dict(x.strip("$").split(" = ") for x in body.split("; "))
    c.eq("three functions", set(got), set(want))
    for k, t in got.items():
        e = _user(t, sym)
        c.ok(f"term for {k}", tuple(subst(e, op)(dict(zip("ab", r))) for r in grid(2)) == want[k])
        c.ok("constants", set(re.findall(r"[01]", t)) <= ({const[1]} if const else set()))
    lin = r"\oplus" in find(r"dass \$\\\{(.*?)\\\}\$ kein", q.prompt)[1]
    have = {(0, 0, 1, 1), (0, 1, 0, 1)} | ({(1, 1, 1, 1)} if lin else set())
    fns = [lambda x, y: x ^ y] if lin else [min, max]
    while True:                                                    # all functions of two variables that the system generates
        new = {tuple(f(x, y) for x, y in zip(s, t)) for f in fns for s, t in itertools.product(have, repeat=2)} - have
        if not new:
            break
        have |= new
    c.ok("incomplete", (0, 0, 0, 1) not in have if lin else (1, 1, 0, 0) not in have)
    c.ok("invariant", all(sum(t) in (0, 2, 4) for t in have) if lin else all(t[3] == 1 for t in have))
    # the explanation is a fixed text, one per system; a reviewed version is recognised by its checksum
    c.eq("explanation", hashlib.sha256(q.solution.encode()).hexdigest()[:16], "972df05010c7243d" if lin else "c9568266c6be7e8f")


def _given(c: Checks) -> tuple[list[str], dict]:
    ns = names(find(r"Funktion \$" + FUNC + r"\$", c.ti.intro)[1])
    if pics := pictures(c.ti.figure):
        return ns, map_table(pics[0], ns)
    one = {int(x) for x in find(r"mit den Nummern ([\d, ]+) den Wert 1", c.ti.intro)[1].split(",")}
    d = re.search(r"Die Belegungen ([\d, ]+) treten nie auf", c.ti.intro)
    free = {int(x) for x in d[1].split(",")} if d else set()
    order = [plain(x) for x in find(r"Binärzahl \$\((.*?)\)_2\$", c.ti.intro)[1].split(r"\,")]
    c.eq("order of the variables", order, ns)
    return ns, {r: None if (i := int("".join(map(str, r)), 2)) in free else int(i in one) for r in grid(len(ns))}


def _many(c: Checks, tex: str, m: int) -> None:
    s = re.search(r"Es gibt (\d+) gleich kurze Lösungen", tex)
    c.eq("number of minimal forms", int(s[1]) if s else 1, m)


def _form(tex: str) -> str:
    return re.findall(r"\$f = ([^$]+)\$", tex)[-1]


def canonical_forms(c: Checks) -> None:
    ns = names(find(r"Funktion \$" + FUNC + r"\$", c.ti.intro)[1])
    tab = next(iter(truth_rows(c.text, ns).values()))
    for method, v in (("canonical_dnf", 1), ("canonical_knf", 0)):
        s = _form(c.part(method).solution)
        normal_form(c, method, s, ns, tab, v, minimal=False)
        ts = terms(R.formula(s), "or" if v else "and")
        c.ok(f"{method}: canonical", all(len(t) == len(ns) for t in ts) and len(cubes_of(ts)) == len(ts) == sum(x == v for x in tab.values()))


def kv_minimize(c: Checks) -> None:
    ns, tab = _given(c)
    for method, v in (("kv_dnf", 1), ("kv_knf", 0)):
        s = c.part(method).solution
        c.eq(f"{method}: map", map_table(pictures(s)[0], ns), tab)
        _many(c, s, normal_form(c, method, _form(s), ns, tab, v))


def kv_dontcare(c: Checks) -> None:
    ns, tab = _given(c)
    s, q = c.part("kv_dontcare").solution, c.part("kv_savings").solution
    c.eq("map", map_table(pictures(s)[0], ns), tab)
    _many(c, s, normal_form(c, "with don't cares", _form(s), ns, tab, 1))
    full = {k: v or 0 for k, v in tab.items()}
    c.eq("second map", map_table(pictures(q)[0], ns), full)
    m = find(r"\$f = ([^$]+)\$ mit (\d+) Literalen; mit Ausnutzung (\d+) Literale\. Ersparnis: (\d+)", q)
    normal_form(c, "without don't cares", m[1], ns, full, 1)
    a, b = (cost(terms(R.formula(x), "or"))[1] for x in (m[1], _form(s)))
    c.eq("literals", (int(m[2]), int(m[3]), int(m[4])), (a, b, a - b))


def kv_formula(c: Checks) -> None:
    p, q = c.part("kv_fill"), c.part("kv_dnf")
    m = find(r"\$" + FUNC + r" = ([^$]+)\$", p.prompt)
    ns, e = names(m[1]), R.formula(m[2])
    tab = _tab(e, ns)
    c.eq("filled map", map_table(pictures(p.solution)[0], ns), tab)
    c.ok("the student's map is empty", set(R.kv_map(pictures(p.prompt)[0])[1].values()) == {r"\,"})
    c.eq("count", int(find(r"für (\d+) der 16", p.solution)[1]), sum(tab.values()))
    c.eq("map with blocks", map_table(pictures(q.solution)[0], ns), tab)
    _many(c, q.solution, normal_form(c, "form", _form(q.solution), ns, tab, 1))


def kv_implicants(c: Checks) -> None:
    ns, tab = _given(c)
    p, q = c.part("kv_primes").solution, c.part("kv_unique").solution
    ones = {r for r, v in tab.items() if v}
    cubes = {x: frozenset(r for r in grid(4) if all(a == 2 or a == b for a, b in zip(x, r))) for x in itertools.product((0, 1, 2), repeat=4)}
    imp = {x: s for x, s in cubes.items() if s <= ones}
    prim = {x: s for x, s in imp.items() if not any(s < t for t in imp.values())}
    ess = {x for x, s in prim.items() if s - frozenset().union(*(t for y, t in prim.items() if y != x))}
    got = {}
    for r in R.tables(p)[0][1:]:
        t = terms(R.formula(r[0]), "or")[0]
        got[tuple(t.get(v, 2) for v in ns)] = r[1]
    c.eq("prime implicants", got, {x: "ja" if x in ess else "nein" for x in prim})
    c.eq("map", map_table(pictures(p)[0], ns), tab)
    m = normal_form(c, "form", _form(q), ns, tab, 1)
    c.ok("uniqueness", q.endswith("Sie ist eindeutig." if m == 1 else f"es gibt {m} minimale Formen."))


CHECK = {k: checker(f) for k, f in dict(truth_table=truth_table, bitmask=bitmask, operator_properties=operator_properties, simplify_term=simplify_term, prove_identity=prove_identity,
                                        rewrite_operators=rewrite_operators, operator_system=operator_system, canonical_forms=canonical_forms, kv_minimize=kv_minimize,
                                        kv_dontcare=kv_dontcare, kv_formula=kv_formula, kv_implicants=kv_implicants).items()}
