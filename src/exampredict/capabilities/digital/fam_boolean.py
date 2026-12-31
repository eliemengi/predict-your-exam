"""Boolean functions, switching algebra, normal forms and KV diagrams (constructing side)."""
from __future__ import annotations

import itertools
import random
import re
from typing import Any

from exampredict.capabilities.digital import expr as E
from exampredict.capabilities.digital.base import attempt, block, part, scale, tab, task
from exampredict.capabilities.digital.draw import kv_tex
from exampredict.capabilities.digital.laws import flat, simplify
from exampredict.capabilities.tasks import GenerationError, Notation, TaskInstance

ALPHA = ["a", "b", "c", "d"]
NAMESETS = (["a", "b", "c", "d"], ["x", "y", "z", "w"], ["x1", "x2", "x3", "x4"], ["p", "q", "r", "s"])


def names(rng: random.Random, n: int) -> list[str]:
    return list(rng.choice(NAMESETS)[:n])


def args(ns: list[str]) -> str:
    return ", ".join(map(E.name_tex, ns))


def truth(ns: list[str], cols: dict[str, Any], empty: bool = False) -> str:
    """Truth table; ``cols``: head -> table."""
    head = [f"${E.name_tex(v)}$" for v in ns] + [f"${h}$" for h in cols]
    body = [[f"${b}$" for b in r] + [r"\hspace*{0.6cm}" if empty else "$-$" if c[i] is None else f"${c[i]}$" for c in cols.values()]
            for i, r in enumerate(E.rows(len(ns)))]
    return tab(head, body, "c" * len(ns) + "|" + "c" * len(cols))


func_key = E.func_key


def balanced(t: tuple[int, ...], lo: int = 2) -> bool:
    return lo <= sum(t) <= len(t) - lo


def essential(e: E.Expr, ns: list[str]) -> bool:
    t, rs = E.table(e, ns), E.rows(len(ns))
    val = dict(zip(rs, t))
    return all(any(val[r] != val[tuple(1 - x if j == i else x for j, x in enumerate(r))] for r in rs) for i in range(len(ns)))


# ------------------------------------------------------------------------------------------------- truth tables
def truth_table(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 4, "b": 2}, spec.get("points"))
    ns = names(rng, 3)

    def make() -> Any:
        e = E.random_expr(rng, ns, 2)
        if _trivial(e) or E.variables(e) != set(ns) or e[0] in ("and", "or", "not") and rng.random() < 0.7 or E.literals(e) < 4:
            return None
        return e if ("formula", E.tex(e)) not in avoid and balanced(E.table(e, ns)) else None
    f = attempt(400, make, "term")
    kind = rng.choice(("taut", "contra", "sat"))

    def make2() -> Any:
        g = E.random_expr(rng, ns[:2], 2)
        t = E.table(g, ns[:2])
        want = {"taut": sum(t) == 4, "contra": sum(t) == 0, "sat": 0 < sum(t) < 4}[kind]
        return g if want and E.variables(g) == set(ns[:2]) and E.literals(g) >= 3 else None
    g = attempt(4000, make2, "statement")
    subs = [x for x in f[1:] if x[0] not in ("var", "not")] if f[0] != "not" else [f[1]]
    subs = [x for x in subs if not (x[0] == "not" and x[1][0] == "var")]
    cols = {E.tex(x): E.table(x, ns) for x in subs if E.tex(x) != E.tex(f)} | {"f": E.table(f, ns)}
    tg = E.table(g, ns[:2])
    word = {"taut": "Der Term ist allgemeingültig (und damit erfüllbar)", "contra": "Der Term ist unerfüllbar", "sat": "Der Term ist erfüllbar, aber nicht allgemeingültig"}[kind]
    a = part("a", p["a"], rf"Stellen Sie die Wahrheitstabelle der Funktion $f({args(ns)}) = {E.tex(f)}$ auf.", "Mit Hilfsspalten für die Teilterme:" + block(truth(ns, cols)),
             [("Teilterme", 2), ("Spalte der Funktion", 2)], 5.0, "truth_table")
    b = part("b", p["b"], rf"Ist der Term ${E.tex(g)}$ allgemeingültig, unerfüllbar oder erfüllbar, aber nicht allgemeingültig? Begründen Sie Ihre Antwort.",
             block(truth(ns[:2], {"g": tg})) + rf"Dabei bezeichnet $g$ den Wert des Terms. {word}.", [("Begründung", 1), ("Entscheidung", 1)], 2.5, "tautology")
    return task("truth_table", "Boolesche Funktionen", r"In den Termen steht $x\,y$ für die Konjunktion und $\overline{x}$ für die Negation.", [a, b], {"names": ns, "f": f, "g": g})


def bitmask(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 3, "b": 2}, spec.get("points"))
    n = 8
    pos = rng.sample(range(n), 6)
    sets = [sorted(pos[:2]), sorted(pos[2:4]), sorted(pos[4:])]
    order = ["setzen", "löschen", "invertieren"]
    rng.shuffle(order)
    sym = {"setzen": r"\vee", "löschen": r"\wedge", "invertieren": r"\oplus"}

    def mask(kind: str, bits: list[int]) -> int:
        m = sum(1 << b for b in bits)
        return 255 - m if kind == "löschen" else m
    rows = [[f"Bits {s[0]} und {s[1]} {k}", f"$x {sym[k]} m$", f"${mask(k, s):08b}$", rf"$\mathrm{{{mask(k, s):02X}}}$"] for k, s in zip(order, sets)]
    x, m1, m2 = rng.randrange(16, 256), rng.randrange(16, 250), rng.randrange(16, 250)
    o1, o2 = rng.sample((r"\wedge", r"\vee", r"\oplus"), 2)
    fn = {r"\wedge": lambda u, v: u & v, r"\vee": lambda u, v: u | v, r"\oplus": lambda u, v: u ^ v}
    y = fn[o1](x, m1)
    z = fn[o2](y, m2)
    text = "; ".join(f"{i}) die Bits {s[0]} und {s[1]} {k}" for i, (k, s) in enumerate(zip(order, sets), 1))
    a = part("a", p["a"], rf"Geben Sie zu jeder Aufgabe eine bitweise Verknüpfung mit einer Maske $m$ an, die genau das Verlangte bewirkt und alle übrigen Bits unverändert lässt "
             rf"(Maske binär und hexadezimal): {text}.", block(tab(["Aufgabe", "Verknüpfung", "Maske binär", "hexadezimal"], rows, "llcc")),
             [("je Aufgabe Verknüpfung und Maske", 1.0)] * 3, 3.5, "bitmask")
    b = part("b", p["b"], rf"Berechnen Sie $y = (x {o1} \mathrm{{{m1:02X}}}) {o2} \mathrm{{{m2:02X}}}$ für $x = \mathrm{{{x:02X}}}$ (alle Zahlen hexadezimal) und geben Sie das Ergebnis hexadezimal an.",
             rf"$x = {x:08b}$; nach der ersten Verknüpfung ${y:08b}$, nach der zweiten ${z:08b}$, also $y = \mathrm{{{z:02X}}}$.", [("Zwischenergebnis", 1), ("Ergebnis", 1)], 2.5, "bitwise_evaluate")
    return task("bitmask", "Bitweise Operationen", rf"Die Variable $x$ enthält {n} Bits; das niederwertigste Bit hat die Nummer 0. Die Operatoren $\wedge$, $\vee$ und $\oplus$ werden bitweise angewendet.",
                [a, b], {"tasks": [[k, s] for k, s in zip(order, sets)], "calc": [x, m1, m2, o1, o2]})


# -------------------------------------------------------------------------------------------- switching algebra
OPS = {"and": (0, 0, 0, 1), "or": (0, 1, 1, 1), "xor": (0, 1, 1, 0), "eqv": (1, 0, 0, 1), "imp": (1, 1, 0, 1), "nand": (1, 1, 1, 0), "nor": (1, 0, 0, 0),
       "inh": (0, 0, 1, 0), "rinh": (0, 1, 0, 0), "rimp": (1, 0, 1, 1)}


def _op_formula(k: str, a: E.Expr, b: E.Expr) -> E.Expr:
    n = E.neg
    return {"nand": E.nand(a, b), "nor": E.nor(a, b), "inh": ("and", a, n(b)), "rinh": ("and", n(a), b), "rimp": ("or", a, n(b)), "imp": ("or", n(a), b),
            "xor": ("or", ("and", a, n(b)), ("and", n(a), b)), "eqv": ("or", ("and", a, b), ("and", n(a), n(b)))}[k]


def _ap(k: str, x: int, y: int) -> int:
    return OPS[k][2 * x + y]


def operator_properties(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 2, "b": 4}, spec.get("points"))
    k = rng.choice(("xor", "eqv", "nand", "nor", "inh", "rinh", "imp", "rimp"))
    F = rng.choice((r"\circ", r"\bullet", r"\diamond"))
    a, b, c = E.var("a"), E.var("b"), E.var("c")
    form = E.tex(_op_formula(k, a, b))
    com = OPS[k][1] == OPS[k][2]
    left = {r: _ap(k, _ap(k, r[0], r[1]), r[2]) for r in E.rows(3)}
    right = {r: _ap(k, r[0], _ap(k, r[1], r[2])) for r in E.rows(3)}
    bad = [r for r in E.rows(3) if left[r] != right[r]]
    L, R = rf"(a {F} b) {F} c", rf"a {F} (b {F} c)"
    ta = block(truth(["a", "b"], {rf"a {F} b": OPS[k], rf"b {F} a": [_ap(k, y, x) for x, y in E.rows(2)]}))
    sa = ta + (rf"Beide Spalten stimmen überein: Der Operator ist kommutativ." if com else rf"Die Spalten unterscheiden sich, zum Beispiel für $a = 0$, $b = 1$: Der Operator ist nicht kommutativ.")
    if bad:
        r = bad[0]
        sb = rf"Gegenbeispiel $a = {r[0]}$, $b = {r[1]}$, $c = {r[2]}$: ${L} = {left[r]}$, aber ${R} = {right[r]}$. Der Operator ist nicht assoziativ."
    else:
        sb = block(truth(["a", "b", "c"], {L: list(left.values()), R: list(right.values())})) + "Beide Spalten stimmen überein: Der Operator ist assoziativ."
    pa = part("a", p["a"], "Ist der Operator kommutativ? Begründen Sie Ihre Antwort.", sa, [("Entscheidung", 1), ("Begründung", 1)], 3.0, "op_commutative")
    pb = part("b", p["b"], "Ist der Operator assoziativ? Führen Sie einen Beweis oder geben Sie ein Gegenbeispiel mit beiden Werten an.", sb, [("Entscheidung", 1), ("Beweis oder Gegenbeispiel", 3)], 5.0,
              "op_associative")
    return task("operator_properties", "Eigenschaften eines Operators", rf"Ein zweistelliger Operator ist definiert durch $a {F} b = {form}$.", [pa, pb], {"op": k, "symbol": F})


def _reduction(rng: random.Random, ns: list[str], lo: int, hi: int, avoid: set, ops: tuple[str, ...]) -> tuple[E.Expr, list[dict[str, Any]]]:
    n = len(ns)

    def make() -> Any:
        e = flat(E.random_expr(rng, ns, 2 if rng.random() < 0.5 else 3, ops))
        if rng.random() < 0.6:
            e = flat(("not", e))
        if _trivial(e) or E.variables(e) != set(ns) or not 5 <= E.literals(e) <= 9 or ("formula", E.tex(e)) in avoid:
            return None
        ones, zeros, _ = E.split(n, E.table(e, ns))
        if not ones or not zeros:
            return None
        goal = min(E.literals(E.dnf(E.minimal_covers(n, ones)[0], ns)), E.literals(E.knf(E.minimal_covers(n, zeros)[0], ns)))
        s = simplify(e, goal) if goal <= 3 else None
        return (e, s) if s and lo <= len(s) <= hi and len({x["law"] for x in s}) >= 3 and not re.search(r"(?<![0-9{_])[01](?![0-9}])", s[-1]["term"]) else None
    return attempt(6000, make, "term with a short derivation")


def _chain(e: E.Expr, steps: list[dict[str, Any]]) -> str:
    rows = [[f"${E.tex(e)}$", ""]] + [[f"$= {s['term']}$", f"{s['law']}: ${s['left']} = {s['right']}$"] for s in steps]
    return block(r"\small " + tab(["Term", "Gesetz"], rows, r"l>{\raggedright\arraybackslash}p{7.4cm}"))


def _trivial(e: E.Expr) -> bool:
    """A derived operator with the same variable on both sides, a repeated operand, a double bar or a constant inside of the term."""
    if e[0] in ("var", "const"):
        return False
    same = e[0] in E.BINARY and len({x[1] if x[0] == "not" else x for x in e[1:]}) == 1
    same = same or e[0] in ("and", "or") and len(set(e[1:])) < len(e) - 1 or e[0] == "not" and e[1][0] == "not"
    return same or any(x[0] == "const" or _trivial(x) for x in e[1:])


def simplify_term(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    pts = scale({"a": 5}, spec.get("points"))["a"]
    ns = names(rng, 3)
    e, s = _reduction(rng, ns, 4, 7, avoid, ("and", "or", "and", "or", "imp"))
    return task("simplify_term", "Umformung", r"In den Termen steht $x\,y$ für die Konjunktion und $\overline{x}$ für die Negation.", [part("a", pts, rf"Vereinfachen Sie den Term ${E.tex(e)}$ mit den Gesetzen der Schaltalgebra so weit wie möglich. "
                "Geben Sie in jedem Schritt das verwendete Gesetz an.", "Eine mögliche Umformung:" + _chain(e, s) + "Andere Reihenfolgen der Schritte sind gleichwertig.",
                [("korrekte Umformungsschritte", 3), ("Angabe der Gesetze", 1), ("vollständig vereinfachtes Ergebnis", 1)], 6.0, "simplify")], {"names": ns, "term": e, "steps": s})


def prove_identity(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 4, "b": 4}, spec.get("points"))
    ns = names(rng, 3)
    e, s = _reduction(rng, ns, 4, 7, avoid, ("and", "or", "xor", "eqv", "imp"))

    def make() -> Any:
        x, y = flat(E.random_expr(rng, ns, 2)), flat(E.random_expr(rng, ns, 2, ("and", "or")))
        if _trivial(x) or _trivial(y) or E.variables(x) != set(ns) or not 4 <= E.literals(x) <= 6 or not 3 <= E.literals(y) <= 5:
            return None
        d = [r for r, u, v in zip(E.rows(3), E.table(x, ns), E.table(y, ns)) if u != v]
        return (x, y, d) if 1 <= len(d) <= 2 else None
    x, y, d = attempt(6000, make, "refutable equation")
    first = rng.random() < 0.5
    env = dict(zip(ns, d[0]))
    good = (rf"${E.tex(e)} = {s[-1]['term']}$", "Die Gleichung gilt. Umformung der linken Seite:" + _chain(e, s), "identity_proof", [("Entscheidung", 1), ("Beweis", 3)])
    bad = (rf"${E.tex(x)} = {E.tex(y)}$", "Die Gleichung gilt nicht. Gegenbeispiel: " + ", ".join(rf"${E.name_tex(v)} = {b}$" for v, b in env.items()) +
           rf". Die linke Seite hat den Wert ${E.value(x, env)}$, die rechte den Wert ${E.value(y, env)}$.", "identity_refute", [("Entscheidung", 1), ("Belegung und beide Werte", 3)])
    parts = [part(lab, p[lab], q[0], q[1], q[3], 5.0, q[2]) for lab, q in zip("ab", (good, bad) if first else (bad, good))]
    return task("prove_identity", "Beweisen oder widerlegen", "Beweisen Sie die folgenden Gleichungen durch Umformung mit den Gesetzen der Schaltalgebra oder widerlegen Sie sie durch ein Gegenbeispiel.",
                parts, {"names": ns, "term": e, "steps": s, "x": x, "y": y})


def rewrite_operators(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 4, "b": 3}, spec.get("points"))
    ns = names(rng, 3)

    def func(op: str) -> Any:
        def make() -> Any:
            t = tuple(rng.randint(0, 1) for _ in range(8))
            if not balanced(t) or func_key(t, 3) in avoid and rng.random() < 0.9:
                return None
            ones, zeros, _ = E.split(3, t)
            c = E.minimal_covers(3, ones if op == "or" else zeros)[0]
            f = E.dnf(c, ns) if op == "or" else E.knf(c, ns)
            return f if len(c) == 2 and all(sum(x is not None for x in q) == 2 for q in c) and E.variables(f) == set(ns) else None
        return attempt(4000, make, "function")
    nand = rng.random() < 0.5
    f = func("or" if nand else "and")
    word, op, du = ("NAND", "and", "or") if nand else ("NOR", "or", "and")

    def only(x: E.Expr) -> E.Expr:                                 # a negated variable as gate with equal inputs
        return ("not", (op, x[1], x[1])) if x[0] == "not" else x
    mid = ("not", (op, *(("not", t) for t in f[1:])))
    res = ("not", (op, *(("not", (op, *map(only, t[1:]))) for t in f[1:])))
    pa = part("a", p["a"], rf"Formen Sie ${E.tex(f)}$ so um, dass der Term nur noch {word}-Verknüpfungen mit zwei Operanden enthält.",
              rf"Doppelte Negation und De Morgan: ${E.tex(f)} = {E.tex(mid)}$. Negierte Variablen entstehen durch {word} mit zwei gleichen Operanden: ${E.tex(res)}$.",
              [("doppelte Negation und De Morgan", 2), ("Ersetzen der negierten Variablen", 1), ("Ergebnis", 1)], 4.5, "rewrite_nand_nor")
    g = E.random_expr(rng, ns, 1, ("and", "or"))
    a, b, c = (E.var(v) for v in rng.sample(ns, 3))
    lit = [E.neg(x) if rng.random() < 0.4 else x for x in (a, b, c)]
    g = ("or", ("and", lit[0], lit[1]), lit[2]) if rng.random() < 0.5 else ("and", ("or", lit[0], lit[1]), lit[2])

    def inv(x: E.Expr) -> E.Expr:
        return x[1] if x[0] == "not" else ("not", x)
    imp = ("imp", ("imp", lit[0], inv(lit[1])), lit[2]) if g[0] == "or" else ("not", ("imp", ("imp", inv(lit[0]), lit[1]), inv(lit[2])))
    pb = part("b", p["b"], rf"Stellen Sie ${E.tex(g)}$ nur mit Implikation und Negation dar.",
              (r"Aus $x \vee y = \overline{x} \rightarrow y$ und $x\,y = \overline{x \rightarrow \overline{y}}$ folgt ") + rf"${E.tex(g)} = {E.tex(imp)}$.",
              [("Umformung", 2), ("Ergebnis", 1)], 3.0, "rewrite_implication")
    return task("rewrite_operators", "Darstellung mit anderen Operatoren", r"In den Termen steht $x\,y$ für die Konjunktion und $\overline{x}$ für die Negation.", [pa, pb], {"names": ns, "f": f, "op": word, "g": g, "f_result": res, "g_result": imp})


def _closure(k: str, start: dict[tuple[int, ...], E.Expr]) -> dict[tuple[int, ...], E.Expr]:
    """Functions of a and b that arise from the start terms by the operator, each with a short term."""
    have = dict(start)
    for _ in range(4):
        new = {}
        for (ta, ea), (tb, eb) in itertools.product(have.items(), repeat=2):
            t = tuple(_ap(k, x, y) for x, y in zip(ta, tb))
            e = ("op", ea, eb)
            for d in (have, new):
                if t in d and len(repr(d[t])) <= len(repr(e)):
                    break
            else:
                new[t] = e
        if not new:
            break
        have |= new
    return have


def _op_tex(e: E.Expr, F: str) -> str:
    if e[0] != "op":
        return E.tex(e)
    return f" {F} ".join(f"({_op_tex(x, F)})" if x[0] == "op" else E.tex(x) for x in e[1:])


def operator_system(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 4, "b": 2}, spec.get("points"))
    k, const = rng.choice((("nand", None), ("nor", None), ("inh", 1), ("rinh", 1), ("imp", 0), ("rimp", 0)))
    F = rng.choice((r"\circ", r"\bullet", r"\diamond"))
    a, b = E.var("a"), E.var("b")
    start = {(0, 0, 1, 1): a, (0, 1, 0, 1): b} | ({(const,) * 4: ("const", const)} if const is not None else {})
    have = _closure(k, start)
    goal = {r"\overline{a}": (1, 1, 0, 0), r"a\,b": (0, 0, 0, 1), r"a \vee b": (0, 1, 1, 1)}
    if any(t not in have for t in goal.values()):
        raise GenerationError("operator without the basic functions")
    lines = "; ".join(rf"${g} = {_op_tex(have[t], F)}$" for g, t in goal.items())
    lin = rng.random() < 0.5
    sys2 = r"\{\oplus, 1\}" if lin else r"\{\wedge, \vee\}"
    why = (r"Jeder Term aus $\oplus$, der Konstanten 1 und den Variablen $a$, $b$ hat die Form $k_0 \oplus k_1 a \oplus k_2 b$ mit festen $k_i$; eine solche Funktion nimmt den Wert 1 für keine, zwei oder alle "
           r"vier Belegungen an. Die Konjunktion nimmt den Wert 1 genau einmal an und ist deshalb nicht darstellbar." if lin else
           r"Jeder Term aus $\wedge$, $\vee$ und Variablen hat den Wert 1, wenn alle Variablen den Wert 1 haben (Induktion über den Aufbau). Die Negation $\overline{a}$ hat für $a = 1$ den Wert 0 und ist "
           r"deshalb nicht darstellbar.")
    with_c = rf" zusammen mit der Konstanten {const}" if const is not None else ""
    pa = part("a", p["a"], rf"Der Operator $\,{F}\,$ ist definiert durch $a {F} b = {E.tex(_op_formula(k, a, b))}$. Zeigen Sie, dass er{with_c} ein vollständiges Operatorsystem bildet, indem Sie "
              r"$\overline{a}$, $a \wedge b$ und $a \vee b$ damit darstellen.", rf"Zum Beispiel: {lines}. Da $\{{\wedge, \vee, \overline{{\phantom{{a}}}}\}}$ vollständig ist, ist es auch dieses System.",
              [("Negation", 1), ("Konjunktion", 1), ("Disjunktion", 1), ("Schluss auf Vollständigkeit", 1)], 5.0, "operator_complete")
    pb = part("b", p["b"], rf"Zeigen Sie, dass ${sys2}$ kein vollständiges Operatorsystem ist.", why, [("Invariante", 1), ("nicht darstellbare Funktion", 1)], 3.0, "operator_incomplete")
    return task("operator_system", "Vollständige Operatorsysteme", "Ein Operatorsystem heißt vollständig, wenn sich jede boolesche Funktion damit darstellen lässt.", [pa, pb], {"op": k, "constant": const, "symbol": F, "incomplete": "linear" if lin else "monotone"})


# --------------------------------------------------------------------------------------- normal forms and maps
def _function(rng: random.Random, n: int, avoid: set, lo: int, hi: int, ok: Any = None, free: int = 0) -> tuple[int | None, ...]:
    def make() -> Any:
        ones = rng.sample(range(2 ** n), rng.randint(lo, hi))
        t: list[int | None] = [int(i in ones) for i in range(2 ** n)]
        for i in rng.sample(range(2 ** n), free):
            t[i] = None
        return None if func_key(t, n) in avoid or ok and not ok(t) else tuple(t)
    return attempt(3000, make, "function")


def canonical_forms(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 3, "b": 3}, spec.get("points"))
    ns = names(rng, 3)
    t = _function(rng, 3, avoid, 3, 5)
    ones, zeros, _ = E.split(3, t)
    D, K = E.dnf(sorted(ones), ns), E.knf(sorted(zeros), ns)
    f = f"f({args(ns)})"
    pa = part("a", p["a"], f"Geben Sie die kanonische disjunktive Normalform von ${f}$ an.", rf"Zu jeder Zeile mit dem Wert 1 gehört ein Minterm: $f = {E.tex(D)}$.",
              [("Minterme", 2), ("Verknüpfung", 1)], 2.5, "canonical_dnf")
    pb = part("b", p["b"], f"Geben Sie die kanonische konjunktive Normalform von ${f}$ an.", rf"Zu jeder Zeile mit dem Wert 0 gehört ein Maxterm (Variablen mit dem Wert 1 werden negiert): $f = {E.tex(K)}$.",
              [("Maxterme", 2), ("Verknüpfung", 1)], 2.5, "canonical_knf")
    return task("canonical_forms", "Normalformen", rf"Die Funktion ${f}$ ist durch ihre Wahrheitstabelle gegeben:" + block(truth(ns, {f"f({args(ns)})": t})), [pa, pb], {"names": ns, "table": list(t)})


def _cover(n: int, t: tuple[int | None, ...], val: int) -> tuple[list[E.Cube], int]:
    ones, zeros, free = E.split(n, t)
    c = E.minimal_covers(n, ones if val else zeros, free)
    return c[0], len(c)


def _nice(n: int, lo: int = 3, hi: int = 4, unique: bool = False) -> Any:
    def ok(t: Any) -> bool:
        for v in (1, 0):
            c, m = _cover(n, t, v)
            if not lo <= len(c) <= hi or unique and m > 1 or m > 3 or not any(sum(x is not None for x in q) == 2 for q in c):
                return False
        return True
    return ok


def _many(m: int) -> str:
    return "" if m == 1 else f" Es gibt {m} gleich kurze Lösungen; jede davon ist richtig."


def _given(rng: random.Random, ns: list[str], t: tuple[int | None, ...]) -> tuple[str, str]:
    """(statement, figure): a filled map, a list of minterm numbers or a truth table."""
    f = f"f({args(ns)})"
    how = rng.choice(("map", "map", "index"))
    free = [i for i, v in enumerate(t) if v is None]
    if how == "map":
        return rf"Die Funktion ${f}$ ist durch das folgende KV-Diagramm gegeben" + (" (Striche kennzeichnen Don't-Care-Belegungen)." if free else "."), block(kv_tex(ns, list(t)))
    one = ", ".join(str(i) for i, v in enumerate(t) if v == 1)
    dc = rf" Die Belegungen {', '.join(map(str, free))} treten nie auf (Don't-Care)." if free else ""
    return rf"Die Funktion ${f}$ hat genau für die Belegungen mit den Nummern {one} den Wert 1. Die Nummer einer Belegung ist der Wert der Binärzahl $({r'\,'.join(map(E.name_tex, ns))})_2$.{dc}", ""


def kv_minimize(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 4, "b": 4}, spec.get("points"))
    ns = names(rng, 4)
    t = _function(rng, 4, avoid, 6, 10, _nice(4))
    intro, fig = _given(rng, ns, t)
    parts = []
    for lab, v, word in (("a", 1, "disjunktive"), ("b", 0, "konjunktive")):
        c, m = _cover(4, t, v)
        e = E.dnf(c, ns) if v else E.knf(c, ns)
        parts.append(part(lab, p[lab], rf"Bestimmen Sie mit einem KV-Diagramm eine minimale {word} Normalform.", rf"Blöcke aus den {'Einsen' if v else 'Nullen'}:" + block(kv_tex(ns, list(t), c)) +
                          rf"$f = {E.tex(e)}$." + _many(m), [("Diagramm mit größtmöglichen Blöcken", 2), ("Normalform", 2)], 5.5, "kv_dnf" if v else "kv_knf"))
    return task("kv_minimize", "KV-Diagramme", intro, parts, {"names": ns, "table": list(t)}, fig)


def kv_dontcare(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 4, "b": 2}, spec.get("points"))
    ns = names(rng, 4)

    def ok(t: Any) -> bool:
        c, m = _cover(4, t, 1)
        c0, _ = _cover(4, tuple(int(v or 0) for v in t), 1)
        lit = [sum(x is not None for q in y for x in q) for y in (c, c0)]
        return 2 <= len(c) <= 4 and m <= 3 and lit[1] >= lit[0] + 2
    t = _function(rng, 4, avoid, 5, 8, ok, rng.randint(3, 5))
    intro, fig = _given(rng, ns, t)
    c, m = _cover(4, t, 1)
    c0, m0 = _cover(4, tuple(int(v or 0) for v in t), 1)
    lits = [sum(x is not None for q in y for x in q) for y in (c, c0)]
    pa = part("a", p["a"], "Bestimmen Sie mit einem KV-Diagramm eine minimale disjunktive Normalform. Nutzen Sie die Don't-Care-Belegungen aus.", "Blöcke aus Einsen und Strichen:" +
              block(kv_tex(ns, list(t), c)) + rf"$f = {E.tex(E.dnf(c, ns))}$." + _many(m), [("Diagramm mit größtmöglichen Blöcken", 2), ("Normalform", 2)], 5.5, "kv_dontcare")
    pb = part("b", p["b"], "Wie viele Literale spart die Lösung aus Teil a) gegenüber einer minimalen disjunktiven Normalform, bei der alle Don't-Care-Belegungen den Wert 0 erhalten?",
              block(kv_tex(ns, [int(v or 0) for v in t], c0)) + rf"Ohne Ausnutzung: $f = {E.tex(E.dnf(c0, ns))}$ mit {lits[1]} Literalen; mit Ausnutzung {lits[0]} Literale. Ersparnis: {lits[1] - lits[0]} Literale.",
              [("Form ohne Ausnutzung", 1), ("Vergleich", 1)], 4.0, "kv_savings", "a")
    return task("kv_dontcare", "KV-Diagramme mit Don't-Care-Belegungen", intro, [pa, pb], {"names": ns, "table": list(t)}, fig)


def kv_formula(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 3, "b": 3}, spec.get("points"))
    ns = names(rng, 4)

    def make() -> Any:
        e = flat(E.random_expr(rng, ns, 2, ("and", "or", "xor", "eqv", "imp")))
        t = E.table(e, ns)
        if E.variables(e) != set(ns) or not essential(e, ns) or E.literals(e) > 7 or func_key(t, 4) in avoid or not balanced(t, 4):
            return None
        c, m = _cover(4, t, 1)
        return (e, t) if 2 <= len(c) <= 5 and m <= 4 else None
    e, t = attempt(4000, make, "term")
    c, m = _cover(4, t, 1)
    pa = part("a", p["a"], rf"Tragen Sie die Funktion $f({args(ns)}) = {E.tex(e)}$ in ein KV-Diagramm ein. Beschriften Sie das Diagramm." + block(kv_tex(ns, list(t), empty=True)), block(kv_tex(ns, list(t))) +
              rf"Die Funktion hat für {sum(t)} der 16 Belegungen den Wert 1.", [("Einträge", 3)], 1.0, "kv_fill")
    pb = part("b", p["b"], "Lesen Sie eine minimale disjunktive Normalform ab.", block(kv_tex(ns, list(t), c)) + rf"$f = {E.tex(E.dnf(c, ns))}$." + _many(m),
              [("Blöcke", 2), ("Normalform", 1)], 2.5, "kv_dnf", "a")
    return task("kv_formula", "KV-Diagramme", "Eine als Term gegebene Funktion soll mit einem KV-Diagramm vereinfacht werden.", [pa, pb], {"names": ns, "term": e})


def kv_implicants(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 4, "b": 2}, spec.get("points"))
    ns = names(rng, 4)

    def ok(t: Any) -> bool:
        ones, _, _ = E.split(4, t)
        ps = E.primes(4, ones)
        ess = [c for c in ps if any(sum(E.covers(x, r) for x in ps) == 1 for r in ones if E.covers(c, r))]
        return 4 <= len(ps) <= 6 and 1 <= len(ess) < len(ps) and len(E.minimal_covers(4, ones)) <= 4
    t = _function(rng, 4, avoid, 6, 10, ok)
    ones, _, _ = E.split(4, t)
    ps, cov = E.primes(4, ones), E.minimal_covers(4, ones)
    ess = [c for c in ps if any(sum(E.covers(x, r) for x in ps) == 1 for r in ones if E.covers(c, r))]
    rows = [[f"${E.tex(E.dnf([c], ns))}$", "ja" if c in ess else "nein"] for c in ps]
    pa = part("a", p["a"], "Bestimmen Sie alle Primimplikanten und geben Sie an, welche davon essentiell sind.", block(kv_tex(ns, list(t), ps)) + block(tab(["Primimplikant", "essentiell"], rows, "lc")),
              [("Primimplikanten", 3), ("essentielle Primimplikanten", 1)], 5.5, "kv_primes")
    pb = part("b", p["b"], "Geben Sie eine minimale disjunktive Normalform an. Ist sie eindeutig?", rf"$f = {E.tex(E.dnf(cov[0], ns))}$. " +
              ("Sie ist eindeutig." if len(cov) == 1 else f"Sie ist nicht eindeutig; es gibt {len(cov)} minimale Formen."), [("Normalform", 1), ("Eindeutigkeit", 1)], 2.5, "kv_unique", "a")
    return task("kv_implicants", "Primimplikanten", rf"Die Funktion $f({args(ns)})$ ist durch das folgende KV-Diagramm gegeben.", [pa, pb], {"names": ns, "table": list(t)}, block(kv_tex(ns, list(t))))


BUILD = {f.__name__: f for f in (truth_table, bitmask, operator_properties, simplify_term, prove_identity, rewrite_operators, operator_system, canonical_forms, kv_minimize,
                                 kv_dontcare, kv_formula, kv_implicants)}
