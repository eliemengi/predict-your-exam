"""True/false statement bank of generator v3 (grammars_v1.yaml: true_false.statements).

Every family builds an original statement for a requested truth value from seeded parameters; the truth value is
recomputed by ``checks.statement_truth`` on a separate code path (brute force / truth tables). Justifications
are short reference answers (template level for the reasoning, computed for every number they contain)."""
from __future__ import annotations

import math
from typing import Any, Callable

from exampredict.generator.v3 import fmt3, mathx

Z = r"\mathbb{Z}"
Statement = dict[str, Any]


def _cyc(rng: Any, n: int, lengths: list[int]) -> list[list[int]]:
    elems = list(range(1, n + 1))
    rng.shuffle(elems)
    out, i = [], 0
    for ln in lengths:
        out.append(elems[i:i + ln])
        i += ln
    out += [[x] for x in elems[i:]]
    for c in out:                                   # canonical: smallest element first, cycles sorted
        j = c.index(min(c))
        c[:] = c[j:] + c[:j]
    return sorted(out, key=min)


def _images(cycles: list[list[int]], n: int) -> list[int]:
    img = list(range(1, n + 1))
    for c in cycles:
        for i, x in enumerate(c):
            img[x - 1] = c[(i + 1) % len(c)]
    return img


# ----------------------------------------------------------------------------------------------- FUNC
def func_affine_bijective(rng: Any, truth: bool) -> Statement:
    n = rng.choice([6, 8, 9, 10, 12])
    pool = [a for a in range(2, n) if (math.gcd(a, n) == 1) == truth]
    a, b = rng.choice(pool), rng.randrange(1, n)
    text = (rf"Die Funktion $f\colon M \to M$, $f(x) := ({a} \cdot x + {b}) \bmod {n}$, mit $M := {fmt3.zset(n)}$ "
            r"ist bijektiv.")
    if truth:
        ai = mathx.inv_mod(a, n)
        just = (rf"Wahr: $\mathrm{{ggT}}({a}, {n}) = 1$, also ist ${a}^{{-1}} = {ai}$ in ${Z}_{{{n}}}$ und "
                rf"$f^{{-1}}(y) = ({ai} \cdot (y - {b})) \bmod {n}$ ist eine Umkehrfunktion.")
    else:
        d = math.gcd(a, n)
        just = (rf"Falsch: $f(0) = {b} = f({n // d})$ (da ${a} \cdot {n // d} = {a * n // d} \equiv 0 \pmod{{{n}}}$), "
                r"also ist $f$ nicht injektiv.")
    return {"text": text, "justification": just, "data": {"n": n, "a": a, "b": b}}


def func_comp_surjective(rng: Any, truth: bool) -> Statement:
    which = "g" if truth else "f"
    text = (r"Für Funktionen $f\colon A \to B$ und $g\colon B \to C$ gilt: Ist $g \circ f$ surjektiv, so ist "
            rf"${which}$ surjektiv.")
    just = (r"Wahr: Zu $c \in C$ gibt es $a \in A$ mit $g(f(a)) = c$; dann ist $f(a) \in B$ ein Urbild von $c$ unter $g$."
            if truth else
            r"Falsch: $A = C = \{1\}$, $B = \{1, 2\}$, $f(1) = 1$, $g(1) = g(2) = 1$: $g \circ f$ ist surjektiv, "
            r"$f$ aber nicht ($2$ hat kein Urbild).")
    return {"text": text, "justification": just, "data": {"conclusion": which}}


def func_comp_injective(rng: Any, truth: bool) -> Statement:
    which = "f" if truth else "g"
    text = (r"Für Funktionen $f\colon A \to B$ und $g\colon B \to C$ gilt: Ist $g \circ f$ injektiv, so ist "
            rf"${which}$ injektiv.")
    just = (r"Wahr: Aus $f(x) = f(y)$ folgt $g(f(x)) = g(f(y))$, wegen der Injektivität von $g \circ f$ also $x = y$."
            if truth else
            r"Falsch: $A = C = \{1\}$, $B = \{1, 2\}$, $f(1) = 1$, $g(1) = g(2) = 1$: $g \circ f$ ist injektiv, "
            r"$g$ aber nicht.")
    return {"text": text, "justification": just, "data": {"conclusion": which}}


# ----------------------------------------------------------------------------------------------- PERM
def perm_power_id(rng: Any, truth: bool) -> Statement:
    n = rng.choice([6, 7, 8])
    lengths = rng.choice([[3, 2], [4, 2], [3, 4] if n >= 7 else [3, 3], [2, 2, 3] if n >= 7 else [4, 2]])
    cyc = _cyc(rng, n, lengths)
    order = math.lcm(*lengths)
    if truth:
        k = order * rng.choice([1, 2])
    else:
        k = rng.choice([v for v in (sum(lengths), max(lengths) * 2, order // 2 if order % 2 == 0 else order + 1,
                                    order + 1) if v % order != 0])
    text = rf"Für $\sigma := {fmt3.cycles_tex(cyc)} \in S_{{{n}}}$ gilt $\sigma^{{{k}}} = \mathrm{{id}}$."
    just = (rf"{'Wahr' if truth else 'Falsch'}: Die kleinste Zahl $j \geq 1$ mit $\sigma^j = \mathrm{{id}}$ ist "
            rf"$\mathrm{{kgV}}({', '.join(map(str, lengths))}) = {order}$, und $\sigma^{{{k}}} = \mathrm{{id}}$ gilt genau "
            rf"dann, wenn ${order} \mid {k}$" + ("." if truth else rf" (${k} = {k // order} \cdot {order} + {k % order}$)."))
    return {"text": text, "justification": just, "data": {"n": n, "images": _images(cyc, n), "k": k}}


def perm_self_inverse(rng: Any, truth: bool) -> Statement:
    n = rng.choice([6, 7, 8])
    lengths = [2, 2] if truth else rng.choice([[3, 2], [2, 4], [3]])
    cyc = _cyc(rng, n, lengths)
    img = _images(cyc, n)
    text = rf"Für $\sigma := {fmt3.cycles_tex(cyc)} \in S_{{{n}}}$ gilt $\sigma^{{-1}} = \sigma$."
    if truth:
        just = (r"Wahr: $\sigma$ besteht aus disjunkten Transpositionen (und Fixpunkten); jede vertauscht zwei "
                r"Elemente, also ist $\sigma \circ \sigma = \mathrm{id}$.")
    else:
        c = next(c for c in cyc if len(c) >= 3)
        just = (rf"Falsch: $(\sigma \circ \sigma)({c[0]}) = \sigma({c[1]}) = {c[2]} \neq {c[0]}$, also ist "
                r"$\sigma \circ \sigma \neq \mathrm{id}$.")
    return {"text": text, "justification": just, "data": {"n": n, "images": img}}


def perm_commute(rng: Any, truth: bool) -> Statement:
    n = rng.choice([5, 6, 7])
    el = list(range(1, n + 1))
    rng.shuffle(el)
    s = sorted(el[:2])
    t = el[2:5] if truth else [el[0]] + el[2:4]
    j = t.index(min(t))
    t = t[j:] + t[:j]
    text = (rf"Für $\sigma := ({s[0]}\;{s[1]})$ und $\tau := ({r'\;'.join(map(str, t))})$ in $S_{{{n}}}$ gilt "
            r"$\sigma \circ \tau = \tau \circ \sigma$.")
    si = _images([s], n)
    ti = _images([t], n)
    st = [si[ti[x] - 1] for x in range(n)]
    ts = [ti[si[x] - 1] for x in range(n)]
    if truth:
        just = r"Wahr: Die Zyklen sind disjunkt; disjunkte Zyklen sind vertauschbar."
    else:
        x = next(i + 1 for i in range(n) if st[i] != ts[i])
        just = (rf"Falsch: $(\sigma \circ \tau)({x}) = {st[x - 1]}$, aber $(\tau \circ \sigma)({x}) = {ts[x - 1]}$ "
                r"(Verkettung von rechts nach links).")
    return {"text": text, "justification": just, "data": {"n": n, "sigma": si, "tau": ti}}


# ----------------------------------------------------------------------------------------------- POLY
def poly_root_exists(rng: Any, truth: bool) -> Statement:
    for _ in range(200):
        p = rng.choice([3, 5, 7])
        a, b = rng.randrange(0, p), rng.randrange(1, p)
        roots = [x for x in range(p) if (x * x + a * x + b) % p == 0]
        if bool(roots) == truth:
            break
    c = [1, a, b]
    text = rf"Das Polynom $p(X) := {fmt3.poly_x(c)} \in {Z}_{{{p}}}[X]$ hat eine Nullstelle in ${Z}_{{{p}}}$."
    vals = ", ".join(f"$p({x}) = {mathx.poly_eval(c, x, p)}$" for x in range(p))
    just = (rf"Wahr: $p({roots[0]}) = {mathx.poly_eval(c, roots[0], p)}$ in ${Z}_{{{p}}}$." if truth
            else rf"Falsch: {vals}; kein Wert ist $0$.")
    return {"text": text, "justification": just, "data": {"p": p, "coeffs": c}}


def poly_degree_product(rng: Any, truth: bool) -> Statement:
    m = rng.choice([5, 7, 11] if truth else [4, 6, 8, 9, 10])
    text = (rf"Für alle Polynome $p(X), q(X) \in {Z}_{{{m}}}[X]$ mit $p(X) \neq 0$ und $q(X) \neq 0$ gilt "
            r"$\deg(p \cdot q) = \deg(p) + \deg(q)$.")
    if truth:
        just = (rf"Wahr: ${m}$ ist prim, ${Z}_{{{m}}}$ also ein Körper ohne Nullteiler; das Produkt der höchsten "
                r"Koeffizienten ist daher $\neq 0$.")
    else:
        a = next(x for x in range(2, m) if math.gcd(x, m) > 1)
        b = m // math.gcd(a, m)
        just = (rf"Falsch: $({a}X + 1) \cdot ({b}X + 1) = {(a + b) % m}X + 1$ in ${Z}_{{{m}}}[X]$, da "
                rf"${a} \cdot {b} = {a * b} \equiv 0$; Grad $1 \neq 2$." if (a + b) % m else
                rf"Falsch: $({a}X + 1) \cdot ({b}X + 1) = 1$ in ${Z}_{{{m}}}[X]$, da ${a} \cdot {b} \equiv 0$ und "
                rf"${a} + {b} \equiv 0$; Grad $0 \neq 2$.")
    return {"text": text, "justification": just, "data": {"m": m}}


def poly_divisible_by_linear(rng: Any, truth: bool) -> Statement:
    n = rng.choice([6, 8, 9, 10])
    a = rng.choice([x for x in range(2, n) if (math.gcd(x, n) == 1) == truth])
    b = rng.randrange(1, n)
    text = (rf"In ${Z}_{{{n}}}[X]$ lässt sich jedes Polynom $p(X)$ als $p(X) = m(X) \cdot q(X) + r(X)$ mit "
            rf"$\deg(r) < \deg(m)$ darstellen, wobei $m(X) := {a}X + {b}$.")
    if truth:
        just = (rf"Wahr: Der höchste Koeffizient ${a}$ ist in ${Z}_{{{n}}}$ invertierbar "
                rf"($\mathrm{{ggT}}({a}, {n}) = 1$), daher funktioniert die Polynomdivision.")
    else:
        just = (rf"Falsch: Für $p(X) = X$ müsste $q$ konstant sein, $q = c$, mit ${a} \cdot c = 1$ in ${Z}_{{{n}}}$; "
                rf"das ist wegen $\mathrm{{ggT}}({a}, {n}) = {math.gcd(a, n)}$ unmöglich.")
    return {"text": text, "justification": just, "data": {"n": n, "a": a, "b": b}}


# ----------------------------------------------------------------------------------------------- DIV
def div_bezout_exists(rng: Any, truth: bool) -> Statement:
    while True:
        a, b = rng.randrange(12, 61), rng.randrange(12, 61)
        g = math.gcd(a, b)
        if a != b and (truth or g > 1) and g < min(a, b):
            break
    c = g * rng.randrange(2, 6) if truth else g * rng.randrange(2, 6) + rng.randrange(1, g)
    text = rf"Es gibt ganze Zahlen $\alpha, \beta$ mit $\alpha \cdot {a} + \beta \cdot {b} = {c}$."
    if truth:
        g0, al, be = mathx.bezout(max(a, b), min(a, b))
        if a < b:
            al, be = be, al
        f = c // g
        just = (rf"Wahr: $\mathrm{{ggT}}({a}, {b}) = {g} = {fmt3.signed_terms([(al, str(a)), (be, str(b))])}$ "
                rf"(erweiterter Euklid); Multiplikation mit ${f}$ liefert $\alpha = {al * f}$, $\beta = {be * f}$.")
    else:
        just = (rf"Falsch: $\mathrm{{ggT}}({a}, {b}) = {g}$ teilt jede Zahl $\alpha \cdot {a} + \beta \cdot {b}$, "
                rf"aber nicht ${c}$.")
    return {"text": text, "justification": just, "data": {"a": a, "b": b, "c": c}}


def div_product_prime(rng: Any, truth: bool) -> Statement:
    n = rng.choice([7, 11, 13] if truth else [6, 9, 10, 15])
    text = rf"Für alle $x, y \in {Z}$ gilt: Aus ${n} \mid x \cdot y$ folgt ${n} \mid x$ oder ${n} \mid y$."
    if truth:
        just = rf"Wahr: ${n}$ ist eine Primzahl; ein Primteiler eines Produkts teilt einen der Faktoren."
    else:
        d = next(x for x in range(2, n) if n % x == 0)
        just = rf"Falsch: ${n} \mid {d} \cdot {n // d} = {n}$, aber ${n} \nmid {d}$ und ${n} \nmid {n // d}$."
    return {"text": text, "justification": just, "data": {"n": n}}


def div_sum_rule(rng: Any, truth: bool) -> Statement:
    d = rng.choice([3, 4, 6, 7, 9])
    if truth:
        text = rf"Für alle $x, y \in {Z}$ gilt: Aus ${d} \mid (x + y)$ und ${d} \mid x$ folgt ${d} \mid y$."
        just = (rf"Wahr: $x + y = k \cdot {d}$ und $x = l \cdot {d}$ mit $k, l \in {Z}$, also "
                rf"$y = (k - l) \cdot {d}$.")
    else:
        text = rf"Für alle $x, y \in {Z}$ gilt: Aus ${d} \mid (x + y)$ folgt ${d} \mid x$ und ${d} \mid y$."
        just = rf"Falsch: ${d} \mid 1 + {d - 1}$, aber ${d} \nmid 1$."
    return {"text": text, "justification": just, "data": {"d": d, "form": "and_x" if truth else "sum_only"}}


# ----------------------------------------------------------------------------------------------- MOD
def mod_invertible(rng: Any, truth: bool) -> Statement:
    m = rng.choice([x for x in range(12, 41) if truth or any(x % d == 0 for d in range(2, x))])
    a = rng.choice([x for x in range(2, m) if (math.gcd(x, m) == 1) == truth])
    text = rf"Die Restklasse $[{a}]$ ist in ${Z}_{{{m}}}$ invertierbar."
    if truth:
        just = rf"Wahr: $\mathrm{{ggT}}({a}, {m}) = 1$; es ist $[{a}]^{{-1}} = [{mathx.inv_mod(a, m)}]$."
    else:
        g = math.gcd(a, m)
        just = (rf"Falsch: $\mathrm{{ggT}}({a}, {m}) = {g}$; $[{a}] \odot [{m // g}] = [{a * m // g}] = [0]$, "
                rf"also ist $[{a}]$ ein Nullteiler.")
    return {"text": text, "justification": just, "data": {"m": m, "a": a}}


def mod_solution_count(rng: Any, truth: bool) -> Statement:
    while True:
        m = rng.randrange(12, 31)
        t = rng.choice([2, 3, 4])
        cand = [a for a in range(2, m) if math.gcd(a, m) == t]
        if cand:
            break
    a = rng.choice(cand)
    b = t * rng.randrange(1, m // t)
    actual = t
    claim = t if truth else rng.choice([1, t + 1 if t + 1 != m else 1])
    count = "eine Lösung" if claim == 1 else f"${claim}$ Lösungen"
    text = rf"Die Gleichung $[{a}] \odot x = [{b % m}]$ hat in ${Z}_{{{m}}}$ genau {count}."
    just = (rf"{'Wahr' if truth else 'Falsch'}: $\mathrm{{ggT}}({a}, {m}) = {t}$ teilt ${b % m}$, daher gibt es genau "
            rf"${actual}$ Lösungen (sie unterscheiden sich um Vielfache von ${m // t}$).")
    return {"text": text, "justification": just, "data": {"m": m, "a": a, "b": b % m, "claim": claim}}


def mod_power(rng: Any, truth: bool) -> Statement:
    p = rng.choice([5, 7, 11, 13])
    a = rng.randrange(2, p)
    k = rng.randrange(3 * (p - 1), 10 * (p - 1))
    r = pow(a, k, p)
    claim = r if truth else rng.choice([x for x in range(1, p) if x != r])
    e = k % (p - 1)
    text = rf"In ${Z}_{{{p}}}$ gilt $[{a}]^{{{k}}} = [{claim}]$."
    just = (rf"{'Wahr' if truth else 'Falsch'}: Nach Fermat ist $[{a}]^{{{p - 1}}} = [1]$, also "
            rf"$[{a}]^{{{k}}} = [{a}]^{{{e}}} = [{r}]$ (${k} = {k // (p - 1)} \cdot {p - 1} + {e}$).")
    return {"text": text, "justification": just, "data": {"p": p, "a": a, "k": k, "claim": claim}}


# ----------------------------------------------------------------------------------------------- ALG
def alg_units_group(rng: Any, truth: bool) -> Statement:
    m = rng.choice([5, 7, 11] if truth else [6, 8, 9, 10])
    text = rf"$({Z}_{{{m}}} \setminus \{{[0]\}}, \odot)$ ist eine Gruppe."
    if truth:
        just = (rf"Wahr: ${m}$ ist prim; jedes $[a] \neq [0]$ ist teilerfremd zu ${m}$ und damit invertierbar, und "
                r"Produkte von Elementen $\neq [0]$ sind $\neq [0]$ (keine Nullteiler).")
    else:
        d = next(x for x in range(2, m) if m % x == 0)
        just = (rf"Falsch: $[{d}] \odot [{m // d}] = [0]$ liegt nicht in der Menge; die Verknüpfung ist nicht "
                "abgeschlossen.")
    return {"text": text, "justification": just, "data": {"m": m}}


def alg_functions_monoid(rng: Any, truth: bool) -> Statement:
    k = rng.choice([2, 3])
    kind = "bijective" if truth else "all"
    S = fmt3.zset(k, 1)
    text = (rf"Die Menge aller {'bijektiven ' if truth else ''}Funktionen $f\colon {S} \to {S}$ bildet mit der "
            r"Komposition $\circ$ eine Gruppe.")
    just = (r"Wahr: Die Komposition bijektiver Funktionen ist bijektiv und assoziativ, $\mathrm{id}$ ist neutral, und "
            r"jede bijektive Funktion hat eine Umkehrfunktion." if truth else
            r"Falsch: Die konstante Funktion $f(x) = 1$ hat kein Inverses, denn $f \circ g$ ist für jedes $g$ "
            r"konstant und damit $\neq \mathrm{id}$ (es liegt nur ein Monoid vor).")
    return {"text": text, "justification": just, "data": {"k": k, "kind": kind}}


def alg_neutral_unique(rng: Any, truth: bool) -> Statement:
    if truth:
        text = r"In jedem Monoid $(M, \ast)$ gibt es genau ein neutrales Element."
        just = r"Wahr: Sind $e$ und $e'$ neutral, so gilt $e = e \ast e' = e'$."
    else:
        text = r"In jeder Halbgruppe $(H, \ast)$ gibt es ein neutrales Element."
        just = (r"Falsch: $H = \{0, 1\}$ mit $a \ast b := 0$ ist assoziativ, aber $e \ast 1 = 0 \neq 1$ für jedes "
                r"$e \in H$.")
    return {"text": text, "justification": just, "data": {"form": "monoid_unique" if truth else "semigroup_exists"}}


# ----------------------------------------------------------------------------------------------- LOGIC / SETS
NEGATIONS = {  # (formula, candidate negation, is correct)
    "AE": (r"\forall x \in M\; \exists y \in M: P(x, y)", {
        True: r"\exists x \in M\; \forall y \in M: \neg P(x, y)",
        False: r"\forall x \in M\; \exists y \in M: \neg P(x, y)"}),
    "EA": (r"\exists x \in M\; \forall y \in M: P(x, y)", {
        True: r"\forall x \in M\; \exists y \in M: \neg P(x, y)",
        False: r"\exists x \in M\; \exists y \in M: \neg P(x, y)"}),
}


def logic_negation(rng: Any, truth: bool) -> Statement:
    form = rng.choice(sorted(NEGATIONS))
    phi, cands = NEGATIONS[form]
    text = rf"Die Verneinung von ${phi}$ ist ${cands[truth]}$."
    just = (r"Wahr: Beim Verneinen werden $\forall$ und $\exists$ vertauscht und die Aussage $P$ verneint." if truth
            else rf"Falsch: Die Verneinung lautet ${cands[True]}$ (beide Quantoren werden vertauscht).")
    return {"text": text, "justification": just, "data": {"form": form, "candidate": truth}}


TAUTOLOGIES = {
    "contraposition": (r"(A \Rightarrow B) \Leftrightarrow (\neg B \Rightarrow \neg A)", True),
    "implication_or": (r"(A \Rightarrow B) \Leftrightarrow (\neg A \lor B)", True),
    "de_morgan_or": (r"\neg (A \lor B) \Leftrightarrow (\neg A \land \neg B)", True),
    "converse": (r"(A \Rightarrow B) \Leftrightarrow (B \Rightarrow A)", False),
    "wrong_de_morgan": (r"\neg (A \land B) \Leftrightarrow (\neg A \land \neg B)", False),
    "inverse": (r"(A \Rightarrow B) \Leftrightarrow (\neg A \Rightarrow \neg B)", False),
}


def logic_tautology(rng: Any, truth: bool) -> Statement:
    key = rng.choice(sorted(k for k, (_, t) in TAUTOLOGIES.items() if t == truth))
    f = TAUTOLOGIES[key][0]
    text = rf"Die Aussage ${f}$ ist eine Tautologie."
    just = (r"Wahr: Beide Seiten haben für alle vier Belegungen von $A, B$ denselben Wahrheitswert." if truth
            else r"Falsch: Für " + {"converse": r"$A$ falsch, $B$ wahr", "wrong_de_morgan": r"$A$ wahr, $B$ falsch",
                                    "inverse": r"$A$ falsch, $B$ wahr"}[key]
            + r" haben beide Seiten verschiedene Wahrheitswerte.")
    return {"text": text, "justification": just, "data": {"formula": key}}


def sets_element_subset(rng: Any, truth: bool) -> Statement:
    a, b = rng.sample(range(1, 10), 2)
    M_tex = rf"M := \{{{a}, \{{{a}\}}, \{{{a}, {b}\}}\}}"
    options = [  # (relation tex, truth)
        (rf"\{{{a}\}} \subseteq M", True), (rf"\{{{a}, {b}\}} \in M", True), (rf"\{{\{{{a}\}}\}} \subseteq M", True),
        (rf"\{{{a}, {b}\}} \subseteq M", False), (rf"{b} \in M", False), (rf"\{{{b}\}} \in M", False),
    ]
    rel = rng.choice([o for o in options if o[1] == truth])[0]
    text = rf"Für ${M_tex}$ gilt ${rel}$."
    just = (rf"{'Wahr' if truth else 'Falsch'}: Die Elemente von $M$ sind ${a}$, $\{{{a}\}}$ und $\{{{a}, {b}\}}$; "
            r"eine Teilmenge besteht nur aus Elementen von $M$.")
    return {"text": text, "justification": just, "data": {"a": a, "b": b, "relation": options.index(
        next(o for o in options if o[0] == rel))}}


IDENTITIES = {
    "diff_union": (r"A \setminus (B \cup C) = (A \setminus B) \cap (A \setminus C)", True),
    "distributive": (r"A \cap (B \cup C) = (A \cap B) \cup (A \cap C)", True),
    "diff_inter_wrong": (r"A \setminus (B \cap C) = (A \setminus B) \cap (A \setminus C)", False),
    "assoc_wrong": (r"(A \cup B) \setminus C = A \cup (B \setminus C)", False),
}


def sets_identity(rng: Any, truth: bool) -> Statement:
    key = rng.choice(sorted(k for k, (_, t) in IDENTITIES.items() if t == truth))
    text = rf"Für alle Mengen $A, B, C$ gilt ${IDENTITIES[key][0]}$."
    just = (r"Wahr: Ein Element liegt genau dann links, wenn es rechts liegt (Elementvergleich)." if truth else
            {"diff_inter_wrong": r"Falsch: $A = B = \{1\}$, $C = \emptyset$: links $\{1\}$, rechts $\emptyset$.",
             "assoc_wrong": r"Falsch: $A = C = \{1\}$, $B = \emptyset$: links $\emptyset$, rechts $\{1\}$."}[key])
    return {"text": text, "justification": just, "data": {"identity": key}}


# ----------------------------------------------------------------------------------------------- LA
def la_affine_line(rng: Any, truth: bool) -> Statement:
    p = rng.choice([3, 5, 7])
    a, b = rng.randrange(1, p), rng.randrange(1, p)
    c = 0 if truth else rng.randrange(1, p)
    text = (rf"$U := \{{\vec x \in {Z}_{{{p}}}^{{2}} \mid {a} x_1 + {b} x_2 = {c}\}}$ ist ein Unterraum von "
            rf"${Z}_{{{p}}}^{{2}}$.")
    just = (rf"Wahr: $\vec 0 \in U$, und mit $\vec x, \vec y \in U$, $\lambda \in {Z}_{{{p}}}$ gilt "
            rf"${a}(x_1 + y_1) + {b}(x_2 + y_2) = 0$ sowie ${a} \lambda x_1 + {b} \lambda x_2 = 0$." if truth else
            rf"Falsch: $\vec 0 \notin U$, da ${a} \cdot 0 + {b} \cdot 0 = 0 \neq {c}$.")
    return {"text": text, "justification": just, "data": {"p": p, "a": a, "b": b, "c": c}}


def la_scalar_zero(rng: Any, truth: bool) -> Statement:
    if truth:
        text = (r"In jedem Vektorraum $V$ über einem Körper $K$ gilt $0 \cdot \vec v = \vec 0$ für alle "
                r"$\vec v \in V$.")
        just = (r"Wahr: $0 \cdot \vec v = (0 + 0) \cdot \vec v = 0 \cdot \vec v + 0 \cdot \vec v$; Addition von "
                r"$-(0 \cdot \vec v)$ liefert $\vec 0 = 0 \cdot \vec v$.")
    else:
        text = (r"Ist $V$ ein Vektorraum über einem Körper $K$ und gilt $\lambda \cdot \vec v = \vec 0$ für "
                r"$\lambda \in K$ und $\vec v \in V$, so ist $\lambda = 0$.")
        just = r"Falsch: Für $\vec v = \vec 0$ gilt $1 \cdot \vec 0 = \vec 0$, aber $1 \neq 0$."
    return {"text": text, "justification": just, "data": {"form": "zero_times" if truth else "lambda_zero"}}


def la_multiples_count(rng: Any, truth: bool) -> Statement:
    p, dim = rng.choice([(3, 3), (5, 2), (5, 3), (7, 2)])
    v = [0] * dim
    while v.count(0) == dim:
        v = [rng.randrange(0, p) for _ in range(dim)]
    claim = p if truth else rng.choice([p - 1, p ** dim])
    text = (rf"Für $\vec v := {fmt3.vec(v)} \in {Z}_{{{p}}}^{{{dim}}}$ hat die Menge "
            rf"$\{{t \cdot \vec v \mid t \in {Z}_{{{p}}}\}}$ genau ${claim}$ Elemente.")
    just = (rf"{'Wahr' if truth else 'Falsch'}: Für $s \neq t$ ist $(s - t) \cdot \vec v \neq \vec 0$, da "
            rf"$\vec v \neq \vec 0$ und ${Z}_{{{p}}}$ ein Körper ist; die Menge hat also genau ${p}$ Elemente.")
    return {"text": text, "justification": just, "data": {"p": p, "v": v, "claim": claim}}


def la_union(rng: Any, truth: bool) -> Statement:
    p = rng.choice([2, 3, 5])
    op = r"\cap" if truth else r"\cup"
    word = "Durchschnitt" if truth else "Vereinigung"
    text = (rf"Der {word} $U_1 {op} U_2$ zweier Unterräume $U_1, U_2$ von ${Z}_{{{p}}}^{{2}}$ ist stets ein "
            r"Unterraum.")
    just = (r"Wahr: $\vec 0$ liegt in beiden; Summen und Vielfache von Vektoren aus beiden Unterräumen liegen in "
            r"beiden." if truth else
            rf"Falsch: $U_1 = \{{t \cdot \vec e_1\}}$, $U_2 = \{{t \cdot \vec e_2\}}$ ($t \in {Z}_{{{p}}}$); "
            r"$\vec e_1 + \vec e_2$ liegt in keinem der beiden.")
    return {"text": text, "justification": just, "data": {"p": p, "op": "cap" if truth else "cup"}}


FAMILIES: dict[str, Callable[[Any, bool], Statement]] = {
    f.__name__: f for f in (func_affine_bijective, func_comp_surjective, func_comp_injective, perm_power_id,
                            perm_self_inverse, perm_commute, poly_root_exists, poly_degree_product,
                            poly_divisible_by_linear, div_bezout_exists, div_product_prime, div_sum_rule,
                            mod_invertible, mod_solution_count, mod_power, alg_units_group, alg_functions_monoid,
                            alg_neutral_unique, logic_negation, logic_tautology, sets_element_subset, sets_identity,
                            la_affine_line, la_scalar_zero, la_multiples_count, la_union)}
