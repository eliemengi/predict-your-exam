"""Task families of the final examination outside linear algebra: permutations, residue classes, algebraic
structures, polynomials and the single-choice task."""
from __future__ import annotations

import math
import random
from typing import Any

from exampredict.generator.final.core import FinalTask, Part, family
from exampredict.generator.v2 import fmt


# --------------------------------------------------------------------------- permutations
def _cycle_type(rng: random.Random, n: int) -> list[int]:
    types = {7: [[4, 3], [3, 2, 2], [5, 2], [4, 2, 1]], 8: [[5, 3], [4, 3, 1], [3, 3, 2], [4, 2, 2], [6, 2]]}
    return rng.choice(types[n])


def _perm(rng: random.Random, n: int) -> list[int]:
    elems = list(range(1, n + 1))
    rng.shuffle(elems)
    img, i = [0] * n, 0
    for k in _cycle_type(rng, n):
        c = elems[i:i + k]
        for a, b in zip(c, c[1:] + c[:1]):
            img[a - 1] = b
        i += k
    return img


@family("permutation", {
    "basic10": ({"PERM": 10}, {"perm.cycles", "perm.sign", "perm.powers"}, 9),
    "compose14": ({"PERM": 14}, {"perm.cycles", "perm.sign", "perm.powers"}, 12),
    "matrix13": ({"PERM": 13}, {"perm.cycles", "perm.sign", "perm.powers", "perm.matrix"}, 11)})
def permutation(rng: random.Random, form: str) -> FinalTask:
    n = rng.choice([7, 8])
    s = _perm(rng, n)
    dom = list(range(1, n + 1))
    cyc = fmt.canonical_cycles(s)
    lens = [len(c) for c in cyc]
    ntr = sum(k - 1 for k in lens)
    sign = -1 if ntr % 2 else 1
    order = math.lcm(*lens)
    # (a1 a2 ... ak) = (a1 ak) ... (a1 a3)(a1 a2), read from right to left
    trans = [(c[0], x) for c in cyc for x in reversed(c[1:])]
    tr_tex = r" \circ ".join(rf"({a}\;{b})" for a, b in trans)
    long = [str(k) for k in lens if k > 1]
    parts = [
        Part(2, r"Schreiben Sie $\sigma$ als Produkt disjunkter Zyklen.",
             [rf"$\sigma = {fmt.cycles_tex(cyc)}$"], [(2, "vollständige Zyklenzerlegung")],
             {"cycles": cyc}, [fmt.cycles_tex(cyc)], "PERM", "exhaustive"),
        Part(2, r"Ist $\sigma$ gerade oder ungerade? Berechnen Sie dazu $\operatorname{sign}(\sigma)$.",
             [r"Ein Zyklus der Länge $k$ lässt sich mit $k-1$ Transpositionen schreiben. Insgesamt sind es "
              rf"${' + '.join(str(k - 1) for k in lens if k > 1)} = {ntr}$ Transpositionen, also "
              rf"$\operatorname{{sign}}(\sigma) = (-1)^{{{ntr}}} = {sign}$."],
             [(1, "Zahl der Transpositionen oder Fehlstände"), (1, "Vorzeichen")],
             {"sign": sign}, [rf"(-1)^{{{ntr}}} = {sign}"], "PERM", "exhaustive"),
        Part(3, r"Zerlegen Sie $\sigma$ in Zweierzyklen und achten Sie auf deren Reihenfolge.",
             [rf"Eine mögliche Darstellung (von rechts nach links gelesen) ist $\sigma = {tr_tex}$. "
              "Andere richtige Zerlegungen zählen ebenso."],
             [(2, "Zyklen richtig in Transpositionen zerlegt"), (1, "Reihenfolge der Verkettung")],
             {"transpositions": trans}, [tr_tex], "PERM", "exhaustive"),
        Part(3, r"Ermitteln Sie die Ordnung von $\sigma$, "
                rf"also das kleinste $k \in \mathbb{{N}}$ mit $\sigma^k = \mathrm{{id}}_{{{n}}}$.",
             [r"Ein Zyklus der Länge $\ell$ ergibt genau dann die Identität, wenn $\ell$ den Exponenten teilt. Gesucht "
              rf"ist deshalb $k = \operatorname{{kgV}}({', '.join(long)}) = {order}$."],
             [(2, "Zusammenhang mit den Zykluslängen"), (1, "Ergebnis")],
             {"order": order}, [rf"= {order}$"], "PERM", "exhaustive")]
    if form == "compose14":
        t = _perm(rng, n)
        comp = [s[t[x - 1] - 1] for x in dom]
        inv = [s.index(x) + 1 for x in dom]
        parts.append(Part(4, rf"Es sei außerdem $\tau := {fmt.two_line(dom, t)} \in S_{{{n}}}$. Geben Sie "
                             r"$\sigma^{-1}$ und $\sigma \circ \tau$ in Tabellenschreibweise an.",
                          [rf"$\sigma^{{-1}} = {fmt.two_line(dom, inv)}, \qquad \sigma \circ \tau = "
                           rf"{fmt.two_line(dom, comp)}$",
                           rf"Beispiel: $(\sigma \circ \tau)(1) = \sigma(\tau(1)) = \sigma({t[0]}) = {comp[0]}$."],
                          [(2, r"$\sigma^{-1}$"), (2, r"$\sigma \circ \tau$ (zuerst $\tau$, dann $\sigma$)")],
                          {"inverse": inv, "tau": t, "composition": comp},
                          [fmt.two_line(dom, inv), fmt.two_line(dom, comp)], "PERM", "exhaustive"))
    if form == "matrix13":
        cols = ", ".join(rf"\vec e_{{{s[j]}}}" for j in range(n))
        parts.append(Part(3, r"Geben Sie die Permutationsmatrix $P_\sigma$ mit $P_\sigma\,\vec e_j = \vec e_{\sigma(j)}$ "
                             r"in Spaltendarstellung an (mit den kartesischen Basisvektoren $\vec e_j$).",
                          [rf"Die $j$-te Spalte ist $\vec e_{{\sigma(j)}}$: $P_\sigma = \left({cols}\right)$."],
                          [(1, "Spalten als Bilder der Basisvektoren"), (2, "alle Spalten richtig")],
                          {"columns": s[:]}, [cols], "PERM", "exhaustive"))
    return FinalTask("permutation", form, "Permutationen",
                     rf"Gegeben sei die Permutation \[\sigma := {fmt.two_line(dom, s)} \in S_{{{n}}}.\]", parts,
                     {"n": n, "sigma": s}, [s])


# --------------------------------------------------------------------------- residue classes
def _power_part(rng: random.Random) -> tuple[Part, dict[str, Any]]:
    while True:
        p = rng.choice([11, 13, 17, 19])
        base = rng.randint(p + 2, 9 * p)
        e = rng.randint(400, 2600)
        b, r = base % p, e % (p - 1)
        res = pow(b, r, p)
        if b not in (0, 1, p - 1) and 3 <= r <= 11 and res not in (0, 1):
            break
    steps, acc, sq, k = [], None, b, 1
    pows = {1: b}
    while 2 * k <= r:
        prev = sq
        sq, k = sq * sq % p, 2 * k
        pows[k] = sq
        steps.append(rf"{b}^{{{k}}} \equiv {prev}^2 = {prev * prev} \equiv {sq}")
    used = [k for k in sorted(pows, reverse=True) if r & k]
    acc = 1
    for k in used:
        acc = acc * pows[k] % p
    prod = r" \cdot ".join(str(pows[k]) for k in used)
    split = r" \cdot ".join(rf"{b}^{{{k}}}" if k > 1 else str(b) for k in used)
    q = e // (p - 1)
    text = (rf"Berechnen Sie $\;{base}^{{{e}}} \bmod {p}\;$ als eindeutigen Wert zwischen $0$ und ${p - 1}$. "
            "Dokumentieren Sie den Rechenweg.")
    final = rf"\equiv {res} \pmod{{{p}}}$"
    sol = [rf"Basis reduzieren: ${base} \equiv {b} \pmod{{{p}}}$. Da ${p}$ prim ist und ${p} \nmid {b}$, gilt nach Fermat "
           rf"${b}^{{{p - 1}}} \equiv 1 \pmod{{{p}}}$. Mit ${e} = {q} \cdot {p - 1} + {r}$ folgt "
           rf"${base}^{{{e}}} \equiv {b}^{{{r}}}$.",
           rf"Wiederholtes Quadrieren: ${',\\quad '.join(steps)}$. Also ${b}^{{{r}}} = {split} \equiv {prod} {final}, "
           rf"d.\,h. ${base}^{{{e}}} \bmod {p} = {res}$."]
    return Part(5, text, sol, [(1, "Basis reduziert"), (2, "Exponent mit Fermat reduziert"), (2, "Potenz berechnet")],
                {"value": res}, [rf"\bmod {p} = {res}$"], "NUMBER"), {"p": p, "base": base, "e": e}


def _inverse_part(rng: random.Random) -> tuple[Part, dict[str, Any], int]:
    while True:
        m = rng.randint(40, 99)
        a = rng.randint(12, m - 10)
        if math.gcd(a, m) == 1 and 3 <= len(fmt.euclid_table_rows(m, a)) <= 5:
            break
    inv = pow(a, -1, m)
    rows = fmt.euclid_table_rows(m, a)
    al, be = next((r[4], r[5]) for r in rows if r[3] == 1)
    fix = "" if be == inv else rf" = [{inv}]"
    sol = [r"Erweiterter euklidischer Algorithmus: \[" + fmt.euclid_table(m, a) + r"\]",
           rf"Daraus $1 = {fmt.num(al)} \cdot {m} + {fmt.num(be)} \cdot {a}$, also "
           rf"$[{a}] \odot [{be}] = [1]$ und $[{a}]^{{-1}} = [{be}]{fix}$ in ${fmt.Z(m)}$."]
    return Part(6, rf"Gesucht ist $[{a}]^{{-1}}$ in ${fmt.Z(m)}$. Stellen Sie dazu $1$ mit dem erweiterten euklidischen Algorithmus als "
                   rf"Vielfachsumme dar. Der Repräsentant der Antwort soll in "
                   rf"$\{{0, \dots, {m - 1}\}}$ liegen.", sol,
                [(3, "Algorithmus"), (2, "Darstellung der Eins"), (1, "Repräsentant im geforderten Bereich")],
                {"inverse": inv}, [f"[{inv}]"], "NUMBER"), {"m": m, "a": a}, inv


@family("residue", {
    "short11": ({"NUMBER": 11}, {"number.fermat", "number.bezout", "number.inverse", "number.residue"}, 11),
    "medium16": ({"NUMBER": 16}, {"number.fermat", "number.bezout", "number.inverse", "number.residue"}, 15),
    "long20": ({"NUMBER": 20}, {"number.fermat", "number.bezout", "number.inverse", "number.residue"}, 18)})
def residue(rng: random.Random, form: str) -> FinalTask:
    p1, f1 = _power_part(rng)
    p2, f2, inv = _inverse_part(rng)
    parts, facts = [p1, p2], {"power": f1, "inverse": f2}
    if form == "long20":
        m, a = f2["m"], f2["a"]
        b, c = rng.randint(3, m - 1), rng.randint(3, m - 1)
        while b == c:
            c = rng.randint(3, m - 1)
        d = (c - b) % m
        x = d * inv % m
        parts.append(Part(4, rf"Bestimmen Sie alle $x \in {fmt.Z(m)}$ mit $[{a}] \odot x \oplus [{b}] = [{c}]$.",
                          [rf"$[{a}] \odot x = [{c}] \ominus [{b}] = [{d}]$. Multiplikation mit $[{a}]^{{-1}} = [{inv}]$ "
                           rf"ergibt $x = [{inv}] \odot [{d}] = [{inv * d}] = [{x}]$. Weil $[{a}]$ invertierbar ist, "
                           "ist das die einzige Lösung."],
                          [(1, "Umstellen"), (2, "Multiplikation mit dem Inversen"), (1, "Eindeutigkeit")],
                          {"x": x}, [f"[{x}]"], "NUMBER", "exhaustive"))
        facts["linear"] = {"m": m, "a": a, "b": b, "c": c}
    if form in ("medium16", "long20"):
        n = rng.choice([10, 12, 14, 15, 18])
        zd = [k for k in range(1, n) if math.gcd(k, n) > 1]
        un = [k for k in range(1, n) if math.gcd(k, n) == 1]
        u = zd[0]
        w = n // math.gcd(u, n)
        parts.append(Part(5, rf"Geben Sie alle Nullteiler von ${fmt.Z(n)}$ an. Ist $({fmt.Z(n)}, \oplus, \odot)$ ein "
                             "Körper? Begründen Sie in einem Satz.",
                          [rf"$[k] \neq [0]$ ist genau dann Nullteiler, wenn $\operatorname{{ggT}}(k, {n}) > 1$ ist: "
                           rf"${fmt.rc_set(zd)}$.",
                           rf"Kein Körper: Nullteiler haben kein multiplikatives Inverses, z.\,B. "
                           rf"$[{u}] \odot [{w}] = [0]$."],
                          [(3, "alle Nullteiler"), (2, "Entscheidung mit Begründung")],
                          {"zero_divisors": zd, "units": un, "field": False}, [fmt.rc_set(zd)], "NUMBER",
                          "exhaustive"))
        facts["zero_divisors"] = {"n": n}
    return FinalTask("residue", form, "Teilbarkeit und Restklassen", "", parts, facts,
                     [[f1["base"], f1["e"], f1["p"]]])


# --------------------------------------------------------------------------- algebraic structures
@family("structure", {"group12": ({"ALG": 12}, {"alg.groups"}, 11), "group9": ({"ALG": 9}, {"alg.groups"}, 8)})
def structure(rng: random.Random, form: str) -> FinalTask:
    k = rng.choice([2, 3, 4, 5])
    exc = rf"-\tfrac{{1}}{{{k}}}"
    a0 = rng.choice([1, 2, 3])
    parts = [
        Part(3, r"Bestimmen Sie das neutrale Element $e$ von $(M, \ast)$.",
             [rf"Ansatz $a \ast e = a$ für alle $a \in M$: $a + e + {k}ae = a \Leftrightarrow e\,(1 + {k}a) = 0$. Wegen "
              rf"$a \neq {exc}$ ist $1 + {k}a \neq 0$, also $e = 0$. Da $\ast$ kommutativ ist, gilt auch $e \ast a = a$."],
             [(2, "Ansatz und Umformung"), (1, "Ergebnis")], {"neutral": 0}, ["e = 0"], "ALG"),
        Part(4, r"Bestimmen Sie zu jedem $a \in M$ das inverse Element. "
                rf"Geben Sie außerdem das Inverse von $a = {a0}$ konkret an.",
             [rf"Ansatz $a \ast b = 0$: $a + b + {k}ab = 0 \Leftrightarrow b\,(1 + {k}a) = -a \Leftrightarrow "
              rf"b = -\dfrac{{a}}{{1 + {k}a}}$. Der Nenner ist nicht $0$, weil $a \neq {exc}$ gilt.",
              rf"Für $a = {a0}$ ist $b = -\tfrac{{{a0}}}{{{1 + k * a0}}}$."],
             [(2, "Ansatz"), (1, "Formel mit Begründung des Nenners"), (1, "konkreter Wert")],
             {"inverse_of": a0, "value": [-a0, 1 + k * a0]}, [rf"-\tfrac{{{a0}}}{{{1 + k * a0}}}"], "ALG")]
    if form == "group12":
        parts.append(Part(3, r"Zeigen Sie durch Rechnung, dass $\ast$ assoziativ ist.",
                          [rf"$(a \ast b) \ast c = (a + b + {k}ab) + c + {k}(a + b + {k}ab)c "
                           rf"= a + b + c + {k}ab + {k}ac + {k}bc + {k * k}abc$",
                           rf"$a \ast (b \ast c) = a + (b + c + {k}bc) + {k}a(b + c + {k}bc) "
                           rf"= a + b + c + {k}ab + {k}ac + {k}bc + {k * k}abc$. Beide Ausdrücke sind gleich."],
                          [(1, "linke Seite"), (1, "rechte Seite"), (1, "Vergleich")], {"associative": True},
                          [rf"{k * k}abc"], "ALG"))
    parts.append(Part(2, r"Welche Struktur der Gruppenhierarchie ist $(M, \ast)$? Nennen Sie die dafür nötigen "
                         "Eigenschaften" + ("." if form == "group12" else r"; die Assoziativität dürfen Sie verwenden."),
                      [r"$(M, \ast)$ ist abgeschlossen und assoziativ, hat ein neutrales Element und zu jedem Element ein "
                       "Inverses. Außerdem ist sie kommutativ. Es handelt sich also um eine abelsche (kommutative) Gruppe."],
                      [(1, "Struktur"), (1, "Eigenschaften")], {"structure": "abelian_group"}, ["abelsche"], "ALG",
                      "template"))
    return FinalTask("structure", form, "Algebraische Strukturen",
                     rf"Auf der Menge $M := \mathbb{{R}} \setminus \left\{{ {exc} \right\}}$ sei die Verknüpfung "
                     rf"$a \ast b := a + b + {k}ab$ gegeben. Die Abgeschlossenheit von $M$ unter $\ast$ "
                     "ist vorausgesetzt.", parts, {"k": k, "a0": a0})


@family("unit_group", {"table8": ({"ALG": 8}, {"alg.groups", "number.inverse"}, 7)})
def unit_group(rng: random.Random, form: str) -> FinalTask:
    n = rng.choice([5, 8, 10, 12])
    el = [k for k in range(1, n) if math.gcd(k, n) == 1]
    table = {(fmt.rc(a), fmt.rc(b)): fmt.rc(a * b % n) for a in el for b in el}
    names = [fmt.rc(a) for a in el]
    inv = {a: next(b for b in el if a * b % n == 1) for a in el}
    inv_tex = r",\quad ".join(rf"[{a}]^{{-1}} = [{b}]" for a, b in inv.items())
    parts = [Part(2, rf"Geben Sie alle Elemente von ${fmt.Z(n)}^*$ an.",
                  [rf"Invertierbar sind genau die zu ${n}$ teilerfremden Klassen: ${fmt.Z(n)}^* = {fmt.rc_set(el)}$."],
                  [(2, "alle Elemente")], {"elements": el}, [fmt.rc_set(el)], "ALG", "exhaustive"),
             Part(4, rf"Stellen Sie die Verknüpfungstafel von $({fmt.Z(n)}^*, \odot)$ auf.",
                  ["Verknüpfungstafel:", r"\[" + fmt.op_table(names, table, r"\odot") + r"\]"], [(4, "Tafel vollständig")],
                  {"table": [[a * b % n for b in el] for a in el]}, [], "ALG", "exhaustive"),
             Part(2, "Lesen Sie aus der Tafel zu jedem Element das inverse Element ab.", [rf"${inv_tex}$"],
                  [(2, "alle Inversen")], {"inverses": [inv[a] for a in el]}, [inv_tex], "ALG", "exhaustive")]
    return FinalTask("unit_group", form, "Einheitengruppe", "", parts, {"n": n})


# --------------------------------------------------------------------------- polynomials
def _bits(c: list[int]) -> str:
    return "".join(str(int(x)) for x in c)


def _scheme(rows: list[tuple[int, list[int], str, str, str]], width: int) -> str:
    """Written calculation with equally wide digit columns. Row: (first column, digits, left mark, right mark, rule);
    the marks take no width, the rule ('' or 'full' or 'part') is drawn below the row."""
    out = []
    for start, vals, left, right, rule in rows:
        cells = [""] * width
        for j, v in enumerate(vals):
            cells[start + j] = str(int(v))
        if left:
            cells[start] = rf"\llap{{${left}$}}" + cells[start]
        if right:
            cells[start + len(vals) - 1] += rf"\rlap{{${right}$}}"
        line = " & ".join(cells) + r" \\"
        if rule:
            line += r" \hline" if rule == "full" else rf" \cline{{{start + 1}-{start + len(vals)}}}"
        out.append(line)
    return r"\[\arraycolsep=3pt\begin{array}{" + "c" * width + "} " + " ".join(out) + r"\end{array}\]"


def _division_z2(p: list[int], m: list[int]) -> str:
    _, _, steps = fmt.long_division(p, m, 2)
    rows: list[tuple[int, list[int], str, str, str]] = [(0, p, "", "", "")]
    for st in steps:
        rows.append((st["col"], st["sub"], "-\\;", "", "part"))
        rows.append((st["col"] + 1, st["after"], "", "", ""))
    return _scheme(rows, len(p))


def _check_z2(m: list[int], q: list[int], r: list[int], p: list[int]) -> str:
    n = len(p)
    prod = [int(x) for x in fmt.product_total(m, q, [0], 2)]
    rows = [(j, [c * x for x in m], "", "", "full" if j == len(q) - 1 else "") for j, c in enumerate(q)]
    rows += [(0, prod, "", "", ""), (n - len(r), r, "+\\;", "", "full"), (0, p, "", r"\;= p\;\checkmark", "")]
    return _scheme(rows, n)


@family("poly_z2", {
    "division13": ({"POLY": 13}, {"poly.arithmetic", "poly.division"}, 12),
    "division16": ({"POLY": 16}, {"poly.arithmetic", "poly.division", "poly.roots"}, 14)})
def poly_z2(rng: random.Random, form: str) -> FinalTask:
    while True:
        dp, dm = rng.randint(8, 10), rng.randint(3, 4)
        p = [1] + [rng.randint(0, 1) for _ in range(dp)]
        m = [1] + [rng.randint(0, 1) for _ in range(dm - 1)] + [1]
        q, r, _ = fmt.long_division(p, m, 2)
        q, r = [int(x) for x in q], [int(x) for x in fmt.strip_desc(r)]
        if sum(p) >= 4 and sum(m) >= 3 and sum(q) >= 3 and any(r) and len(r) >= 2:
            break
    parts = [
        Part(2, "Übersetzen Sie die Tupel $p$ und $m$ in die Summenschreibweise mit der Unbestimmten $X$.",
             [rf"$p(X) = {fmt.poly(p)}, \qquad m(X) = {fmt.poly(m)}$"], [(1, "$p(X)$"), (1, "$m(X)$")],
             {"p": p, "m": m}, [fmt.poly(p), fmt.poly(m)], "POLY"),
        Part(5, r"Berechnen Sie in reduzierter Tupelschreibweise die Polynomdivision $p = m \cdot q + r$. Achten Sie auf "
                "eine übersichtliche Darstellung.",
             ["Schriftliche Division (Koeffizienten modulo $2$):", _division_z2(p, m), rf"Also $q = {_bits(q)}$ und $r = {_bits(r)}$."],
             [(3, "Divisionsschritte"), (1, "$q$"), (1, "$r$")], {"q": q, "r": r},
             [f"q = {_bits(q)}", f"r = {_bits(r)}"], "POLY"),
        Part(4, "Kontrollieren Sie Ihr Ergebnis: Berechnen Sie $m \\cdot q + r$ mit Tupeln.",
             [rf"Produkt ${_bits(m)} \cdot {_bits(q)}$, danach Addition von $r = {_bits(r)}$:", _check_z2(m, q, r, p)], [(3, r"Produkt $m \cdot q$"), (1, "Addition von $r$")],
             {"check": p}, [], "POLY"),
        Part(2, "Schreiben Sie auch $q$ und $r$ als Summen von Potenzen der Unbestimmten $X$.",
             [rf"$q(X) = {fmt.poly(q)}, \qquad r(X) = {fmt.poly(r)}$"], [(1, "$q(X)$"), (1, "$r(X)$")],
             {"q": q, "r": r}, [fmt.poly(q), fmt.poly(r)], "POLY")]
    if form == "division16":
        v0, v1 = p[-1], sum(p) % 2
        roots = [x for x, v in ((0, v0), (1, v1)) if v == 0]
        concl = (r"$p(X)$ hat in $\mathbb{Z}_2$ keine Nullstelle, also ist kein Linearfaktor abspaltbar." if not roots
                 else rf"Nullstellen sind $\{{{', '.join(map(str, roots))}\}}$; abspaltbar "
                      + ("sind" if len(roots) > 1 else "ist") + " $"
                      + r"$ und $".join({0: "X", 1: "(X + 1)"}[x] for x in roots) + "$.")
        parts.append(Part(3, r"Bestimmen Sie alle Nullstellen von $p(X)$ in $\mathbb{Z}_2$. Welche Linearfaktoren lassen "
                             "sich folglich abspalten?",
                          [rf"$p(0) = {v0}$ (konstantes Glied) und $p(1) = {v1}$ (${sum(p)}$ Koeffizienten gleich $1$, "
                           rf"modulo $2$). {concl}"], [(2, "beide Werte geprüft"), (1, "Folgerung")],
                          {"roots": roots}, [f"p(0) = {v0}", f"p(1) = {v1}"], "POLY", "exhaustive"))
    return FinalTask("poly_z2", form, "Polynome",
                     rf"Gegeben seien in $\mathbb{{Z}}_2[X]$ die Polynome mit der reduzierten Tupelschreibweise "
                     rf"\[p := {_bits(p)} \qquad\text{{und}}\qquad m := {_bits(m)}.\]", parts, {"p": p, "m": m}, [p])


@family("poly_real", {"factor12": ({"POLY": 12}, {"poly.division", "poly.roots"}, 11)})
def poly_real(rng: random.Random, form: str) -> FinalTask:
    from exampredict.generator.final.exact import poly_mul

    s = rng.choice([2, 3, -2])
    r1, r2, r3 = rng.sample([-6, -5, -4, -3, -2, 2, 3, 4, 5, 6, 7], 3)
    while r2 + r3 == 0:
        r1, r2, r3 = rng.sample([-6, -5, -4, -3, -2, 2, 3, 4, 5, 6, 7], 3)
    f = [int(x) for x in poly_mul(poly_mul([s, -s * r1], [1, -r2]), [1, -r3])]
    g = [int(x) for x in poly_mul([s, -s * r2], [1, -r3])]
    b, c = -(r2 + r3), r2 * r3
    disc = b * b - 4 * c
    lo, hi = sorted((r2, r3))

    def lf(r: int) -> str:
        return f"(X {'-' if r > 0 else '+'} {abs(r)})"

    full = rf"{s} \cdot {lf(r1)} \cdot {lf(lo)} \cdot {lf(hi)}"
    parts = [
        Part(2, rf"Zeigen Sie durch Einsetzen $p({r1}) = 0$ und nennen Sie den Linearfaktor, der sich daraus "
                "ergibt.",
             [rf"Linearfaktor ${lf(r1)}$, denn $p({r1}) = {f[0] * r1 ** 3} {f[1] * r1 ** 2:+d} {f[2] * r1:+d} {f[3]:+d} = 0$."],
             [(1, "Linearfaktor"), (1, "Einsetzen")], {"factor_root": r1}, [lf(r1)], "POLY"),
        Part(6, "Bestimmen Sie die beiden anderen Nullstellen.",
             [rf"Polynomdivision: $p(X) : {lf(r1)} = {fmt.poly(g)} = {s} \cdot ({fmt.poly([1, b, c])})$.",
              rf"$X_{{1,2}} = \frac{{{-b}}}{{2}} \pm \sqrt{{\frac{{{b * b}}}{{4}} - {fmt.num(c)}}} = "
              rf"\frac{{{-b} \pm {math.isqrt(disc)}}}{{2}}$, also ${lo}$ und ${hi}$."],
             [(3, "Division"), (3, "quadratische Gleichung")], {"roots": [lo, hi], "quotient": g},
             [rf"${lo}$ und ${hi}$", fmt.poly(g)], "POLY"),
        Part(2, "Geben Sie $p(X)$ als Produkt von Linearfaktoren und einem globalen Faktor an.",
             [rf"$p(X) = {full}$"], [(2, "vollständige Faktorisierung")], {"scale": s, "roots": sorted((r1, r2, r3))},
             [full], "POLY"),
        Part(2, "Geben Sie ein Polynom mit denselben Nullstellen und denselben Vielfachheiten an, dessen Wert an der "
                rf"Stelle $X = 0$ gleich ${r1 * r2 * r3}$ ist.",
             [rf"Der Wert von ${lf(r1)} {lf(lo)} {lf(hi)}$ an der Stelle $0$ ist ${-r1 * r2 * r3}$. Mit dem Faktor $-1$ "
              rf"folgt $-{lf(r1)} {lf(lo)} {lf(hi)}$."],
             [(1, "Wert an der Stelle 0"), (1, "Skalierung")], {"scale": -1, "value": r1 * r2 * r3},
             [rf"$-{lf(r1)} {lf(lo)} {lf(hi)}$"], "POLY")]
    return FinalTask("poly_real", form, "Polynome",
                     rf"Gegeben sei das reelle Polynom \[p(X) := {fmt.poly(f)}.\]", parts, {"p": f, "given_root": r1}, [f])


# --------------------------------------------------------------------------- single choice
def _q_negation(rng: random.Random) -> dict[str, Any]:
    forms = [("A \\Rightarrow B", "A \\wedge \\neg B"), ("A \\wedge \\neg B", "\\neg A \\vee B"),
             ("\\neg A \\Rightarrow B", "\\neg A \\wedge \\neg B"), ("A \\vee \\neg B", "\\neg A \\wedge B")]
    stmt, right = rng.choice(forms)
    pool = ["A \\wedge \\neg B", "\\neg A \\vee B", "\\neg A \\wedge \\neg B", "\\neg A \\wedge B", "A \\vee \\neg B",
            "A \\vee B", "A \\wedge B", "\\neg A \\vee \\neg B"]
    opts = [right, *rng.sample([x for x in pool if x != right], 4)]
    return {"kind": "negation", "unit": "BASICS", "stem": rf"Welche Aussage ist äquivalent zu $\neg({stmt})$?",
            "options": [f"${o}$" for o in opts], "data": {"statement": stmt, "options": opts},
            "why": rf"Umformung mit De Morgan: $\neg({stmt}) \Leftrightarrow {right}$."}


def _q_quantifier(rng: random.Random) -> dict[str, Any]:
    q1, q2 = rng.choice([("\\forall", "\\exists"), ("\\exists", "\\forall")])
    rel, neg = rng.choice([("x < y", "x \\geq y"), ("x \\leq y", "x > y"), ("x = y", "x \\neq y")])
    f1, f2 = {"\\forall": "\\exists", "\\exists": "\\forall"}[q1], {"\\forall": "\\exists", "\\exists": "\\forall"}[q2]

    def s(a: str, b: str, r: str) -> str:
        return rf"{a}\, x \in M\; {b}\, y \in M:\; {r}"

    opts = [s(f1, f2, neg), s(f1, f2, rel), s(q1, q2, neg), s(f1, q2, neg), s(q1, f2, neg)]
    return {"kind": "quantifier", "unit": "BASICS",
            "stem": rf"Welche Aussage ist die Verneinung von $\;{s(q1, q2, rel)}$?", "options": [f"${o}$" for o in opts],
            "data": {"q": [q1, q2], "rel": rel, "options": [[f1, f2, neg], [f1, f2, rel], [q1, q2, neg],
                                                             [f1, q2, neg], [q1, f2, neg]]},
            "why": "Beim Verneinen wird jeder Quantor vertauscht und die Aussage am Ende verneint."}


RELATIONS = {"mod": r"$x \sim y :\Leftrightarrow 3 \mid (x - y)$", "abs": r"$x \sim y :\Leftrightarrow |x| = |y|$",
             "square": r"$x \sim y :\Leftrightarrow x^2 = y^2$", "eq": r"$x \sim y :\Leftrightarrow x = y$",
             "parity": r"$x \sim y :\Leftrightarrow x + y$ ist gerade", "leq": r"$x \sim y :\Leftrightarrow x \leq y$",
             "close": r"$x \sim y :\Leftrightarrow |x - y| \leq 1$", "prod": r"$x \sim y :\Leftrightarrow x \cdot y > 0$",
             "divides": r"$x \sim y :\Leftrightarrow x + y$ ist ungerade"}


def _q_relation(rng: random.Random) -> dict[str, Any]:
    bad = rng.choice(["leq", "close", "prod", "divides"])
    opts = [bad, *rng.sample(["mod", "abs", "square", "eq", "parity"], 4)]
    why = {"leq": "Nicht symmetrisch: $1 \\leq 2$, aber nicht $2 \\leq 1$.",
           "close": "Nicht transitiv: $0 \\sim 1$ und $1 \\sim 2$, aber nicht $0 \\sim 2$.",
           "prod": "Nicht reflexiv: $0 \\cdot 0 > 0$ ist falsch.",
           "divides": "Nicht reflexiv: $x + x = 2x$ ist immer gerade."}[bad]
    return {"kind": "relation", "unit": "BASICS",
            "stem": r"Genau eine dieser Relationen auf $\mathbb{Z}$ ist \textbf{keine} Äquivalenzrelation. Welche?",
            "options": [RELATIONS[o] for o in opts], "data": {"options": opts}, "why": why}


def _q_function(rng: random.Random) -> dict[str, Any]:
    n = rng.choice([6, 8, 9, 10])
    a = rng.randint(2, n - 1)
    b = rng.randint(1, n - 1)
    bij = math.gcd(a, n) == 1
    props = [("bij", "$f$ ist bijektiv."), ("inj_not_surj", "$f$ ist injektiv, aber nicht surjektiv."),
             ("surj_not_inj", "$f$ ist surjektiv, aber nicht injektiv."),
             ("none", "$f$ ist weder injektiv noch surjektiv."),
             ("const", "$f$ ist konstant.")]
    right = "bij" if bij else "none"
    opts = [next(p for p in props if p[0] == right), *[p for p in props if p[0] != right]]
    g = math.gcd(a, n)
    why = (rf"Wegen $\operatorname{{ggT}}({a}, {n}) = 1$ ist $[{a}]$ invertierbar, also $f$ bijektiv." if bij else
           rf"Wegen $\operatorname{{ggT}}({a}, {n}) = {g}$ gilt $f([0]) = f([{n // g}])$. Auf einer endlichen Menge ist "
           "$f$ dann auch nicht surjektiv.")
    return {"kind": "function", "unit": "FUNC",
            "stem": rf"Welche Aussage über $f: {fmt.Z(n)} \to {fmt.Z(n)}$, $f(x) := [{a}] \odot x \oplus [{b}]$, ist korrekt?",
            "options": [o[1] for o in opts], "data": {"n": n, "a": a, "b": b, "options": [o[0] for o in opts]}, "why": why}


def _q_group(rng: random.Random) -> dict[str, Any]:
    p, m = rng.choice([5, 7, 11]), rng.choice([6, 8, 9, 10])
    names = {"zp_mult": rf"$({fmt.Z(p)} \setminus \{{[0]\}}, \odot)$", "zm_mult": rf"$({fmt.Z(m)} \setminus \{{[0]\}}, \odot)$",
             "zm_all": rf"$({fmt.Z(m)}, \odot)$", "n_add": r"$(\mathbb{N}, +)$",
             "z_mult": r"$(\mathbb{Z} \setminus \{0\}, \cdot)$"}
    opts = list(names)
    return {"kind": "group", "unit": "ALG", "stem": "Welche der folgenden Strukturen ist eine Gruppe?",
            "options": [names[o] for o in opts], "data": {"p": p, "m": m, "options": opts},
            "why": rf"In ${fmt.Z(p)}$ ist jedes Element außer $[0]$ invertierbar, weil ${p}$ prim ist. In den anderen "
                   "Strukturen fehlen Inverse oder die Abgeschlossenheit."}


SUBSPACES = {"plane": r"$\{(x, y, z)^T \in \mathbb{R}^3 \mid 2x - y + z = 0\}$",
             "line": r"$\{(x, y, z)^T \in \mathbb{R}^3 \mid x = 2y = 3z\}$",
             "affine": r"$\{(x, y, z)^T \in \mathbb{R}^3 \mid x + y + z = 1\}$",
             "halfspace": r"$\{(x, y, z)^T \in \mathbb{R}^3 \mid x \geq 0\}$",
             "product": r"$\{(x, y, z)^T \in \mathbb{R}^3 \mid x \cdot y = 0\}$",
             "sphere": r"$\{(x, y, z)^T \in \mathbb{R}^3 \mid x^2 + y^2 + z^2 \leq 1\}$",
             "integers": r"$\{(x, y, z)^T \in \mathbb{R}^3 \mid x, y, z \in \mathbb{Z}\}$"}


def _q_subspace(rng: random.Random) -> dict[str, Any]:
    opts = [rng.choice(["plane", "line"]), *rng.sample(["affine", "halfspace", "product", "sphere", "integers"], 4)]
    return {"kind": "subspace", "unit": "LA.VEC",
            "stem": r"Welche der folgenden Teilmengen von $\mathbb{R}^3$ ist ein Untervektorraum?",
            "options": [SUBSPACES[o] for o in opts], "data": {"options": opts},
            "why": "Homogene lineare Bedingungen bleiben unter Addition und Skalierung erhalten und enthalten "
                   r"$\vec 0$. Bei den anderen Mengen ist mindestens eine dieser Bedingungen verletzt."}


def _q_shape(rng: random.Random) -> dict[str, Any]:
    m, n = rng.choice([(2, 3), (3, 2), (4, 3), (3, 4), (2, 4)])
    opts = [("true", rf"$\vec f$ bildet Vektoren aus $\mathbb{{R}}^{n}$ auf Vektoren aus $\mathbb{{R}}^{m}$ ab."),
            ("swapped", rf"$\vec f$ bildet Vektoren aus $\mathbb{{R}}^{m}$ auf Vektoren aus $\mathbb{{R}}^{n}$ ab."),
            ("rows", rf"Die Zeilen von $F$ sind die Bilder $\vec f(\vec e_1), \dots, \vec f(\vec e_{m})$."),
            ("zero", r"Es kann $\vec f(\vec 0) \neq \vec 0$ gelten."),
            ("count", rf"$F$ hat ${n}$ Zeilen und ${m}$ Spalten.")]
    return {"kind": "shape", "unit": "LA.MAP",
            "stem": rf"Es sei $F \in \mathbb{{R}}^{{({m},{n})}}$ die Abbildungsmatrix einer linearen Abbildung $\vec f$. "
                    "Welche Aussage ist korrekt?",
            "options": [o[1] for o in opts], "data": {"m": m, "n": n, "options": [o[0] for o in opts]},
            "why": rf"${n}$ Spalten bedeuten ${n}$ Eingabekomponenten, ${m}$ Zeilen bedeuten ${m}$ Ausgabekomponenten."}


QUESTIONS = {"negation": _q_negation, "quantifier": _q_quantifier, "relation": _q_relation, "function": _q_function,
             "group": _q_group, "subspace": _q_subspace, "shape": _q_shape}
_SC_REQ = {"logic.propositional", "logic.predicate", "relations.equivalence", "func.properties", "alg.groups",
           "number.inverse", "la.space"}


@family("single_choice", {
    "sc12": ({"BASICS": 3, "FUNC": 3, "ALG": 3, "LA.VEC": 3}, _SC_REQ, 8),
    "sc18": ({"BASICS": 6, "FUNC": 3, "ALG": 3, "LA.VEC": 3, "LA.MAP": 3}, _SC_REQ | {"la.map"}, 12)})
def single_choice(rng: random.Random, form: str) -> FinalTask:
    kinds = {"sc12": [rng.choice(["negation", "quantifier", "relation"]), "function", "group", "subspace"],
             "sc18": [rng.choice(["negation", "quantifier"]), "function", "group", "relation", "subspace", "shape"]}[form]
    parts, facts = [], []
    for k in kinds:
        q = QUESTIONS[k](rng)
        order = list(range(5))
        rng.shuffle(order)                                   # option 0 is the correct one before shuffling
        right = "ABCDE"[order.index(0)]
        lines = "".join(rf"\item[$\Box$ ({'ABCDE'[i]})] {q['options'][j]} " for i, j in enumerate(order))
        text = (q["stem"] + r"\begin{itemize}[leftmargin=14mm,labelwidth=11mm,labelsep=2mm,itemsep=0.5pt,topsep=1pt,"
                            r"beginpenalty=10000,midpenalty=10000,"
                            r"align=left] " + lines + r"\end{itemize}")
        parts.append(Part(3, text, [rf"Richtig ist \textbf{{({right})}}. {q['why']}"], [(3, "richtige Antwort")],
                          {"correct": right}, [rf"\textbf{{({right})}}"], q["unit"], "exhaustive"))
        facts.append({"kind": k, "order": order, **q["data"]})
    return FinalTask("single_choice", form, "Single Choice",
                     "Bei jeder Teilaufgabe ist genau eine Antwort richtig (je 3 Punkte). Mehrfach angekreuzte Teilaufgaben "
                     "werden mit 0 Punkten bewertet.", parts, {"questions": facts})
