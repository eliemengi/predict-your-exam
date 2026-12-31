"""Further task families: congruences, functions, relations, field extensions, power permutations, subspaces, planes,
span, bases, affine maps and matrix products.

Every family covers a common task type of an introductory mathematics course. Definitions that a lecture may not give
(for example the product of a field extension) are part of the question."""
from __future__ import annotations

import math
import random
from fractions import Fraction

from exampredict.generator.final import exact as X
from exampredict.generator.final.core import FinalTask, Part, family
from exampredict.generator.final.linear import _flat, _ivec, _nz, vec
from exampredict.generator.texfmt import frac
from exampredict.generator.v2 import fmt


def _dot(a: list[int], b: list[int]) -> int:
    return sum(x * y for x, y in zip(a, b))


def _cross(a: list[int], b: list[int]) -> list[int]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _lin(coeffs: list[int], names: list[str]) -> str:
    return X.lin_comb(coeffs, names)


def _set(xs: list) -> str:
    return r"\{" + ", ".join(str(x) for x in xs) + r"\}"


# --------------------------------------------------------------------------- foundations
@family("congruence", {"cases12": ({"NUMBER": 12}, {"number.residue", "number.inverse", "number.gcd", "number.lineq"}, 11)})
def congruence(rng: random.Random, form: str) -> FinalTask:
    while True:
        g = rng.choice([2, 3, 4, 5])
        m1 = rng.choice([5, 7, 8, 9, 11, 13])
        m = g * m1
        a1 = rng.randint(2, m1 - 1)
        a = g * a1
        x0 = rng.randint(1, m1 - 1)
        b = a * x0 % m
        c = b + rng.randint(1, g - 1)
        if math.gcd(a1, m1) == 1 and b and c < m and 20 <= m <= 60 and m != 24 and math.gcd(a, m) == g:   # modulo 24 every unit is self-inverse
            break
    inv = pow(a1, -1, m1)
    sols = [x0 + k * m1 for k in range(g)]
    u = rng.choice([x for x in range(3, m - 1) if math.gcd(x, m) == 1 and x * x % m != 1])
    ui = pow(u, -1, m)
    v = rng.randint(2, m - 1)
    xu = ui * v % m
    parts = [
        Part(6, rf"Bestimmen Sie alle $x \in \{{0, \dots, {m - 1}\}}$ mit ${a}x \equiv {b} \pmod{{{m}}}$.",
             [rf"Es ist $\operatorname{{ggT}}({a}, {m}) = {g}$ und ${g} \mid {b}$. Division der ganzen Kongruenz durch ${g}$ (auch "
              rf"des Moduls) liefert ${a1}x \equiv {b // g} \pmod{{{m1}}}$. Wegen ${a1} \cdot {inv} = {a1 * inv} \equiv 1 "
              rf"\pmod{{{m1}}}$ folgt $x \equiv {inv} \cdot {b // g} \equiv {x0} \pmod{{{m1}}}$.",
              rf"Modulo ${m}$ sind das ${g}$ Lösungen: $x \in {_set(sols)}$."],
             [(2, "ggT und Teilbarkeit"), (2, "gekürzte Kongruenz gelöst"), (2, "alle Lösungen modulo $" + str(m) + "$")],
             {"solutions": sols}, [_set(sols)], "NUMBER"),
        Part(2, rf"Warum hat ${a}x \equiv {c} \pmod{{{m}}}$ keine Lösung?",
             [rf"${a}x$ und ${m}$ sind durch ${g}$ teilbar, also auch jeder Rest von ${a}x$ modulo ${m}$. Da ${g} \nmid {c}$ gilt, "
              "gibt es keine Lösung."], [(2, "Teilbarkeitsargument")], {"unsolvable": c, "divisor": g}, [rf"${g} \nmid {c}$"],
             "NUMBER"),
        Part(4, rf"Bestimmen Sie das multiplikativ Inverse von $[{u}]$ in $\mathbb{{Z}}_{{{m}}}$ und lösen Sie damit "
                rf"$[{u}] \odot x = [{v}]$.",
             [rf"${u} \cdot {ui} = {u * ui} = {u * ui // m} \cdot {m} + 1$, also $[{u}]^{{-1}} = [{ui}]$ (Rechenweg: erweiterter "
              rf"euklidischer Algorithmus). Damit $x = [{ui}] \odot [{v}] = [{ui * v}] = [{xu}]$."],
             [(2, "Inverses"), (2, "Lösung")], {"unit": u, "unit_inverse": ui, "rhs": v, "x": xu},
             [f"[{ui}]", f"= [{xu}]$"], "NUMBER")]
    return FinalTask("congruence", form, "Kongruenzen", "", parts, {"a": a, "b": b, "m": m}, [[a, b, m, c, u, v]])


@family("finite_function", {"modn10": ({"FUNC": 10}, {"func.properties", "func.inverse", "number.residue", "number.inverse"}, 9)})
def finite_function(rng: random.Random, form: str) -> FinalTask:
    p = rng.choice([5, 7])
    n = rng.choice([6, 8])
    a, b = rng.randint(2, p - 2), rng.randint(1, p - 1)
    c, d = rng.choice([x for x in range(2, n - 1) if math.gcd(x, n) > 1]), rng.randint(1, n - 1)
    f, g = [(a * x + b) % p for x in range(p)], [(c * x + d) % n for x in range(n)]
    ai = pow(a, -1, p)
    e = -ai * b % p
    x1, x2 = next((i, j) for i in range(n) for j in range(i + 1, n) if g[i] == g[j])
    miss = next(y for y in range(n) if y not in g)

    def table(name: str, vals: list[int]) -> str:
        return (r"\begin{array}{c|" + "c" * len(vals) + "}x & " + " & ".join(map(str, range(len(vals)))) + r" \\ \hline "
                + f"{name}(x) & " + " & ".join(map(str, vals)) + r"\end{array}")
    parts = [
        Part(3, "Geben Sie die Wertetabellen beider Funktionen an.", ["Einsetzen und reduzieren:", rf"\[{table('f', f)} \qquad {table('g', g)}\]"],
             [(2, "$f$"), (1, "$g$")], {"f": f, "g": g}, [table("f", f), table("g", g)], "FUNC", "exhaustive"),
        Part(4, "Untersuchen Sie beide Funktionen auf Injektivität und Surjektivität. Begründen Sie Ihre Antworten.",
             [rf"In der Tabelle von $f$ kommt jeder Wert aus $\{{0, \dots, {p - 1}\}}$ genau einmal vor: $f$ ist injektiv und "
              "surjektiv.",
              rf"Es ist $g({x1}) = g({x2}) = {g[x1]}$, also ist $g$ nicht injektiv. Der Wert ${miss}$ wird nicht angenommen, "
              "also ist $g$ nicht surjektiv."], [(2, "$f$"), (2, "$g$ mit Gegenbeispielen")],
             {"f_bijective": True, "g_injective": False, "g_surjective": False, "collision": [x1, x2], "missed": miss},
             [f"g({x1}) = g({x2}) = {g[x1]}", f"${miss}$"], "FUNC", "exhaustive"),
        Part(3, r"Geben Sie eine Funktionsvorschrift der Umkehrfunktion $f^{-1}$ in der Form $y \mapsto (r \cdot y + s) \bmod "
                + str(p) + r"$ mit $r, s \in \{0, \dots, " + str(p - 1) + r"\}$ an.",
             [rf"Aus $y \equiv {a}x + {b}$ folgt $x \equiv {ai}(y - {b}) \pmod{{{p}}}$, da ${a} \cdot {ai} = {a * ai} \equiv 1$. Also "
              rf"$f^{{-1}}(y) = ({ai}y + {e}) \bmod {p}$."], [(2, "Inverses des Faktors"), (1, "Vorschrift")],
             {"r": ai, "s": e}, [rf"({ai}y + {e}) \bmod {p}"], "FUNC", "exhaustive")]
    intro = (rf"Gegeben seien die Funktionen \[f: \{{0, \dots, {p - 1}\}} \to \{{0, \dots, {p - 1}\}},\; f(x) := ({a}x + {b}) \bmod {p}"
             rf"\] und \[g: \{{0, \dots, {n - 1}\}} \to \{{0, \dots, {n - 1}\}},\; g(x) := ({c}x + {d}) \bmod {n}.\]")
    return FinalTask("finite_function", form, "Funktionen", intro, parts, {"a": a, "b": b, "p": p, "c": c, "d": d, "n": n},
                     [[a, b, p, c, d, n]])


@family("real_function", {"inverse10": ({"FUNC": 10}, {"func.properties", "func.inverse"}, 10)})
def real_function(rng: random.Random, form: str) -> FinalTask:
    while True:
        a, b, c, d = _nz(rng, 2, 7), _nz(rng, -6, 6), _nz(rng, 2, 5), _nz(rng, -7, 7)
        det = a * d - b * c
        if det and math.gcd(a, c) == 1 and math.gcd(d, c) == 1 and math.gcd(a, b) == 1:
            break
    pole, gap = Fraction(-d, c), Fraction(a, c)
    num, den = _lin([a], ["x"]), _lin([c], ["x"])

    def aff(k: str, t: int) -> str:
        return f"{k} {'+' if t > 0 else '-'} {abs(t)}"
    # y = (ax+b)/(cx+d)  <=>  x (cy - a) = b - dy
    top, bot = X.affine(b, [-d], ["y"]), aff(f"{c}y", -a)
    x0 = next(x for x in (1, 2, 3, -1, 0) if c * x + d)
    y0 = Fraction(a * x0 + b, c * x0 + d)
    parts = [
        Part(1, r"Geben Sie den größtmöglichen Definitionsbereich $D \subseteq \mathbb{R}$ an.",
             [rf"Der Nenner ist null für $x = {frac(pole)}$, also $D = \mathbb{{R}} \setminus \left\{{{frac(pole)}\right\}}$."],
             [(1, "Definitionsbereich")], {"pole": [pole.numerator, pole.denominator]}, [frac(pole)], "FUNC"),
        Part(6, r"Bestimmen Sie den Wertebereich $W$ und die Umkehrfunktion $f^{-1}: W \to D$ mit Rechenweg. Warum ist $f$ damit "
                "injektiv?",
             [rf"$y = \dfrac{{{aff(num, b)}}}{{{aff(den, d)}}} \Leftrightarrow y({aff(den, d)}) = {aff(num, b)} \Leftrightarrow "
              rf"x({bot}) = {top}$.",
              rf"Für $y = {frac(gap)}$ ist die linke Seite null, die rechte nicht. Also "
              rf"$W = \mathbb{{R}} \setminus \left\{{{frac(gap)}\right\}}$ und \[f^{{-1}}(y) = \dfrac{{{top}}}{{{bot}}}.\]",
              r"Zu jedem $y \in W$ gibt es genau ein $x$. Deshalb ist $f$ injektiv (und auf $W$ surjektiv)."],
             [(3, "Auflösen nach $x$"), (1, "Wertebereich"), (1, "Vorschrift"), (1, "Injektivität")],
             {"gap": [gap.numerator, gap.denominator], "inverse": [-d, b, c, -a]}, [frac(gap), rf"\dfrac{{{top}}}{{{bot}}}"],
             "FUNC"),
        Part(3, rf"Berechnen Sie $f({x0})$ und machen Sie mit $f^{{-1}}$ die Probe.",
             [rf"$f({x0}) = {frac(y0)}$ und $f^{{-1}}\!\left({frac(y0)}\right) = {x0}$."],
             [(1, "Funktionswert"), (2, "Probe")], {"x0": x0, "y0": [y0.numerator, y0.denominator]},
             [rf"f({x0}) = {frac(y0)}"], "FUNC")]
    return FinalTask("real_function", form, "Umkehrfunktion",
                     rf"Gegeben sei \[f(x) := \dfrac{{{aff(num, b)}}}{{{aff(den, d)}}}.\]", parts, {"f": [a, b, c, d]}, [[a, b, c, d]])


@family("relation_classes", {"classes10": ({"BASICS": 10}, {"relations.equivalence", "relations.classes"}, 9)})
def relation_classes(rng: random.Random, form: str) -> FinalTask:
    m, k = rng.choice([(3, 1), (4, 1), (5, 1), (4, 2), (5, 2), (6, 2), (7, 2), (8, 2)])
    lo = rng.choice([0, 1, -2, -3])
    n = rng.choice([8, 9, 10])
    els = list(range(lo, lo + n))
    val = {x: (x if k == 1 else x * x) % m for x in els}
    classes = [[x for x in els if val[x] == r] for r in dict.fromkeys(val.values())]
    pairs = sum(len(c) ** 2 for c in classes)
    sq = "^2" if k == 2 else ""
    term = "x - y" if k == 1 else "x^2 - y^2"
    cl = ",\\; ".join(_set(c) for c in classes)
    parts = [
        Part(5, r"Zeigen Sie, dass $\sim$ eine Äquivalenzrelation ist.",
             [rf"Reflexiv: $x{sq} - x{sq} = 0$ und ${m} \mid 0$. Symmetrisch: Aus ${m} \mid ({term})$ folgt "
              rf"${m} \mid -({term}) = y{sq} - x{sq}$. Transitiv: Aus ${m} \mid ({term})$ und ${m} \mid (y{sq} - z{sq})$ folgt "
              rf"${m} \mid \left(({term}) + (y{sq} - z{sq})\right) = x{sq} - z{sq}$."],
             [(1, "reflexiv"), (2, "symmetrisch"), (2, "transitiv")], {"equivalence": True}, [], "BASICS", "template"),
        Part(3, r"Bestimmen Sie alle Äquivalenzklassen.",
             [rf"Zusammen gehören die Elemente, bei denen $x{sq}$ denselben Rest modulo ${m}$ hat:", rf"\[{cl}\]"], [(3, "alle Klassen")], {"classes": classes}, [cl],
             "BASICS", "exhaustive"),
        Part(2, r"Aus wie vielen Paaren besteht die Relation $\sim$ als Teilmenge von $M \times M$?",
             [rf"Jede Klasse mit $\ell$ Elementen liefert $\ell^2$ Paare: ${' + '.join(f'{len(c)}^2' for c in classes)} = {pairs}$."],
             [(1, "Ansatz"), (1, "Ergebnis")], {"pairs": pairs}, [f"= {pairs}$"], "BASICS", "exhaustive")]
    return FinalTask("relation_classes", form, "Äquivalenzrelation",
                     rf"Auf der Menge $M := {_set(els)}$ sei die Relation $x \sim y \;:\Leftrightarrow\; {m} \mid ({term})$ gegeben.",
                     parts, {"m": m, "k": k, "elements": els}, [[m, k, *els]])


@family("field_extension", {"tuple12": ({"ALG": 12}, {"alg.rings"}, 11)})
def field_extension(rng: random.Random, form: str) -> FinalTask:
    d = rng.choice([2, 3, 5, 6, 10, 11])
    while True:
        a, b = [(_nz(rng, -4, 6), _nz(rng, -3, 4)) for _ in range(2)]
        na = a[0] ** 2 - d * a[1] ** 2
        if a != b and 1 < abs(na) <= 25:
            break
    ab = [a[0] * b[0] + d * a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
    inv = [Fraction(a[0], na), Fraction(-a[1], na)]
    sol = [inv[0] * b[0] + d * inv[1] * b[1], inv[0] * b[1] + inv[1] * b[0]]

    def tup(t: object) -> str:
        return r"\left(" + r",\, ".join(frac(x) for x in t) + r"\right)"      # type: ignore[attr-defined]
    parts = [
        Part(3, rf"Berechnen Sie ${tup(a)} \odot {tup(b)}$ und geben Sie das neutrale Element der Multiplikation an.",
             [rf"${tup(a)} \odot {tup(b)} = {tup(ab)}$; neutral ist $(1, 0)$, denn $(a, b) \odot (1, 0) = (a, b)$."],
             [(2, "Produkt"), (1, "neutrales Element")], {"product": ab, "one": [1, 0]}, [tup(ab), "(1, 0)"], "ALG"),
        Part(4, rf"Bestimmen Sie das multiplikativ Inverse von ${tup(a)}$.",
             [rf"Es ist $(a, b) \odot (a, -b) = (a^2 - {d}b^2,\, 0)$. Hier ist $a^2 - {d}b^2 = {na}$, also "
              rf"${tup(a)}^{{-1}} = {tup(inv)}$."],
             [(2, "Ansatz"), (2, "Ergebnis")], {"inverse": [[x.numerator, x.denominator] for x in inv]}, [tup(inv)], "ALG"),
        Part(3, r"Warum besitzt jedes Element $(a, b) \neq (0, 0)$ ein Inverses?",
             [rf"Sonst wäre $a^2 = {d}b^2$. Für $b = 0$ folgt $a = 0$, ein Widerspruch. Für $b \neq 0$ wäre $\sqrt{{{d}}} = "
              r"\left|\tfrac{a}{b}\right|$ rational, was falsch ist. Also ist $a^2 - " + str(d) + r"b^2 \neq 0$ und das Inverse wie oben "
              "bildbar."], [(1, r"Bedingung $a^2 - " + str(d) + r"b^2 \neq 0$"), (2, "Irrationalität der Wurzel")], {"field": True}, [],
             "ALG", "template"),
        Part(2, rf"Lösen Sie ${tup(a)} \odot x = {tup(b)}$ in $K$.",
             [rf"$x = {tup(a)}^{{-1}} \odot {tup(b)} = {tup(sol)}$"], [(2, "Lösung")],
             {"x": [[x.numerator, x.denominator] for x in sol]}, [tup(sol)], "ALG")]
    return FinalTask("field_extension", form, "Körpererweiterung",
                     rf"Auf $K := \mathbb{{Q}} \times \mathbb{{Q}}$ seien die Addition komponentenweise und die Multiplikation durch "
                     rf"\[(a, b) \odot (c, d) := (ac + {d}bd,\; ad + bc)\] erklärt. Das Paar $(a, b)$ steht für die Zahl "
                     rf"$a + b\sqrt{{{d}}}$. Assoziativ-, Kommutativ- und Distributivgesetze dürfen Sie verwenden.", parts,
                     {"d": d, "a": list(a), "b": list(b)}, [[d, *a, *b]])


@family("power_permutation", {"table11": ({"PERM": 8, "NUMBER": 3}, {"perm.cycles", "perm.sign", "number.residue"}, 10)})
def power_permutation(rng: random.Random, form: str) -> FinalTask:
    p, gens = rng.choice([(7, [3, 5]), (11, [2, 6, 7, 8])])
    g = rng.choice(gens)
    dom = list(range(1, p))
    s = [pow(g, x, p) for x in dom]
    cyc = fmt.canonical_cycles(s)
    ntr = sum(len(c) - 1 for c in cyc)
    sign = -1 if ntr % 2 else 1
    x0 = rng.randint(2, p - 2)
    e = x0 + (p - 1) * rng.randint(3, 12)
    parts = [
        Part(3, r"Stellen Sie $\sigma$ in Tabellenschreibweise dar.", [rf"$\sigma = {fmt.two_line(dom, s)}$"],
             [(3, "alle Potenzen richtig reduziert")], {"sigma": s}, [fmt.two_line(dom, s)], "PERM", "exhaustive"),
        Part(3, r"Zerlegen Sie $\sigma$ in Zyklen.", [rf"$\sigma = {fmt.cycles_tex(cyc)}$"], [(3, "Zyklenzerlegung")],
             {"cycles": cyc}, [fmt.cycles_tex(cyc)], "PERM", "exhaustive"),
        Part(2, r"Bestimmen Sie $\operatorname{sign}(\sigma)$.",
             [rf"Es genügen ${ntr}$ Transpositionen, also $\operatorname{{sign}}(\sigma) = (-1)^{{{ntr}}} = {sign}$."],
             [(2, "Vorzeichen")], {"sign": sign}, [f"= {sign}$"], "PERM", "exhaustive"),
        Part(3, rf"Bestimmen Sie ${g}^{{{e}}} \bmod {p}$ mit Hilfe der Tabelle.",
             [rf"Nach Fermat ist ${g}^{{{p - 1}}} \equiv 1 \pmod{{{p}}}$. Aus ${e} = {(e - x0) // (p - 1)} \cdot {p - 1} + {x0}$ folgt "
              rf"${g}^{{{e}}} \equiv {g}^{{{x0}}} \equiv \sigma({x0}) = {s[x0 - 1]}$."],
             [(2, "Exponent reduziert"), (1, "Wert abgelesen")], {"e": e, "value": s[x0 - 1]}, [f"= {s[x0 - 1]}$"], "NUMBER")]
    return FinalTask("power_permutation", form, "Potenzen als Permutation",
                     rf"Auf $\{{1, \dots, {p - 1}\}}$ sei $\sigma(x) := {g}^x \bmod {p}$. Sie dürfen verwenden, dass $\sigma$ eine "
                     "Permutation ist.", parts, {"g": g, "p": p}, [[g, p, e]])


# --------------------------------------------------------------------------- vectors and subspaces
@family("subspaces", {"decide12": ({"LA.VEC": 12}, {"la.space"}, 11)})
def subspaces(rng: random.Random, form: str) -> FinalTask:
    while True:
        a = [_nz(rng, -5, 5) for _ in range(2)]
        a.insert(rng.randint(0, 2), rng.choice([1, -1]))
        if len(set(map(abs, a))) > 1:
            break
    c = _nz(rng, -6, 6)
    piv = next(i for i, x in enumerate(a) if abs(x) == 1)
    free = [i for i in range(3) if i != piv]
    dirs = []
    for f in free:
        v = [0, 0, 0]
        v[f], v[piv] = 1, -a[f] * a[piv]
        dirs.append(v)
    lhs = _lin(a, X.xs(3))
    kind = rng.choice(["product", "square", "sign"])
    cond, u, v2, why = {
        "product": (r"x_1 \cdot x_2 = 0", [1, 0, 0], [0, 1, 0], "Summe"),
        "square": ("x_1^2 = x_2^2", [1, 1, 0], [1, -1, 0], "Summe"),
        "sign": (r"x_1 \geq 0", [1, 0, 0], None, "Vielfaches")}[kind]
    if v2 is not None:
        s = [x + y for x, y in zip(u, v2)]
        ce = rf"${vec(u)}$ und ${vec(v2)}$ liegen in $M$, ihre Summe ${vec(s)}$ aber nicht."
    else:
        s = [-x for x in u]
        ce = rf"${vec(u)}$ liegt in $M$, das $(-1)$-Fache ${vec(s)}$ aber nicht."
    parts = [
        Part(5, r"Weisen Sie für $U$ die drei Unterraumbedingungen in $\mathbb{R}^3$ nach.",
             [r"$\vec 0 \in U$, denn die linke Seite ist dann $0$. Für $\vec x, \vec y \in U$ und $\alpha \in \mathbb{R}$ gilt "
              r"$\vec a \bullet (\vec x + \vec y) = \vec a \bullet \vec x + \vec a \bullet \vec y = 0$ und $\vec a \bullet (\alpha \vec x) = "
              rf"\alpha (\vec a \bullet \vec x) = 0$ mit $\vec a := {vec(a)}$. Also ist $U$ abgeschlossen."],
             [(1, "Nullvektor"), (2, "Summe"), (2, "Vielfache")], {"subspace": True}, [vec(a)], "LA.VEC", "template"),
        Part(3, r"Geben Sie zwei nicht parallele Vektoren $\vec u, \vec v \in U$ an und beschreiben Sie damit alle Elemente von $U$.",
             [rf"Aus ${lhs} = 0$ folgt nach Wahl von $x_{free[0] + 1}$ und $x_{free[1] + 1}$ der Wert von $x_{piv + 1}$:",
              rf"\[U = \left\{{ s \cdot {vec(dirs[0])} + t \cdot {vec(dirs[1])} \;\middle|\; s, t \in \mathbb{{R}} \right\}}\]",
              "Andere richtige Paare zählen ebenso."],
             [(2, "zwei Vektoren"), (1, "Darstellung")], {"directions": dirs}, [vec(dirs[0]), vec(dirs[1])], "LA.VEC"),
        Part(4, rf"Sind $V := \{{\vec x \in \mathbb{{R}}^3 \mid {lhs} = {c}\}}$ und $M := \{{\vec x \in \mathbb{{R}}^3 \mid {cond}\}}$ "
                "Unterräume? Begründen Sie jeweils.",
             [rf"$V$ nicht: Für $\vec x = \vec 0$ ist die linke Seite $0 \neq {c}$, also $\vec 0 \notin V$.", f"$M$ nicht: {ce}"],
             [(2, "$V$"), (2, "$M$ mit Gegenbeispiel")],
             {"v_subspace": False, "m_subspace": False, "kind": kind, "members": [u] + ([v2] if v2 else []), "outside": s,
              "rule": why}, [vec(s)], "LA.VEC")]
    return FinalTask("subspaces", form, "Unterräume",
                     rf"Gegeben sei $U := \{{\vec x \in \mathbb{{R}}^3 \mid {lhs} = 0\}}$.", parts, {"a": a, "c": c}, [[*a, c]])


@family("plane", {"normal14": ({"LA.VEC": 14}, {"la.dot", "la.cross", "la.plane"}, 12)})
def plane(rng: random.Random, form: str) -> FinalTask:
    while True:
        a = [rng.randint(-3, 4) for _ in range(3)]
        u, v = [[rng.randint(-4, 4) for _ in range(3)] for _ in range(2)]
        n = _cross(u, v)
        g = math.gcd(*n)
        if not any(n) or not all(n) or max(map(abs, n)) > 24:
            continue
        norm = math.isqrt(_dot(n, n))
        k = [x // g for x in n]
        q = [_nz(rng, -4, 5), _nz(rng, -4, 5)]
        rhs = _dot(k, a)
        rest = rhs - k[0] * q[0] - k[1] * q[1]
        if norm * norm == _dot(n, n) and rest % k[2] == 0 and any(a) and rest // k[2] not in (0, a[2]):
            break
    b, c = [x + y for x, y in zip(a, u)], [x + y for x, y in zip(a, v)]
    t = rest // k[2]
    area = Fraction(norm, 2)
    eq = _lin(k, X.xs(3))
    parts = [
        Part(2, r"Berechnen Sie die Vektoren $\vec u := \overrightarrow{AB}$ und $\vec v := \overrightarrow{AC}$.",
             [rf"$\vec u = {vec(u)}, \qquad \vec v = {vec(v)}$"], [(2, "beide Vektoren")], {"u": u, "v": v}, [vec(u), vec(v)], "LA.VEC"),
        Part(4, r"Bestimmen Sie einen Normalenvektor der Ebene $E$ durch $A$, $B$ und $C$ und prüfen Sie ihn.",
             [rf"$\vec u \times \vec v = {vec(n)}$" + (rf"$\; = {g} \cdot {vec(k)}$" if g > 1 else "")
              + r". Probe: Das Skalarprodukt mit $\vec u$ und mit $\vec v$ ist jeweils $0$."],
             [(3, "Kreuzprodukt"), (1, "Probe")], {"normal": n}, [vec(n)], "LA.VEC"),
        Part(3, r"Geben Sie eine Gleichung der Ebene $E$ in der Form $n_1x_1 + n_2x_2 + n_3x_3 = d$ an.",
             [rf"Einsetzen von $A$ liefert $d = {rhs}$, also $E: {eq} = {rhs}$."], [(1, "linke Seite"), (2, "rechte Seite")],
             {"equation": k, "rhs": rhs}, [f"{eq} = {rhs}"], "LA.VEC"),
        Part(3, rf"Für welches $t \in \mathbb{{R}}$ liegt $D = ({q[0]} \mid {q[1]} \mid t)$ in $E$?",
             [rf"Einsetzen: ${X.affine(k[0] * q[0] + k[1] * q[1], [k[2]], ['t'])} = {rhs} \Leftrightarrow t = {t}$."],
             [(1, "Ansatz"), (2, "Ergebnis")], {"q": q, "t": t}, [f"t = {t}$"], "LA.VEC"),
        Part(2, "Welchen Flächeninhalt hat das Dreieck $ABC$?",
             [rf"$\tfrac{{1}}{{2}} \|\vec u \times \vec v\| = \tfrac{{1}}{{2}} \cdot {norm} = {frac(area)}$"],
             [(1, "Ansatz"), (1, "Ergebnis")], {"area": [area.numerator, area.denominator]}, [f"= {frac(area)}$"], "LA.VEC")]
    pts = ", ".join(f"${nm} = ({' \\mid '.join(map(str, z))})$" for nm, z in (("A", a), ("B", b), ("C", c)))
    return FinalTask("plane", form, "Ebene im Raum", rf"Gegeben seien die Punkte {pts} im $\mathbb{{R}}^3$.", parts,
                     {"a": a, "b": b, "c": c}, [a + b + c])


@family("span", {"decide10": ({"LA.VEC": 10}, {"la.span", "la.lgs"}, 11)})
def span(rng: random.Random, form: str) -> FinalTask:
    while True:
        v1, v2 = [[1, _nz(rng, -3, 3), _nz(rng, -3, 3)], [rng.choice([1, 2, -1, 3]), rng.randint(-4, 4), rng.randint(-4, 4)]]
        al, be = _nz(rng, -2, 3), _nz(rng, -2, 2)
        v3 = [al * x + be * y for x, y in zip(v1, v2)]
        n = _cross(v1, v2)
        if not all(n) or max(map(abs, v3)) > 9 or max(map(abs, n)) > 20:
            continue
        g = math.gcd(*n) * (1 if n[2] > 0 else -1)
        k = [x // g for x in n]
        c1, c2 = _nz(rng, -2, 3), _nz(rng, -2, 3)
        w = [c1 * x + c2 * y for x, y in zip(v1, v2)]
        if w not in (v1, v2, v3) and max(map(abs, w)) <= 12:
            break
    out = [w[0], w[1], w[2] + rng.choice([1, -1])]
    # elimination of (v1 v2 v3 | w): the last row becomes 0 = k.w / k3
    rows = [[v1[i], v2[i], v3[i]] for i in range(3)]
    stages, _ = X.gauss_jordan(rows, 3, upward=False)
    cond = _lin(k, ["w_1", "w_2", "w_3"])
    parts = [
        Part(6, r"Entspricht der Spann von $\vec v_1, \vec v_2, \vec v_3$ dem ganzen $\mathbb{R}^3$? Begründen Sie mit dem "
                "Gauß-Verfahren.",
             [r"Die Matrix $(\vec v_1, \vec v_2, \vec v_3)$ auf Zeilen-Stufen-Form bringen:", *X.chain(stages, 3),
              r"Es entsteht eine Nullzeile (Rang $2$). Das LGS ist daher nicht für jede rechte Seite lösbar: Der Spann ist ein echter "
              r"Unterraum von $\mathbb{R}^3$."],
             [(4, "Umformungen"), (2, "Schluss aus dem Rang")], {"rank": 2, "whole_space": False}, ["Rang $2$"], "LA.VEC"),
        Part(4, rf"Liegen $\vec w := {vec(w)}$ und $\vec z := {vec(out)}$ im Spann? Geben Sie gegebenenfalls eine Linearkombination an.",
             [rf"Es ist $\vec w = {X.lin_comb([c1, c2], [r'\vec v_1', r'\vec v_2'])}$, also liegt $\vec w$ im Spann.",
              rf"Alle Vektoren des Spanns erfüllen ${cond} = 0$; für $\vec z$ ergibt sich ${_dot(k, out)} \neq 0$. Also liegt $\vec z$ "
              "nicht im Spann."],
             [(2, r"$\vec w$ mit Linearkombination"), (2, r"$\vec z$")],
             {"w": w, "combination": [c1, c2], "z": out, "z_inside": False}, [X.lin_comb([c1, c2], [r'\vec v_1', r'\vec v_2'])],
             "LA.VEC")]
    return FinalTask("span", form, "Linearkombinationen und Spann",
                     rf"Gegeben seien $\vec v_1 := {vec(v1)}$, $\vec v_2 := {vec(v2)}$, $\vec v_3 := {vec(v3)}$.", parts,
                     {"v": [v1, v2, v3]}, [v1 + v2 + v3])


@family("basis", {"coordinates15": ({"LA.VEC": 15}, {"la.independence", "la.lgs"}, 15)})
def basis(rng: random.Random, form: str) -> FinalTask:
    while True:
        m, inv = X.unimodular(rng, 3)
        x = [_nz(rng, -3, 3) for _ in range(3)]
        w = _ivec(X.apply(m, x))
        cols = [[m[i][j] for i in range(3)] for j in range(3)]
        n = _cross(cols[0], cols[1])
        if max(map(abs, _flat(m))) > 5 or max(map(abs, w)) > 12 or sum(y == 0 for y in _flat(m)) > 2 or not n[2]:
            continue
        q = [_nz(rng, -3, 4), _nz(rng, -3, 4)]
        rest = -(n[0] * q[0] + n[1] * q[1])
        if rest % n[2] == 0 and abs(rest // n[2]) <= 9:
            break
    t = rest // n[2]
    aug = [[*m[i], w[i]] for i in range(3)]
    stages, _ = X.gauss_jordan(aug, 3)
    names = [rf"\vec b_{j}" for j in (1, 2, 3)]
    parts = [
        Part(6, r"Zeigen Sie, dass $\vec b_1, \vec b_2, \vec b_3$ linear unabhängig sind, und bestimmen Sie die Koordinaten von "
                r"$\vec w$ bezüglich dieser Vektoren.",
             [r"Gauß-Jordan für $(\vec b_1, \vec b_2, \vec b_3 \mid \vec w)$:", *X.chain(stages, 3),
              r"Links entsteht die Einheitsmatrix. Das homogene LGS hat also nur die Lösung $\vec 0$, die Vektoren sind linear "
              rf"unabhängig. Die Koordinaten sind ${vec(x)}$, d.\,h. $\vec w = {X.lin_comb(x, names)}$."],
             [(3, "Umformungen"), (1, "lineare Unabhängigkeit"), (2, "Koordinaten")], {"independent": True, "coordinates": x},
             [vec(x), X.lin_comb(x, names)], "LA.VEC"),
        Part(4, r"Warum bilden die drei Vektoren eine Basis von $\mathbb{R}^3$? Können vier Vektoren aus $\mathbb{R}^3$ linear "
                "unabhängig sein?",
             [r"Drei linear unabhängige Vektoren eines dreidimensionalen Raums bilden eine Basis; zu jedem $\vec w$ gibt es genau eine "
              r"Darstellung. Vier Vektoren sind immer linear abhängig: Das homogene LGS hat $3$ Gleichungen und $4$ Unbekannte, "
              "also eine freie Variable."], [(2, "Basis"), (2, "vier Vektoren")], {"dimension": 3, "four_independent": False}, [],
             "LA.VEC", "template"),
        Part(5, rf"Für welches $t \in \mathbb{{R}}$ sind $\vec b_1$, $\vec b_2$ und $\vec c_t := {X.pm([[q[0]], [q[1]], ['t']])}$ linear "
                "abhängig?",
             [rf"Linear abhängig sind sie genau dann, wenn $\vec c_t$ in der von $\vec b_1, \vec b_2$ aufgespannten Ebene liegt. Alle "
              rf"Vektoren dieser Ebene erfüllen ${_lin(n, X.xs(3))} = 0$. Einsetzen: "
              rf"${X.affine(n[0] * q[0] + n[1] * q[1], [n[2]], ['t'])} = 0 \Leftrightarrow t = {t}$. (Mit dem Gauß-Verfahren "
              "erhält man dieselbe Bedingung.)"],
             [(3, "Bedingung"), (2, "Ergebnis")], {"q": q, "t": t}, [f"t = {t}$"], "LA.VEC")]
    return FinalTask("basis", form, "Lineare Unabhängigkeit und Basis",
                     "Gegeben seien " + ", ".join(rf"$\vec b_{j + 1} := {vec(cols[j])}$" for j in range(3))
                     + rf" und $\vec w := {vec(w)}$.", parts, {"b": cols, "w": w}, [_flat(m), w + _flat(m)])


# --------------------------------------------------------------------------- maps and matrices
@family("affine_map", {"compose17": ({"LA.MAP": 17}, {"la.affine", "la.map", "la.matrix_product"}, 16)})
def affine_map(rng: random.Random, form: str) -> FinalTask:
    while True:
        A, B = [[[rng.randint(-3, 4) for _ in range(2)] for _ in range(2)] for _ in range(2)]
        a, b = [[_nz(rng, -4, 5) for _ in range(2)] for _ in range(2)]
        dets = [M[0][0] * M[1][1] - M[0][1] * M[1][0] for M in (A, B)]
        ab, ba = X.ints(X.mul(A, B)), X.ints(X.mul(B, A))
        if all(dets) and sum(x == 0 for x in _flat(A) + _flat(B)) <= 2 and ab != ba and A != B:
            break
    t1 = [int(x) + y for x, y in zip(X.apply(A, b), a)]
    t2 = [int(x) + y for x, y in zip(X.apply(B, a), b)]
    p = [_nz(rng, -3, 4), _nz(rng, -3, 4)]
    fp = [int(x) + y for x, y in zip(X.apply(A, p), a)]

    def hom(M: list[list[int]], s: list[int]) -> str:
        return X.pm([[*M[0], s[0]], [*M[1], s[1]], [0, 0, 1]])
    parts = [
        Part(3, rf"Berechnen Sie $\vec f(\vec p)$ für $\vec p := {vec(p)}$. Warum ist $\vec f$ nicht linear?",
             [rf"$\vec f(\vec p) = {vec(fp)}$. Es ist $\vec f(\vec 0) = {vec(a)} \neq \vec 0$; eine lineare Abbildung bildet "
              r"$\vec 0$ auf $\vec 0$ ab."], [(1, "Bild"), (2, "Begründung")], {"p": p, "fp": fp, "linear": False}, [vec(fp)], "LA.MAP"),
        Part(6, r"Bestimmen Sie $\vec f \circ \vec g$ in der Form $\vec x \mapsto C\vec x + \vec c$.",
             [r"$\vec f(\vec g(\vec x)) = A(B\vec x + \vec b) + \vec a = (AB)\vec x + (A\vec b + \vec a)$, also "
              rf"\[C = AB = {X.pm(ab)}, \qquad \vec c = A\vec b + \vec a = {vec(t1)}.\]"],
             [(2, "Ansatz"), (2, "$C$"), (2, r"$\vec c$")], {"c": ab, "shift": t1}, [X.pm(ab), vec(t1)], "LA.MAP"),
        Part(4, r"Gilt $\vec f \circ \vec g = \vec g \circ \vec f$? Begründen Sie mit einer Rechnung.",
             [rf"Nein. Die Abbildungsmatrix von $\vec g \circ \vec f$ ist $BA = {X.pm(ba)} \neq AB$."],
             [(3, "Rechnung"), (1, "Schluss")], {"commute": False, "ba": ba, "shift_gf": t2}, [X.pm(ba)], "LA.MAP"),
        Part(4, r"Geben Sie die $3 \times 3$-Matrizen von $\vec f$ und $\vec f \circ \vec g$ in homogenen Koordinaten an.",
             [rf"$\vec f: {hom(A, a)}, \qquad \vec f \circ \vec g: {hom(ab, t1)}$"], [(2, r"$\vec f$"), (2, r"$\vec f \circ \vec g$")],
             {"hom_f": [[*A[0], a[0]], [*A[1], a[1]], [0, 0, 1]], "hom_fg": [[*ab[0], t1[0]], [*ab[1], t1[1]], [0, 0, 1]]},
             [hom(A, a), hom(ab, t1)], "LA.MAP")]
    return FinalTask("affine_map", form, "Affine Abbildungen",
                     rf"Gegeben seien $\vec f(\vec x) := A\vec x + \vec a$ und $\vec g(\vec x) := B\vec x + \vec b$ mit "
                     rf"\[A := {X.pm(A)},\; \vec a := {vec(a)},\; B := {X.pm(B)},\; \vec b := {vec(b)}.\]", parts,
                     {"A": A, "a": a, "B": B, "b": b}, [_flat(A) + a, _flat(B) + b])


@family("matrix_product", {"rules10": ({"LA.MAT": 10}, {"la.matrix_product", "la.transpose"}, 9)})
def matrix_product(rng: random.Random, form: str) -> FinalTask:
    while True:
        a = [[rng.randint(-4, 5) for _ in range(3)] for _ in range(2)]
        b = [[rng.randint(-3, 4) for _ in range(2)] for _ in range(3)]
        if sum(x == 0 for x in _flat(a) + _flat(b)) <= 2 and all(any(r) for r in a + b):
            break
    ab, ba = X.ints(X.mul(a, b)), X.ints(X.mul(b, a))
    abt = [list(r) for r in zip(*ab)]
    parts = [
        Part(5, r"Berechnen Sie $A \cdot B$ und $B \cdot A$.", [rf"$A \cdot B = {X.pm(ab)}, \qquad B \cdot A = {X.pm(ba)}$"],
             [(2, r"$A \cdot B$"), (3, r"$B \cdot A$")], {"ab": ab, "ba": ba}, [X.pm(ab), X.pm(ba)], "LA.MAT"),
        Part(3, r"Geben Sie $B^T \cdot A^T$ ohne eine weitere Matrizenmultiplikation an und nennen Sie die verwendete Regel.",
             [rf"$B^T \cdot A^T = (A \cdot B)^T = {X.pm(abt)}$"], [(1, "Regel"), (2, "Ergebnis")], {"abt": abt}, [X.pm(abt)], "LA.MAT"),
        Part(2, r"Welche der Produkte $A \cdot A$, $A \cdot A^T$, $B \cdot A^T$ sind definiert? Geben Sie für diese die Größe an.",
             [r"Nur $A \cdot A^T$ ist definiert: $(2 \times 3) \cdot (3 \times 2)$ ergibt eine $2 \times 2$-Matrix. Bei $A \cdot A$ und "
              r"$B \cdot A^T$ passen Spalten- und Zeilenzahl nicht zusammen."], [(1, "Auswahl"), (1, "Größe")],
             {"defined": [False, True, False], "shape": [2, 2]}, [r"Nur $A \cdot A^T$"], "LA.MAT")]
    return FinalTask("matrix_product", form, "Matrixprodukt", rf"Gegeben seien $A := {X.pm(a)}$ und $B := {X.pm(b)}$.", parts,
                     {"a": a, "b": b}, [_flat(a), _flat(b)])
