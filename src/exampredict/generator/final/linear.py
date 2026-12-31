"""Task families of linear algebra: vectors, linear maps, matrices, systems of linear equations, determinants,
eigenvalues and diagonalisation. Matrices are built from their solution, so all intermediate values stay small."""
from __future__ import annotations

import math
import random
from fractions import Fraction

from exampredict.generator.final import exact as X
from exampredict.generator.final.core import FinalTask, Part, family
from exampredict.generator.texfmt import frac
from exampredict.generator.v2 import fmt

vec = fmt.vec


def _small(m: list[list], bound: int) -> bool:
    return all(abs(x) <= bound for r in m for x in r)


def _flat(m: list[list]) -> list[int]:
    return [int(x) for r in m for x in r]


def _nz(rng: random.Random, lo: int, hi: int) -> int:
    return rng.choice([x for x in range(lo, hi + 1) if x])


def _ivec(v: list) -> list[int]:
    return [int(x) for x in v]


# --------------------------------------------------------------------------- vectors
@family("vectors", {"dot12": ({"LA.VEC": 12}, {"la.dot", "la.cross"}, 10)})
def vectors(rng: random.Random, form: str) -> FinalTask:
    nice = [(1, 2, 2), (2, 1, -2), (2, 3, 6), (3, -2, 6), (1, 4, 8), (4, 4, 7), (2, -6, 3), (1, -2, 2), (4, -1, 8)]
    while True:
        a, b = [list(rng.sample(rng.choice(nice), 3)) for _ in range(2)]
        a, b = [x * rng.choice([1, -1]) for x in a], [x * rng.choice([1, -1]) for x in b]
        d = sum(x * y for x, y in zip(a, b))
        na, nb = (math.isqrt(sum(x * x for x in v)) for v in (a, b))
        c1, c2 = _nz(rng, -4, 4), _nz(rng, -4, 4)
        rest = c1 * a[0] + c2 * a[1]
        cr = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        if d and abs(d) < na * nb and rest % a[2] == 0 and rest and any(cr):
            break
    t = -rest // a[2]
    cos = Fraction(d, na * nb)
    sq = " + ".join(f"{fmt.num(x)}^2" for x in a), " + ".join(f"{fmt.num(x)}^2" for x in b)
    prod = " + ".join(rf"{fmt.num(x)} \cdot {fmt.num(y)}" for x, y in zip(a, b))
    parts = [
        Part(4, r"Berechnen Sie $\vec a \bullet \vec b$ sowie die Normen $\|\vec a\|$ und $\|\vec b\|$.",
             [rf"$\vec a \bullet \vec b = {prod} = {d}$",
              rf"$\|\vec a\| = \sqrt{{{sq[0]}}} = {na}, \qquad \|\vec b\| = \sqrt{{{sq[1]}}} = {nb}$"],
             [(2, "Skalarprodukt"), (2, "Normen")], {"dot": d, "norms": [na, nb]}, [f"= {d}$", f"= {na},", f"= {nb}$"],
             "LA.VEC"),
        Part(2, r"Geben Sie den Kosinus des Winkels zwischen $\vec a$ und $\vec b$ an. Ist der Winkel spitz oder stumpf?",
             [rf"$\cos \varphi = \dfrac{{\vec a \bullet \vec b}}{{\|\vec a\| \cdot \|\vec b\|}} = {frac(cos)}$. Der Wert ist "
              + ("positiv, der Winkel ist spitz." if d > 0 else "negativ, der Winkel ist stumpf.")],
             [(1, "Kosinus"), (1, "Art des Winkels")], {"cos": [cos.numerator, cos.denominator], "acute": d > 0},
             [frac(cos)], "LA.VEC"),
        Part(3, rf"Für welches $t \in \mathbb{{R}}$ ist $\vec c := {X.pm([[c1], [c2], ['t']])}$ orthogonal zu $\vec a$?",
             [rf"$\vec a \bullet \vec c = {fmt.num(a[0])} \cdot {fmt.num(c1)} + {fmt.num(a[1])} \cdot {fmt.num(c2)} + "
              rf"{fmt.num(a[2])}\,t = {rest} + {fmt.num(a[2])}\,t = 0 \Leftrightarrow t = {t}$."],
             [(1, "Bedingung"), (2, "Auflösen")], {"c": [c1, c2], "t": t}, [f"t = {t}$"], "LA.VEC"),
        Part(3, r"Berechnen Sie das Kreuzprodukt $\vec a \times \vec b$ und prüfen Sie, dass es orthogonal zu $\vec a$ ist.",
             [rf"$\vec a \times \vec b = {vec(cr)}$. Probe: ${' + '.join(rf'{fmt.num(x)} \cdot {fmt.num(y)}' for x, y in zip(a, cr))} = 0$."],
             [(2, "Kreuzprodukt"), (1, "Probe")], {"cross": cr}, [vec(cr)], "LA.VEC")]
    return FinalTask("vectors", form, "Vektoren",
                     rf"Gegeben seien $\vec a := {vec(a)}$ und $\vec b := {vec(b)}$ aus $\mathbb{{R}}^3$.", parts,
                     {"a": a, "b": b}, [a + b])


# --------------------------------------------------------------------------- linear maps
def _map_tex(f: list[list[int]]) -> str:
    n = len(f[0])
    return X.pm([[X.lin_comb(r, X.xs(n))] for r in f]).replace("{r}", "{c}")


_MAP_REQ = {"la.map", "la.matrix_vector"}


@family("linear_map", {
    "show16": ({"LA.MAP": 13, "LA.MAT": 3}, _MAP_REQ, 14),
    "show20": ({"LA.MAP": 17, "LA.MAT": 3}, _MAP_REQ, 17),
    "compose24": ({"LA.MAP": 13, "LA.MAT": 11}, _MAP_REQ | {"la.matrix_product"}, 20)})
def linear_map(rng: random.Random, form: str) -> FinalTask:
    m, n = rng.choice([(2, 3), (3, 2)]) if form == "compose24" else rng.choice([(2, 3), (3, 3)])
    while True:
        f = [[rng.randint(-4, 4) for _ in range(n)] for _ in range(m)]
        if all(sum(x != 0 for x in r) >= 2 for r in f) and (n == 2 or any(x == 0 for r in f for x in r)):
            break
    v = [_nz(rng, -3, 4) for _ in range(n)]
    w = [_nz(rng, -3, 4) for _ in range(n)]
    while w == v:
        w = [_nz(rng, -3, 4) for _ in range(n)]
    fv, fw = _ivec(X.apply(f, v)), _ivec(X.apply(f, w))
    names = X.xs(n)
    first = X.lin_comb(f[0], names)

    def row(vals: list[str]) -> str:
        return X.lin_comb(f[0], [f"({x})" for x in vals])

    cols = [[f[i][j] for i in range(m)] for j in range(n)]
    img = r",\quad ".join(rf"\vec f(\vec e_{{{j + 1}}}) = {vec(cols[j])}" for j in range(n))
    parts = [
        Part(6, r"Zeigen Sie, dass $\vec f$ linear ist.",
             [r"Es seien $\vec x, \vec y \in \mathbb{R}^" + str(n) + r"$ und $\alpha \in \mathbb{R}$. Jede Komponente von "
              r"$\vec f$ ist eine Summe von Vielfachen der Eingabekomponenten. Für die erste Komponente gilt",
              rf"\[\begin{{aligned}}f_1(\vec x + \vec y) &= {row([f'x_{{{j + 1}}} + y_{{{j + 1}}}' for j in range(n)])}\\ &= ({first}) + "
              rf"({X.lin_comb(f[0], [f'y_{{{j + 1}}}' for j in range(n)])}) = f_1(\vec x) + f_1(\vec y),\end{{aligned}}\]",
              rf"\[f_1(\alpha \vec x) = {row([rf'\alpha x_{{{j + 1}}}' for j in range(n)])} = \alpha \cdot ({first}) = "
              r"\alpha\, f_1(\vec x).\]",
              r"Für die übrigen Komponenten rechnet man genauso. Also $\vec f(\vec x + \vec y) = \vec f(\vec x) + "
              r"\vec f(\vec y)$ und $\vec f(\alpha \vec x) = \alpha \vec f(\vec x)$."],
             [(1, "Ansatz mit beiden Bedingungen"), (3, "Additivität"), (2, "Homogenität")], {"linear": True}, [first],
             "LA.MAP", "template"),
        Part(3, r"Bestimmen Sie die Abbildungsmatrix $F$ von $\vec f$.",
             [rf"Die Spalten von $F$ sind die Bilder der Basisvektoren: ${img}$. Also $F = {X.pm(f)}$."],
             [(1, "Spalten als Bilder der Basisvektoren"), (2, "Matrix")], {"matrix": f}, [X.pm(f)], "LA.MAP"),
        Part(3, rf"Berechnen Sie mit Hilfe von $F$ die Bilder von $\vec v := {vec(v)}$ und $\vec w := {vec(w)}$.",
             [rf"$\vec f(\vec v) = F \vec v = {vec(fv)}, \qquad \vec f(\vec w) = F \vec w = {vec(fw)}$"],
             [(2, r"$F\vec v$"), (1, r"$F\vec w$")], {"v": v, "w": w, "images": [fv, fw]}, [vec(fv), vec(fw)], "LA.MAT")]
    kind = rng.choice(["shift", "square", "product"])
    c = _nz(rng, 1, 5)
    g1, g2 = {"shift": (f"x_1 + {c}", "x_2"), "square": ("x_1^2", f"{c}x_2" if c > 1 else "x_2"),
              "product": (r"x_1 \cdot x_2", "x_1")}[kind]
    why = {"shift": rf"$\vec g(\vec 0) = {vec([c, 0])} \neq \vec 0$, eine lineare Abbildung erfüllt aber "
                    r"$\vec g(\vec 0) = \vec 0$.",
           "square": rf"$\vec g(2\vec e_1) = {vec([4, 0])}$, aber $2\,\vec g(\vec e_1) = {vec([2, 0])}$.",
           "product": rf"Mit $\vec u := {vec([1, 1])}$ ist $\vec g(2\vec u) = {vec([4, 2])}$, aber "
                      rf"$2\,\vec g(\vec u) = {vec([2, 2])}$."}[kind]
    parts.append(Part(4, rf"Ist die Abbildung $\vec g: \mathbb{{R}}^2 \to \mathbb{{R}}^2$ mit $\vec g(\vec x) := "
                         rf"{X.pm([[g1], [g2]]).replace('{r}', '{c}')}$ linear? Beweisen Sie Ihre Aussage oder geben Sie ein "
                         "Gegenbeispiel an.", ["Nein. " + why], [(1, "Entscheidung"), (3, "Gegenbeispiel mit Rechnung")],
                      {"linear": False, "kind": kind, "c": c}, [why], "LA.MAP"))
    facts: dict = {"f": f}
    objects = [_flat(f)]
    if form == "show20":
        al, be = rng.sample([-3, -2, 2, 3, 4], 2)
        u = [al * x + be * y for x, y in zip(fv, fw)]
        parts.append(Part(4, rf"Berechnen Sie $\vec f({al}\vec v {'+' if be > 0 else '-'} {abs(be)}\vec w)$ nur aus den "
                             r"Bildern $\vec f(\vec v)$ und $\vec f(\vec w)$. Welche Eigenschaften von $\vec f$ verwenden Sie?",
                          [rf"Additivität und Homogenität liefern $\vec f({al}\vec v {'+' if be > 0 else '-'} {abs(be)}\vec w) = "
                           rf"{al}\,\vec f(\vec v) {'+' if be > 0 else '-'} {abs(be)}\,\vec f(\vec w) = {vec(u)}$."],
                          [(2, "Eigenschaften benannt und verwendet"), (2, "Rechnung")],
                          {"alpha": al, "beta": be, "image": u}, [vec(u)], "LA.MAP"))
    if form == "compose24":
        while True:
            h = [[rng.randint(-3, 3) for _ in range(m)] for _ in range(n)]
            if all(any(r) for r in h):
                break
        fh, hf = X.ints(X.mul(f, h)), X.ints(X.mul(h, f))
        parts.append(Part(8, rf"Eine weitere lineare Abbildung $\vec h: \mathbb{{R}}^{m} \to \mathbb{{R}}^{n}$ hat die "
                             rf"Abbildungsmatrix $H := {X.pm(h)}$. Bestimmen Sie die Abbildungsmatrizen von "
                             r"$\vec f \circ \vec h$ und $\vec h \circ \vec f$.",
                          [rf"$F \cdot H = {X.pm(fh)}, \qquad H \cdot F = {X.pm(hf)}$"],
                          [(4, r"$F \cdot H$"), (4, r"$H \cdot F$")], {"h": h, "fh": fh, "hf": hf},
                          [X.pm(fh), X.pm(hf)], "LA.MAT"))
        objects.append(_flat(h))
    body = _map_tex(f)
    return FinalTask("linear_map", form, "Lineare Abbildungen",
                     rf"Gegeben sei die Abbildung $\vec f: \mathbb{{R}}^{n} \to \mathbb{{R}}^{m}$ mit \[\vec f(\vec x) := {body}"
                     r"\qquad\text{für } \vec x := " + X.pm([[x] for x in names]) + r".\]", parts, facts, objects)


# --------------------------------------------------------------------------- matrices
@family("matrices", {
    "sum8": ({"LA.MAT": 8}, {"la.matrix_sum", "la.matrix_vector"}, 7),
    "inverse14": ({"LA.MAT": 14}, {"la.matrix_product", "la.matrix_inverse", "la.lgs", "la.transpose"}, 13)})
def matrices(rng: random.Random, form: str) -> FinalTask:
    if form == "sum8":
        n = 3
        a, b = [[[rng.randint(-5, 6) for _ in range(n)] for _ in range(2)] for _ in range(2)]
        al, be = rng.choice([2, 3, 4]), rng.choice([-3, -2, -1])
        c = [[al * x + be * y for x, y in zip(r, s)] for r, s in zip(a, b)]
        v = [_nz(rng, -3, 3) for _ in range(n)]
        cv = _ivec(X.apply(c, v))
        j = rng.randint(1, n)
        bt = "" if be == -1 else str(-be)
        parts = [Part(3, rf"Berechnen Sie $C := {al}A - {bt}B$.", [rf"$C = {X.pm(c)}$"], [(3, "alle Einträge")],
                      {"alpha": al, "beta": be, "c": c}, [X.pm(c)], "LA.MAT"),
                 Part(3, rf"Berechnen Sie $C \vec v$ für $\vec v := {vec(v)}$.",
                      [r"$C \vec v = " + X.pm([[" + ".join(rf"{fmt.num(x)} \cdot {fmt.num(y)}" for x, y in zip(r, v))]
                                               for r in c]).replace("{r}", "{c}") + f" = {vec(cv)}$"],
                      [(2, "Zeile mal Spalte"), (1, "Ergebnis")], {"v": v, "cv": cv}, [vec(cv)], "LA.MAT"),
                 Part(2, rf"Geben Sie $A \vec e_{j}$ ohne Rechnung an und begründen Sie kurz.",
                      [rf"$A \vec e_{j}$ ist die {j}. Spalte von $A$: ${vec([r[j - 1] for r in a])}$."],
                      [(1, "Vektor"), (1, "Begründung")], {"j": j, "column": [r[j - 1] for r in a]},
                      [vec([r[j - 1] for r in a])], "LA.MAT")]
        return FinalTask("matrices", form, "Matrizen",
                         rf"Gegeben seien $A := {X.pm(a)}$ und $B := {X.pm(b)}$ aus $\mathbb{{R}}^{{(2,3)}}$.", parts,
                         {"a": a, "b": b}, [_flat(a), _flat(b)])
    while True:
        a, inv = X.unimodular(rng, 3)
        if _small(a, 6) and _small(inv, 9) and sum(x == 0 for r in a for x in r) <= 2 and a[0][0] == 1:
            break
    b = [[rng.randint(-3, 3) for _ in range(2)] for _ in range(3)]
    while not all(any(r) for r in b):
        b = [[rng.randint(-3, 3) for _ in range(2)] for _ in range(3)]
    ab = X.ints(X.mul(a, b))
    y = [rng.randint(-4, 5) for _ in range(3)]
    while not any(y):
        y = [rng.randint(-4, 5) for _ in range(3)]
    x = _ivec(X.apply(inv, y))
    _, stages = X.inverse(a)
    parts = [Part(4, r"Berechnen Sie $A \cdot B$ und geben Sie $B^T$ an.",
                  [rf"$A \cdot B = {X.pm(ab)}, \qquad B^T = {X.pm([list(r) for r in zip(*b)])}$"],
                  [(3, r"$A \cdot B$"), (1, "$B^T$")], {"b": b, "ab": ab}, [X.pm(ab)], "LA.MAT"),
             Part(8, r"Bestimmen Sie mit dem Gauß-Jordan-Verfahren die inverse Matrix $A^{-1}$. Dokumentieren Sie alle "
                     "Zeilenoperationen.",
                  ["Umformung von $(A \\mid E)$:", *X.chain(stages, 3), rf"Also $A^{{-1}} = {X.pm(inv)}$."],
                  [(1, "Ansatz mit Einheitsmatrix"), (5, "Umformungen"), (2, "Ergebnis")], {"inverse": inv}, [X.pm(inv)],
                  "LA.MAT"),
             Part(2, rf"Lösen Sie $A \vec x = {vec(y)}$ mit Hilfe von $A^{{-1}}$.",
                  [rf"$\vec x = A^{{-1}} \vec y = {vec(x)}$"], [(2, "Lösung")], {"y": y, "x": x}, [vec(x)], "LA.MAT")]
    return FinalTask("matrices", form, "Matrizen",
                     rf"Gegeben seien $A := {X.pm(a)}$ und $B := {X.pm(b)}$.", parts, {"a": a}, [_flat(a)])


# --------------------------------------------------------------------------- systems of linear equations
def _system(rows: list[list], rhs: list, names: list[str]) -> str:
    """System with one aligned column per variable; coefficients are numbers or LaTeX strings."""
    out = []
    for r, y in zip(rows, rhs):
        cells, started = [], False
        for c, n in zip(r, names):
            if isinstance(c, str):
                cells += ["+" if started else "", f"({c})\\,{n}"]
                started = True
            elif c == 0:
                cells += ["", ""]
            else:
                sign = "-" if c < 0 else ("+" if started else "")
                mag = "" if abs(c) == 1 else str(abs(c))
                cells += [sign if started else "", (sign if not started else "") + mag + n]
                started = True
        out.append(" & ".join([*cells, "=", y if isinstance(y, str) else str(y)]))
    return r"\begin{array}{" + "r@{\\;}r@{\\;}" * len(names) + r"c@{\;}r}" + r" \\ ".join(out) + r"\end{array}"


@family("lgs_parameter", {
    "cases18": ({"LA.LGS": 18}, {"la.lgs", "la.lgs_parameter"}, 17),
    "cases22": ({"LA.LGS": 22}, {"la.lgs", "la.lgs_parameter"}, 20)})
def lgs_parameter(rng: random.Random, form: str) -> FinalTask:
    """Echelon form (1 a b | y1), (0 1 g | y2), (0 0 a^2-r^2 | c(a -+ r)): one parameter value without solution, one
    with infinitely many, otherwise exactly one."""
    while True:
        r = rng.choice([1, 2, 3])
        s = rng.choice([1, -1])                       # infinitely many solutions for a = s*r, none for a = -s*r
        al, be, ga = _nz(rng, -2, 3), rng.randint(-2, 3), _nz(rng, -2, 2)
        y1, y2, c = rng.randint(-3, 5), rng.randint(-3, 4), rng.choice([1, 2])
        l21, l31, l32 = _nz(rng, -2, 3), _nz(rng, -2, 3), _nz(rng, -2, 2)
        k = l31 * be + l32 * ga - r * r               # a_33 = a^2 + k
        a2 = [l21, l21 * al + 1, l21 * be + ga]
        a3 = [l31, l31 * al + l32]
        c0 = l31 * y1 + l32 * y2 - c * s * r          # rhs_3 = c*a + c0
        if all(a2) and all(a3) and max(map(abs, [*a2, *a3, k, c0])) <= 9:
            break
    inf, non = s * r, -s * r
    rhs = [y1, l21 * y1 + y2, X.pa([c, c0])]
    third = X.pa([1, 0, k])
    sys_tex = _system([[1, al, be], a2, [*a3, third]], rhs, X.xs(3))
    ops1 = ["", X._op(1, 0, Fraction(l21)), X._op(2, 0, Fraction(l31))]
    m1 = [[1, al, be, y1], [*a2, rhs[1]], [*a3, third, rhs[2]]]
    m2 = [[1, al, be, y1], [0, 1, ga, y2], [0, l32, X.pa([1, 0, k - l31 * be]), X.pa([c, c0 - l31 * y1])]]
    ops2 = ["", "", X._op(2, 1, Fraction(l32))]
    last, lasty = X.pa([1, 0, -r * r]), X.pa([c, -c * s * r])
    m3 = [[1, al, be, y1], [0, 1, ga, y2], [0, 0, last, lasty]]
    # general solution for a = inf: x3 = t, x2 = y2 - g t, x1 = y1 - al*x2 - be*t
    p = [y1 - al * y2, y2, 0]
    d = [al * ga - be, -ga, 1]
    fact = rf"(a - {r})(a + {r})"
    parts = [
        Part(8, "Bringen Sie das LGS mit dem Gauß-Verfahren auf Zeilen-Stufen-Form. Führen Sie dabei $a$ als Parameter mit "
                "und dokumentieren Sie die Zeilenoperationen.",
             ["Gauß-Matrix und Umformungen:", r"\[" + X.aug(m1, 3, ops1) + r"\]", r"\[\Leftrightarrow\; " + X.aug(m2, 3, ops2)
              + r" \;\Leftrightarrow\; " + X.aug(m3, 3) + r"\]"],
             [(2, "Gauß-Matrix"), (3, "erste Spalte"), (3, "zweite Spalte")],
             {"echelon": {"rows": [[1, al, be, y1], [0, 1, ga, y2]], "last": [1, 0, -r * r], "last_rhs": [c, -c * s * r]}},
             [X.aug(m3, 3)], "LA.LGS"),
        Part(2, "Wählen Sie $a$ so, dass das System unlösbar ist, und erklären Sie dies an der letzten Zeile Ihrer Umformung.",
             [rf"Es ist ${last} = {fact}$. Für $a = {non}$ lautet die letzte Zeile "
              rf"$0 \cdot x_3 = {c * non - c * s * r}$. Das ist nie erfüllt."],
             [(1, "Wert"), (1, "Begründung")], {"none": non}, [f"$a = {non}$"], "LA.LGS"),
        Part(6, "Wählen Sie nun $a$ so, dass die Lösung nicht eindeutig ist. Beschreiben Sie alle Lösungen dieses Falls mit "
                "einem Stützvektor und einem Richtungsvektor.",
             [rf"Für $a = {inf}$ lautet die letzte Zeile $0 = 0$; $x_3 = t$ ist frei wählbar. Rückwärtseinsetzen: "
              rf"$x_2 = {X.affine(y2, [-ga], ['t'])}$ und "
              rf"$x_1 = {X.affine(y1, [-al, -be], ['x_2', 't'])} = {X.affine(p[0], [d[0]], ['t'])}$.",
              rf"\[\mathbb{{L}} = \left\{{ {vec(p)} + t \cdot {vec(d)} \;\middle|\; t \in \mathbb{{R}} \right\}}\]"],
             [(1, "Wert"), (3, "Rückwärtseinsetzen"), (2, "Lösungsmenge")], {"infinite": inf, "p": p, "d": d},
             [f"$a = {inf}$", vec(p), vec(d)], "LA.LGS"),
        Part(2, "Warum hat das LGS für alle übrigen Werte von $a$ genau eine Lösung?",
             [rf"Für $a \notin \{{{-r}, {r}\}}$ ist ${last} \neq 0$. Dann hat jede Spalte der Koeffizientenmatrix ein "
              "Stufenelement (Rang $3$). Es gibt keine freie Variable, also ist die Lösung eindeutig."],
             [(2, "Rang oder Stufenelemente")], {"excluded": sorted([-r, r])}, [rf"\{{{-r}, {r}\}}"], "LA.LGS",
             "template")]
    if form == "cases22":
        a0 = 1 - s * r                                # never one of the special values; x_3 = c is an integer
        z = Fraction(c)
        x2 = y2 - ga * z
        sol = [y1 - al * x2 - be * z, x2, z]
        parts.append(Part(4, f"Bestimmen Sie die Lösung für $a = {a0}$.",
                          [rf"Letzte Zeile: ${X.pa([a0 * a0 - r * r])} \cdot x_3 = {c * a0 - c * s * r}$, also "
                           rf"$x_3 = {frac(z)}$. Rückwärtseinsetzen liefert $\vec x = {vec(sol)}$."],
                          [(1, "$x_3$"), (3, "Rückwärtseinsetzen")], {"a0": a0, "x": _ivec(sol)}, [vec(sol)], "LA.LGS"))
    return FinalTask("lgs_parameter", form, "Lineare Gleichungssysteme",
                     rf"Gegeben sei das von $a \in \mathbb{{R}}$ abhängige lineare Gleichungssystem \[{sys_tex}\]", parts,
                     {"a": [[1, al, be], a2, a3], "a33": [1, 0, k], "y": [y1, rhs[1]], "y3": [c, c0]},
                     [[1, al, be, y1, *a2, rhs[1]]])


def _general(rref: list[list], piv: list[int], n: int) -> tuple[list, dict[int, list]]:
    p = [Fraction(0)] * n
    for i, j in enumerate(piv):
        p[j] = Fraction(rref[i][n])
    dirs = {}
    for f in range(n):
        if f in piv:
            continue
        v = [Fraction(0)] * n
        v[f] = Fraction(1)
        for i, j in enumerate(piv):
            v[j] = -Fraction(rref[i][f])
        dirs[f] = v
    return p, dirs


def _solution_set(p: list, dirs: dict[int, list]) -> str:
    free = "".join(rf" + x_{{{f + 1}}} \cdot {vec(d)}" for f, d in dirs.items())
    who = ", ".join(rf"x_{{{f + 1}}}" for f in dirs)
    return rf"\mathbb{{L}} = \left\{{ {vec(p)}{free} \;\middle|\; {who} \in \mathbb{{R}} \right\}}"


@family("lgs_solve", {
    "jordan18": ({"LA.LGS": 18}, {"la.lgs", "la.kernel_rank"}, 17),
    "read10": ({"LA.LGS": 10}, {"la.lgs", "la.kernel_rank"}, 8)})
def lgs_solve(rng: random.Random, form: str) -> FinalTask:
    n = 5 if form == "read10" else 4
    piv = rng.choice([[0, 1, 3], [0, 2, 3], [0, 2, 4], [0, 1, 4]] if n == 5 else [[0, 1, 3], [0, 2, 3], [0, 1]])
    rk = len(piv)
    while True:
        rref = []
        for i in range(rk):
            row = [0] * (n + 1)
            row[piv[i]] = 1
            for j in range(piv[i] + 1, n):
                if j not in piv:
                    row[j] = _nz(rng, -3, 4) if rng.random() < 0.8 else 0
            row[n] = rng.randint(-4, 6)
            rref.append(row)
        full = rref + [[0] * (n + 1)] * (3 - rk)
        if form == "read10":
            m = full
            if any(r[n] for r in rref) and any(rref[0][j] for j in range(n) if j not in piv):
                break
            continue
        lower = X.unit_lower(rng, 3, (-2, -1, 1, 2, 3))
        upper = [[1 if i == j else _nz(rng, -2, 2) if i < j < rk else 0 for j in range(3)] for i in range(3)]
        m = X.ints(X.mul(X.mul(lower, upper), full))
        if _small(m, 12) and all(any(r[:n]) for r in m) and sum(x == 0 for r in m for x in r) <= 3 and rref[0][n]:
            break
    p, dirs = _general(full, piv, n)
    dep = ", ".join(rf"x_{{{j + 1}}}" for j in piv)
    fre = ", ".join(rf"x_{{{j + 1}}}" for j in dirs)
    sset = _solution_set(p, dirs)
    nf = n - rk
    ans_vars = {"dependent": [j + 1 for j in piv], "free": [j + 1 for j in dirs]}
    ans_sol = {"p": _ivec(p), "dirs": [_ivec(d) for d in dirs.values()]}
    hom = r" + ".join(rf"x_{{{f + 1}}} \cdot {vec(d)}" for f, d in dirs.items())
    p_vars = Part(2, "Teilen Sie die Unbekannten in abhängige und freie Variablen ein.",
                  [rf"Abhängig (Spalten mit Stufenelement): ${dep}$. Frei wählbar: ${fre}$."],
                  [(1, "abhängige"), (1, "freie Variablen")], ans_vars, [f"${dep}$", f"${fre}$"], "LA.LGS")
    p_rank = Part(3, "Geben Sie den Rang der Koeffizientenmatrix $A$ an und bestätigen Sie den Rangsatz. Wie lautet der "
                     r"Kern von $A$, also die Lösungsmenge von $A\vec x = \vec 0$?",
                  [rf"$\operatorname{{rang}} A = {rk}$. Rangsatz: $n = {n} = {rk} + {nf}$ (Rang plus Zahl der freien "
                   rf"Variablen). Der Kern besteht aus allen Vektoren ${hom}$ mit ${fre} \in \mathbb{{R}}$."],
                  [(1, "Rang"), (1, "Rangsatz"), (1, "Kern")], {"rank": rk, "n": n, "free": nf},
                  [rf"\operatorname{{rang}} A = {rk}$", f"{n} = {rk} + {nf}"], "LA.LGS")
    p_sol = Part(5, "Geben Sie die vollständige Lösungsmenge in Vektorschreibweise an. Trennen Sie dabei eine spezielle Lösung "
                    "und die homogene Lösung.",
                 ["Mit den freien Variablen als Parametern:", rf"\[{sset}\]"], [(2, "spezielle Lösung"), (3, "homogene Lösung")], ans_sol, [sset], "LA.LGS")
    if form == "read10":
        intro = (r"Ein lineares Gleichungssystem $A \vec x = \vec y$ wurde bereits vollständig umgeformt. Die Gauß-Matrix "
                 rf"lautet jetzt \[{X.aug(m, n)}.\]")
        parts = [p_vars, p_rank, p_sol]
    else:
        stages, _ = X.gauss_jordan(m, n)
        sys_tex = _system([r[:n] for r in m], [r[n] for r in m], X.xs(n))
        intro = rf"Gegeben sei das lineare Gleichungssystem \[{sys_tex}\]"
        parts = [Part(8, "Überführen Sie das LGS mit dem Gauß-Jordan-Verfahren in die reduzierte Zeilen-Stufen-Form. "
                         "Dokumentieren Sie die Zeilenoperationen.", ["Gauß-Matrix und Umformungen:", *X.chain(stages, n)],
                      [(1, "Gauß-Matrix"), (4, "Vorwärtselimination"), (3, "Rückwärtselimination")],
                      {"rref": [[int(x) for x in r] for r in full]}, [X.aug(full, n)], "LA.LGS"), p_vars, p_sol, p_rank]
    return FinalTask("lgs_solve", form, "Lineare Gleichungssysteme", intro, parts,
                     {"matrix": [list(map(int, r)) for r in m], "n": n, "reduced": form == "read10"}, [_flat(m)])


# --------------------------------------------------------------------------- determinants
def _sarrus(a: list[list[int]]) -> tuple[str, int]:
    trip = [((0, 0), (1, 1), (2, 2), 1), ((0, 1), (1, 2), (2, 0), 1), ((0, 2), (1, 0), (2, 1), 1),
            ((0, 2), (1, 1), (2, 0), -1), ((0, 0), (1, 2), (2, 1), -1), ((0, 1), (1, 0), (2, 2), -1)]
    out, tot = "", 0
    for i, (p, q, r, s) in enumerate(trip):
        f = [a[x][y] for x, y in (p, q, r)]
        out += (" + " if s > 0 else " - ") if i else ""
        out += r" \cdot ".join(fmt.num(x) for x in f)
        tot += s * f[0] * f[1] * f[2]
    return out, tot


def _minor(a: list[list[int]], i: int, j: int) -> list[list[int]]:
    return [[x for c, x in enumerate(r) if c != j] for k, r in enumerate(a) if k != i]


def _laplace(a: list[list[int]], j: int) -> tuple[str, int]:
    """Expansion along column j: only non-zero entries are written."""
    terms, tot = [], 0
    for i, r in enumerate(a):
        if r[j] == 0:
            continue
        s, d = (-1) ** (i + j), int(X.det(_minor(a, i, j)))
        mm = _minor(a, i, j)
        terms.append(rf"{'+' if s > 0 else '-'} {fmt.num(r[j])} \cdot \det{X.pm(mm)}")
        tot += s * r[j] * d
    return " ".join(terms).removeprefix("+ "), tot


def _det3(rng: random.Random, zeros: int, bound: int = 5) -> list[list[int]]:
    while True:
        a = [[rng.randint(-3, bound) for _ in range(3)] for _ in range(3)]
        d = X.det(a)
        if d and abs(d) <= 60 and sum(x == 0 for r in a for x in r) == zeros and all(any(r) for r in a):
            return a


@family("determinants", {
    "rules24": ({"LA.DET": 24}, {"la.determinant", "la.transpose", "la.matrix_product", "la.matrix_inverse"}, 21),
    "rules14": ({"LA.DET": 14}, {"la.determinant", "la.transpose", "la.matrix_product", "la.matrix_inverse"}, 12),
    "laplace12": ({"LA.DET": 12}, {"la.determinant"}, 12)})
def determinants(rng: random.Random, form: str) -> FinalTask:
    if form == "laplace12":
        while True:
            a = [[rng.randint(-3, 5) for _ in range(4)] for _ in range(4)]
            j = rng.randrange(4)
            i = rng.randrange(4)
            for k in range(4):
                if k != i:
                    a[k][j] = 0
            a[i][j] = _nz(rng, -3, 4)
            sub = _minor(a, i, j)
            z = min(sum(x == 0 for x in col) for col in zip(*sub))
            d = int(X.det(a))
            if d and abs(d) <= 250 and z == 0 and sum(x == 0 for r in sub for x in r) == 1:
                break
        st, sv = _sarrus(sub)
        lap, _ = _laplace(a, j)
        parts = [Part(12, "", [rf"Entwicklung nach der {j + 1}. Spalte, weil dort nur ein Eintrag ungleich $0$ steht:",
                               rf"\[\det A = {lap}\]", rf"Regel von Sarrus: \[{st} = {sv}\]",
                               rf"Also $\det A = {'' if (i + j) % 2 == 0 else '-'}{fmt.num(a[i][j])} \cdot {fmt.num(sv)} = {d}$."],
                      [(3, "günstige Entwicklung gewählt"), (2, "Vorzeichen"), (5, "Unterdeterminante"), (2, "Ergebnis")],
                      {"det": d}, [f"= {d}$"], "LA.DET")]
        return FinalTask("determinants", form, "Determinanten",
                         r"Bestimmen Sie die Determinante der Matrix \[A := " + X.pm(a) + r" \in \mathbb{R}^{(4,4)}.\] "
                         "Wählen Sie einen möglichst günstigen Weg und dokumentieren Sie alle Schritte.", parts, {"a": a},
                         [_flat(a)])
    a, b = _det3(rng, 1), _det3(rng, 2)
    st, da = _sarrus(a)
    j = max(range(3), key=lambda c: sum(r[c] == 0 for r in b))
    lap, db = _laplace(b, j)
    vals = [rf"\det {X.pm(_minor(b, i, j))} = {int(X.det(_minor(b, i, j)))}" for i in range(3) if b[i][j]]
    parts = [Part(4, rf"Gegeben ist $A := {X.pm(a)}$. Ermitteln Sie $\det A$ nach Sarrus.",
                  [rf"$\det A = {st} = {da}$"], [(3, "sechs Produkte"), (1, "Ergebnis")], {"a": a, "det": da},
                  [f"= {da}$"], "LA.DET"),
             Part(4, rf"Berechnen Sie die Determinante von $B := {X.pm(b)}$ durch Laplace-Entwicklung nach der {j + 1}. Spalte.",
                  ["Entwicklung:", rf"\[\det B = {lap} = {db}\]", rf"mit ${',\\quad '.join(vals)}$."],
                  [(2, "Entwicklung mit Vorzeichen"), (2, "Unterdeterminanten und Ergebnis")],
                  {"b": b, "column": j, "det": db}, [rf"= {db}\]"], "LA.DET")]
    objects = [_flat(a), _flat(b)]
    if form == "rules24":
        while True:
            low = X.unit_lower(rng, 4, (-1, 1, 2))
            up = [[_nz(rng, -3, 3) if i == k else rng.randint(-2, 3) if k > i else 0 for k in range(4)] for i in range(4)]
            c = X.ints(X.mul(low, up))
            if _small(c, 9) and abs(up[0][0]) <= 2 and sum(x == 0 for r in c for x in r) <= 4:
                break
        stages, _ = X.gauss_jordan(c, 4, upward=False)
        dc = math.prod(up[i][i] for i in range(4))
        chain = [r"\[" + X.pm(m) + (r"\;\begin{array}{l}" + r" \\ ".join(f"{{}}{o}" for o in ops) + r"\end{array}"
                                    if any(ops) else "") + r"\]" for m, ops in stages]
        diag = r" \cdot ".join(fmt.num(up[i][i]) for i in range(4))
        parts.append(Part(10, rf"Bringen Sie $C := {X.pm(c)}$ durch Zeilenumformungen auf obere Dreiecksform und "
                              "berechnen Sie damit die Determinante. Geben Sie an, wie sich Ihre Umformungen auf die "
                              "Determinante auswirken.",
                          ["Umformungen:", *chain, "Das Addieren eines Vielfachen einer Zeile zu einer anderen ändert die Determinante nicht. "
                                   rf"Also $\det C = {diag} = {dc}$ (Produkt der Diagonale)."],
                          [(7, "Dreiecksform"), (1, "Wirkung der Umformungen"), (2, "Determinante")], {"c": c, "det": dc},
                          [f"= {dc}$"], "LA.DET"))
        objects.append(_flat(c))
    n, d = rng.choice([3, 4]), rng.choice([2, 3, 5, -2, -3])
    al, e = rng.choice([2, 3]), rng.choice([2, 3])
    v = {"scaled": al ** n * d, "transpose": d, "inverse": [1, d] if d > 0 else [-1, -d], "power": d ** e}
    inv = frac(Fraction(1, d))
    parts.append(Part(6, rf"Für eine nicht näher bekannte Matrix $D \in \mathbb{{R}}^{{({n},{n})}}$ gelte $\det D = {d}$. "
                         rf"Bestimmen Sie $\det({al}D)$, $\det(D^T)$, $\det(D^{{-1}})$ und $\det(D^{e})$ mit kurzer Begründung.",
                      [rf"$\det({al}D) = {al}^{n} \cdot {fmt.num(d)} = {v['scaled']}$ (Faktor {al} in jeder der {n} Zeilen), "
                       rf"$\det(D^T) = {d}$, $\det(D^{{-1}}) = \tfrac{{1}}{{\det D}} = {inv}$, "
                       rf"$\det(D^{e}) = (\det D)^{e} = {v['power']}$ (Multiplikationssatz)."],
                      [(2, rf"$\det({al}D)$"), (1, r"$\det(D^T)$"), (2, r"$\det(D^{-1})$"), (1, rf"$\det(D^{e})$")],
                      {"n": n, "d": d, "alpha": al, "e": e, **v}, [f"= {v['scaled']}$", f"= {inv}$", f"= {v['power']}$"],
                      "LA.DET"))
    return FinalTask("determinants", form, "Determinanten", "", parts, {}, objects)


# --------------------------------------------------------------------------- eigenvalues
def _charpoly_tex(desc: list) -> str:
    return fmt.poly(desc, r"\lambda")


def _primitive(v: list[int]) -> list[int]:
    g = math.gcd(*v)
    v = [x // g for x in v]
    return [-x for x in v] if next(x for x in v if x) < 0 else v


@family("eigen2", {
    "full25": ({"LA.EIGEN": 25}, {"la.eigen", "la.diagonal", "la.matrix_product", "la.matrix_inverse", "la.lgs"}, 22),
    "short16": ({"LA.EIGEN": 16}, {"la.eigen", "la.diagonal", "la.lgs"}, 14)})
def eigen2(rng: random.Random, form: str) -> FinalTask:
    while True:
        s, si = X.unimodular(rng, 2)
        l1, l2 = rng.sample([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6], 2)
        a = X.ints(X.mul(X.mul(s, [[l1, 0], [0, l2]]), si))
        if _small(a, 12) and all(x for r in a for x in r) and l1 + l2:
            break
    lo, hi = sorted((l1, l2))
    vs = {l1: _primitive([s[0][0], s[1][0]]), l2: _primitive([s[0][1], s[1][1]])}
    tr, d = a[0][0] + a[1][1], a[0][0] * a[1][1] - a[0][1] * a[1][0]
    chi = [1, -tr, d]

    def ent(x: int) -> str:
        return rf"{x} - \lambda"

    disc = tr * tr - 4 * d
    ev = []
    for lam in (lo, hi):
        m = [[a[0][0] - lam, a[0][1]], [a[1][0], a[1][1] - lam]]
        ev.append(rf"$\lambda = {lam}$: ${X.pm(m)}\,\vec v = \vec 0$, also ${X.lin_comb(m[0], ['v_1', 'v_2'])} = 0$. Ein "
                  rf"Eigenvektor ist $\vec v = {vec(vs[lam])}$; geometrische Vielfachheit $1$.")
    parts = [
        Part(4, r"Stellen Sie $\chi_A(\lambda) = \det(A - \lambda E)$ auf und schreiben Sie das Ergebnis als Summe von Potenzen von $\lambda$.",
             [rf"$\chi_A(\lambda) = \det(A - \lambda E) = \det{X.pm([[ent(a[0][0]), a[0][1]], [a[1][0], ent(a[1][1])]])} = "
              rf"({ent(a[0][0])})({ent(a[1][1])}) - {fmt.num(a[0][1])} \cdot {fmt.num(a[1][0])} = {_charpoly_tex(chi)}$"],
             [(2, r"$\det(A - \lambda E)$"), (2, "ausmultipliziert")], {"chi": chi}, [_charpoly_tex(chi)], "LA.EIGEN"),
        Part(4, "Lösen Sie die charakteristische Gleichung. Notieren Sie zu jeder Lösung ihre algebraische Vielfachheit.",
             [rf"$\lambda_{{1,2}} = \frac{{{tr} \pm \sqrt{{{disc}}}}}{{2}} = \frac{{{tr} \pm {math.isqrt(disc)}}}{{2}}$, also "
              rf"$\lambda_1 = {lo}$ und $\lambda_2 = {hi}$, jeweils mit algebraischer Vielfachheit $1$."],
             [(3, "Eigenwerte"), (1, "Vielfachheiten")], {"eigenvalues": [lo, hi]},
             [rf"\lambda_1 = {lo}$", rf"\lambda_2 = {hi}$"], "LA.EIGEN"),
        Part(8 if form == "full25" else 6, "Ermitteln Sie die Eigenräume von $A$: je einen Basisvektor und die "
                                           "Dimension.", ev,
             [(4, "erster Eigenvektor"), (4, "zweiter Eigenvektor")] if form == "full25" else
             [(3, "erster Eigenvektor"), (3, "zweiter Eigenvektor")],
             {"vectors": [vs[lo], vs[hi]]}, [vec(vs[lo]), vec(vs[hi])], "LA.EIGEN"),
        Part(2, "Begründen Sie kurz, warum $A$ diagonalisierbar ist.",
             ["Das charakteristische Polynom zerfällt in Linearfaktoren, und bei jedem Eigenwert stimmen algebraische und "
              "geometrische Vielfachheit überein (zwei verschiedene Eigenwerte bei einer $2 \\times 2$-Matrix)."],
             [(2, "Begründung")], {"diagonalisable": True}, [], "LA.EIGEN", "template")]
    if form == "full25":
        S = [[vs[lo][0], vs[hi][0]], [vs[lo][1], vs[hi][1]]]
        Si = X.inverse(S)[0]
        AS = X.ints(X.mul(a, S))
        parts.append(Part(7, r"Geben Sie eine Matrix $S$ mit ganzzahligen Einträgen an, die $A$ diagonalisiert. Berechnen Sie "
                             r"$S^{-1}$ und bestätigen Sie die Diagonalform durch Berechnung von $S^{-1}AS$.",
                          [rf"$S = {X.pm(S)}, \qquad S^{{-1}} = {X.pm(Si)}$",
                           rf"$AS = {X.pm(AS)}, \qquad S^{{-1}}AS = {X.pm([[lo, 0], [0, hi]])}$"],
                          [(2, "$S$"), (2, "$S^{-1}$"), (3, "Rechnung")],
                          {"s": S, "s_inv": [[[x.numerator, x.denominator] for x in r] for r in Si],
                           "diag": [lo, hi]}, [X.pm(S), X.pm(Si), X.pm([[lo, 0], [0, hi]])], "LA.EIGEN"))
    return FinalTask("eigen2", form, "Matrizen und Eigenwertproblem", rf"Gegeben sei die Matrix \[A := {X.pm(a)}.\]",
                     parts, {"a": a}, [_flat(a)])


@family("eigen3", {"given20": ({"LA.EIGEN": 16, "LA.DET": 4}, {"la.eigen", "la.determinant", "la.matrix_inverse"}, 18)})
def eigen3(rng: random.Random, form: str) -> FinalTask:
    while True:
        s, si = X.unimodular(rng, 3)
        ls = rng.sample([-4, -3, -2, -1, 1, 2, 3, 4, 5], 3)
        a = X.ints(X.mul(X.mul(s, [[ls[0], 0, 0], [0, ls[1], 0], [0, 0, ls[2]]]), si))
        if _small(a, 9) and sum(x == 0 for r in a for x in r) <= 3 and sum(r[0] != 0 for r in s) >= 2 \
                and a != [list(r) for r in zip(*a)]:
            break
    v1 = _primitive([s[i][0] for i in range(3)])
    av = _ivec(X.apply(a, v1))
    l1, (lo, hi) = ls[0], sorted(ls[1:])
    tr = sum(ls)
    e2 = ls[0] * ls[1] + ls[0] * ls[2] + ls[1] * ls[2]
    d = math.prod(ls)
    chi = [-1, tr, -e2, d]
    quad = [1, -(lo + hi), lo * hi]
    lam = r"\lambda"
    m = [[f"{a[i][j]} - {lam}" if i == j else a[i][j] for j in range(3)] for i in range(3)]
    fac = rf"\lambda {'-' if l1 > 0 else '+'} {abs(l1)}"
    parts = [
        Part(4, rf"Rechnen Sie nach, dass $A$ den Vektor $\vec v_1 := {vec(v1)}$ nur streckt, und geben Sie den Streckfaktor "
                r"$\lambda_1$ an.",
             [rf"$A \vec v_1 = {vec(av)} = {l1} \cdot {vec(v1)}$, also $\lambda_1 = {l1}$."],
             [(3, r"$A\vec v_1$"), (1, "Eigenwert")], {"v": v1, "lambda1": l1}, [rf"\lambda_1 = {l1}$"], "LA.EIGEN"),
        Part(6, r"Bestimmen Sie mit der Regel von Sarrus das charakteristische Polynom $\chi_A(\lambda)$ (ausmultipliziert).",
             [rf"$\chi_A(\lambda) = \det{X.pm(m)} = {_charpoly_tex(chi)}$"],
             [(3, "Ansatz und Produkte"), (3, "zusammengefasst")], {"chi": chi}, [_charpoly_tex(chi)], "LA.EIGEN"),
        Part(6, "Bestimmen Sie die beiden anderen Eigenwerte.",
             [rf"Division durch $({fac})$: $\chi_A(\lambda) = -({fac})({_charpoly_tex(quad)})$. Die quadratische Gleichung "
              rf"liefert $\lambda_2 = {lo}$ und $\lambda_3 = {hi}$."],
             [(3, "Polynomdivision"), (3, "quadratische Gleichung")], {"others": [lo, hi]},
             [rf"\lambda_2 = {lo}$", rf"\lambda_3 = {hi}$"], "LA.EIGEN"),
        Part(4, r"Bestimmen Sie $\det A$ aus den bisherigen Ergebnissen. Ist $A$ invertierbar?",
             [rf"$\det A = \lambda_1 \lambda_2 \lambda_3 = {fmt.num(l1)} \cdot {fmt.num(lo)} \cdot {fmt.num(hi)} = {d}$ "
              rf"(ebenso $\chi_A(0) = {d}$). Wegen $\det A \neq 0$ ist $A$ invertierbar."],
             [(2, "Determinante"), (2, "Invertierbarkeit")], {"det": d, "invertible": True}, [f"= {d}$"], "LA.DET")]
    return FinalTask("eigen3", form, "Eigenwertproblem", rf"Gegeben sei die Matrix \[A := {X.pm(a)}.\]", parts, {"a": a},
                     [_flat(a)])


@family("diagonal_critique", {"defect14": ({"LA.EIGEN": 14}, {"la.eigen", "la.diagonal", "la.lgs"}, 14)})
def diagonal_critique(rng: random.Random, form: str) -> FinalTask:
    while True:
        s, si = X.unimodular(rng, 3)
        l1, l2 = rng.sample([-3, -2, -1, 1, 2, 3, 4], 2)
        a = X.ints(X.mul(X.mul(s, [[l1, 1, 0], [0, l1, 0], [0, 0, l2]]), si))
        if _small(a, 9) and sum(x == 0 for r in a for x in r) <= 3 and sum(r[0] != 0 for r in s) >= 2:
            break
    v = _primitive([r[0] for r in s])
    chi = [-1, 2 * l1 + l2, -(l1 * l1 + 2 * l1 * l2), l1 * l1 * l2]

    def lf(r: int) -> str:
        return rf"(\lambda {'-' if r > 0 else '+'} {abs(r)})"

    fac = rf"-{lf(l1)}^2 {lf(l2)}"
    m = [[a[i][j] - (l1 if i == j else 0) for j in range(3)] for i in range(3)]
    stages, _ = X.gauss_jordan([[*r, 0] for r in m], 3)
    tr = a[0][0] + a[1][1] + a[2][2]
    d = int(X.det(a))
    parts = [
        Part(3, r"Prüfen Sie durch eine kurze Rechnung, ob die angegebenen Eigenwerte zu Spur und Determinante von $A$ passen.",
             [rf"Spur: ${' + '.join(fmt.num(a[i][i]) for i in range(3))} = {tr}$ und ${fmt.num(l1)} + {fmt.num(l1)} + "
              rf"{fmt.num(l2)} = {tr}$. Determinante: $\det A = {d}$ und ${fmt.num(l1)}^2 \cdot {fmt.num(l2)} = {d}$. "
              "Die Angaben passen."],
             [(1, "Spur"), (2, "Determinante")], {"trace": tr, "det": d}, [f"= {tr}$", f"= {d}$"], "LA.EIGEN"),
        Part(4, "Der Schluss enthält dennoch einen entscheidenden Fehler. Benennen Sie ihn und formulieren Sie die richtige "
                "Bedingung für Diagonalisierbarkeit.",
             ["Dass das charakteristische Polynom in Linearfaktoren zerfällt, genügt nicht. Zusätzlich muss bei "
              r"\emph{jedem} Eigenwert die geometrische gleich der algebraischen Vielfachheit sein."],
             [(2, "Fehler benannt"), (2, "richtige Bedingung")], {}, ["geometrische"], "LA.EIGEN", "template"),
        Part(7, "Für einen der Eigenwerte reicht die algebraische Vielfachheit als Argument nicht aus. Nennen Sie ihn, untersuchen "
                "Sie seinen Eigenraum und folgern Sie, ob $A$ diagonalisierbar ist.",
             [rf"Nötig ist sie bei $\lambda = {l1}$ (algebraische Vielfachheit $2$):", *X.chain(stages, 3),
              rf"Der Rang von $A - {fmt.num(l1)}E$ ist $2$, es gibt also nur eine freie Variable. Der Eigenraum besteht aus den "
              rf"Vielfachen von ${vec(v)}$, die geometrische Vielfachheit ist $1 < 2$. $A$ ist \textbf{{nicht}} "
              "diagonalisierbar."],
             [(1, "Eigenwert"), (4, "Eigenraum"), (2, "Schluss")], {"double": l1, "vector": v, "diagonalisable": False},
             [rf"$\lambda = {l1}$", vec(v)], "LA.EIGEN")]
    return FinalTask("diagonal_critique", form, "Diagonalisierbarkeit",
                     rf"Gegeben sei \[A := {X.pm(a)}.\] In einer Abgabe steht: \glqq Das charakteristische Polynom ist "
                     rf"$\chi_A(\lambda) = {fac}$. Die Eigenwerte sind also ${l1}$ (doppelt) und ${l2}$ (einfach). Da "
                     rf"$\chi_A$ vollständig in Linearfaktoren zerfällt, ist $A$ diagonalisierbar.\grqq", parts,
                     {"a": a, "claimed": [l1, l2], "chi": chi}, [_flat(a)])
