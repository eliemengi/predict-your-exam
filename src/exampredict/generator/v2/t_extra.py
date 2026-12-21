"""Supplemental families (only in 'balanced' / 'supplemental' mode, never presented as the prediction):
REL (relations: properties, equivalence classes, partial orders), COMB (counting, sum notation) and
TRANSFORM (absolute values, case distinctions). Their historical point share is zero; they are offered for
study coverage because they appear in the current exercises and lecture notes. Exhaustive / exact / SymPy."""
from __future__ import annotations

import math
import random
from fractions import Fraction
from itertools import combinations

from exampredict.generator.model import tx
from exampredict.generator.v2 import fmt as F
from exampredict.generator.v2.core import Compound, TemplateSpec, mk, register, trim

RULES = {
    "mod": (r"a \sim b :\Leftrightarrow «k» \mid (a - b)", lambda a, b, k: (a - b) % k == 0),
    "div": (r"a \sim b :\Leftrightarrow a \mid b", lambda a, b, k: b % a == 0),
    "near": (r"a \sim b :\Leftrightarrow |a - b| \le 1", lambda a, b, k: abs(a - b) <= 1),
    "less": (r"a \sim b :\Leftrightarrow a < b", lambda a, b, k: a < b),
}
PROP_DE = {"refl": "reflexiv", "sym": "symmetrisch", "anti": "antisymmetrisch", "trans": "transitiv"}


def _props(M, R) -> dict:
    return {"refl": all((a, a) in R for a in M),
            "sym": all((b, a) in R for a, b in R),
            "anti": all(a == b for a, b in R if (b, a) in R),
            "trans": all((a, d) in R for a, b in R for c, d in R if b == c)}


def _witness(M, R, prop):
    if prop == "refl":
        return next(((a, a),) for a in M if (a, a) not in R)
    if prop == "sym":
        return next(((a, b),) for a, b in R if (b, a) not in R)
    if prop == "anti":
        return next(((a, b), (b, a)) for a, b in R if a != b and (b, a) in R)
    return next(((a, b), (b, d)) for a, b in R for c, d in R if b == c and (a, d) not in R)


def g_relation_properties(rng: random.Random, budget: int) -> Compound:
    kind = rng.choice(list(RULES))
    n = rng.choice([5, 6]) if kind != "div" else 6
    k = rng.choice([2, 3]) if kind == "mod" else 0
    M = list(range(1, n + 1))
    rule_tex, rel = RULES[kind]
    R = sorted((a, b) for a in M for b in M if rel(a, b, k))
    P = _props(M, R)
    rtex = tx(rule_tex, k=k)
    pairs_tex = r"\{" + r",\allowbreak ".join(f"({a}, {b})" for a, b in R) + r"\}"
    steps = []
    for pr in ("refl", "sym", "anti", "trans"):
        if P[pr]:
            steps.append(f"{PROP_DE[pr]}: ja (alle Paare geprüft).")
        else:
            w = _witness(M, R, pr)
            ws = ", ".join(f"$({a}, {b}) \\in R$" for a, b in w)
            if pr == "refl":
                steps.append(tx(r"reflexiv: nein, $(«a», «a») \notin R$.", a=w[0][0]))
                continue
            tail = (tx(r", aber $(«b», «a») \notin R$", a=w[0][0], b=w[0][1]) if pr == "sym" else
                    r" mit $a \neq b$" if pr == "anti" else tx(r", aber $(«a», «d») \notin R$", a=w[0][0], d=w[1][1]))
            steps.append(f"{PROP_DE[pr]}: nein, " + ws + tail + ".")
    equiv = P["refl"] and P["sym"] and P["trans"]
    order = P["refl"] and P["anti"] and P["trans"]
    if equiv:
        classes = sorted({tuple(sorted(b for b in M if (a, b) in R)) for a in M})
        c_text = r"Bestimmen Sie die Äquivalenzklassen von $\sim$."
        c_ans = r"$" + r",\ ".join(F.set_of(c) for c in classes) + "$"
        c_steps = [r"Nach @@ref:props@@ ist $\sim$ eine Äquivalenzrelation. Klassen $[a] = \{ b \in M \mid a \sim b \}$: $"
                   + r",\ ".join(F.set_of(c) for c in classes) + "$ (eine Zerlegung von $M$)."]
        extra = {"classes": [list(c) for c in classes]}
    elif order:
        minimal = [a for a in M if not any((b, a) in R and b != a for b in M)]
        maximal = [a for a in M if not any((a, b) in R and b != a for b in M)]
        c_text = r"Bestimmen Sie alle minimalen und alle maximalen Elemente der Halbordnung $(M, \sim)$."
        c_ans = "minimal: $" + F.set_of(minimal) + "$, maximal: $" + F.set_of(maximal) + "$"
        c_steps = [r"Nach @@ref:props@@ ist $\sim$ eine Halbordnung. Minimal: kein echter Vorgänger; maximal: kein "
                   r"echter Nachfolger. Minimal $" + F.set_of(minimal) + "$, maximal $" + F.set_of(maximal) + "$."]
        extra = {"minimal": minimal, "maximal": maximal}
    else:
        c_text = r"Ist $\sim$ eine Äquivalenzrelation oder eine Halbordnung? Begründen Sie mit @@ref:props@@."
        c_ans = "weder noch"
        c_steps = [r"Äquivalenzrelation braucht reflexiv, symmetrisch, transitiv; Halbordnung reflexiv, antisymmetrisch, "
                   r"transitiv. Nach @@ref:props@@ ist beides verletzt."]
        extra = {}
    intro = tx(r"Auf $M := «M»$ ist die Relation $\sim$ definiert durch $«r»$.", M=F.set_of(M), r=rtex)
    parts = [
        mk(r"Geben Sie $R := \{ (a, b) \in M \times M \mid a \sim b \}$ in aufzählender Form an.", "$R = " + pairs_tex + "$",
           ["$R = " + pairs_tex + "$."], key="pairs", weight=2, ttype="COMPUTE", fine="REL.PROP",
           concepts=["relation"], ver="exhaustive", marking=[["alle Paare", 1.0]]),
        mk(r"Ist $\sim$ reflexiv, symmetrisch, antisymmetrisch, transitiv? Begründen Sie jeweils (Gegenbeispiel bei "
           r"„nein“).", ", ".join(f"{PROP_DE[p]}: {'ja' if P[p] else 'nein'}" for p in PROP_DE), steps,
           key="props", weight=4, ttype="CLASSIFY", fine="REL.PROP", concepts=["relation_properties"],
           ver="exhaustive", deps=["pairs"], marking=[[f"{PROP_DE[p]}", 0.25] for p in PROP_DE]),
        mk(c_text, c_ans, c_steps, key="structure", weight=3, ttype="COMPUTE" if (equiv or order) else "CLASSIFY",
           fine="REL.EQUIV" if equiv else "REL.ORDER" if order else "REL.PROP", concepts=["relation_properties"],
           ver="exhaustive", deps=["props"], opt=1, marking=[["Ergebnis mit Begründung", 1.0]]),
    ]
    parts = trim(parts, budget)
    sol = {"pairs": [list(x) for x in R], "props": P, **extra}
    return Compound("relation_properties", "X", intro, {"kind": kind, "n": n, "k": k}, sol, parts, None,
                    ["relation_property_check", "equivalence_class"], ["REL"], {"n": n, "pairs": len(R)}, "medium")


def c_relation_properties(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    M = range(1, p["n"] + 1)
    k = p["k"]
    rel = {"mod": lambda a, b: (a - b) % k == 0, "div": lambda a, b: b % a == 0, "near": lambda a, b: abs(a - b) <= 1,
           "less": lambda a, b: a < b}[p["kind"]]
    R = {(a, b) for a in M for b in M if rel(a, b)}
    probs = []
    if {tuple(x) for x in s["pairs"]} != R:
        probs.append("relation pairs wrong")
    refl = all(rel(a, a) for a in M)
    sym = all(rel(b, a) for a in M for b in M if rel(a, b))
    anti = all(a == b for a in M for b in M if rel(a, b) and rel(b, a))
    trans = all(rel(a, c) for a in M for b in M for c in M if rel(a, b) and rel(b, c))
    if s["props"] != {"refl": refl, "sym": sym, "anti": anti, "trans": trans}:
        probs.append("properties wrong")
    if "classes" in s and sorted(map(tuple, s["classes"])) != sorted({tuple(b for b in M if rel(a, b)) for a in M}):
        probs.append("classes wrong")
    if "minimal" in s:
        if s["minimal"] != [a for a in M if not any(rel(b, a) and b != a for b in M)] or \
                s["maximal"] != [a for a in M if not any(rel(a, b) and b != a for b in M)]:
            probs.append("minimal/maximal wrong")
    return "exhaustive", ["all pairs and triples of M"], probs


# --------------------------------------------------------------------------- COMB
def g_counting_sums(rng: random.Random, budget: int) -> Compound:
    n, k = rng.choice([6, 7, 8]), rng.choice([2, 3])
    m = rng.randint(5, 12)
    a, b = rng.choice([2, 3]), rng.choice([-1, 1, 2])
    total = sum(a * i + b for i in range(1, m + 1))
    intro = tx(r"Es sei $M := \{1, 2, \dots, «n»\}$.", n=n)
    term = F.poly([a, b], "i")
    parts = [
        mk(tx(r"Wie viele «k»-elementige Teilmengen hat $M$?", k=k), tx(r"$\binom{«n»}{«k»} = «c»$", n=n, k=k,
                                                                          c=math.comb(n, k)),
           [tx(r"$\binom{«n»}{«k»} = \frac{«n»!}{«k»! \, «r»!} = «c»$.", n=n, k=k, r=n - k, c=math.comb(n, k))],
           key="subsets", weight=2, ttype="COMPUTE", fine="COMB.BINOM", concepts=["binomial_coefficient"], ver="exact",
           marking=[["Ansatz", 0.5], ["Wert", 0.5]]),
        mk(tx(r"Wie viele davon enthalten die Zahl $1$?", k=k),
           tx(r"$\binom{«n1»}{«k1»} = «c»$", n1=n - 1, k1=k - 1, c=math.comb(n - 1, k - 1)),
           [tx(r"$1$ ist fest; die übrigen $«k1»$ Elemente werden aus $«n1»$ gewählt: $\binom{«n1»}{«k1»} = «c»$ "
               r"(vgl. @@ref:subsets@@).", k1=k - 1, n1=n - 1, c=math.comb(n - 1, k - 1))],
           key="with_one", weight=2, ttype="COMPUTE", fine="COMB.BINOM", concepts=["binomial_coefficient"],
           ver="exhaustive", deps=["subsets"], marking=[["Ansatz", 0.5], ["Wert", 0.5]]),
        mk(tx(r"Berechnen Sie $\sum_{i=1}^{«m»} («t»)$.", m=m, t=term), f"${total}$",
           [tx(r"$\sum_{i=1}^{«m»} («t») = «a» \sum_{i=1}^{«m»} i + «m» \cdot («b») = «a» \cdot \frac{«m» \cdot «m1»}{2} "
               r"+ «mb» = «s»$.", m=m, t=term, a=a, b=b, m1=m + 1, mb=m * b, s=total)],
           key="sum", weight=3, ttype="COMPUTE", fine="COMB.SUM", concepts=["sum_notation"], ver="exact", opt=1,
           marking=[["Zerlegung der Summe", 0.5], ["Gauß-Summe und Ergebnis", 0.5]]),
    ]
    parts = trim(parts, budget)
    sol = {"subsets": math.comb(n, k), "with_one": math.comb(n - 1, k - 1), "sum": total}
    return Compound("counting_sums", "X", intro, {"n": n, "k": k, "m": m, "a": a, "b": b}, sol, parts, None,
                    ["binomial_counting", "sum_product_notation"], ["COMB"], {"n": n}, "easy")


def c_counting_sums(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    M = range(1, p["n"] + 1)
    subs = list(combinations(M, p["k"]))
    probs = []
    if len(subs) != s["subsets"] or sum(1 for c in subs if 1 in c) != s["with_one"]:
        probs.append("counting wrong")
    if sum(p["a"] * i + p["b"] for i in range(1, p["m"] + 1)) != s["sum"]:
        probs.append("sum wrong")
    return "exhaustive", ["all k-subsets enumerated", "sum evaluated term by term"], probs


# --------------------------------------------------------------------------- TRANSFORM
def _abs_solutions(a, b, c, d):
    sols, cases = [], []
    for sign in (1, -1):                      # sign*(a x + b) = c x + d on the region sign*(a x + b) >= 0
        den = sign * a - c
        if den == 0:
            cases.append((sign, None, False))
            continue
        x = Fraction(d - sign * b, den)
        ok = sign * (a * x + b) >= 0 and (sign == 1 or a * x + b != 0)
        cases.append((sign, x, ok))
        if ok and x not in sols:
            sols.append(x)
    return sorted(sols), cases


def g_abs_value(rng: random.Random, budget: int) -> Compound:
    while True:
        a, b = rng.choice([1, 2, 3]), rng.randint(-6, 6)
        c, d = rng.choice([-1, 1, 2]), rng.randint(-4, 6)
        sols, cases = _abs_solutions(a, b, c, d)
        if 1 <= len(sols) <= 2 and any(x is not None and not ok for _, x, ok in cases) or len(sols) == 2:
            break
    p_, q_ = sorted(rng.sample(range(-4, 6), 2))
    r = (q_ - p_) + 2 * rng.randint(1, 3)
    lo, hi = Fraction(p_ + q_ - r, 2), Fraction(p_ + q_ + r, 2)
    lhs = F.poly([a, b])
    rhs = F.poly([c, d])
    z = F.frac(Fraction(-b, a))
    steps = []
    for sign, x, ok in cases:
        head = (tx(r"Fall 1 ($«l» \ge 0$, d.\,h. $x \ge «z»$)", l=lhs, z=z) if sign == 1 else
                tx(r"Fall 2 ($«l» < 0$, d.\,h. $x < «z»$)", l=lhs, z=z))
        if x is None:
            steps.append(f"{head}: keine eindeutige Lösung der linearen Gleichung (Koeffizient 0).")
            continue
        eq = (tx(r"«l» = «r»", l=lhs, r=rhs) if sign == 1 else tx(r"-(«l») = «r»", l=lhs, r=rhs))
        steps.append(tx(r"«h»: $«e» \Leftrightarrow x = «x»$; «v».", h=head, e=eq, x=F.frac(x),
                        v="liegt im Fallbereich, also Lösung" if ok else "liegt NICHT im Fallbereich, also keine Lösung"))
    steps.append(r"Lösungsmenge: $L = " + (r"\{" + ", ".join(F.frac(x) for x in sols) + r"\}" if sols else r"\emptyset")
                 + r"$. Probe durch Einsetzen.")
    intro = r"Lösen Sie in $\mathbb{R}$ durch Fallunterscheidung (mit Probe)."
    parts = [
        mk(tx(r"$|«l»| = «r»$", l=lhs, r=rhs),
           r"$L = \{" + ", ".join(F.frac(x) for x in sols) + r"\}$", steps,
           key="equation", weight=5, ttype="SOLVE_EQUATION", fine="TRANSFORM.ABS", concepts=["absolute_value",
                                                                                             "case_distinction"],
           ver="symbolic", marking=[["Fallunterscheidung", 0.4], ["Lösungen je Fall mit Bereichsprüfung", 0.4],
                                    ["Lösungsmenge", 0.2]]),
        mk(tx(r"$|x - «p»| + |x - «q»| \le «r»$", p=p_, q=q_, r=r).replace("- -", "+ ").replace("x - 0", "x"),
           r"$L = [" + F.frac(lo) + ", " + F.frac(hi) + "]$",
           [tx(r"Drei Fälle: $x < «p»$, $«p» \le x < «q»$, $x \ge «q»$.", p=p_, q=q_),
            tx(r"$x < «p»$: $-2x + «s» \le «r» \Leftrightarrow x \ge «lo»$; $«p» \le x < «q»$: $«d» \le «r»$ (immer "
               r"erfüllt); $x \ge «q»$: $2x - «s» \le «r» \Leftrightarrow x \le «hi»$.", p=p_, q=q_, s=p_ + q_, r=r,
               lo=F.frac(lo), hi=F.frac(hi), d=q_ - p_),
            r"Zusammen: $L = [" + F.frac(lo) + ", " + F.frac(hi) + r"]$ (Randpunkte eingeschlossen, da $\le$)."],
           key="inequality", weight=5, ttype="SOLVE_EQUATION", fine="TRANSFORM.ABS",
           concepts=["absolute_value", "inequality"], ver="symbolic", opt=1,
           marking=[["Fälle", 0.4], ["Teillösungen", 0.4], ["Intervall mit Randpunkten", 0.2]]),
    ]
    parts = trim(parts, budget)
    sol = {"solutions": [str(x) for x in sols], "interval": [str(lo), str(hi)]}
    return Compound("abs_value", "X", intro, {"a": a, "b": b, "c": c, "d": d, "p": p_, "q": q_, "r": r}, sol, parts,
                    None, ["absolute_value_cases"], ["TRANSFORM"], {"cases": 2}, "medium")


def c_abs_value(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    import sympy as sp

    x = sp.symbols("x", real=True)
    a, b, c, d = p["a"], p["b"], p["c"], p["d"]
    S = sp.solveset(sp.Eq(sp.Abs(a * x + b), c * x + d), x, sp.S.Reals)
    probs = []
    if sorted(sp.Rational(v) for v in s["solutions"]) != sorted(S):
        probs.append(f"equation solutions differ from SymPy ({S})")
    I = sp.solveset(sp.Abs(x - p["p"]) + sp.Abs(x - p["q"]) - p["r"] <= 0, x, sp.S.Reals)
    if I != sp.Interval(sp.Rational(s["interval"][0]), sp.Rational(s["interval"][1])):
        probs.append(f"inequality solution differs from SymPy ({I})")
    return "symbolic", ["SymPy solveset over the reals (equation and inequality)"], probs


register(TemplateSpec("relation_properties", "X", ["REL"], ["REL.PROP", "REL.EQUIV", "REL.ORDER"], None,
                      ["relation_property_check", "equivalence_class"], g_relation_properties, c_relation_properties,
                      (5, 11), "Relationen", supplemental=True))
register(TemplateSpec("counting_sums", "X", ["COMB"], ["COMB.BINOM", "COMB.SUM"], None,
                      ["binomial_counting", "sum_product_notation"], g_counting_sums, c_counting_sums, (4, 9),
                      "Kombinatorik und Summen", supplemental=True))
register(TemplateSpec("abs_value", "X", ["TRANSFORM"], ["TRANSFORM.ABS"], None, ["absolute_value_cases"],
                      g_abs_value, c_abs_value, (5, 12), "Beträge und Fallunterscheidungen", supplemental=True))
