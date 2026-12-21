"""Family E (POLY): Z_p tables -> tuple notation -> written long division -> result in X -> check (P4), shared
polynomials -> sum -> product -> division feasibility -> division in Q[X] (P5), roots and linear factors.
Tuples list the coefficients in DESCENDING order (course convention). Checkers use SymPy (GF(p) / QQ) and
an independent convolution, never the generator's division code."""
from __future__ import annotations

import math
import random
from fractions import Fraction

from exampredict.generator.model import tx
from exampredict.generator.v2 import fmt as F
from exampredict.generator.v2.core import Compound, TemplateSpec, mk, register, trim

REPR_NOTE = (r"Koeffizienten werden wie in der Übung durch ganzzahlige Repräsentanten angegeben; Ergebnisse sind mit "
             r"Repräsentanten $0, 1, \dots, «m»$ zu notieren.")


def _shown(rng: random.Random, coeffs: list[int], p: int) -> list[int]:
    """Same residue classes, some written with other representatives (negative or >= p)."""
    out = []
    for i, c in enumerate(coeffs):
        if c == 0 or rng.random() < 0.55:
            out.append(c)
        elif i == 0:
            out.append(c + p)
        else:
            out.append(c - p if rng.random() < 0.6 else c + p)
    return out


def _conv(a: list[int], b: list[int]) -> list[int]:
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def _mult_table(p: int) -> str:
    return F.op_table([str(x) for x in range(p)], {(str(a), str(b)): str(a * b % p) for a in range(p) for b in range(p)},
                      r"\odot")


# --------------------------------------------------------------------------- P4
def g_poly_division_zp(rng: random.Random, budget: int) -> Compound:
    p = rng.choice([5, 5, 7])
    while True:
        df, dg = rng.choice([5, 6]), rng.choice([2, 3])
        f = [rng.randint(1, p - 1)] + [rng.randint(0, p - 1) for _ in range(df)]
        g = [rng.randint(2, p - 1)] + [rng.randint(0, p - 1) for _ in range(dg)]
        q, r, steps = F.long_division(f, g, p)
        if any(r) and f.count(0) <= 2 and q.count(0) <= 1 and g[-1] != 0:
            break
    q, r = [int(x) for x in q], [int(x) for x in r]
    sf, sg = _shown(rng, f, p), _shown(rng, g, p)
    li = pow(g[0], -1, p)
    inv = {x: pow(x, -1, p) for x in range(1, p)}
    intro = (tx(r"Gegeben sind die Polynome \[ f := «f», \qquad g := «g» \qquad \text{in } «Z»[X]. \]", f=F.poly(sf),
                g=F.poly(sg), Z=F.Z(p)) + tx(REPR_NOTE, m=p - 1))
    inv_txt = r",\ ".join(tx(r"[«a»]^{-1} = [«b»]", a=a, b=b) for a, b in inv.items())
    if p == 5:
        t_text = (r"Stellen Sie die Multiplikationstafel von $(" + F.Z(p) + r", \odot)$ auf und lesen Sie die "
                  r"multiplikativen Inversen aller Elemente $\neq [0]$ ab.")
        t_ans = r"\[" + _mult_table(p) + r"\] $" + inv_txt + "$"
        t_steps = [r"(Repräsentanten in der Tafel)\[" + _mult_table(p) + r"\]",
                   r"Inverse (Eintrag $1$ in der Zeile): $" + inv_txt + "$."]
        ttype = "TABLE"
    else:
        t_text = r"Bestimmen Sie die multiplikativen Inversen aller Elemente $\neq [0]$ von $" + F.Z(p) + "$."
        t_ans = "$" + inv_txt + "$"
        t_steps = [r"Probieren bzw. $a \cdot b = k \cdot " + str(p) + r" + 1$: " + ", ".join(
            tx(r"$«a» \cdot «b» = «c»$", a=a, b=b, c=a * b) for a, b in inv.items() if a <= b) + ".",
                   "$" + inv_txt + "$."]
        ttype = "COMPUTE"
    q_poly, r_poly = F.poly(F.strip_desc(q)), F.poly(F.strip_desc(r))
    parts = [
        mk(t_text, t_ans, t_steps, key="inv", weight=2, ttype=ttype, fine="MOD.ARITH",
           concepts=["multiplication_table", "modular_inverse"], ver="exhaustive",
           marking=[["Tafel bzw. Rechnung", 0.6], ["Inverse", 0.4]]),
        mk(tx(r"Schreiben Sie $f$ und $g$ in Tupelschreibweise (Koeffizienten absteigend, Repräsentanten $0, \dots, «m»$).",
              m=p - 1),
           "$f = " + F.tup(f) + r"$, $g = " + F.tup(g) + "$",
           [tx(r"Fehlende Potenzen erhalten den Koeffizienten $0$; Repräsentanten werden modulo $«p»$ reduziert:", p=p),
            "$f = " + F.tup(f) + r"$ und $g = " + F.tup(g) + "$."],
           key="tuples", weight=2, ttype="FORMALIZE", fine="POLY.ARITH", concepts=["tuple_notation"], ver="exact",
           marking=[["$f$", 0.5], ["$g$", 0.5]]),
        mk(r"Dividieren Sie $f$ mit Rest durch $g$ in $" + F.Z(p) + r"[X]$. Führen Sie die Division in Tupelschreibweise "
           r"durch (verwenden Sie @@ref:inv@@ und @@ref:tuples@@) und geben Sie Quotient $q$ und Rest $r$ auch als "
           r"Polynome in $X$ an.",
           "$q = " + F.tup(F.strip_desc(q)) + " = " + q_poly + r"$, $r = " + F.tup(F.strip_desc(r)) + " = " + r_poly + "$",
           [tx(r"Leitkoeffizient von $g$ ist $[«l»]$ mit $[«l»]^{-1} = [«li»]$ (vgl. @@ref:inv@@): Jeder Faktor ist der erste "
               r"Eintrag des aktuellen Fensters mal $«li»$ (modulo $«p»$).", l=g[0], li=li, p=p),
            r"\[" + F.division_scheme(f, g, p) + r"\]",
            "Also $q = " + q_poly + r"$ und $r = " + r_poly + r"$ mit $\deg r < \deg g = " + str(len(g) - 1) + "$."],
           key="division", weight=9, ttype="COMPUTE", fine="POLY.DIV", concepts=["polynomial_division"], ver="exact",
           deps=["inv", "tuples"],
           marking=[["Faktoren über das Inverse des Leitkoeffizienten", 0.3], ["Subtraktionsschritte", 0.4],
                    ["Quotient und Rest", 0.2], ["Darstellung in $X$", 0.1]]),
        mk(r"Machen Sie die Probe: Berechnen Sie $g \odot q \oplus r$ in Tupelschreibweise.",
           "$g \\odot q \\oplus r = " + F.tup(f) + r" = f\;\checkmark$",
           [r"Schriftliche Multiplikation mit den Ergebnissen aus @@ref:division@@ (modulo $" + str(p) + "$):\\["
            + F.product_scheme(g, q, r, p) + r"\]"],
           key="check", weight=4, ttype="COMPUTE", fine="POLY.ARITH", concepts=["polynomial_multiplication"],
           ver="exact", deps=["division"], opt=1, marking=[["Teilprodukte", 0.6], ["Summe und Vergleich", 0.4]]),
    ]
    parts = trim(parts, budget)
    sol = {"f": f, "g": g, "q": q, "r": r, "inverses": {str(a): b for a, b in inv.items()},
           "steps": [[int(s["factor"]), [int(x) for x in s["sub"]], [int(x) for x in s["after"]]] for s in steps],
           "check": [int(x) for x in F.product_total(g, q, r, p)]}
    return Compound("poly_division_zp", "E", intro, {"p": p, "shown_f": sf, "shown_g": sg}, sol, parts, "P4",
                    ["polynomial_long_division", "polynomial_tuple", "residue_table", "modular_inverse"],
                    ["POLY", "MOD"], {"deg_f": len(f) - 1, "deg_g": len(g) - 1, "division_steps": len(steps), "p": p},
                    "advanced" if len(f) - len(g) >= 4 else "medium")


def c_poly_division_zp(p_: dict, s: dict) -> tuple[str, list[str], list[str]]:
    import sympy as sp

    p = p_["p"]
    X = sp.symbols("X")
    probs = []
    f, g = s["f"], s["g"]
    if [c % p for c in p_["shown_f"]] != f or [c % p for c in p_["shown_g"]] != g:
        probs.append("tuple notation does not match the given polynomials")
    if any((int(a) * b) % p != 1 for a, b in s["inverses"].items()) or len(s["inverses"]) != p - 1:
        probs.append("inverses wrong")
    Pf = sp.Poly(sum(c * X ** (len(f) - 1 - i) for i, c in enumerate(f)), X, modulus=p)
    Pg = sp.Poly(sum(c * X ** (len(g) - 1 - i) for i, c in enumerate(g)), X, modulus=p)
    qq, rr = sp.div(Pf, Pg)
    q_ref = [int(c) % p for c in qq.all_coeffs()]
    r_ref = [int(c) % p for c in rr.all_coeffs()] if not rr.is_zero else [0]
    if F.strip_desc(s["q"]) != q_ref or F.strip_desc(s["r"]) != F.strip_desc(r_ref) or len(s["r"]) != len(g) - 1:
        probs.append(f"quotient/remainder differ from SymPy ({q_ref}, {r_ref})")
    # running remainder of the written scheme, recomputed on full coefficient vectors
    R, k = list(f), len(g)
    for i, (fac, sub, after) in enumerate(s["steps"]):
        if fac != s["q"][i] or [(fac * x) % p for x in g] != sub:
            probs.append(f"step {i}: factor/subtracted tuple wrong")
        for t in range(k):
            R[i + t] = (R[i + t] - fac * g[t]) % p
        if R[i] != 0 or after != R[i + 1:i + 1 + k]:
            probs.append(f"step {i}: window after subtraction wrong")
    tot = _conv(g, F.strip_desc(s["q"]))
    for t, v in enumerate(reversed(s["r"])):
        tot[len(tot) - 1 - t] += v
    tot = [x % p for x in tot]
    if F.strip_desc(tot) != f or s["check"] != tot:
        probs.append("check g*q+r != f")
    return "exact", ["SymPy division over GF(p)", "every scheme step recomputed on full coefficient vectors",
                     "g*q+r by independent convolution", "inverses by multiplication"], probs


# --------------------------------------------------------------------------- P5
PAIRS = {6: [(2, 3), (3, 2), (3, 4), (4, 3)], 8: [(2, 4), (6, 4)], 10: [(2, 5), (5, 2), (4, 5), (5, 4), (6, 5), (8, 5)]}


def g_poly_arith_feasibility(rng: random.Random, budget: int) -> Compound:
    n = rng.choice(sorted(PAIRS))
    u, v = rng.choice(PAIRS[n])
    dg = rng.choice([2, 3])
    while True:
        f = [u] + [rng.randint(0, n - 1) for _ in range(4)]
        g = [v] + [rng.randint(0, n - 1) for _ in range(dg)]
        q, r, _ = F.long_division(f, g, None)
        dens = {x.denominator for x in q + r}
        if f.count(0) <= 1 and g.count(0) <= 1 and max(dens) <= 27 and any(r):
            break
    s_ = [0] * max(len(f), len(g))
    for i, c in enumerate(reversed(f)):
        s_[-1 - i] += c
    for i, c in enumerate(reversed(g)):
        s_[-1 - i] += c
    s_ = F.strip_desc([x % n for x in s_])
    prod = F.strip_desc([x % n for x in _conv(f, g)])
    cand = [c for c in range(n) if (v * c - u) % n == 0]
    intro = tx(r"Gegeben sind $f := «F»$ und $g := «G»$ in $«Z»[X]$ (Tupelschreibweise, Koeffizienten absteigend, "
               r"Repräsentanten $0, \dots, «m»$).", F=F.tup(f), G=F.tup(g), Z=F.Z(n), m=n - 1)
    prod_full = len(f) + len(g) - 2
    parts = [
        mk(r"Berechnen Sie $f \oplus g$.", "$f \\oplus g = " + F.tup(s_) + "$",
           [r"Koeffizientenweise (gleiche Potenzen untereinander, fehlende Stellen mit $0$ auffüllen), modulo "
            + str(n) + ": $f \\oplus g = " + F.tup(s_) + " = " + F.poly(s_) + "$."],
           key="sum", weight=3, ttype="COMPUTE", fine="POLY.ARITH", concepts=["polynomial_addition"], ver="exact",
           marking=[["korrekt ausgerichtet und reduziert", 1.0]]),
        mk(r"Berechnen Sie $f \odot g$. Vergleichen Sie $\deg(f \odot g)$ mit $\deg f + \deg g$ und erklären Sie den "
           r"Unterschied.",
           "$f \\odot g = " + F.tup(prod) + tx(r"$, Grad $«d» < «e»$", d=len(prod) - 1, e=prod_full),
           [r"Alle Produkte $a_i b_j$ der Koeffizienten aufsummieren (Faltung) und modulo " + str(n) + " reduzieren: "
            r"$f \odot g = " + F.tup(prod) + "$.",
            tx(r"Der Grad ist $«d»$, nicht $«e» + «h» = «s»$: Der Koeffizient von $X^{«s»}$ ist $[«u»] \odot [«v»] = [«uv»]"
               r" = [0]$, denn $«Z»$ hat Nullteiler.", d=len(prod) - 1, e=len(f) - 1, h=len(g) - 1, s=prod_full, u=u,
               v=v, uv=u * v, Z=F.Z(n))],
           key="product", weight=4, ttype="COMPUTE", fine="POLY.ARITH", concepts=["polynomial_multiplication",
                                                                                 "zero_divisor"], ver="exact",
           marking=[["Produkt", 0.6], ["Gradvergleich mit Nullteilern", 0.4]]),
        mk(r"Begründen Sie, warum sich $f$ in $" + F.Z(n) + r"[X]$ nicht mit dem üblichen Verfahren mit Rest durch $g$ "
           r"dividieren lässt.",
           tx(r"$[«v»] \odot c = [«u»]$ ist unlösbar ($[«v»]$ nicht invertierbar)", u=u, v=v),
           [tx(r"Im ersten Schritt bräuchte man $c$ mit $[«v»] \odot c = [«u»]$ (Leitkoeffizienten). Wegen "
               r"$\operatorname{ggT}(«n», «v») = «gg»$ und $«gg» \nmid «u»$ gibt es kein solches $c$ (alle Vielfachen von "
               r"$[«v»]$ liegen in $«M»$).", n=n, v=v, gg=math.gcd(n, v), u=u,
               M=F.rc_set(sorted({v * c % n for c in range(n)}))),
            r"Das Verfahren setzt einen invertierbaren Leitkoeffizienten des Divisors voraus; $[" + str(v) + r"]$ ist "
            r"ein Nullteiler."],
           key="feasible", weight=3, ttype="EXPLAIN", fine="POLY.DIV", concepts=["division_feasibility", "units"],
           ver="exhaustive", marking=[["unlösbarer erster Schritt", 0.6], ["Leitkoeffizient nicht invertierbar", 0.4]]),
        mk(r"Fassen Sie die Repräsentanten als ganze Zahlen auf und dividieren Sie $f$ mit Rest durch $g$ in "
           r"$\mathbb{Q}[X]$.",
           "$q = " + F.poly(F.strip_desc(q)) + r"$, $r = " + F.poly(F.strip_desc(r)) + "$",
           [r"In $\mathbb{Q}$ ist jeder Leitkoeffizient $\neq 0$ invertierbar:\[" + F.division_scheme(f, g, None) + r"\]",
            "Also $q = " + F.poly(F.strip_desc(q)) + r"$, $r = " + F.poly(F.strip_desc(r)) + "$."],
           key="division_q", weight=7, ttype="COMPUTE", fine="POLY.DIV", concepts=["polynomial_division"], ver="exact",
           deps=["feasible"], marking=[["Schritte", 0.6], ["Quotient", 0.2], ["Rest", 0.2]]),
    ]
    parts = trim(parts, budget)
    sol = {"sum": s_, "product": prod, "no_first_step": cand == [], "q": [str(x) for x in q], "r": [str(x) for x in r]}
    return Compound("poly_arith_feasibility", "E", intro, {"n": n, "f": f, "g": g}, sol, parts, "P5",
                    ["polynomial_add_mult", "polynomial_tuple", "polynomial_long_division", "zero_divisor_check"],
                    ["POLY", "MOD"], {"modulus": n, "deg_f": 4, "deg_g": dg}, "medium")


def c_poly_arith_feasibility(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    import sympy as sp

    n, f, g = p["n"], p["f"], p["g"]
    X = sp.symbols("X")
    Pf = sum(c * X ** (len(f) - 1 - i) for i, c in enumerate(f))
    Pg = sum(c * X ** (len(g) - 1 - i) for i, c in enumerate(g))
    probs = []
    coeffs = lambda e: [int(c) % n for c in sp.Poly(sp.expand(e), X).all_coeffs()]  # noqa: E731
    if F.strip_desc(coeffs(Pf + Pg)) != s["sum"]:
        probs.append("sum wrong")
    if F.strip_desc(coeffs(Pf * Pg)) != s["product"] or len(s["product"]) - 1 >= len(f) + len(g) - 2:
        probs.append("product wrong or no degree drop")
    if s["no_first_step"] != all((g[0] * c - f[0]) % n for c in range(n)) or not s["no_first_step"]:
        probs.append("division feasibility wrong")
    qq, rr = sp.div(sp.Poly(Pf, X, domain="QQ"), sp.Poly(Pg, X, domain="QQ"))
    q_ref = [Fraction(int(c.p), int(c.q)) for c in qq.all_coeffs()]
    r_ref = [Fraction(int(c.p), int(c.q)) for c in rr.all_coeffs()]
    if [Fraction(x) for x in F.strip_desc([Fraction(x) for x in s["q"]])] != q_ref or \
            F.strip_desc([Fraction(x) for x in s["r"]]) != F.strip_desc(r_ref):
        probs.append("division over Q differs from SymPy")
    return "exact", ["SymPy polynomial arithmetic, reduced mod n", "first division step checked for every c in Z_n",
                     "SymPy division over QQ"], probs


# --------------------------------------------------------------------------- roots and linear factors
def g_poly_roots(rng: random.Random, budget: int) -> Compound:
    p = rng.choice([5, 7])
    a = rng.randint(0, p - 1)
    while True:
        h = [1, rng.randint(0, p - 1), rng.randint(0, p - 1)]
        hroots = [x for x in range(p) if (x * x + h[1] * x + h[2]) % p == 0]
        if len(hroots) != 1 and h[2] != 0:       # either irreducible or two distinct roots (no double root)
            break
    f = [x % p for x in _conv([1, -a], h)]
    roots = [x for x in range(p) if sum(c * x ** (len(f) - 1 - i) for i, c in enumerate(f)) % p == 0]
    vals = [sum(c * x ** (len(f) - 1 - i) for i, c in enumerate(f)) % p for x in range(p)]
    q, r, _ = F.long_division(f, [1, (-a) % p], p)
    q = [int(x) for x in q]
    lin = lambda b: f"(X - {b})" if b else "X"  # noqa: E731
    if hroots:
        factors = [lin(a)] + [lin(b) for b in hroots]
        others = [b for b in roots if b != a]
        h_txt = tx(r"$h$ hat die Nullstellen $«R»$, also zerfällt $f$ in Linearfaktoren.", R=", ".join(
            str(b) for b in hroots))
    else:
        factors = [lin(a), "(" + F.poly(h) + ")"]
        others = []
        h_txt = (r"$h$ hat Grad 2 und keine Nullstelle in $" + F.Z(p) + r"$ (vgl. @@ref:roots@@), ist also irreduzibel.")
    intro = (tx(r"Gegeben ist $f := «f» \in «Z»[X]$.", f=F.poly(f), Z=F.Z(p)) + " "
             + tx(REPR_NOTE, m=p - 1))
    parts = [
        mk(r"Bestimmen Sie alle Nullstellen von $f$ in $" + F.Z(p) + "$.",
           r"Nullstellen: $" + ", ".join(str(x) for x in roots) + "$",
           [r"Wertetabelle (modulo " + str(p) + r"):\[" + F.value_rows(list(range(p)), [("f(x)", vals)]) + r"\]",
            r"Nullstellen sind genau die $x$ mit $f(x) = 0$: $" + ", ".join(str(x) for x in roots) + "$."],
           key="roots", weight=3, ttype="COMPUTE", fine="POLY.ROOTS", concepts=["polynomial_root"], ver="exhaustive",
           marking=[["Wertetabelle", 0.6], ["Nullstellen", 0.4]]),
        mk(tx(r"Dividieren Sie $f$ durch $«l»$ (Tupelschreibweise) und geben Sie $h$ mit $f = «l» \cdot h$ an.",
              l=lin(a)),
           "$h = " + F.tup(q) + " = " + F.poly(q) + "$",
           [r"\[" + F.division_scheme(f, [1, (-a) % p], p) + r"\]",
            "Rest $0$ (da $" + str(a) + r"$ nach @@ref:roots@@ eine Nullstelle ist), also $h = " + F.poly(q) + "$."],
           key="split", weight=4, ttype="COMPUTE", fine="POLY.DIV", concepts=["polynomial_division", "linear_factor"],
           ver="exact", deps=["roots"], marking=[["Division", 0.7], ["$h$", 0.3]]),
        mk(r"Zerlegen Sie $f$ vollständig in irreduzible Faktoren über $" + F.Z(p) + "$.",
           "$f = " + r" \cdot ".join(factors) + "$",
           [h_txt, "$f = " + r" \cdot ".join(factors) + "$."],
           key="factor", weight=3, ttype="CLASSIFY", fine="POLY.ROOTS", concepts=["irreducible"], ver="exact",
           deps=["roots", "split"], opt=1, marking=[["Zerlegung", 0.6], ["Begründung (Irreduzibilität)", 0.4]]),
    ]
    parts = trim(parts, budget)
    sol = {"f": f, "roots": roots, "h": q, "h_roots": hroots, "others": others}
    return Compound("poly_roots", "E", intro, {"p": p, "a": a}, sol, parts, None,
                    ["root_linear_factor", "polynomial_long_division"], ["POLY"], {"degree": 3, "p": p}, "medium")


def c_poly_roots(p_: dict, s: dict) -> tuple[str, list[str], list[str]]:
    import sympy as sp

    p, a = p_["p"], p_["a"]
    X = sp.symbols("X")
    f = s["f"]
    P = sp.Poly(sum(c * X ** (len(f) - 1 - i) for i, c in enumerate(f)), X, modulus=p)
    probs = []
    roots = [x for x in range(p) if int(P.eval(x)) % p == 0]
    if roots != s["roots"] or a not in roots:
        probs.append("roots wrong")
    q, r = sp.div(P, sp.Poly(X - a, X, modulus=p))
    if [int(c) % p for c in q.all_coeffs()] != s["h"] or not r.is_zero:
        probs.append("division by the linear factor wrong")
    h = s["h"]
    if [x for x in range(p) if (sum(c * x ** (len(h) - 1 - i) for i, c in enumerate(h))) % p == 0] != s["h_roots"] \
            or s["others"] != [b for b in roots if b != a]:
        probs.append("roots of h / remaining roots wrong")
    _, fl = sp.factor_list(P.as_expr(), X, modulus=p)
    degs = sorted(sp.Poly(fx, X).degree() for fx, e in fl for _ in range(e))
    expect = [1, 1, 1] if s["h_roots"] else [1, 2]
    if degs != expect:
        probs.append(f"factorisation degrees {degs} != {expect}")
    return "exact", ["roots by evaluating every element", "SymPy division and factorisation over GF(p)"], probs


register(TemplateSpec("poly_division_zp", "E", ["POLY", "MOD"], ["POLY.DIV", "POLY.ARITH"], "P4",
                      ["polynomial_long_division", "polynomial_tuple", "residue_table", "modular_inverse"],
                      g_poly_division_zp, c_poly_division_zp, (12, 26), r"Polynomdivision in $\mathbb{Z}_p[X]$"))
register(TemplateSpec("poly_arith_feasibility", "E", ["POLY", "MOD"], ["POLY.ARITH", "POLY.DIV"], "P5",
                      ["polynomial_add_mult", "polynomial_tuple", "polynomial_long_division", "zero_divisor_check"],
                      g_poly_arith_feasibility, c_poly_arith_feasibility, (10, 22), "Polynome über Restklassenringen"))
register(TemplateSpec("poly_roots", "E", ["POLY"], ["POLY.ROOTS"], None,
                      ["root_linear_factor", "polynomial_long_division"], g_poly_roots, c_poly_roots, (7, 12),
                      "Nullstellen und Linearfaktoren"))
