"""Deterministic sub-task generators (German exam wording, LaTeX). Each generator returns a Subtask
with a machine-readable ``solution``; correctness is checked by ``validators.py`` on a SEPARATE
computational path (brute force / built-ins / SymPy). Generators never read documents."""
from __future__ import annotations

import math
import random
from collections.abc import Callable
from fractions import Fraction

from exampredict.generator import texfmt as T
from exampredict.generator.model import Subtask, tx


# --------------------------------------------------------------------------- arithmetic (generator path)
def euclid_rows(a: int, b: int) -> list[tuple[int, int, int, int]]:
    rows = []
    while b:
        q, r = a // b, a % b
        rows.append((a, b, q, r))
        a, b = b, r
    return rows


def bezout(a: int, b: int) -> tuple[int, int, int]:
    old_r, r, old_s, s, old_t, t = a, b, 1, 0, 0, 1
    while r:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    return old_r, old_s, old_t


def inverse_mod(a: int, n: int) -> int | None:
    g, s, _ = bezout(a % n, n)
    return s % n if g == 1 else None


def congruence_solutions(a: int, b: int, n: int) -> list[int]:
    g = bezout(a % n, n)[0]
    if b % g:
        return []
    m = n // g
    x0 = (b // g) * inverse_mod((a // g) % m, m) % m if m > 1 else 0
    return sorted(x0 + k * m for k in range(g))


def _factor(n: int) -> dict[int, int]:
    out, p = {}, 2
    while p * p <= n:
        while n % p == 0:
            out[p] = out.get(p, 0) + 1
            n //= p
        p += 1
    if n > 1:
        out[n] = out.get(n, 0) + 1
    return out


def divisors_from_factorisation(n: int) -> list[int]:
    divs = [1]
    for p, e in _factor(n).items():
        divs = [d * p ** k for d in divs for k in range(e + 1)]
    return sorted(divs)


def square_multiply(a: int, k: int, n: int) -> int:
    result, base = 1, a % n
    while k:
        if k & 1:
            result = result * base % n
        base = base * base % n
        k >>= 1
    return result


# --------------------------------------------------------------------------- family A: Teilbarkeit / Restklassen
def g_div_basic(rng: random.Random) -> Subtask:
    a, b = -rng.randint(50, 400), rng.randint(6, 19)
    q, r = a // b, a % b
    n = rng.choice([36, 48, 60, 72, 84, 90, 96, 100, 108, 120, 126, 150])
    divs = divisors_from_factorisation(n)
    text = tx(r"(i) Bestimmen Sie $q, r \in \mathbb{Z}$ mit $«a» = q \cdot «b» + r$ und $0 \le r < «b»$. "
              r"(ii) Bestimmen Sie die Menge $T(«n»)$ aller positiven Teiler von $«n»$.", a=a, b=b, n=n)
    fac = r" \cdot ".join(f"{p}^{{{e}}}" if e > 1 else str(p) for p, e in _factor(n).items())
    steps = [tx(r"(i) $«a» = («q») \cdot «b» + «r»$ mit $0 \le «r» < «b»$.", a=a, q=q, b=b, r=r),
             tx(r"(ii) $«n» = «f»$, also $T(«n») = «d»$ ($«k»$ Teiler).", n=n, f=fac, d=T.set_tex(divs),
                k=len(divs))]
    return Subtask("div_basic", "DIV.BASIC", ["division_with_remainder", "divisors"], text,
                   tx(r"$q = «q»$, $r = «r»$; $T(«n») = «d»$", q=q, r=r, n=n, d=T.set_tex(divs)), steps,
                   {"a": a, "b": b, "n": n}, {"q": q, "r": r, "divisors": divs}, 4)


def g_gcd_bezout(rng: random.Random) -> Subtask:
    while True:
        g = rng.choice([1, 2, 3, 6, 7, 9, 11, 12, 13, 14, 17, 21])
        x, y = rng.randint(8, 95), rng.randint(8, 95)
        if x == y or math.gcd(x, y) != 1:
            continue
        a, b = max(x, y) * g, min(x, y) * g
        if 100 <= b < a <= 999 and 3 <= len(euclid_rows(a, b)) <= 6:
            break
    d, s, t = bezout(a, b)
    rows = euclid_rows(a, b)
    text = tx(r"Bestimmen Sie mit dem erweiterten euklidischen Algorithmus $d = \operatorname{ggT}(«a», «b»)$ "
              r"sowie ganze Zahlen $s, t$ mit $d = s \cdot «a» + t \cdot «b»$.", a=a, b=b)
    steps = [tx(r"$«x» = «q» \cdot «y» + «r»$", x=x_, q=q, y=y_, r=r) for x_, y_, q, r in rows]
    steps.append(tx(r"Der letzte Rest $\neq 0$ ist $d = «d»$. Rückwärtseinsetzen: $«d» = («s») \cdot «a» + («t»)"
                    r" \cdot «b»$.", d=d, s=s, a=a, t=t, b=b))
    return Subtask("gcd_bezout", "DIV.GCD", ["gcd", "extended_euclid", "bezout"], text,
                   tx(r"$d = «d»$, z.\,B. $s = «s»$, $t = «t»$", d=d, s=s, t=t), steps,
                   {"a": a, "b": b}, {"gcd": d, "s": s, "t": t, "rows": rows}, 7)


COMPOSITE = [18, 20, 21, 22, 24, 26, 28, 33, 34, 35, 39, 40, 44, 45, 46, 51, 52, 55, 56, 57]


def g_mod_inverse(rng: random.Random) -> Subtask:
    n = rng.choice(COMPOSITE)
    a = rng.choice([x for x in range(2, n - 1) if math.gcd(x, n) == 1])
    c = rng.choice([x for x in range(2, n) if math.gcd(x, n) > 1])
    inv = inverse_mod(a, n)
    d = math.gcd(c, n)
    _, s, t = bezout(n, a)
    text = tx(r"(i) Bestimmen Sie das multiplikative Inverse von $«oa»$ in $«Z»$. (ii) Begründen Sie, warum "
              r"$«oc»$ in $«Z»$ kein multiplikatives Inverses besitzt.", oa=T.ov(a), Z=T.zn(n), oc=T.ov(c))
    steps = [tx(r"$\operatorname{ggT}(«a», «n») = 1$; erweiterter euklidischer Algorithmus: $1 = («s») \cdot «n»"
                r" + («t») \cdot «a»$, also $«oa»^{-1} = «oi»$ (Probe: $«a» \cdot «i» = «p» \equiv 1 \pmod{«n»}$).",
                a=a, n=n, s=s, t=t, oa=T.ov(a), oi=T.ov(inv), i=inv, p=a * inv),
             tx(r"$\operatorname{ggT}(«c», «n») = «d» > 1$, und $«oc» \cdot «ow» = «o0»$ mit $«ow» \neq «o0»$: "
                r"$«oc»$ ist Nullteiler, also nicht invertierbar.", c=c, n=n, d=d, oc=T.ov(c), ow=T.ov(n // d),
                o0=T.ov(0))]
    return Subtask("mod_inverse", "MOD.INV", ["modular_inverse", "zero_divisor"], text,
                   tx(r"$«oa»^{-1} = «oi»$; $«oc»$ ist Nullteiler ($\operatorname{ggT} = «d»$)", oa=T.ov(a),
                      oi=T.ov(inv), oc=T.ov(c), d=d), steps,
                   {"a": a, "c": c, "n": n}, {"inverse": inv, "c_gcd": d, "c_witness": n // d}, 5)


def _congruence(rng: random.Random, case: str) -> tuple[int, int, int]:
    while True:
        n = rng.randint(12, 60)
        a = rng.randint(2, n - 1)
        g = math.gcd(a, n)
        b = rng.randint(1, n - 1)
        if case == "unique" and g == 1:
            return a, b, n
        if case == "multiple" and 1 < g <= 6 and b % g == 0:
            return a, b, n
        if case == "none" and g > 1 and b % g:
            return a, b, n


def g_lin_congruence(rng: random.Random) -> Subtask:
    pair = rng.choice([("unique", "none"), ("multiple", "none"), ("unique", "multiple"), ("multiple", "unique")])
    eqs = [_congruence(rng, c) for c in pair]
    sols = [congruence_solutions(a, b, n) for a, b, n in eqs]
    labels = ["(i)", "(ii)"]
    text = (r"Bestimmen Sie jeweils alle Lösungen $x \in \{0, 1, \dots, n-1\}$ (mit dem jeweiligen Modul $n$) oder "
            r"begründen Sie, dass keine existiert: " + "; ".join(
                tx(r"«l» $«a» x \equiv «b» \pmod{«n»}$", l=lab, a=a, b=b, n=n) for lab, (a, b, n) in zip(labels, eqs))
            + ".")
    steps, answers = [], []
    for lab, (a, b, n), s in zip(labels, eqs, sols):
        g = math.gcd(a, n)
        if not s:
            steps.append(tx(r"«l» $\operatorname{ggT}(«a», «n») = «g»$ und $«g» \nmid «b»$: keine Lösung.",
                            l=lab, a=a, n=n, g=g, b=b))
            answers.append(tx(r"«l» keine Lösung", l=lab))
            continue
        m = n // g
        if g == 1:
            steps.append(tx(r"«l» $\operatorname{ggT}(«a», «n») = 1$: eindeutige Lösung $x \equiv «b» \cdot "
                            r"«ia» \equiv «x» \pmod{«n»}$ (mit $«a»^{-1} \equiv «ia»$).", l=lab, a=a, n=n, b=b,
                            ia=inverse_mod(a, n), x=s[0]))
        else:
            steps.append(tx(r"«l» $\operatorname{ggT}(«a», «n») = «g»$ und $«g» \mid «b»$: $«g»$ Lösungen. Kürzen: "
                            r"$«a2» \equiv «b2» \pmod{«m»}$, also $x \equiv «x0» \pmod{«m»}$.", l=lab, a=a, n=n,
                            g=g, b=b, a2=T.term(a // g, "x", first=True), b2=b // g, m=m, x0=s[0]))
        answers.append(tx(r"«l» $x \in «S»$", l=lab, S=T.set_tex(s)))
    return Subtask("lin_congruence", "MOD.LINEQ", ["linear_congruence"], text, "; ".join(answers), steps,
                   {"equations": [list(e) for e in eqs], "cases": list(pair)}, {"solutions": sols}, 8)


def g_mod_power(rng: random.Random) -> Subtask:
    p = rng.choice([7, 11, 13, 17, 19, 23, 29])
    a = rng.choice([x for x in range(2, 6 * p) if x % p])
    k = rng.randint(100, 2000)
    r = k % (p - 1)
    res = square_multiply(a, r, p)
    text = tx(r"Berechnen Sie $«a»^{«k»} \bmod «p»$ (z.\,B. mit dem kleinen Satz von Fermat).", a=a, k=k, p=p)
    steps = [tx(r"$«p»$ ist prim und $«p» \nmid «a»$, also $«a»^{«pm»} \equiv 1 \pmod{«p»}$.", p=p, a=a, pm=p - 1),
             tx(r"$«k» = «m» \cdot «pm» + «r»$, also $«a»^{«k»} \equiv «a»^{«r»} \equiv «ar»^{«r»} \equiv «res» "
                r"\pmod{«p»}$.", k=k, m=k // (p - 1), pm=p - 1, r=r, a=a, ar=a % p, res=res, p=p)]
    return Subtask("mod_power", "MOD.POW", ["modular_power", "fermat"], text, tx(r"$«res»$", res=res), steps,
                   {"a": a, "k": k, "p": p}, {"result": res}, 5)


def g_zero_divisors(rng: random.Random) -> Subtask:
    n = rng.choice([12, 14, 15, 18, 20, 21])
    units = [x for x in range(1, n) if math.gcd(x, n) == 1]
    zd = [x for x in range(1, n) if math.gcd(x, n) > 1]
    cands = sorted(rng.sample([5, 6, 7, 9, 11, 13, 15, 16, 17, 19, 21, 23], 3))
    fields = [m for m in cands if len(_factor(m)) == 1 and sum(_factor(m).values()) == 1]
    text = tx(r"(i) Bestimmen Sie alle Einheiten und alle Nullteiler von $«Z»$. (ii) Für welche "
              r"$m \in «C»$ ist $\mathbb{Z}_m$ ein Körper? Begründen Sie kurz.", Z=T.zn(n), C=T.set_tex(cands))
    steps = [tx(r"Einheiten: $\overline{x}$ mit $\operatorname{ggT}(x, «n») = 1$: $«U»$.", n=n, U=T.set_tex(units)),
             tx(r"Nullteiler: $\overline{x} \neq \overline{0}$ mit $\operatorname{ggT}(x, «n») > 1$: $«N»$.", n=n,
                N=T.set_tex(zd)),
             tx(r"$\mathbb{Z}_m$ ist genau dann ein Körper, wenn $m$ prim ist: $m \in «F»$.", F=T.set_tex(fields))]
    return Subtask("zero_divisors", "MOD.ARITH", ["units", "zero_divisor", "field"], text,
                   tx(r"Einheiten $«U»$; Nullteiler $«N»$; Körper für $m \in «F»$", U=T.set_tex(units),
                      N=T.set_tex(zd), F=T.set_tex(fields)), steps,
                   {"n": n, "candidates": cands}, {"units": units, "zero_divisors": zd, "fields": fields}, 5)


# --------------------------------------------------------------------------- family B: Abbildungen
LETTERS = ["a", "b", "c", "d", "e"]


def g_finite_function(rng: random.Random) -> Subtask:
    profile = rng.choice(["injective", "surjective", "bijective", "neither"])
    m, k = {"injective": (4, 5), "surjective": (5, 4), "bijective": (4, 4), "neither": (5, 5)}[profile]
    dom, cod = list(range(1, m + 1)), LETTERS[:k]
    while True:
        if profile in ("injective", "bijective"):
            vals = rng.sample(cod, m)
        else:
            vals = [rng.choice(cod) for _ in dom]
        img = set(vals)
        inj, surj = len(img) == m, img == set(cod)
        if {"injective": inj and not surj, "surjective": surj and not inj, "bijective": inj and surj,
                "neither": not inj and not surj}[profile]:
            break
    b = rng.choice(cod)
    pre = [x for x, y in zip(dom, vals) if y == b]
    f = dict(zip(dom, vals))
    text = (tx(r"Gegeben sei $f\colon A \to B$ mit $A = «A»$, $B = «B»$ durch die Wertetabelle", A=T.set_tex(dom),
               B=T.set_tex(cod, sort=False)) + T.fn_table(dom, vals)
            + tx(r"(i) Bestimmen Sie $f(A)$ und $f^{-1}(\{«b»\})$. (ii) Ist $f$ injektiv, surjektiv, bijektiv? "
                 r"Begründen Sie.", b=b))
    why = []
    if not inj:
        x1, x2 = next((x, y) for x in dom for y in dom if x < y and f[x] == f[y])
        why.append(tx(r"nicht injektiv, da $f(«x») = f(«y») = «v»$", x=x1, y=x2, v=f[x1]))
    else:
        why.append("injektiv (verschiedene Argumente haben verschiedene Bilder)")
    missing = [c for c in cod if c not in img]
    why.append(tx(r"nicht surjektiv, da $«c» \notin f(A)$", c=missing[0]) if missing else
               "surjektiv (jedes Element von $B$ wird getroffen)")
    steps = [tx(r"$f(A) = «I»$, $f^{-1}(\{«b»\}) = «P»$.", I=T.set_tex([c for c in cod if c in img], sort=False),
                b=b, P=T.set_tex(pre)), "; ".join(why) + "."]
    sol = {"image": [c for c in cod if c in img], "preimage": pre, "injective": inj, "surjective": surj}
    if inj and surj:
        inv = {v: x for x, v in f.items()}
        steps.append(r"Umkehrabbildung: " + ", ".join(tx(r"$f^{-1}(«v») = «x»$", v=v, x=inv[v]) for v in cod) + ".")
        sol["inverse"] = {v: inv[v] for v in cod}
    ans = (tx(r"$f(A) = «I»$, $f^{-1}(\{«b»\}) = «P»$; ", I=T.set_tex(sol["image"], sort=False), b=b,
              P=T.set_tex(pre))
           + ("injektiv" if inj else "nicht injektiv") + ", " + ("surjektiv" if surj else "nicht surjektiv")
           + (", also bijektiv" if inj and surj else ", also nicht bijektiv"))
    return Subtask("finite_function", "FUNC.PROP", ["image", "preimage", "injective", "surjective"], text, ans,
                   steps, {"domain": dom, "codomain": cod, "values": vals, "b": b}, sol, 6)


def g_composition_finite(rng: random.Random) -> Subtask:
    A, B, C = [1, 2, 3, 4], ["a", "b", "c"], ["u", "v", "w"]
    while True:
        f = [rng.choice(B) for _ in A]
        g = [rng.choice(C) for _ in B]
        gf = [g[B.index(y)] for y in f]
        if len(set(f)) >= 2 and len(set(g)) >= 2:
            break
    surj = set(gf) == set(C)
    text = (tx(r"Gegeben seien $f\colon A \to B$ und $g\colon B \to C$ mit $A = «A»$, $B = «B»$, $C = «C»$ durch",
               A=T.set_tex(A), B=T.set_tex(B, sort=False), C=T.set_tex(C, sort=False))
            + T.fn_table(A, f, "f") + T.fn_table(B, g, "g")
            + r"(i) Bestimmen Sie die Wertetabelle von $g \circ f$. (ii) Ist $g \circ f$ surjektiv? "
              r"(iii) Ist $f \circ g$ definiert? Begründen Sie.")
    steps = [", ".join(tx(r"$(g \circ f)(«x») = g(f(«x»)) = g(«y») = «z»$", x=x, y=y, z=z)
                       for x, y, z in zip(A, f, gf)) + ".",
             (r"$g \circ f$ ist surjektiv." if surj else
              tx(r"$g \circ f$ ist nicht surjektiv, da $«c»$ nicht getroffen wird.",
                 c=next(c for c in C if c not in gf))),
             r"$f \circ g$ ist nicht definiert: $g$ bildet nach $C$ ab, $f$ ist aber nur auf $A$ definiert "
             r"und $C \not\subseteq A$."]
    ans = ("$g \\circ f$: " + ", ".join(tx(r"$«x» \mapsto «z»$", x=x, z=z) for x, z in zip(A, gf)) + "; "
           + ("surjektiv" if surj else "nicht surjektiv") + r"; $f \circ g$ nicht definiert")
    return Subtask("composition_finite", "FUNC.COMP", ["composition"], text, ans, steps,
                   {"A": A, "B": B, "C": C, "f": f, "g": g}, {"gf": gf, "surjective": surj, "fg_defined": False}, 5)


def g_real_inverse(rng: random.Random) -> Subtask:
    if rng.random() < 0.5:
        p = Fraction(rng.choice([-3, -2, 2, 3, 4, 5]), rng.choice([1, 1, 2, 3]))
        q = rng.randint(-9, 9)
        fx = T.term(p, "x", first=True) + (" " + T.signed(q) if q else "")
        f_tex = tx(r"f\colon \mathbb{R} \to \mathbb{R},\ f(x) = «fx»", fx=fx)
        inv = (Fraction(1) / p, Fraction(-q) / p)
        gy = T.term(inv[0], "y", first=True) + (" " + T.signed(inv[1]) if inv[1] else "")
        g_tex = tx(r"f^{-1}(y) = «gy»", gy=gy)
        params = {"type": "affine", "p": str(p), "q": q}
        sol = {"inverse": f"({inv[0]})*y + ({inv[1]})"}
        steps = [tx(r"Für $y \in \mathbb{R}$: $«fx» = y \iff x = «gy»$; genau ein Urbild, also bijektiv.",
                    fx=fx, gy=gy)]
    else:
        c, d = rng.choice([-4, -3, -2, -1, 1, 2, 3, 4]), rng.randint(-5, 5)
        f_tex = tx(r"f\colon [«c», \infty) \to [«d», \infty),\ f(x) = («l»)^2 «d2»", c=c, d=d, l=T.lin("x", c),
                   d2=T.signed(d) if d else "")
        g_tex = tx(r"f^{-1}(y) = «c» + \sqrt{«yd»}", c=c, yd=T.lin("y", d))
        params = {"type": "quadratic", "c": c, "d": d}
        sol = {"inverse": f"({c}) + sqrt(y - ({d}))"}
        steps = [tx(r"Für $y \ge «d»$: $(x «mc»)^2 = y «md» \iff x «mc» = \pm\sqrt{«yd»}$; wegen $x \ge «c»$ "
                    r"nur $x = «c» + \sqrt{«yd»} \ge «c»$. Jedes $y$ hat genau ein Urbild, also bijektiv.",
                    d=d, mc=T.signed(-c), md=T.signed(-d) if d else "", yd=T.lin("y", d), c=c)]
    text = tx(r"Gegeben sei $«f»$. Zeigen Sie, dass $f$ bijektiv ist, und bestimmen Sie $f^{-1}$.", f=f_tex)
    return Subtask("real_inverse", "FUNC.PROP", ["bijective", "inverse_function"], text, f"${g_tex}$",
                   steps, params, sol, 5)


def g_image_codomain(rng: random.Random) -> Subtask:
    c, d = rng.choice([-4, -3, -2, -1, 1, 2, 3, 4]), rng.randint(-6, 6)
    b, e = -2 * c, c * c + d
    f_tex = tx(r"f\colon \mathbb{R} \to \mathbb{R},\ f(x) = x^2 «b»x «e»", b=T.signed(b), e=T.signed(e) if e else "")
    text = tx(r"Gegeben sei $«f»$. (i) Bestimmen Sie das Bild $f(\mathbb{R})$. (ii) Ist $f$ injektiv bzw. "
              r"surjektiv? (iii) Geben Sie $D, W \subseteq \mathbb{R}$ an, sodass $f\colon D \to W$ bijektiv ist.",
              f=f_tex)
    steps = [tx(r"Quadratische Ergänzung: $f(x) = («l»)^2 «d»$, also $f(x) \ge «d0»$ mit Gleichheit bei $x = «c»$: "
                r"$f(\mathbb{R}) = [«d0», \infty)$.", l=T.lin("x", c), d=T.signed(d) if d else "", d0=d, c=c),
             tx(r"Nicht injektiv: $f(«a») = f(«b2») = «v»$. Nicht surjektiv: $«dm» \notin f(\mathbb{R})$.",
                a=c - 1, b2=c + 1, v=1 + d, dm=d - 1),
             tx(r"Z.\,B. $D = [«c», \infty)$, $W = [«d», \infty)$.", c=c, d=d)]
    return Subtask("image_codomain", "FUNC.DEF", ["image", "codomain", "injective", "surjective"], text,
                   tx(r"$f(\mathbb{R}) = [«d», \infty)$; weder injektiv noch surjektiv; $D = [«c», \infty)$, "
                      r"$W = [«d», \infty)$", d=d, c=c), steps,
                   {"c": c, "d": d, "b": b, "e": e},
                   {"image_min": d, "witness": [c - 1, c + 1], "not_hit": d - 1, "D_min": c, "W_min": d}, 6)


# --------------------------------------------------------------------------- family C: Permutationen
def cycles_of(arr: list[int]) -> list[list[int]]:
    seen, out = set(), []
    for i in range(1, len(arr) + 1):
        if i in seen:
            continue
        cyc, j = [], i
        while j not in seen:
            seen.add(j)
            cyc.append(j)
            j = arr[j - 1]
        if len(cyc) > 1:
            out.append(cyc)
    return out


def compose(s: list[int], t: list[int]) -> list[int]:
    """(s o t)(i) = s(t(i)) - apply t first."""
    return [s[t[i] - 1] for i in range(len(s))]


def inverse_perm(s: list[int]) -> list[int]:
    out = [0] * len(s)
    for i, v in enumerate(s, start=1):
        out[v - 1] = i
    return out


def sign_of(arr: list[int]) -> int:
    n_cycles = len(cycles_of(arr)) + sum(1 for i, v in enumerate(arr, 1) if i == v)
    return (-1) ** (len(arr) - n_cycles)


def order_of(arr: list[int]) -> int:
    return math.lcm(*[len(c) for c in cycles_of(arr)]) if cycles_of(arr) else 1


def transpositions(arr: list[int]) -> list[tuple[int, int]]:
    """sigma = t_1 o t_2 o ... (rightmost applied first); (a1 ... ak) = (a1 ak)(a1 a_{k-1})...(a1 a2)."""
    out = []
    for c in cycles_of(arr):
        out += [(c[0], c[j]) for j in range(len(c) - 1, 0, -1)]
    return out


def _perm(rng: random.Random, n: int, min_cycles: int = 2) -> list[int]:
    while True:
        arr = list(range(1, n + 1))
        rng.shuffle(arr)
        if len(cycles_of(arr)) >= min_cycles:
            return arr


CONVENTION = r"Konvention: $(\sigma \circ \tau)(i) = \sigma(\tau(i))$, d.\,h. zuerst $\tau$."


def g_perm_cycles(rng: random.Random) -> Subtask:
    arr = _perm(rng, 7)
    cyc, o, sg = cycles_of(arr), order_of(arr), sign_of(arr)
    text = tx(r"Gegeben sei $\sigma = «s» \in S_7$. Bestimmen Sie die Zykeldarstellung von $\sigma$, die Ordnung "
              r"$\operatorname{ord}(\sigma)$ und das Signum $\operatorname{sgn}(\sigma)$.", s=T.two_line(arr))
    steps = [tx(r"Zykel: $\sigma = «c»$ (Fixpunkte weggelassen).", c=T.cycles_tex(cyc)),
             tx(r"$\operatorname{ord}(\sigma) = \operatorname{kgV}(«l») = «o»$.",
                l=", ".join(str(len(c)) for c in cyc), o=o),
             tx(r"$\operatorname{sgn}(\sigma) = \prod (-1)^{\ell - 1} = «sg»$.", sg=sg)]
    return Subtask("perm_cycles", "PERM.NOTATION", ["two_line", "cycles", "order", "sign"], text,
                   tx(r"$\sigma = «c»$, $\operatorname{ord}(\sigma) = «o»$, $\operatorname{sgn}(\sigma) = «sg»$",
                      c=T.cycles_tex(cyc), o=o, sg=sg), steps, {"sigma": arr},
                   {"cycles": cyc, "order": o, "sign": sg}, 5)


def g_perm_compose(rng: random.Random) -> Subtask:
    while True:
        s, t = _perm(rng, 6, 1), _perm(rng, 6, 1)
        if compose(s, t) != compose(t, s):
            break
    st, ts, si = compose(s, t), compose(t, s), inverse_perm(s)
    text = tx(r"Gegeben seien $\sigma = «cs»$ und $\tau = «tl»$ in $S_6$. «conv» Bestimmen Sie $\sigma \circ \tau$, "
              r"$\tau \circ \sigma$ und $\sigma^{-1}$ (jeweils in Zykeldarstellung).", cs=T.cycles_tex(cycles_of(s)),
              tl=T.two_line(t), conv=CONVENTION)
    steps = [tx(r"$\sigma$ in Zweizeilenform: $«s»$.", s=T.two_line(s)),
             tx(r"$\sigma \circ \tau = «a»$, $\tau \circ \sigma = «b»$ (verschieden: $S_6$ ist nicht abelsch).",
                a=T.cycles_tex(cycles_of(st)), b=T.cycles_tex(cycles_of(ts))),
             tx(r"$\sigma^{-1}$: Zykel rückwärts lesen: $«c»$.", c=T.cycles_tex(cycles_of(si)))]
    return Subtask("perm_compose", "PERM.OPS", ["composition", "inverse", "cycles"], text,
                   tx(r"$\sigma \circ \tau = «a»$, $\tau \circ \sigma = «b»$, $\sigma^{-1} = «c»$",
                      a=T.cycles_tex(cycles_of(st)), b=T.cycles_tex(cycles_of(ts)), c=T.cycles_tex(cycles_of(si))),
                   steps, {"sigma": s, "tau": t}, {"sigma_tau": st, "tau_sigma": ts, "sigma_inv": si}, 6)


def g_perm_sign(rng: random.Random) -> Subtask:
    arr = _perm(rng, 7)
    tr = transpositions(arr)
    sg = sign_of(arr)
    text = tx(r"Schreiben Sie $\sigma = «c» \in S_7$ als Produkt von Transpositionen und bestimmen Sie "
              r"$\operatorname{sgn}(\sigma)$. «conv»", c=T.cycles_tex(cycles_of(arr)), conv=CONVENTION)
    prod = "".join(tx(r"(«a»\,«b»)", a=a, b=b) for a, b in tr)
    steps = [r"$(a_1\,a_2\,\dots\,a_k) = (a_1\,a_k)(a_1\,a_{k-1})\cdots(a_1\,a_2)$.",
             tx(r"$\sigma = «p»$ ($«m»$ Transpositionen), also $\operatorname{sgn}(\sigma) = (-1)^{«m»} = «sg»$.",
                p=prod, m=len(tr), sg=sg)]
    return Subtask("perm_sign", "PERM.NOTATION", ["transpositions", "sign"], text,
                   tx(r"$\sigma = «p»$, $\operatorname{sgn}(\sigma) = «sg»$", p=prod, sg=sg), steps,
                   {"sigma": arr}, {"transpositions": [list(x) for x in tr], "sign": sg}, 5)


# --------------------------------------------------------------------------- family D: algebraische Strukturen
def _structure(kind: str) -> tuple[list[int], Callable[[int, int], int]]:
    if kind == "Z4":
        return [0, 1, 2, 3], lambda a, b: (a + b) % 4
    if kind == "V4":
        return [0, 1, 2, 3], lambda a, b: a ^ b
    if kind == "mult_mod4":
        return [0, 1, 2, 3], lambda a, b: (a * b) % 4
    if kind == "min":
        return [0, 1, 2, 3], min
    if kind == "left_zero":
        return [0, 1, 2, 3], lambda a, b: a
    raise ValueError(kind)


def _inv_summary(inv: dict[str, str | None], ident: str | None) -> str:
    if ident is None:
        return "keine Inversen"
    has = [x for x, y in inv.items() if y is not None]
    if len(has) == len(inv):
        return "alle Elemente invertierbar"
    return "invertierbar: " + (", ".join(f"${x}$" for x in has) if has else "keines")


def g_group_table(rng: random.Random) -> Subtask:
    kind = rng.choice(["Z4", "V4", "mult_mod4", "min", "left_zero", "Z4", "V4"])
    base, op = _structure(kind)
    labels = rng.sample(["a", "b", "c", "d"], 4)
    lab = dict(zip(base, labels))
    elems = sorted(labels)
    table = {(lab[x], lab[y]): lab[op(x, y)] for x in base for y in base}
    ident = next((e for e in elems if all(table[(e, x)] == x and table[(x, e)] == x for x in elems)), None)
    inv = {x: (next((y for y in elems if table[(x, y)] == ident and table[(y, x)] == ident), None)
               if ident else None) for x in elems}
    comm = all(table[(x, y)] == table[(y, x)] for x in elems for y in elems)
    group = ident is not None and all(v is not None for v in inv.values())
    text = (tx(r"Auf $M = «M»$ sei die Verknüpfung $\ast$ durch die folgende Tafel gegeben "
               r"(die Assoziativität dürfen Sie ohne Nachweis verwenden):", M=T.set_tex(elems))
            + T.op_table(elems, table)
            + r"(i) Besitzt $(M, \ast)$ ein neutrales Element? (ii) Welche Elemente besitzen ein Inverses? "
              r"(iii) Ist $\ast$ kommutativ? (iv) Ist $(M, \ast)$ eine Gruppe?")
    steps = [tx(r"Neutrales Element: $«e»$.", e=ident) if ident else
             r"Kein neutrales Element: keine Zeile/Spalte stimmt mit der Kopfzeile überein.",
             (r"Inverse: " + ", ".join(tx(r"$«x»^{-1} = «y»$", x=x, y=y) if y else tx(r"$«x»$ hat keines", x=x)
                                      for x, y in inv.items())) if ident else r"Ohne neutrales Element keine Inversen.",
             r"Kommutativ: " + ("ja (Tafel symmetrisch)." if comm else "nein (Tafel nicht symmetrisch)."),
             r"Gruppe: " + ("ja." if group else "nein.")]
    return Subtask("group_table", "ALG.HIER", ["group_axioms", "cayley_table"], text,
                   ("neutral " + (f"${ident}$" if ident else "keins") + "; "
                    + _inv_summary(inv, ident) + "; "
                    + ("kommutativ" if comm else "nicht kommutativ") + "; " + ("Gruppe" if group else "keine Gruppe")),
                   steps, {"elements": elems, "table": [[a, b, table[(a, b)]] for a in elems for b in elems],
                           "structure": kind},
                   {"identity": ident, "inverses": inv, "commutative": comm, "group": group}, 7)


def g_operation_on_z(rng: random.Random) -> Subtask:
    if rng.random() < 0.6:
        k = rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])
        op_tex = tx(r"a \circ b = a + b «k»", k=T.signed(k))
        params = {"variant": "add_k", "k": k}
        sol = {"identity": -k, "inverse": f"-a - 2*({k})", "group": True, "commutative": True}
        steps = [tx(r"Assoziativ: $(a \circ b) \circ c = a + b + c «k2» = a \circ (b \circ c)$.", k2=T.signed(2 * k)),
                 tx(r"Neutral: $a \circ e = a + e «k» = a \iff e = «e»$.", k=T.signed(k), e=-k),
                 tx(r"Invers: $a \circ a' = a + a' «k» = «e» \iff a' = -a «m»$.", k=T.signed(k), e=-k,
                    m=T.signed(-2 * k)),
                 r"Kommutativ (Addition ist kommutativ): $(\mathbb{Z}, \circ)$ ist eine abelsche Gruppe."]
        ans = tx(r"Gruppe; $e = «e»$, $a' = -a «m»$", e=-k, m=T.signed(-2 * k))
    else:
        op_tex = r"a \circ b = a + b + a \cdot b"
        params = {"variant": "a_plus_b_plus_ab"}
        sol = {"identity": 0, "absorbing": -1, "group": False, "commutative": True}
        steps = [r"Assoziativ: $(a \circ b) \circ c = a + b + c + ab + ac + bc + abc = a \circ (b \circ c)$.",
                 r"Neutral: $a \circ 0 = a$, also $e = 0$.",
                 r"$(-1) \circ x = -1 + x - x = -1 \neq 0$ für alle $x$: $-1$ besitzt kein Inverses.",
                 r"Also ist $(\mathbb{Z}, \circ)$ keine Gruppe (aber ein kommutatives Monoid)."]
        ans = r"keine Gruppe: $e = 0$, aber $-1$ hat kein Inverses"
    text = tx(r"Auf $\mathbb{Z}$ sei $«op»$ definiert. Untersuchen Sie, ob $(\mathbb{Z}, \circ)$ eine Gruppe ist "
              r"(Assoziativität, neutrales Element, Inverse), und ob $\circ$ kommutativ ist.", op=op_tex)
    return Subtask("operation_on_z", "ALG.HIER", ["group_axioms", "axiom_based_proof"], text, ans, steps, params,
                   sol, 6)


def g_units_group(rng: random.Random) -> Subtask:
    n = rng.choice([5, 7, 8, 9, 10, 12, 14])
    units = [x for x in range(1, n) if math.gcd(x, n) == 1]

    def order(x: int) -> int:
        k, y = 1, x % n
        while y != 1:
            y, k = y * x % n, k + 1
        return k

    orders = {x: order(x) for x in units}
    gens = [x for x in units if orders[x] == len(units)]
    text = tx(r"Betrachten Sie die Einheitengruppe $(«Z»^{*}, \cdot)$. (i) Bestimmen Sie ihre Elemente und die "
              r"Ordnung jedes Elements. (ii) Ist die Gruppe zyklisch? Geben Sie ggf. einen Erzeuger an.", Z=T.zn(n))
    steps = [tx(r"$«Z»^{*} = \{\overline{x} : \operatorname{ggT}(x, «n») = 1\} = «U»$ ($«k»$ Elemente).", Z=T.zn(n),
                n=n, U=T.set_tex(units), k=len(units)),
             r"Ordnungen: " + ", ".join(tx(r"$\operatorname{ord}(\overline{«x»}) = «o»$", x=x, o=o)
                                        for x, o in orders.items()) + ".",
             (tx(r"Zyklisch, z.\,B. erzeugt von $\overline{«g»}$.", g=gens[0]) if gens else
              tx(r"Nicht zyklisch: kein Element hat Ordnung $«k»$.", k=len(units)))]
    return Subtask("units_group", "ALG.RING", ["units", "element_order", "cyclic_group"], text,
                   tx(r"$«U»$; zyklisch: «c»", U=T.set_tex(units),
                      c=(tx(r"ja (Erzeuger $\overline{«g»}$)", g=gens[0]) if gens else "nein")), steps,
                   {"n": n}, {"units": units, "orders": {str(k): v for k, v in orders.items()},
                              "cyclic": bool(gens), "generator": gens[0] if gens else None}, 5)


def g_subgroup_check(rng: random.Random) -> Subtask:
    n = rng.choice([12, 18, 20, 24])
    d = rng.choice([x for x in range(2, n) if n % x == 0])
    h1 = list(range(0, n, d))
    while True:
        extra = rng.sample([x for x in range(1, n) if x % d], 1)
        h2 = sorted(set(h1[: max(2, len(h1) // 2)]) | set(extra))
        if any((a + b) % n not in h2 for a in h2 for b in h2):
            break
    a, b = next((a, b) for a in h2 for b in h2 if (a + b) % n not in h2)
    text = tx(r"Sind die folgenden Teilmengen Untergruppen von $(«Z», +)$? Begründen Sie. "
              r"$H_1 = «H1»$, $H_2 = «H2»$ (Restklassen durch Repräsentanten angegeben).", Z=T.zn(n),
              H1=T.set_tex(h1), H2=T.set_tex(h2))
    steps = [tx(r"$H_1$ besteht aus allen Vielfachen von $«d»$: enthält $0$, abgeschlossen unter $+$ und unter "
                r"Inversen ($-x$ ist wieder Vielfaches von $«d»$): Untergruppe.", d=d),
             tx(r"$H_2$: $«a» + «b» = «s» \notin H_2$, nicht abgeschlossen: keine Untergruppe.", a=a, b=b,
                s=(a + b) % n)]
    return Subtask("subgroup_check", "ALG.HIER", ["subgroup_criterion"], text,
                   r"$H_1$ ja, $H_2$ nein", steps, {"n": n, "H1": h1, "H2": h2},
                   {"H1": True, "H2": False, "witness": [a, b]}, 4)


# --------------------------------------------------------------------------- family E: Polynome
def pnorm(c: list[int], p: int) -> list[int]:
    c = [x % p for x in c]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    return c


def padd(f: list[int], g: list[int], p: int) -> list[int]:
    n = max(len(f), len(g))
    return pnorm([(f[i] if i < len(f) else 0) + (g[i] if i < len(g) else 0) for i in range(n)], p)


def pmul(f: list[int], g: list[int], p: int) -> list[int]:
    out = [0] * (len(f) + len(g) - 1)
    for i, a in enumerate(f):
        for j, b in enumerate(g):
            out[i + j] += a * b
    return pnorm(out, p)


def pdivmod(f: list[int], g: list[int], p: int) -> tuple[list[int], list[int], list[str]]:
    """Long division in Z_p[X] (g with invertible leading coefficient); returns q, r and step texts."""
    r, q, steps = pnorm(f, p), [0] * max(1, len(f) - len(g) + 1), []
    inv_lc = pow(g[-1], -1, p)
    while len(r) >= len(g) and r != [0]:
        k = len(r) - len(g)
        c = r[-1] * inv_lc % p
        q[k] = c
        sub = [0] * k + [c * x for x in g]
        r = pnorm([a - b for a, b in zip(r + [0] * (len(sub) - len(r)), sub)], p)
        steps.append(tx(r"$«t»$: Rest $«r»$", t=T.poly([0] * k + [c]), r=T.poly(r)))
    return pnorm(q, p), r, steps


def _rand_poly(rng: random.Random, deg: int, p: int, monic: bool = False) -> list[int]:
    return [rng.randrange(p) for _ in range(deg)] + [1 if monic else rng.randrange(1, p)]


def g_poly_add_mul(rng: random.Random) -> Subtask:
    p = rng.choice([2, 3, 5])
    f, g = _rand_poly(rng, 3, p), _rand_poly(rng, 2, p)
    s, m = padd(f, g, p), pmul(f, g, p)
    text = tx(r"Es seien $f = «f»$ und $g = «g»$ in $«Z»[X]$. Berechnen Sie $f + g$ und $f \cdot g$ und geben Sie "
              r"beide auch in Tupelschreibweise $(a_0, a_1, \dots, a_n)$ an.", f=T.poly(f), g=T.poly(g), Z=T.zn(p))
    steps = [tx(r"Koeffizientenweise modulo $«p»$: $f + g = «s» \;\hat=\; «st»$.", p=p, s=T.poly(s),
                st=T.tuple_tex(s)),
             tx(r"Ausmultiplizieren und modulo $«p»$ reduzieren: $f \cdot g = «m» \;\hat=\; «mt»$.", p=p,
                m=T.poly(m), mt=T.tuple_tex(m))]
    return Subtask("poly_add_mul", "POLY.ARITH", ["polynomial_add_mult", "tuple_notation"], text,
                   tx(r"$f + g = «s»$, $f \cdot g = «m»$", s=T.poly(s), m=T.poly(m)), steps,
                   {"p": p, "f": f, "g": g}, {"sum": s, "product": m}, 5)


def g_poly_div(rng: random.Random) -> Subtask:
    p = rng.choice([3, 5, 7])
    g = _rand_poly(rng, 2, p)
    f = _rand_poly(rng, rng.choice([4, 5]), p)
    q, r, st = pdivmod(f, g, p)
    text = tx(r"Führen Sie in $«Z»[X]$ die Division mit Rest von $f = «f»$ durch $g = «g»$ durch, d.\,h. bestimmen "
              r"Sie $q, r$ mit $f = q \cdot g + r$ und $\deg r < \deg g$.", Z=T.zn(p), f=T.poly(f), g=T.poly(g))
    steps = [tx(r"Leitkoeffizient von $g$ ist invertierbar ($«lc»^{-1} = «inv»$ in $«Z»$).", lc=g[-1],
                inv=pow(g[-1], -1, p), Z=T.zn(p)), *st,
             tx(r"$q = «q»$, $r = «r»$.", q=T.poly(q), r=T.poly(r))]
    return Subtask("poly_div", "POLY.DIV", ["polynomial_division"], text,
                   tx(r"$q = «q»$, $r = «r»$", q=T.poly(q), r=T.poly(r)), steps,
                   {"p": p, "f": f, "g": g}, {"q": q, "r": r}, 7)


def g_poly_roots(rng: random.Random) -> Subtask:
    p = rng.choice([5, 7])
    while True:
        roots = sorted(rng.sample(range(p), 2))
        h = _rand_poly(rng, 2, p, monic=True)
        if all(sum(c * x ** i for i, c in enumerate(h)) % p for x in range(p)):
            break
    f = pmul(pmul([-roots[0] % p, 1], [-roots[1] % p, 1], p), h, p)
    fact = T.product(T.lin_factor(roots[0]), T.lin_factor(roots[1]), T.poly(h))
    text = tx(r"Bestimmen Sie alle Nullstellen von $f = «f» \in «Z»[X]$ und zerlegen Sie $f$ in Linearfaktoren und "
              r"einen Restfaktor ohne Nullstellen.", f=T.poly(f), Z=T.zn(p))
    steps = [tx(r"Einsetzen aller $x \in «Z»$: Nullstellen $«R»$.", Z=T.zn(p), R=T.set_tex(roots)),
             tx(r"Abspalten der Linearfaktoren (Polynomdivision): $f = «F»$, und $«h»$ hat keine "
                r"Nullstelle in $«Z»$.", F=fact, h=T.poly(h), Z=T.zn(p))]
    return Subtask("poly_roots", "POLY.ROOTS", ["roots", "linear_factors"], text,
                   tx(r"Nullstellen $«R»$; $f = «F»$", R=T.set_tex(roots), F=fact), steps,
                   {"p": p, "f": f}, {"roots": roots, "rest": h}, 6)


def g_poly_lc_unit(rng: random.Random) -> Subtask:
    n = rng.choice([6, 8, 9, 10, 12])
    zd = [x for x in range(2, n) if math.gcd(x, n) > 1]
    a = rng.choice(zd)
    b = n // math.gcd(a, n)
    unit = rng.choice([x for x in range(1, n) if math.gcd(x, n) == 1])
    g1, g2 = [rng.randrange(n), unit], [rng.randrange(n), rng.randrange(n), a]
    prod = [0, b % n, (a * b) % n]
    text = tx(r"Es sei $R = «Z»$. (i) Für welches der Polynome $g_1 = «g1»$, $g_2 = «g2»$ ist die Division mit Rest "
              r"in $R[X]$ für jedes $f$ durchführbar? Begründen Sie über den Leitkoeffizienten. (ii) Berechnen Sie "
              r"$(«a»X + 1) \cdot «b»X$ in $R[X]$ und vergleichen Sie den Grad mit der Summe der Grade.",
              Z=T.zn(n), g1=T.poly(pnorm(g1, n)), g2=T.poly(pnorm(g2, n)), a=a, b=b)
    steps = [tx(r"Leitkoeffizient von $g_1$: $«u»$ ist Einheit in $«Z»$, also durchführbar. Leitkoeffizient von "
                r"$g_2$: $«a»$ ist Nullteiler, nicht invertierbar.", u=unit, a=a, Z=T.zn(n)),
             tx(r"$(«a»X + 1) \cdot «b»X = «ab»X^{2} + «b»X = «r»$, da $«a» \cdot «b» \equiv 0 \pmod{«n»}$: Grad $1 "
                r"\neq 1 + 1$.", a=a, b=b, ab=a * b, r=T.poly(pnorm(prod, n)), n=n)]
    return Subtask("poly_lc_unit", "POLY.DIV", ["leading_coefficient", "zero_divisor"], text,
                   tx(r"(i) nur $g_1$; (ii) $«r»$, Grad $1 < 2$", r=T.poly(pnorm(prod, n))), steps,
                   {"n": n, "g1": g1, "g2": g2, "a": a, "b": b},
                   {"divisible_by": "g1", "product": pnorm(prod, n)}, 4)


# --------------------------------------------------------------------------- family F: Vektorräume (Einführung)
def g_vec_arith_zp(rng: random.Random) -> Subtask:
    p = rng.choice([5, 7])
    u, v = [rng.randrange(p) for _ in range(3)], [rng.randrange(p) for _ in range(3)]
    lam = rng.randrange(2, p)
    s = [(a + b) % p for a, b in zip(u, v)]
    lu = [(lam * a) % p for a in u]
    neg = [(-a) % p for a in u]
    x = [(b - a) % p for a, b in zip(u, v)]
    text = tx(r"Im $«Z»$-Vektorraum $«Z»^3$ seien $u = «u»$ und $v = «v»$. Berechnen Sie $u + v$, $«l» \cdot u$, "
              r"den Gegenvektor $-u$ sowie den Vektor $x$ mit $u + x = v$.", Z=T.zn(p), u=T.vec(u), v=T.vec(v), l=lam)
    steps = [tx(r"Komponentenweise modulo $«p»$: $u + v = «s»$, $«l» \cdot u = «lu»$.", p=p, s=T.vec(s), l=lam,
                lu=T.vec(lu)),
             tx(r"$-u = «n»$ (denn $u + (-u) = (0, 0, 0)$), $x = v + (-u) = «x»$.", n=T.vec(neg), x=T.vec(x))]
    return Subtask("vec_arith_zp", "LA.VEC", ["vector_addition", "scalar_multiplication", "opposite_vector",
                                              "finite_field_vectors"], text,
                   tx(r"$u + v = «s»$, $«l» u = «lu»$, $-u = «n»$, $x = «x»$", s=T.vec(s), l=lam, lu=T.vec(lu),
                      n=T.vec(neg), x=T.vec(x)), steps,
                   {"p": p, "u": u, "v": v, "lambda": lam}, {"sum": s, "scaled": lu, "neg": neg, "x": x}, 4)


def g_subspace_finite(rng: random.Random) -> Subtask:
    p = rng.choice([3, 5])
    while True:
        v = [rng.randrange(p), rng.randrange(p)]
        w = [rng.randrange(p), rng.randrange(p)]
        line_v = sorted({((t * v[0]) % p, (t * v[1]) % p) for t in range(p)})
        line_w = sorted({((t * w[0]) % p, (t * w[1]) % p) for t in range(p)})
        if v != [0, 0] and w != [0, 0] and tuple(w) not in line_v:
            break
    u1 = line_v
    u2 = sorted({((a + w[0]) % p, (b + w[1]) % p) for a, b in line_v})
    u3 = sorted(set(line_v) | set(line_w))
    fmt = lambda s: r"\{" + ", ".join(T.vec(x) for x in s) + r"\}"  # noqa: E731
    a = next(x for x in line_v if x != (0, 0))
    b = next(x for x in line_w if x != (0, 0))
    c = ((a[0] + b[0]) % p, (a[1] + b[1]) % p)
    text = tx(r"Im $«Z»$-Vektorraum $«Z»^2$ seien $U_1 = \{t \cdot «v» : t \in «Z»\}$, $U_2 = \{t \cdot «v» + «w» : "
              r"t \in «Z»\}$ und $U_3 = U_1 \cup \{t \cdot «w» : t \in «Z»\}$. (i) Listen Sie die Elemente von $U_1$ "
              r"auf. (ii) Welche der Mengen sind Untervektorräume? Begründen Sie.", Z=T.zn(p), v=T.vec(v), w=T.vec(w))
    steps = [tx(r"$U_1 = «U»$.", U=fmt(u1)),
             r"$U_1$ ist Untervektorraum: $0 = 0 \cdot v \in U_1$, $s v + t v = (s + t) v \in U_1$, "
             r"$\lambda (t v) = (\lambda t) v \in U_1$.",
             tx(r"$U_2$ ist kein Untervektorraum: $(0, 0) \notin U_2$ (sonst wäre $«w» \in U_1$).", w=T.vec(w)),
             tx(r"$U_3$ ist kein Untervektorraum: $«a» + «b» = «c» \notin U_3$.", a=T.vec(a), b=T.vec(b),
                c=T.vec(c))]
    return Subtask("subspace_finite", "LA.SPACE", ["subspace_definition", "subspace_criterion",
                                                   "scalar_multiples_set", "examples_counterexamples",
                                                   "finite_field_vectors"], text,
                   tx(r"$U_1 = «U»$; nur $U_1$ ist Untervektorraum", U=fmt(u1)), steps,
                   {"p": p, "v": v, "w": w},
                   {"U1": [list(x) for x in u1], "U2": [list(x) for x in u2], "U3": [list(x) for x in u3],
                    "subspace": {"U1": True, "U2": False, "U3": False}, "witness_U3": [list(a), list(b)]}, 6)


R3_CASES = {
    # name: (condition template, is_subspace)
    "lin": True, "aff": False, "prod": False, "ineq": False, "square": True, "two_lin": True,
}


def _r3_case(rng: random.Random, name: str) -> dict:
    a, b = rng.choice([1, 2, 3, -1, -2]), rng.choice([1, 2, 3, -1, -2, 4])
    d = rng.choice([1, 2, 3, -1, -2])
    if name == "lin":
        return {"name": name, "cond": f"({a})*x + ({b})*y - z",
                "tex": tx(r"«a» «b» - z = 0", a=T.term(a, "x", first=True), b=T.term(b, "y")),
                "solve_for": "z", "subspace": True}
    if name == "aff":
        return {"name": name, "cond": f"x + ({b})*y - ({d})", "tex": tx(r"x «b» = «d»", b=T.term(b, "y"), d=d),
                "solve_for": "x", "subspace": False, "witness": {"type": "zero_missing"}, "d": d}
    if name == "prod":
        return {"name": name, "cond": "x*y", "tex": r"x \cdot y = 0", "subspace": False,
                "witness": {"type": "sum", "u": [1, 0, 0], "v": [0, 1, 0]}}
    if name == "ineq":
        return {"name": name, "cond": "x >= 0", "tex": r"x \ge 0", "subspace": False,
                "witness": {"type": "scalar", "u": [1, 0, 0], "lambda": -1}}
    if name == "square":
        return {"name": name, "cond": f"(x - ({a})*y)**2", "tex": tx(r"(x «ma»)^2 = 0", ma=T.term(-a, "y")),
                "solve_for": "x", "subspace": True,
                "equiv": tx(r"(x «ma»)^2 = 0 \iff x = «ay»", ma=T.term(-a, "y"), ay=T.term(a, "y", first=True))}
    if name == "two_lin":
        return {"name": name, "cond": f"x - ({a})*y", "tex": tx(r"x = «a»", a=T.term(a, "y", first=True)),
                "solve_for": "x", "subspace": True}
    raise ValueError(name)


def g_subspace_r3(rng: random.Random) -> Subtask:
    while True:
        names = rng.sample(sorted(R3_CASES), 3)
        if any(R3_CASES[n] for n in names) and not all(R3_CASES[n] for n in names):
            break
    cases = [_r3_case(rng, n) for n in names]
    parts = [tx(r"$U_«i» = \{(x, y, z) \in \mathbb{R}^3 : «c»\}$", i=i + 1, c=c["tex"]) for i, c in enumerate(cases)]
    text = r"Entscheiden Sie, welche der folgenden Mengen Untervektorräume des $\mathbb{R}^3$ sind, und begründen " \
           r"Sie Ihre Antwort (Nachweis der Kriterien bzw. Gegenbeispiel): " + ", ".join(parts) + "."
    steps = []
    for i, c in enumerate(cases, start=1):
        if c["subspace"]:
            steps.append(tx(r"$U_«i»$: «pre»Lösungsmenge einer homogenen linearen Bedingung: enthält $(0, 0, 0)$ und "
                            r"ist abgeschlossen unter Addition und skalarer Multiplikation: Untervektorraum.", i=i,
                            pre=(tx(r"Wegen $«e»$ ", e=c["equiv"]) if c.get("equiv") else "")))
        elif c["witness"]["type"] == "zero_missing":
            steps.append(tx(r"$U_«i»$: $(0, 0, 0)$ erfüllt die Bedingung nicht ($0 \neq «d»$): kein Untervektorraum.",
                            i=i, d=c["d"]))
        elif c["witness"]["type"] == "sum":
            steps.append(tx(r"$U_«i»$: $(1, 0, 0), (0, 1, 0) \in U_«i»$, aber $(1, 1, 0) \notin U_«i»$: nicht "
                            r"abgeschlossen unter Addition.", i=i))
        else:
            steps.append(tx(r"$U_«i»$: $(1, 0, 0) \in U_«i»$, aber $(-1) \cdot (1, 0, 0) = (-1, 0, 0) \notin U_«i»$: "
                            r"nicht abgeschlossen unter skalarer Multiplikation.", i=i))
    ans = ", ".join(tx(r"$U_«i»$ «v»", i=i, v="ja" if c["subspace"] else "nein") for i, c in enumerate(cases, 1))
    return Subtask("subspace_r3", "LA.SPACE", ["subspace_criterion", "examples_counterexamples"], text, ans, steps,
                   {"cases": cases}, {"subspace": [c["subspace"] for c in cases]}, 7)


def g_vs_field(rng: random.Random) -> Subtask:
    n = rng.choice([4, 6, 8, 9, 10])
    p = rng.choice([3, 5, 7])
    lam = next(x for x in range(2, n) if math.gcd(x, n) > 1)
    v = [n // math.gcd(lam, n), 0]
    text = tx(r"(i) Warum ist $«Zn»^2$ mit komponentenweisen Operationen kein Vektorraum über $«Zn»$ im Sinne der "
              r"Vorlesung? (ii) Geben Sie $\lambda \in «Zn»$, $\lambda \neq 0$, und $v \in «Zn»^2$, $v \neq 0$, an mit "
              r"$\lambda \cdot v = 0$. (iii) Kann das in $«Zp»^2$ passieren? Begründen Sie.", Zn=T.zn(n), Zp=T.zn(p))
    steps = [tx(r"(i) Ein Vektorraum ist über einem Körper definiert; $«Zn»$ ist kein Körper ($«n»$ ist nicht prim).",
                Zn=T.zn(n), n=n),
             tx(r"(ii) z.\,B. $\lambda = «l»$, $v = «v»$: $\lambda v = «z»$.", l=lam, v=T.vec(v),
                z=T.vec([(lam * v[0]) % n, 0])),
             tx(r"(iii) Nein: In $«Zp»$ ($«p»$ prim) ist $\lambda \neq 0$ invertierbar; aus $\lambda v = 0$ "
                r"folgt $v = \lambda^{-1}(\lambda v) = \lambda^{-1} \cdot 0 = 0$.", Zp=T.zn(p), p=p)]
    return Subtask("vs_field", "LA.SPACE", ["field_requirement", "axiom_consequences", "zero_vector",
                                            "finite_field_vectors"], text,
                   tx(r"(i) $«Zn»$ kein Körper; (ii) $\lambda = «l»$, $v = «v»$; (iii) nein", Zn=T.zn(n), l=lam,
                      v=T.vec(v)), steps, {"n": n, "p": p}, {"lambda": lam, "v": v, "possible_in_p": False}, 4)


# --------------------------------------------------------------------------- family G: Logik / Mengen
PRED = {"sum_c": r"x + y \equiv «c»", "prod_one": r"x \cdot y \equiv 1", "prod_zero": r"x \cdot y \equiv 0",
        "self_zero": r"x \cdot x \equiv 0", "square": r"y \cdot y \equiv x"}
NEG = {"sum_c": r"x + y \not\equiv «c»", "prod_one": r"x \cdot y \not\equiv 1", "prod_zero": r"x \cdot y \not\equiv 0",
       "self_zero": r"x \cdot x \not\equiv 0", "square": r"y \cdot y \not\equiv x"}
TEMPLATES = [  # (quantifier prefix, predicate); restriction "nz" = x != 0
    ([("forall", "x", None), ("exists", "y", None)], "sum_c"),
    ([("exists", "y", None), ("forall", "x", None)], "prod_zero"),
    ([("forall", "x", "nz"), ("exists", "y", None)], "prod_one"),
    ([("exists", "x", "nz")], "self_zero"),
    ([("forall", "x", None), ("exists", "y", None)], "square"),
]


def _quant_tex(qs: list[tuple[str, str, str | None]], n: int) -> str:
    out = []
    for q, var, restr in qs:
        sym = r"\forall" if q == "forall" else r"\exists"
        dom = T.zn(n) if restr is None else T.zn(n) + r" \setminus \{\overline{0}\}"
        out.append(tx(r"«q» «v» \in «d»", q=sym, v=var, d=dom))
    return r"\ ".join(out) + ":"


def g_pred_logic(rng: random.Random) -> Subtask:
    n = rng.choice([4, 5, 6, 7, 8, 9])
    qs, pred = rng.choice(TEMPLATES)
    c = rng.randrange(n)
    neg_qs = [("exists" if q == "forall" else "forall", v, r) for q, v, r in qs]
    stmt = _quant_tex(qs, n) + r"\ " + tx(PRED[pred], c=c)
    neg = _quant_tex(neg_qs, n) + r"\ " + tx(NEG[pred], c=c)
    value = _eval_pred(qs, pred, n, c)
    text = tx(r"Gegeben sei die Aussage $A$: $«s» \pmod{«n»}$. (i) Ist $A$ wahr? Begründen Sie. (ii) Bilden Sie die "
              r"formale Negation von $A$ (ohne Negationszeichen vor einem Quantor).", s=stmt, n=n)
    steps = [tx(r"(i) $A$ ist «w» (vollständige Prüfung aller Elemente von $«Z»$).", w="wahr" if value else "falsch",
                Z=T.zn(n)),
             tx(r"(ii) $\neg A$: $«ng»$ (Quantoren tauschen, Aussage verneinen).", ng=neg)]
    return Subtask("pred_logic", "LOGIC.PRED", ["quantifiers", "negation"], text,
                   tx(r"$A$ «w»; $\neg A$: $«ng»$", w="wahr" if value else "falsch", ng=neg), steps,
                   {"n": n, "quantifiers": [list(q) for q in qs], "pred": pred, "c": c},
                   {"value": value, "negation": [list(q) for q in neg_qs]}, 4)


def _eval_pred(qs, pred: str, n: int, c: int) -> bool:
    """Generator-side evaluation (nested loops); the validator re-evaluates independently."""
    def holds(env: dict[str, int]) -> bool:
        x, y = env.get("x", 0), env.get("y", 0)
        return {"sum_c": (x + y) % n == c, "prod_one": (x * y) % n == 1, "prod_zero": (x * y) % n == 0,
                "self_zero": (x * x) % n == 0, "square": (y * y) % n == x % n}[pred]

    def rec(i: int, env: dict[str, int]) -> bool:
        if i == len(qs):
            return holds(env)
        q, var, restr = qs[i]
        dom = [v for v in range(n) if restr is None or v != 0]
        vals = (rec(i + 1, {**env, var: v}) for v in dom)
        return all(vals) if q == "forall" else any(vals)

    return rec(0, {})


def g_set_ops(rng: random.Random) -> Subtask:
    U = list(range(1, 11))
    A, B, C = (sorted(rng.sample(U, rng.randint(3, 6))) for _ in range(3))
    mask = lambda s: sum(1 << (x - 1) for x in s)  # noqa: E731
    unmask = lambda m: [x for x in U if m >> (x - 1) & 1]  # noqa: E731
    a, b, c, u = mask(A), mask(B), mask(C), mask(U)
    res = {"A_cap_B": unmask(a & b), "A_cup_C": unmask(a | c), "A_minus_B": unmask(a & ~b),
           "complement_B": unmask(u & ~b), "AuB_cap_C": unmask((a | b) & c)}
    card = {"AxB": len(A) * len(B), "P_AcapC": 2 ** len(unmask(a & c))}
    text = tx(r"Es seien $U = \{1, \dots, 10\}$, $A = «A»$, $B = «B»$, $C = «C»$. Bestimmen Sie $A \cap B$, $A \cup C$, "
              r"$A \setminus B$, $\overline{B} = U \setminus B$, $(A \cup B) \cap C$ sowie $|A \times B|$ und "
              r"$|\mathcal{P}(A \cap C)|$.", A=T.set_tex(A), B=T.set_tex(B), C=T.set_tex(C))
    steps = [tx(r"$A \cap B = «a»$, $A \cup C = «b»$, $A \setminus B = «c»$, $\overline{B} = «d»$, "
                r"$(A \cup B) \cap C = «e»$.", a=T.set_tex(res["A_cap_B"]), b=T.set_tex(res["A_cup_C"]),
                c=T.set_tex(res["A_minus_B"]), d=T.set_tex(res["complement_B"]), e=T.set_tex(res["AuB_cap_C"])),
             tx(r"$|A \times B| = |A| \cdot |B| = «x»$, $|\mathcal{P}(A \cap C)| = 2^{|A \cap C|} = «y»$.",
                x=card["AxB"], y=card["P_AcapC"])]
    return Subtask("set_ops", "SETS.OPS", ["set_operations", "cardinality"], text,
                   tx(r"$A \cap B = «a»$, …, $|A \times B| = «x»$, $|\mathcal{P}(A \cap C)| = «y»$",
                      a=T.set_tex(res["A_cap_B"]), x=card["AxB"], y=card["P_AcapC"]), steps,
                   {"U": U, "A": A, "B": B, "C": C}, {**res, **card}, 4)


GENERATORS: dict[str, Callable[[random.Random], Subtask]] = {
    "div_basic": g_div_basic, "gcd_bezout": g_gcd_bezout, "mod_inverse": g_mod_inverse,
    "lin_congruence": g_lin_congruence, "mod_power": g_mod_power, "zero_divisors": g_zero_divisors,
    "finite_function": g_finite_function, "composition_finite": g_composition_finite,
    "real_inverse": g_real_inverse, "image_codomain": g_image_codomain,
    "perm_cycles": g_perm_cycles, "perm_compose": g_perm_compose, "perm_sign": g_perm_sign,
    "group_table": g_group_table, "operation_on_z": g_operation_on_z, "units_group": g_units_group,
    "subgroup_check": g_subgroup_check,
    "poly_add_mul": g_poly_add_mul, "poly_div": g_poly_div, "poly_roots": g_poly_roots, "poly_lc_unit": g_poly_lc_unit,
    "vec_arith_zp": g_vec_arith_zp, "subspace_finite": g_subspace_finite, "subspace_r3": g_subspace_r3,
    "vs_field": g_vs_field,
    "pred_logic": g_pred_logic, "set_ops": g_set_ops,
}
FINE_OF = {"div_basic": "DIV.BASIC", "gcd_bezout": "DIV.GCD", "mod_inverse": "MOD.INV", "lin_congruence": "MOD.LINEQ",
           "mod_power": "MOD.POW", "zero_divisors": "MOD.ARITH", "finite_function": "FUNC.PROP",
           "composition_finite": "FUNC.COMP", "real_inverse": "FUNC.PROP", "image_codomain": "FUNC.DEF",
           "perm_cycles": "PERM.NOTATION", "perm_compose": "PERM.OPS", "perm_sign": "PERM.NOTATION",
           "group_table": "ALG.HIER", "operation_on_z": "ALG.HIER", "units_group": "ALG.RING",
           "subgroup_check": "ALG.HIER", "poly_add_mul": "POLY.ARITH", "poly_div": "POLY.DIV",
           "poly_roots": "POLY.ROOTS", "poly_lc_unit": "POLY.DIV", "vec_arith_zp": "LA.VEC",
           "subspace_finite": "LA.SPACE", "subspace_r3": "LA.SPACE", "vs_field": "LA.SPACE",
           "pred_logic": "LOGIC.PRED", "set_ops": "SETS.OPS"}
BASE_POINTS = {"div_basic": 4, "gcd_bezout": 7, "mod_inverse": 5, "lin_congruence": 8, "mod_power": 5,
               "zero_divisors": 5, "finite_function": 6, "composition_finite": 5, "real_inverse": 5,
               "image_codomain": 6, "perm_cycles": 5, "perm_compose": 6, "perm_sign": 5, "group_table": 7,
               "operation_on_z": 6, "units_group": 5, "subgroup_check": 4, "poly_add_mul": 5, "poly_div": 7,
               "poly_roots": 6, "poly_lc_unit": 4, "vec_arith_zp": 4, "subspace_finite": 6, "subspace_r3": 7,
               "vs_field": 4, "pred_logic": 4, "set_ops": 4}
KIND_DE = {"div_basic": "Division mit Rest, Teilermenge", "gcd_bezout": "ggT, erweiterter Euklid, Bézout",
           "mod_inverse": "Inverse modulo n, Nullteiler", "lin_congruence": "lineare Kongruenzen",
           "mod_power": "Potenzen modulo p (Fermat)", "zero_divisors": "Einheiten, Nullteiler, Körper",
           "finite_function": "Bild, Urbild, inj./surj.", "composition_finite": "Verkettung",
           "real_inverse": "Umkehrfunktion", "image_codomain": "Bild vs. Zielmenge",
           "perm_cycles": "Zykel, Ordnung, Signum", "perm_compose": "Verkettung, Inverse",
           "perm_sign": "Transpositionen, Signum", "group_table": "Verknüpfungstafel, Gruppenaxiome",
           "operation_on_z": "Verknüpfung auf den ganzen Zahlen", "units_group": "Einheitengruppe, Ordnungen",
           "subgroup_check": "Untergruppen", "poly_add_mul": "Polynom-Addition/-Multiplikation",
           "poly_div": "Polynomdivision", "poly_roots": "Nullstellen, Linearfaktoren",
           "poly_lc_unit": "Leitkoeffizient, Nullteiler", "vec_arith_zp": "Vektorrechnung über endlichem Körper",
           "subspace_finite": "Untervektorräume über endlichem Körper", "subspace_r3": "Untervektorräume des reellen Raums",
           "vs_field": "Körpervoraussetzung", "pred_logic": "Quantoren, Negation", "set_ops": "Mengenoperationen"}
FAMILY_KINDS = {
    "A": ["gcd_bezout", "div_basic", "mod_inverse", "lin_congruence", "mod_power", "zero_divisors"],
    "B": ["finite_function", "image_codomain", "real_inverse", "composition_finite"],
    "C": ["perm_cycles", "perm_compose", "perm_sign"],
    "D": ["group_table", "operation_on_z", "units_group", "subgroup_check"],
    "E": ["poly_div", "poly_add_mul", "poly_roots", "poly_lc_unit"],
    "F": ["vec_arith_zp", "subspace_finite", "subspace_r3", "vs_field"],
    "G": ["pred_logic", "set_ops"],
}
