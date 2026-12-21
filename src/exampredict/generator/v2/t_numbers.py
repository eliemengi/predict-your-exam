"""Family A (DIV, MOD) and number-theoretic proof templates, in course notation ([a], oplus, odot, ggT,
Euclid table). Generators compute with ``fmt``/built-ins; every checker re-derives the results on an
independent path (brute force over Z_m, math.gcd, pow, SymPy)."""
from __future__ import annotations

import math
import random

from exampredict.generator.model import tx
from exampredict.generator.v2 import fmt as F
from exampredict.generator.v2.core import Compound, TemplateSpec, mk, register

HINT = (r"\emph{Hinweis (darf ohne Beweis verwendet werden):} Eine Gleichung $[a] \odot x = [b]$ in $\mathbb{Z}_m$ "
        r"ist genau dann lösbar, wenn $\operatorname{ggT}(m, a) \mid b$; die Anzahl der Lösungen ist dann "
        r"$\operatorname{ggT}(m, a)$.")
RING_NOTE = (r"Notiert wird in Restklassen mit den Operatoren $\oplus, \ominus, \odot$; Endergebnisse sind mit "
             r"eindeutigen Repräsentanten $0, 1, \dots, «m1»$ anzugeben.")


def _euclid_ok(a: int, b: int, lo: int, hi: int) -> bool:
    return lo <= len(F.euclid_table_rows(a, b)) <= hi


def _bezout_last(a: int, b: int) -> tuple[int, int, int]:
    rows = F.euclid_table_rows(a, b)
    nz = [r for r in rows if r[3]]
    if not nz:                                    # b divides a
        return b, 0, 1
    _, _, _, r, al, be = nz[-1]
    return r, al, be


def _probe(a: int, x: int, c: int, m: int, op: str = r"\oplus") -> str:
    v = a * x + c
    return tx(r"([«a»] \odot [«x»]) «op» [«c»] = [«v»] = [«k» \cdot «m» + «r»] = [«r»]", a=a, x=x, c=c, op=op, v=v,
              k=v // m, m=m, r=v % m)


# --------------------------------------------------------------------------- P1: Bezout -> residue equations
def g_rc_bezout_equations(rng: random.Random, budget: int) -> Compound:
    full = budget >= 18
    while True:
        m = rng.randint(36, 99)
        a1 = rng.randint(11, m - 1)
        if math.gcd(a1, m) != 1 or not _euclid_ok(m, a1, 3, 5):
            continue
        g = rng.choice([2, 3, 4, 5, 6])
        if m % g:
            continue
        a2 = rng.randint(8, m - 1)
        if math.gcd(a2, m) != g or not _euclid_ok(m, a2, 2, 5):
            continue
        b1 = rng.randint(1, m - 1)
        b2 = g * rng.randint(1, m // g - 1)
        b3 = rng.choice([x for x in range(1, m) if x % g])
        break
    c1 = rng.randint(1, m - 1)
    d1 = (b1 + c1) % m
    v = rng.randint(2, m - 1)
    u = (a2 + v) % m
    c2 = rng.randint(1, m - 1)
    w2 = (-b2 - c2) % m
    if u == 0 or w2 == 0:
        return g_rc_bezout_equations(rng, budget)
    g1, al1, be1 = _bezout_last(m, a1)
    inv1 = be1 % m
    x0 = inv1 * b1 % m
    gg, al2, be2 = _bezout_last(m, a2)
    t = b2 // g
    y0 = be2 * t % m
    ys = sorted((y0 + k * (m // g)) % m for k in range(g))
    intro = (tx(r"Wir rechnen im Ring $«R»$. ", R=F.ring(m)) + tx(RING_NOTE, m1=m - 1) + r"\par " + HINT)
    parts = []
    marking_e = [["Divisionskette korrekt", 0.5], ["ggT", 0.15], ["Koeffizienten (Tabelle/Rückwärtsrechnung)", 0.35]]
    parts.append(mk(
        tx(r"Berechnen Sie mit dem erweiterten euklidischen Algorithmus $«G»$ sowie ganze Zahlen $\alpha, \beta$ mit "
           r"$\operatorname{ggT}(«m», «a») = \alpha \cdot «m» + \beta \cdot «a»$.", G=F.ggt(m, a1), m=m, a=a1),
        tx(r"$«G» = 1 = «al» \cdot «m» + «be» \cdot «a»$", G=F.ggt(m, a1), al=F.num(al1), m=m, be=F.num(be1), a=a1),
        [r"Erweiterter euklidischer Algorithmus (Tabellenschema der Übung; $r = \alpha \cdot " + str(m)
         + r" + \beta \cdot " + str(a1) + r"$ in jeder Zeile):\[" + F.euclid_table(m, a1) + r"\]",
         tx(r"Also $«G» = 1 = «al» \cdot «m» + «be» \cdot «a» \equiv «be» \cdot «a» \pmod{«m»}$, d.\,h. "
            r"$[«a»] \odot [«inv»] = [1]$ und $[«a»]^{-1} = [«inv»]$.", G=F.ggt(m, a1), al=F.num(al1), m=m,
            be=F.num(be1), a=a1, inv=inv1)],
        key="euclid1", weight=3, ttype="COMPUTE", fine="DIV.GCD", concepts=["extended_euclid", "bezout"], ver="exact",
        marking=marking_e))
    if full:
        parts.append(mk(
            tx(r"Berechnen Sie ebenso $«G»$ und ganze Zahlen $\alpha, \beta$ mit $\operatorname{ggT}(«m», «a») = "
               r"\alpha \cdot «m» + \beta \cdot «a»$.", G=F.ggt(m, a2), m=m, a=a2),
            tx(r"$«G» = «g» = «al» \cdot «m» + «be» \cdot «a»$", G=F.ggt(m, a2), g=g, al=F.num(al2), m=m,
               be=F.num(be2), a=a2),
            [r"\[" + F.euclid_table(m, a2) + r"\]",
             tx(r"Also $«G» = «g» = «al» \cdot «m» + «be» \cdot «a»$.", G=F.ggt(m, a2), g=g, al=F.num(al2), m=m,
                be=F.num(be2), a=a2)],
            key="euclid2", weight=3, ttype="COMPUTE", fine="DIV.GCD", concepts=["extended_euclid", "bezout"],
            ver="exact", marking=marking_e))
    eq1 = tx(r"([«a»] \odot x) \oplus [«c»] = [«d»]", a=a1, c=c1, d=d1)
    parts.append(mk(
        tx(r"Bestimmen Sie alle Lösungen $x \in «Z»$ der Gleichung $«eq»$. Verwenden Sie Ihr Ergebnis aus "
           r"@@ref:euclid1@@.", Z=F.Z(m), eq=eq1),
        tx(r"$x = [«x»]$ (eindeutig)", x=x0),
        [tx(r"$«eq» \;\Leftrightarrow\; [«a»] \odot x = [«d»] \ominus [«c»] = [«b»]$.", eq=eq1, a=a1, d=d1, c=c1, b=b1),
         tx(r"Wegen $\operatorname{ggT}(«m», «a») = 1$ genau eine Lösung; mit $[«a»]^{-1} = [«inv»]$ aus "
            r"@@ref:euclid1@@: $x = [«inv»] \odot [«b»] = [«p»] = [«x»]$.", m=m, a=a1, inv=inv1, b=b1, p=inv1 * b1, x=x0),
         r"Probe: $" + _probe(a1, x0, c1, m) + r"\;\checkmark$"],
        key="eq_unique", weight=6, ttype="SOLVE_EQUATION", fine="MOD.LINEQ",
        concepts=["linear_congruence", "modular_inverse"], ver="exhaustive", deps=["euclid1"],
        marking=[["Umformung auf $[a] \\odot x = [b]$", 0.3], ["Inverses aus der Bézout-Darstellung", 0.3],
                 ["Lösung mit eindeutigem Repräsentanten", 0.2], ["Probe", 0.2]]))
    if full:
        eq2 = tx(r"([«u»] \odot y) \oplus [«c»] = ([«v»] \odot y) \ominus [«w»]", u=u, c=c2, v=v, w=w2)
        parts.append(mk(
            tx(r"Bestimmen Sie alle Lösungen $y \in «Z»$ der Gleichung $«eq»$. Bringen Sie die Gleichung zunächst "
               r"auf die Form $[a] \odot y = [b]$ mit eindeutigen Repräsentanten $a, b$ und verwenden Sie "
               r"@@ref:euclid2@@.", Z=F.Z(m), eq=eq2),
            r"$y \in " + F.rc_set(ys) + r"$ (" + str(g) + r" Lösungen)",
            [tx(r"$«eq» \;\Leftrightarrow\; ([«u»] \ominus [«v»]) \odot y = [-«w»] \ominus [«c»] \;\Leftrightarrow\; "
                r"[«a»] \odot y = [«b»]$.", eq=eq2, u=u, v=v, w=w2, c=c2, a=a2, b=b2),
             tx(r"Nach @@ref:euclid2@@ ist $\operatorname{ggT}(«m», «a») = «g»$ und $«g» \mid «b»$: genau $«g»$ "
                r"Lösungen. Aus $«g» = «al» \cdot «m» + «be» \cdot «a»$ folgt durch Multiplikation mit $«t»$: "
                r"$[«a»] \odot [«be» \cdot «t»] = [«b»]$, also $y_0 = [«y0»]$.", m=m, a=a2, g=g, b=b2, al=F.num(al2),
                be=F.num(be2), t=t, y0=y0),
             tx(r"Wegen $[«a»] \odot [«k»] = [«ak»] = [0]$ sind alle Lösungen $y_0 \oplus [j \cdot «k»]$, "
                r"$j = 0, \dots, «g1»$: $y \in «S»$.", a=a2, k=m // g, ak=a2 * (m // g), g1=g - 1, S=F.rc_set(ys)),
             r"Probe für $y_0$: $" + tx(r"[«u»] \odot [«y»] \oplus [«c»] = [«l»]", u=u, y=y0, c=c2, l=(u * y0 + c2) % m)
             + r"$ und $" + tx(r"[«v»] \odot [«y»] \ominus [«w»] = [«r»]", v=v, y=y0, w=w2, r=(v * y0 - w2) % m)
             + r"$\;\checkmark"],
            key="eq_multi", weight=7, ttype="SOLVE_EQUATION", fine="MOD.LINEQ",
            concepts=["linear_congruence", "bezout", "zero_divisor"], ver="exhaustive", deps=["euclid2"],
            marking=[["Umformung (Distributivgesetz, $\\ominus$)", 0.25], ["Lösbarkeit und Anzahl (ggT-Kriterium)", 0.2],
                     ["eine Lösung über die Bézout-Darstellung", 0.3], ["alle Lösungen (Periode)", 0.25]]))
    if budget >= 26 or not full:
        dep = ["euclid2"] if full else []
        ref = r" Verwenden Sie @@ref:euclid2@@." if full else ""
        parts.append(mk(
            tx(r"Begründen Sie, dass die Gleichung $[«a»] \odot z = [«b»]$ in $«Z»$ keine Lösung besitzt.«ref»",
               a=a2, b=b3, Z=F.Z(m), ref=ref),
            tx(r"keine Lösung, da $«g» \nmid «b»$", g=g, b=b3),
            [tx(r"$\operatorname{ggT}(«m», «a») = «g»$ und $«g» \nmid «b»$; nach dem Lösbarkeitskriterium hat die "
                r"Gleichung keine Lösung (jedes $[«a»] \odot [z] = [«a» z]$ ist ein Vielfaches von $[«g»]$).",
                m=m, a=a2, g=g, b=b3)],
            key="eq_none", weight=2, ttype="EXPLAIN", fine="MOD.LINEQ", concepts=["linear_congruence"],
            ver="exhaustive", deps=dep, marking=[["ggT-Kriterium korrekt angewandt", 1.0]]))
    sol = {"gcd1": g1, "bezout1": [al1, be1], "rows1": [list(r) for r in F.euclid_table_rows(m, a1)], "inv1": inv1,
           "b1": b1, "x": [x0], "gcd2": gg, "bezout2": [al2, be2], "rows2": [list(r) for r in F.euclid_table_rows(m, a2)],
           "a2": a2, "b2": b2, "y": ys, "y0": y0, "z": []}
    prm = {"m": m, "a1": a1, "c1": c1, "d1": d1, "u": u, "v": v, "c2": c2, "w2": w2, "b3": b3, "full": full}
    proxies = {"modulus": m, "euclid_steps": [len(sol["rows1"]), len(sol["rows2"])], "solutions": [1, g, 0],
               "equations": 1 + full + 1}
    return Compound("rc_bezout_equations", "A", intro, prm, sol, parts, "P1",
                    ["extended_euclid", "gcd_euclid", "modular_inverse", "residue_equation"], ["DIV", "MOD"],
                    proxies, "advanced" if (m >= 60 or g >= 4) else "medium")


def _rows_ok(a: int, b: int, rows: list) -> bool:
    x, y, ok = a, b, True
    for M, q, mm, r, al, be in rows:
        ok &= (M, mm) == (x, y) and M == q * mm + r and 0 <= r < mm and al * a + be * b == r
        x, y = mm, r
    return ok and bool(rows) and rows[-1][3] == 0


def c_rc_bezout_equations(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    m, a1, c1, d1, u, v, c2, w2, b3 = (p[k] for k in ("m", "a1", "c1", "d1", "u", "v", "c2", "w2", "b3"))
    probs = []
    if s["gcd1"] != math.gcd(m, a1) or s["gcd1"] != 1:
        probs.append("gcd1 wrong")
    if s["bezout1"][0] * m + s["bezout1"][1] * a1 != s["gcd1"] or not _rows_ok(m, a1, s["rows1"]):
        probs.append("Bezout/Euclid rows 1 wrong")
    if [x for x in range(m) if (a1 * x) % m == 1] != [s["inv1"]] or s["inv1"] != s["bezout1"][1] % m:
        probs.append("inverse not the Bezout coefficient")
    if s["b1"] != (d1 - c1) % m:
        probs.append("transformation of equation 1 wrong")
    brute1 = [x for x in range(m) if (a1 * x + c1 - d1) % m == 0]
    if brute1 != s["x"] or s["x"] != [s["inv1"] * s["b1"] % m]:
        probs.append(f"solutions of equation 1 wrong (brute force {brute1})")
    a2 = (u - v) % m
    g2 = math.gcd(m, a2)
    if s["a2"] != a2 or s["b2"] != (-w2 - c2) % m:
        probs.append("transformation of equation 2 wrong")
    if s["gcd2"] != g2 or s["bezout2"][0] * m + s["bezout2"][1] * a2 != g2 or not _rows_ok(m, a2, s["rows2"]):
        probs.append("Bezout/Euclid rows 2 wrong")
    brute2 = [y for y in range(m) if (u * y + c2 - (v * y - w2)) % m == 0]
    if brute2 != s["y"] or len(brute2) != g2 or g2 < 2 or s["y0"] not in brute2:
        probs.append(f"solutions of equation 2 wrong (brute force {brute2})")
    if p["full"] and s["y0"] != s["bezout2"][1] * (s["b2"] // g2) % m:
        probs.append("y0 does not use the Bezout coefficient of part (b)")
    if [z for z in range(m) if (a2 * z - b3) % m == 0] != s["z"]:
        probs.append("equation 3 is solvable")
    return "exhaustive", [f"all x in Z_{m} for every equation", "math.gcd", "Bezout identities", "Euclid rows",
                          "later parts use the earlier Bezout results"], probs


# --------------------------------------------------------------------------- P7: units, zero divisors, unit group
def g_rc_units_field(rng: random.Random, budget: int) -> Compound:
    n = rng.choice([8, 9, 10, 12, 14])
    units = [x for x in range(1, n) if math.gcd(x, n) == 1]
    zd = [x for x in range(1, n) if math.gcd(x, n) > 1]
    inv = {x: pow(x, -1, n) for x in units}
    z1 = zd[0]
    z2 = n // math.gcd(z1, n)
    table = {(a, b): a * b % n for a in units for b in units}
    s1, s2 = next((a, b) for a in units for b in units if (a + b) % n not in units)
    intro = tx(r"Wir betrachten den Restklassenring $«R»$ und seine Einheitengruppe $\mathbb{Z}_{«n»}^{*}$ "
               r"(Restklassen mit eindeutigen Repräsentanten).", R=F.ring(n), n=n)
    parts = [
        mk(tx(r"Bestimmen Sie alle Einheiten und alle Nullteiler von $«Z»$ und geben Sie zu jeder Einheit ihr "
              r"Inverses an.", Z=F.Z(n)),
           r"Einheiten $" + F.rc_set(units) + r"$; Nullteiler $" + F.rc_set(zd) + r"$",
           [tx(r"$[x]$ ist genau dann Einheit, wenn $\operatorname{ggT}(x, «n») = 1$: $«U»$.", n=n, U=F.rc_set(units)),
            r"Inverse: $" + r",\ ".join(tx(r"[«a»]^{-1} = [«b»]", a=a, b=b) for a, b in inv.items()) + r"$.",
            tx(r"Nullteiler ($[x] \neq [0]$ mit $\operatorname{ggT}(x, «n») > 1$): $«N»$; z.\,B. $[«a»] \odot [«b»] = "
               r"[«p»] = [0]$.", n=n, N=F.rc_set(zd), a=z1, b=z2, p=z1 * z2)],
           key="units", weight=4, ttype="COMPUTE", fine="MOD.ARITH", concepts=["units", "zero_divisor"],
           ver="exhaustive", marking=[["Einheiten (ggT-Kriterium)", 0.4], ["Inverse", 0.3], ["Nullteiler", 0.3]]),
        mk(tx(r"Begründen Sie, warum $«R»$ kein Körper ist.", R=F.ring(n)),
           tx(r"kein Körper, z.\,B. $[«a»] \odot [«b»] = [0]$", a=z1, b=z2),
           [tx(r"In einem Körper gibt es keine Nullteiler. Hier ist $[«a»] \odot [«b»] = [0]$ mit $[«a»], [«b»] \neq "
               r"[0]$ (aus @@ref:units@@), also ist $[«a»]$ nicht invertierbar.", a=z1, b=z2)],
           key="no_field", weight=2, ttype="EXPLAIN", fine="ALG.RING", concepts=["field", "zero_divisor"],
           ver="exhaustive", deps=["units"], marking=[["Nullteiler/nicht invertierbares Element genannt", 1.0]]),
        mk(tx(r"Stellen Sie die Verknüpfungstafel von $(\mathbb{Z}_{«n»}^{*}, \odot)$ auf und entscheiden Sie mit "
              r"Begründung, ob $(\mathbb{Z}_{«n»}^{*}, \odot)$ eine Gruppe ist.", n=n),
           tx(r"abelsche Gruppe der Ordnung $«k»$, neutrales Element $[1]$", k=len(units)),
           [r"\[" + F.op_table([F.rc(x) for x in units], {(F.rc(a), F.rc(b)): F.rc(v) for (a, b), v in table.items()},
                               r"\odot") + r"\]",
            r"Abgeschlossen (alle Einträge in der Tafel sind Einheiten), assoziativ und kommutativ (geerbt von "
            r"$\odot$), neutrales Element $[1]$, jedes Element hat ein Inverses (jede Zeile enthält $[1]$): "
            r"abelsche Gruppe."],
           key="unit_group", weight=4, ttype="CLASSIFY", fine="ALG.RING", concepts=["units", "group_axioms"],
           ver="exhaustive", deps=["units"],
           marking=[["Tafel", 0.4], ["Abgeschlossenheit und neutrales Element", 0.3], ["Inverse, Schluss", 0.3]]),
    ]
    if budget >= 14:
        parts.append(mk(
            tx(r"Wäre $(\mathbb{Z}_{«n»}^{*}, \oplus, \odot)$ ein Körper? (mit Begründung)", n=n),
            "nein",
            [tx(r"Nein: $\mathbb{Z}_{«n»}^{*}$ ist unter $\oplus$ nicht abgeschlossen, z.\,B. $[«a»] \oplus [«b»] = "
                r"[«c»] \notin \mathbb{Z}_{«n»}^{*}$; außerdem fehlt das neutrale Element $[0]$ der Addition.",
                n=n, a=s1, b=s2, c=(s1 + s2) % n)],
            key="not_field_units", weight=2, ttype="EXPLAIN", fine="ALG.RING", concepts=["field"], ver="exhaustive",
            deps=["units"], marking=[["Gegenbeispiel zur Abgeschlossenheit oder fehlendes [0]", 1.0]]))
    sol = {"units": units, "zero_divisors": zd, "inverses": {str(k): v for k, v in inv.items()}, "zd_witness": [z1, z2],
           "table": [[a, b, v] for (a, b), v in table.items()], "group": True, "add_witness": [s1, s2]}
    return Compound("rc_units_field", "A", intro, {"n": n}, sol, parts, "P7", ["zero_divisor_check", "residue_table",
                    "modular_inverse"], ["MOD", "ALG"], {"modulus": n, "table_cells": len(units) ** 2}, "medium")


def c_rc_units_field(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    n = p["n"]
    units = [x for x in range(1, n) if any(x * y % n == 1 for y in range(n))]
    zd = [x for x in range(1, n) if any(x * y % n == 0 for y in range(1, n))]
    probs = []
    if units != s["units"] or zd != s["zero_divisors"]:
        probs.append("units/zero divisors wrong")
    if any(int(k) * v % n != 1 for k, v in s["inverses"].items()) or sorted(int(k) for k in s["inverses"]) != units:
        probs.append("inverses wrong")
    a, b = s["zd_witness"]
    if not (a % n and b % n and a * b % n == 0):
        probs.append("zero-divisor witness wrong")
    if sorted([x, y, x * y % n] for x in units for y in units) != sorted(s["table"]):
        probs.append("unit table wrong")
    closed = all(x * y % n in units for x in units for y in units)
    invs = all(any(x * y % n == 1 for y in units) for x in units)
    if (closed and invs and 1 in units) != s["group"]:
        probs.append("group decision wrong")
    x, y = s["add_witness"]
    if not (x in units and y in units and (x + y) % n not in units):
        probs.append("additive witness wrong")
    return "exhaustive", [f"all products in Z_{n}", "closure, identity, inverses of the unit group"], probs


# --------------------------------------------------------------------------- modular power (Fermat)
def g_mod_power(rng: random.Random, budget: int) -> Compound:
    p = rng.choice([7, 11, 13, 17, 19, 23])
    a = rng.choice([x for x in range(2, 4 * p) if x % p and x % p != 1])
    k = rng.randint(200, 3000)
    q, r = divmod(k, p - 1)
    res = pow(a, k, p)
    intro = tx(r"Es sei $p = «p»$ (eine Primzahl).", p=p)
    parts = [mk(
        tx(r"Ermitteln Sie $«a»^{«k»} \bmod «p»$. Unterscheiden Sie im Rechenweg zwischen Gleichheit $=$ und "
           r"Kongruenz $\equiv$.", a=a, k=k, p=p),
        tx(r"$«a»^{«k»} \bmod «p» = «res»$", a=a, k=k, p=p, res=res),
        [tx(r"$«p» \nmid «a»$, also nach dem kleinen Satz von Fermat $«a»^{«pm»} \equiv 1 \pmod{«p»}$.", p=p, a=a,
            pm=p - 1),
         tx(r"$«k» = «q» \cdot «pm» + «r»$, also $«a»^{«k»} = \left(«a»^{«pm»}\right)^{«q»} \cdot «a»^{«r»} \equiv "
            r"1^{«q»} \cdot «a»^{«r»} \equiv «ar»^{«r»} \equiv «res» \pmod{«p»}$.", k=k, q=q, pm=p - 1, r=r, a=a,
            ar=a % p, res=res, p=p),
         tx(r"Da $0 \le «res» < «p»$: $«a»^{«k»} \bmod «p» = «res»$ (Gleichheit nur für den Rest, sonst $\equiv$).",
            res=res, p=p, a=a, k=k)],
        key="power", weight=4, ttype="COMPUTE", fine="MOD.POW", concepts=["modular_power", "fermat"], ver="exact",
        marking=[["Fermat/Exponentenreduktion", 0.4], ["Rechnung", 0.4], ["korrekte Zeichen $=$/$\\equiv$", 0.2]])]
    if budget >= 8:
        parts.append(mk(
            tx(r"Warum darf der Exponent hier modulo $«pm»$ reduziert werden? Nennen Sie die verwendete Aussage und "
               r"prüfen Sie ihre Voraussetzungen.", pm=p - 1),
            r"kleiner Satz von Fermat ($p$ prim, $p \nmid a$)",
            [tx(r"Kleiner Satz von Fermat: Für eine Primzahl $p$ und $p \nmid a$ gilt $a^{p-1} \equiv 1 \pmod p$. "
                r"Voraussetzungen: $«p»$ ist prim, $«p» \nmid «a»$ (denn $«a» = «qq» \cdot «p» + «rr»$ mit $«rr» \neq 0$).",
                p=p, a=a, qq=a // p, rr=a % p)],
            key="why", weight=2, ttype="EXPLAIN", fine="MOD.POW", concepts=["fermat"], ver="template",
            deps=["power"], marking=[["Satz korrekt genannt", 0.5], ["Voraussetzungen geprüft", 0.5]]))
    sol = {"result": res, "q": q, "r": r, "template_checks": {"p_prime": True, "a_not_divisible": True}}
    return Compound("mod_power", "A", intro, {"a": a, "k": k, "p": p}, sol, parts, None,
                    ["modular_power_fermat", "exponent_reduction"], ["MOD"], {"exponent": k, "modulus": p}, "medium")


def c_mod_power(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    a, k, m = p["a"], p["k"], p["p"]
    prime = m > 1 and all(m % d for d in range(2, m))
    probs = []
    if pow(a, k, m) != s["result"]:
        probs.append("power wrong")
    if divmod(k, m - 1) != (s["q"], s["r"]) or pow(a % m, s["r"], m) != s["result"]:
        probs.append("exponent reduction wrong")
    if s["template_checks"] != {"p_prime": prime, "a_not_divisible": a % m != 0} or not prime or a % m == 0:
        probs.append("Fermat assumptions not satisfied")
    return "exact", ["built-in modular exponentiation", "trial-division primality", "reduction identity"], probs


# --------------------------------------------------------------------------- proof critique: cancellation
def g_proof_cancel_critique(rng: random.Random, budget: int) -> Compound:
    while True:
        n = rng.choice([6, 8, 9, 10, 12, 14, 15])
        c = rng.choice([x for x in range(2, n) if math.gcd(x, n) > 1])
        pairs = [(a, b) for a in range(n) for b in range(a + 1, n) if (c * a - c * b) % n == 0]
        if pairs:
            break
    a, b = rng.choice(pairs)
    cop = rng.choice([x for x in range(2, n) if math.gcd(x, n) == 1])
    intro = (tx(r"Behauptung: Für alle $a, b \in \mathbb{Z}$ gilt: $«c» \cdot a \equiv «c» \cdot b \pmod{«n»} "
                r"\;\Rightarrow\; a \equiv b \pmod{«n»}$.", c=c, n=n) + r"\par Beweisvorschlag:"
             + r"\begin{enumerate}[label=\roman*.,itemsep=0pt,topsep=2pt]"
             + tx(r"\item Aus $«c» a \equiv «c» b \pmod{«n»}$ folgt $«n» \mid «c» \cdot (a - b)$.", c=c, n=n)
             + tx(r"\item Also gilt $«n» \mid «c»$ oder $«n» \mid (a - b)$.", c=c, n=n)
             + tx(r"\item Da $«n» \nmid «c»$, folgt $«n» \mid (a - b)$.", c=c, n=n)
             + tx(r"\item Also $a \equiv b \pmod{«n»}$.", n=n) + r"\end{enumerate}")
    parts = [
        mk(r"Welcher Schritt des Beweisvorschlags ist fehlerhaft? Begründen Sie kurz.",
           r"Schritt ii",
           [tx(r"Schritt ii ist falsch: Aus $«n» \mid x \cdot y$ folgt im Allgemeinen nicht $«n» \mid x$ oder "
               r"$«n» \mid y$ (das gilt nur für Primzahlen). Hier: $«n» \mid «c» \cdot «d»$, aber $«n» \nmid «c»$ und "
               r"$«n» \nmid «d»$.", n=n, c=c, d=b - a),
            r"Schritte i, iii, iv sind einzeln korrekt (iii folgt aus ii, iv ist die Definition der Kongruenz)."],
           key="wrong_step", weight=3, ttype="PROOF_CRITIQUE", fine="MOD.ARITH", concepts=["congruence"],
           ver="template", marking=[["fehlerhaften Schritt benannt", 0.5], ["Begründung (Primzahleigenschaft)", 0.5]]),
        mk(tx(r"Widerlegen Sie die Behauptung durch ein Gegenbeispiel mit $a, b \in \{0, \dots, «n1»\}$.", n1=n - 1),
           tx(r"z.\,B. $a = «a»$, $b = «b»$", a=a, b=b),
           [tx(r"$«c» \cdot «a» = «x»$ und $«c» \cdot «b» = «y»$, $«y» - «x» = «d» = «k» \cdot «n»$: also "
               r"$«c» \cdot «a» \equiv «c» \cdot «b» \pmod{«n»}$, aber $«a» \not\equiv «b» \pmod{«n»}$.",
               c=c, a=a, b=b, x=c * a, y=c * b, d=c * (b - a), k=c * (b - a) // n, n=n)],
           key="counterexample", weight=2, ttype="COUNTEREXAMPLE", fine="MOD.ARITH", concepts=["congruence"],
           ver="exhaustive", marking=[["gültiges Gegenbeispiel mit Nachrechnung", 1.0]]),
    ]
    if budget >= 8:
        parts.append(mk(
            r"Unter welcher zusätzlichen Voraussetzung an den Faktor gilt die Aussage? Beweisen Sie sie für diesen "
            + tx(r"Fall, z.\,B. für den Faktor $«e»$ statt $«c»$.", e=cop, c=c),
            tx(r"falls $\operatorname{ggT}(c, «n») = 1$, z.\,B. $c = «e»$", n=n, e=cop),
            [tx(r"Ist $\operatorname{ggT}(c, «n») = 1$, so besitzt $[c]$ ein Inverses $[c]^{-1}$ in "
                r"$\mathbb{Z}_{«n»}$. Für $c = «e»$: $[«e»]^{-1} = [«i»]$.", n=n, e=cop, i=pow(cop, -1, n)),
             tx(r"Aus $«e» a \equiv «e» b \pmod{«n»}$ folgt durch Multiplikation mit $«i»$: $«i» \cdot «e» \cdot a "
                r"\equiv «i» \cdot «e» \cdot b$, und wegen $«i» \cdot «e» \equiv 1 \pmod{«n»}$: $a \equiv b \pmod{«n»}$.",
                e=cop, i=pow(cop, -1, n), n=n)],
            key="repair", weight=4, ttype="PROOF", fine="MOD.ARITH", concepts=["congruence", "modular_inverse"],
            ver="template", deps=["wrong_step"],
            marking=[["Voraussetzung ggT = 1", 0.3], ["Inverses als Beweisidee", 0.3], ["korrekte Folgerung", 0.4]]))
    sol = {"wrong_step": 2, "counterexample": [a, b], "coprime_factor": cop,
           "template_checks": {"step_i_identity": True, "step_ii_refuted": True, "repair_exhaustive": True}}
    return Compound("proof_cancel_critique", "A", intro, {"n": n, "c": c}, sol, parts, "P10",
                    ["proof_critique", "modular_inverse"], ["MOD", "PROOF"], {"proof_steps": 4}, "advanced")


def c_proof_cancel_critique(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    import sympy as sp

    n, c = p["n"], p["c"]
    probs = []
    a, b = s["counterexample"]
    if not (0 <= a < n and 0 <= b < n and (c * a - c * b) % n == 0 and (a - b) % n):
        probs.append("counterexample invalid")
    x, y = sp.symbols("a b", integer=True)
    step_i = sp.expand(c * x - c * y - c * (x - y)) == 0
    refuted = c % n != 0 and any((c * (u - v)) % n == 0 and (u - v) % n for u in range(n) for v in range(n))
    e = s["coprime_factor"]
    repair = math.gcd(e, n) == 1 and all((e * u - e * v) % n or (u - v) % n == 0 for u in range(n) for v in range(n))
    if s["wrong_step"] != 2 or not (step_i and refuted):
        probs.append("wrong step not identified correctly")
    if not repair or s["template_checks"] != {"step_i_identity": step_i, "step_ii_refuted": refuted,
                                              "repair_exhaustive": repair}:
        probs.append("repaired statement not verified")
    return "template", ["SymPy identity for step i", "exhaustive refutation of step ii in Z_n",
                        "repaired statement checked for all a, b in Z_n"], probs


# --------------------------------------------------------------------------- proof critique: binomial step
def g_proof_power_critique(rng: random.Random, budget: int) -> Compound:
    m = rng.choice([3, 4, 5, 6, 7, 8, 9, 11])
    e = rng.choice([2, 2, 3])
    wrong = r"k^{2} m^{2} + r^{2}" if e == 2 else r"k^{3} m^{3} + r^{3}"
    right = r"k^{2} m^{2} + 2 k m r + r^{2}" if e == 2 else r"k^{3} m^{3} + 3 k^{2} m^{2} r + 3 k m r^{2} + r^{3}"
    factor = r"m \cdot (k^{2} m + 2 k r)" if e == 2 else r"m \cdot (k^{3} m^{2} + 3 k^{2} m r + 3 k r^{2})"
    intro = (tx(r"Behauptung: Für alle $n, r \in \mathbb{Z}$ gilt: $n \equiv r \pmod{«m»} \;\Rightarrow\; n^{«e»} \equiv "
                r"r^{«e»} \pmod{«m»}$.", m=m, e=e) + r"\par Beweisvorschlag (mit $m = " + str(m) + "$):"
             + r"\begin{enumerate}[label=\roman*.,itemsep=0pt,topsep=2pt]"
             + r"\item Wegen $n \equiv r \pmod{m}$ gibt es $k \in \mathbb{Z}$ mit $n = k m + r$."
             + tx(r"\item Also ist $n^{«e»} = «w»$.", e=e, w=wrong)
             + tx(r"\item Also ist $n^{«e»} - r^{«e»} = «d»$ ein Vielfaches von $m$.", e=e,
                  d=r"k^{2} m^{2}" if e == 2 else r"k^{3} m^{3}")
             + tx(r"\item Also $n^{«e»} \equiv r^{«e»} \pmod{m}$.", e=e) + r"\end{enumerate}")
    parts = [
        mk(r"Welcher Schritt ist fehlerhaft? Begründen Sie kurz.", r"Schritt ii",
           [tx(r"Schritt ii ist falsch: $(k m + r)^{«e»} = «r»$; der Beweisvorschlag lässt die gemischten Terme weg. "
               r"Gegenprobe: $k = 1$, $r = 1$ ergibt $(m + 1)^{«e»} = «v1» \neq «v2»$.", e=e, r=right,
               v1=(m + 1) ** e, v2=m ** e + 1),
            r"Schritt iii folgt (rein formal) aus ii; i und iv sind korrekt."],
           key="wrong_step", weight=3, ttype="PROOF_CRITIQUE", fine="MOD.ARITH", concepts=["congruence"],
           ver="template", marking=[["Schritt ii benannt", 0.5], ["korrekte Ausmultiplikation als Begründung", 0.5]]),
        mk(r"Geben Sie einen korrekten Beweis der Behauptung an.", r"siehe Lösung",
           [tx(r"Aus $n = k m + r$ folgt $n^{«e»} = «r»$.", e=e, r=right),
            tx(r"Also $n^{«e»} - r^{«e»} = «f»$, ein Vielfaches von $m$; d.\,h. $n^{«e»} \equiv r^{«e»} \pmod{m}$. "
               r"$\square$", e=e, f=factor)],
           key="proof", weight=5, ttype="PROOF", fine="MOD.ARITH", concepts=["congruence"], ver="template",
           deps=["wrong_step"], marking=[["Ansatz $n = km + r$", 0.3], ["korrekte Ausmultiplikation", 0.4],
                                         ["Schluss auf die Kongruenz", 0.3]]),
    ]
    sol = {"wrong_step": 2, "exponent": e, "template_checks": {"step_ii_false": True, "correct_identity": True,
                                                               "claim_exhaustive": True}}
    return Compound("proof_power_critique", "A", intro, {"m": m, "e": e}, sol, parts, "P10", ["proof_critique",
                    "congruence_definition"], ["MOD", "PROOF"], {"proof_steps": 4}, "medium")


def c_proof_power_critique(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    import sympy as sp

    m, e = p["m"], p["e"]
    k, r = sp.symbols("k r", integer=True)
    n = k * m + r
    wrong = (k * m) ** e + r ** e
    step_ii_false = sp.expand(n ** e - wrong) != 0
    diff = sp.expand(n ** e - r ** e)
    correct = all(sp.Poly(diff, k, r).coeffs()[i] % m == 0 for i in range(len(sp.Poly(diff, k, r).coeffs())))
    claim = all(pow(x, e, m) == pow(x % m, e, m) for x in range(-3 * m, 3 * m))
    probs = []
    if s["wrong_step"] != 2 or s["exponent"] != e or e not in (2, 3):
        probs.append("critique answer inconsistent")
    if s["template_checks"] != {"step_ii_false": step_ii_false, "correct_identity": correct, "claim_exhaustive": claim} \
            or not (step_ii_false and correct and claim):
        probs.append("proof template checks fail")
    return "template", ["SymPy: step ii is not an identity", "SymPy: n^e - r^e has only multiples of m as coefficients",
                        "claim checked on a range of integers"], probs


# --------------------------------------------------------------------------- proof: contraposition (p | n^2 => p | n)
def g_proof_contrapositive(rng: random.Random, budget: int) -> Compound:
    p = rng.choice([2, 3, 5])
    c = rng.choice([4, 9, 8, 12])                    # composite counterexample modulus
    w = next(x for x in range(1, c) if (x * x) % c == 0)
    squares = {r: (r * r) % p for r in range(1, p)}
    intro = tx(r"Für eine ganze Zahl $n$ betrachten wir die Aussage $A(n)$: $«p» \mid n^{2} \Rightarrow «p» \mid n$.", p=p)
    parts = [
        mk(r"Formulieren Sie die Kontraposition der Implikation $A(n)$.", tx(r"$«p» \nmid n \Rightarrow «p» \nmid n^{2}$", p=p),
           [tx(r"Kontraposition von $X \Rightarrow Y$ ist $\neg Y \Rightarrow \neg X$: $«p» \nmid n \Rightarrow «p» "
               r"\nmid n^{2}$.", p=p)],
           key="contra", weight=1.5, ttype="FORMALIZE", fine="PROOF.METHOD", concepts=["contraposition"],
           ver="template", marking=[["korrekte Kontraposition", 1.0]]),
        mk(tx(r"Beweisen Sie $A(n)$ für alle $n \in \mathbb{Z}$ durch Kontraposition (Fallunterscheidung nach dem Rest "
              r"von $n$ bei Division durch $«p»$).", p=p),
           r"Beweis siehe Lösung",
           [tx(r"Sei $«p» \nmid n$, also $n = «p» k + r$ mit $r \in \{«rs»\}$.", p=p,
               rs=", ".join(str(x) for x in range(1, p))),
            r"Dann ist $n^{2} = " + str(p) + r" \cdot (" + str(p) + r" k^{2} + 2 k r) + r^{2}$, also $n^{2} \equiv r^{2} "
            r"\pmod{" + str(p) + "}$ mit " + ", ".join(tx(r"$«r»^{2} = «s» \equiv «t»$", r=r, s=r * r, t=t)
                                                     for r, t in squares.items()) + ".",
            tx(r"In keinem Fall ist $n^{2} \equiv 0 \pmod{«p»}$, also $«p» \nmid n^{2}$. Damit gilt die "
               r"Kontraposition und folglich $A(n)$. $\square$", p=p)],
           key="proof", weight=4, ttype="PROOF", fine="PROOF.METHOD", concepts=["contraposition", "case_distinction"],
           ver="template", deps=["contra"],
           marking=[["Fallunterscheidung nach Resten", 0.4], ["Quadrate der Reste korrekt", 0.3], ["Schluss", 0.3]]),
    ]
    if budget >= 8:
        parts.append(mk(
            tx(r"Gilt die Aussage auch, wenn man $«p»$ durch $«c»$ ersetzt? Begründen Sie mit einem Gegenbeispiel "
               r"oder Beweis.", p=p, c=c),
            tx(r"nein, z.\,B. $n = «w»$", w=w),
            [tx(r"Nein: $n = «w»$ liefert $n^{2} = «s»$, und $«c» \mid «s»$, aber $«c» \nmid «w»$.", w=w, s=w * w, c=c)],
            key="counter", weight=2, ttype="COUNTEREXAMPLE", fine="PROOF.METHOD", concepts=["counterexample"],
            ver="exhaustive", deps=["proof"], marking=[["Gegenbeispiel mit Nachrechnung", 1.0]]))
    sol = {"squares": {str(k): v for k, v in squares.items()}, "counter_modulus": c, "witness": w,
           "template_checks": {"residues_exhaustive": True, "identity": True}}
    return Compound("proof_contrapositive", "A", intro, {"p": p, "c": c}, sol, parts, None,
                    ["contraposition_proof", "divisibility_rule_proof"], ["DIV", "PROOF"], {"cases": p - 1}, "medium")


def c_proof_contrapositive(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    import sympy as sp

    q, c = p["p"], p["c"]
    k, r = sp.symbols("k r", integer=True)
    identity = sp.expand((q * k + r) ** 2 - (q * (q * k ** 2 + 2 * k * r) + r ** 2)) == 0
    residues = all((x * x) % q != 0 for x in range(1, q)) and {str(x): (x * x) % q for x in range(1, q)} == s["squares"]
    claim = all(n % q == 0 for n in range(-200, 201) if (n * n) % q == 0)
    w = s["witness"]
    probs = []
    if not (identity and residues and claim) or s["template_checks"] != {"residues_exhaustive": residues,
                                                                         "identity": identity}:
        probs.append("contraposition template checks fail")
    if s["counter_modulus"] != c or not ((w * w) % c == 0 and w % c):
        probs.append("counterexample wrong")
    return "template", ["SymPy expansion identity", "all non-zero residues squared", "claim on -200..200",
                        "exhaustive counterexample"], probs


# --------------------------------------------------------------------------- registry
register(TemplateSpec("rc_bezout_equations", "A", ["DIV", "MOD"], ["MOD.LINEQ", "DIV.GCD", "MOD.INV"], "P1",
                      ["extended_euclid", "gcd_euclid", "modular_inverse", "residue_equation"], g_rc_bezout_equations,
                      c_rc_bezout_equations, (12, 34), "ggT, Bézout und Gleichungen in Restklassen"))
register(TemplateSpec("rc_units_field", "A", ["MOD", "ALG"], ["MOD.ARITH", "ALG.RING"], "P7",
                      ["zero_divisor_check", "residue_table", "modular_inverse"], g_rc_units_field, c_rc_units_field,
                      (8, 18), "Einheiten, Nullteiler, Einheitengruppe"))
register(TemplateSpec("mod_power", "A", ["MOD"], ["MOD.POW"], None, ["modular_power_fermat", "exponent_reduction"],
                      g_mod_power, c_mod_power, (4, 9), "Potenzen modulo p"))
register(TemplateSpec("proof_cancel_critique", "A", ["MOD", "PROOF"], ["MOD.ARITH"], "P10",
                      ["proof_critique", "modular_inverse"], g_proof_cancel_critique, c_proof_cancel_critique, (6, 11),
                      "Beweiskritik: Kürzen in Kongruenzen", proof_oriented=True))
register(TemplateSpec("proof_power_critique", "A", ["MOD", "PROOF"], ["MOD.ARITH"], "P10",
                      ["proof_critique", "congruence_definition"], g_proof_power_critique, c_proof_power_critique,
                      (6, 11), "Beweiskritik: Potenzen von Kongruenzen", proof_oriented=True))
register(TemplateSpec("proof_contrapositive", "A", ["DIV", "PROOF"], ["PROOF.METHOD"], None,
                      ["contraposition_proof", "divisibility_rule_proof"], g_proof_contrapositive,
                      c_proof_contrapositive, (5, 10), "Beweis durch Kontraposition", proof_oriented=True))
