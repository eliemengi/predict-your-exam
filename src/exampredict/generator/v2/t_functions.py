"""Family BC (FUNC, PERM): modular function -> permutation (P2), permutation chain (P3), function
modification (P12). Course conventions: canonical cycles INCLUDING fixed points, composition from right to
left ((s o t)(x) = s(t(x))), transpositions tau_{i,j}. Checkers recompute everything by brute force."""
from __future__ import annotations

import math
import random
from itertools import permutations

from exampredict.generator.model import tx
from exampredict.generator.v2 import fmt as F
from exampredict.generator.v2.core import Compound, TemplateSpec, mk, register, trim


def _cycles_bf(m: dict) -> list[list]:
    """Independent cycle computation (checker side): smallest unseen element, follow the map."""
    out, seen = [], set()
    for x in sorted(m):
        if x in seen:
            continue
        c = [x]
        seen.add(x)
        y = m[x]
        while y != x:
            c.append(y)
            seen.add(y)
            y = m[y]
        out.append(c)
    return out


def _order_bf(m: dict) -> int:
    cur, k = dict(m), 1
    while any(cur[x] != x for x in cur):
        cur = {x: m[cur[x]] for x in cur}
        k += 1
    return k


def _ctex(arr: list[int], start: int) -> str:
    return F.cycles_tex(F.canonical_cycles(arr, start))


# --------------------------------------------------------------------------- P2
def g_mod_function_permutation(rng: random.Random, budget: int) -> Compound:
    while True:
        n = rng.choice([7, 8, 9])
        a = rng.choice([x for x in range(2, n - 1) if math.gcd(x, n) == 1])
        b, c = rng.randint(1, n - 1), rng.randint(0, n - 1)
        f = [(a * (x - b) + c) % n for x in range(n)]
        cyc = F.canonical_cycles(f, 0)
        lens = [len(z) for z in cyc]
        if len(cyc) >= 2 and max(lens) >= 3 and lens.count(1) <= 2:
            break
    M = list(range(n))
    quad = n == 7 or rng.random() < 0.4
    if quad:
        e, h = 0, rng.randint(0, n - 1)
        g = [(x * x + h) % n for x in M]
        gdef = rf"(x^{{2}} + {h}) \bmod {n}" if h else rf"x^{{2}} \bmod {n}"
    else:
        d = rng.choice([x for x in range(2, n) if math.gcd(x, n) > 1])
        e, h = rng.randint(0, n - 1), rng.randint(0, n - 1)
        g = [(d * (x - e) + h) % n for x in M]
        gdef = F.lin_mod(d, e, h, n)
    img = sorted(set(g))
    y1 = next(y for y in img if g.count(y) >= 2)
    z = next(y for y in M if y not in img)
    pre = [x for x in M if g[x] == y1]
    ai = pow(a, -1, n)
    finv = [(ai * (y - c) + b) % n for y in M]
    order = math.lcm(*lens)
    fdef = F.lin_mod(a, b, c, n)
    Mset = rf"\{{0, 1, \dots, {n - 1}\}}"
    intro = tx(r"Es sei $M := «M»$. Wir betrachten die Funktionen $f\colon M \to M$ und $g\colon M \to M$ mit"
               r"\[ f(x) := «fd», \qquad g(x) := «gd». \]", M=Mset, fd=fdef, gd=gdef)
    ex = 2 if n > 2 else 0
    parts = [
        mk(r"Stellen Sie die Wertetabellen von $f$ und $g$ auf.",
           r"\[" + F.value_rows(M, [("f(x)", f), ("g(x)", g)]) + r"\]",
           [tx(r"Zum Beispiel $f(«x») = «fd2» = «v»$ und $g(«x») = «gv»$.", x=ex,
               fd2=F.lin_mod(a, b, c, n, str(ex)), v=f[ex], gv=g[ex]),
            r"\[" + F.value_rows(M, [("f(x)", f), ("g(x)", g)]) + r"\]"],
           key="table", weight=3, ttype="TABLE", fine="FUNC.DEF", concepts=["function", "value_table"],
           ver="exhaustive", marking=[["Werte von $f$", 0.5], ["Werte von $g$", 0.5]]),
        mk(r"Zeichnen Sie den Graphen von $f$ (für jedes $x \in M$ ein Pfeil von $x$ nach $f(x)$).",
           r"Pfeile $" + F.arrows(M, f) + "$",
           [r"Aus der Wertetabelle (vgl. @@ref:table@@) ergeben sich die " + str(n) + r" Pfeile $" + F.arrows(M, f)
            + r"$; sie bilden die geschlossenen Ketten $" + r";\quad ".join(F.cycle_chain(cy) for cy in cyc)
            + r"$ (Fixpunkte als Schleifen)."],
           key="graph", weight=2, ttype="GRAPH_SKETCH", fine="FUNC.DEF", concepts=["graph_of_function"],
           ver="exhaustive", deps=["table"], opt=2, marking=[["alle Punkte korrekt", 1.0]]),
        mk(r"Untersuchen Sie $f$ und $g$ jeweils auf Injektivität, Surjektivität und Bijektivität. Begründen Sie "
           r"Ihre Antworten.",
           r"$f$ ist bijektiv; $g$ ist weder injektiv noch surjektiv.",
           [r"$f$: In der Wertetabelle aus @@ref:table@@ kommt jedes Element von $M$ genau einmal als Funktionswert "
            r"vor. Also ist $f$ injektiv und surjektiv, d.\,h. bijektiv.",
            tx(r"$g$: $g(«x1») = g(«x2») = «y»$ mit $«x1» \neq «x2»$, also ist $g$ nicht injektiv. $«z»$ kommt nicht als "
               r"Funktionswert vor ($«z» \notin g(M)$), also ist $g$ nicht surjektiv und damit nicht bijektiv.",
               x1=pre[0], x2=pre[1], y=y1, z=z)],
           key="classify", weight=3, ttype="CLASSIFY", fine="FUNC.PROP", concepts=["injective", "surjective"],
           ver="exhaustive", deps=["table"],
           marking=[["$f$ bijektiv mit Begründung", 0.4], ["$g$ nicht injektiv (Gegenbeispiel)", 0.3],
                    ["$g$ nicht surjektiv (fehlender Wert)", 0.3]]),
        mk(tx(r"Bestimmen Sie das Bild $g(M)$ sowie die Urbildmengen $g^{-1}(\{«y»\})$ und $g^{-1}(\{«z»\})$.",
              y=y1, z=z),
           r"$g(M) = " + F.set_of(img) + r"$, $g^{-1}(\{" + str(y1) + r"\}) = " + F.set_of(pre) + r"$, $g^{-1}(\{"
           + str(z) + r"\}) = \emptyset$",
           [r"Bild (Menge aller Funktionswerte): $g(M) = " + F.set_of(img) + r"$; die Zielmenge $M$ ist größer.",
            r"Urbilder (alle $x \in M$ mit $g(x)$ in der Menge): $g^{-1}(\{" + str(y1) + r"\}) = " + F.set_of(pre)
            + r"$ und $g^{-1}(\{" + str(z) + r"\}) = \emptyset$, da $" + str(z) + r" \notin g(M)$."],
           key="image", weight=2, ttype="COMPUTE", fine="FUNC.DEF", concepts=["image", "preimage"], ver="exhaustive",
           deps=["table"], opt=3, marking=[["Bild", 0.4], ["Urbildmengen", 0.6]]),
        mk(r"Nach @@ref:classify@@ ist $f$ eine Permutation von $M$. Geben Sie $f$ in kanonischer Zykelschreibweise "
           r"(einschließlich Fixpunkten) an.",
           "$f = " + F.cycles_tex(cyc) + "$",
           [r"Jeder Zykel beginnt mit dem kleinsten noch nicht verwendeten Element: $"
            + r";\quad ".join(F.cycle_chain(cy) for cy in cyc) + "$.",
            "Also $f = " + F.cycles_tex(cyc) + "$."],
           key="cycles", weight=3, ttype="CONSTRUCT", fine="PERM.NOTATION", concepts=["permutation", "cycle_notation"],
           ver="exhaustive", deps=["classify"], marking=[["Zykel korrekt", 0.7], ["kanonische Form mit Fixpunkten", 0.3]]),
        mk(tx(r"Bestimmen Sie die Umkehrfunktion $f^{-1}$ in kanonischer Zykelschreibweise sowie ein $a' \in M$ mit "
              r"$f^{-1}(y) = «fi»$ für alle $y \in M$.", fi=F.lin_mod("a'", c, b, n, "y")),
           "$f^{-1} = " + _ctex(finv, 0) + tx(r"$, $a' = «ai»$", ai=ai),
           [r"Zykel rückwärts lesen: $f^{-1} = " + _ctex(finv, 0) + "$.",
            tx(r"Aus $y = «fd»$ folgt $«a» \cdot (x - «b») \equiv «yc» \pmod{«n»}$. Mit $[«a»] \odot [«ai»] = [1]$ "
               r"(denn $«a» \cdot «ai» = «p» = «q» \cdot «n» + 1$) folgt $x \equiv «ai» \cdot «yc2» + «b» \pmod{«n»}$, "
               r"also $a' = «ai»$.", fd=F.lin_mod(a, b, c, n), a=a, b=b, n=n, ai=ai, p=a * ai, q=a * ai // n,
               yc=f"y - {c}" if c else "y", yc2=f"(y - {c})" if c else "y"),
            tx(r"Probe: $f^{-1}(f(0)) = f^{-1}(«f0») = «r» \;\checkmark$", f0=f[0], r=finv[f[0]])],
           key="inverse", weight=3, ttype="COMPUTE", fine="FUNC.PROP", concepts=["inverse_function", "modular_inverse"],
           ver="exhaustive", deps=["cycles"], opt=1,
           marking=[["$f^{-1}$ als Zykel", 0.5], ["$a'$ als Inverses von $a$ modulo $n$", 0.5]]),
        mk(r"Bestimmen Sie die kleinste natürliche Zahl $k \ge 1$ mit $f^{k} = \operatorname{id}_M$.",
           f"$k = {order}$",
           [tx(r"$k$ ist das kleinste gemeinsame Vielfache der Zykellängen aus @@ref:cycles@@: $k = "
               r"\operatorname{kgV}(«ls») = «k»$.", ls=", ".join(str(x) for x in lens), k=order)],
           key="order", weight=2, ttype="COMPUTE", fine="PERM.OPS", concepts=["permutation_order"], ver="exhaustive",
           deps=["cycles"], opt=4, marking=[["kgV der Zykellängen", 1.0]]),
    ]
    parts = trim(parts, budget)
    sol = {"f": f, "g": g, "image_g": img, "y1": y1, "pre_y1": pre, "z": z, "cycles_f": cyc, "finv": finv, "a_inv": ai,
           "order": order, "f_bijective": True, "g_injective": False, "g_surjective": False}
    prm = {"n": n, "a": a, "b": b, "c": c, "g_kind": "quad" if quad else "lin", "d": None if quad else d, "e": e, "h": h}
    return Compound("mod_function_permutation", "BC", intro, prm, sol, parts, "P2",
                    ["function_table_graph", "injective_surjective_check", "inverse_function", "cycle_decomposition"],
                    ["FUNC", "PERM"], {"domain_size": n, "cycles": len(cyc)}, "medium")


def c_mod_function_permutation(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    n, a, b, c = p["n"], p["a"], p["b"], p["c"]
    M = range(n)
    f = {x: (a * (x - b) + c) % n for x in M}
    if p["g_kind"] == "quad":
        g = {x: (x ** 2 + p["h"]) % n for x in M}
    else:
        g = {x: (p["d"] * (x - p["e"]) + p["h"]) % n for x in M}
    probs = []
    if [f[x] for x in M] != s["f"] or [g[x] for x in M] != s["g"]:
        probs.append("value tables wrong")
    if (len(set(f.values())) == n) != s["f_bijective"] or (len(set(g.values())) == n) != s["g_injective"] \
            or (set(g.values()) == set(M)) != s["g_surjective"] or not s["f_bijective"] or s["g_injective"]:
        probs.append("classification wrong")
    if sorted(set(g.values())) != s["image_g"] or [x for x in M if g[x] == s["y1"]] != s["pre_y1"] \
            or len(s["pre_y1"]) < 2 or s["z"] in g.values() or s["z"] not in M:
        probs.append("image/preimage wrong")
    if _cycles_bf(f) != s["cycles_f"]:
        probs.append("cycles wrong")
    inv = {f[x]: x for x in M}
    if [inv[y] for y in M] != s["finv"] or any((s["a_inv"] * (y - c) + b) % n != inv[y] for y in M):
        probs.append("inverse wrong")
    if _order_bf(f) != s["order"]:
        probs.append("order wrong")
    return "exhaustive", [f"all {n} arguments", "injectivity/surjectivity by counting", "cycles by following the map",
                          "inverse checked for every y", "order by iterated composition"], probs


# --------------------------------------------------------------------------- P3
def _comp(p: list[int], q: list[int]) -> list[int]:
    """(p o q)(x) = p(q(x)) for permutations of 1..n given as image lists."""
    return [p[q[x] - 1] for x in range(len(p))]


def g_permutation_chain(rng: random.Random, budget: int) -> Compound:
    n = rng.choice([7, 8])
    while True:
        s = list(range(1, n + 1))
        rng.shuffle(s)
        cyc = F.canonical_cycles(s, 1)
        lens = [len(z) for z in cyc]
        if 3 <= len(cyc) <= n - 3 and max(lens) >= 3 and 1 <= lens.count(1) <= 2 and math.lcm(*lens) >= 4:
            break
    while True:
        i, j = sorted(rng.sample(range(1, n + 1), 2))
        tau = list(range(1, n + 1))
        tau[i - 1], tau[j - 1] = j, i
        st, ts = _comp(s, tau), _comp(tau, s)
        if st != ts:
            break
    inv = [0] * n
    for x in range(1, n + 1):
        inv[s[x - 1] - 1] = x
    order = math.lcm(*lens)
    N = rng.choice([k for k in range(40, 200) if k % order not in (0, 1)])
    pw = list(range(1, n + 1))
    for _ in range(N % order):
        pw = _comp(s, pw)
    transp = [(cy[0], cy[t]) for cy in cyc if len(cy) > 1 for t in range(len(cy) - 1, 0, -1)]
    sign = (-1) ** (n - len(cyc))
    dom = list(range(1, n + 1))
    T = rf"\tau_{{{i},{j}}}"
    intro = tx(r"Gegeben ist die Permutation $\sigma \in S_{«n»}$ und die Transposition $«T»$ mit"
               r"\[ \sigma = «two» . \]", n=n, T=T, two=F.two_line(dom, s))
    tr_tex = r" \circ ".join(rf"\tau_{{{x},{y}}}" for x, y in transp)
    parts = [
        mk(r"Geben Sie $\sigma$ in kanonischer Zykelschreibweise (einschließlich Fixpunkten) an.",
           r"$\sigma = " + F.cycles_tex(cyc) + "$",
           [r"$" + r";\quad ".join(F.cycle_chain(cy) for cy in cyc) + r"$, also $\sigma = " + F.cycles_tex(cyc) + "$."],
           key="cycles", weight=2, ttype="CONSTRUCT", fine="PERM.NOTATION", concepts=["cycle_notation"],
           ver="exhaustive", marking=[["Zykel", 0.7], ["kanonische Form mit Fixpunkten", 0.3]]),
        mk(r"Zeichnen Sie den Graphen von $\sigma$ (ein Pfeil von $x$ nach $\sigma(x)$ für jedes $x$).",
           r"Pfeile $" + F.arrows(dom, s) + "$",
           [r"Die Zykel aus @@ref:cycles@@ bilden geschlossene Pfeilketten: $" + r";\quad ".join(
               F.cycle_chain(cy) for cy in cyc) + r"$ (Fixpunkte als Schleifen)."],
           key="graph", weight=2, ttype="GRAPH_SKETCH", fine="PERM.NOTATION", concepts=["permutation_graph"],
           ver="exhaustive", deps=["cycles"], opt=3, marking=[["alle Pfeile korrekt", 1.0]]),
        mk(r"Bestimmen Sie $\sigma^{-1}$ in Zweizeilenschreibweise und in kanonischer Zykelschreibweise.",
           r"$\sigma^{-1} = " + F.two_line(dom, inv) + " = " + _ctex(inv, 1) + "$",
           [r"Zykel aus @@ref:cycles@@ rückwärts durchlaufen: $\sigma^{-1} = " + _ctex(inv, 1) + r"$, d.\,h. $\sigma^{-1}"
            r" = " + F.two_line(dom, inv) + "$.",
            tx(r"Probe: $\sigma(\sigma^{-1}(«x»)) = \sigma(«y») = «x» \;\checkmark$", x=dom[0], y=inv[0])],
           key="inverse", weight=3, ttype="COMPUTE", fine="PERM.OPS", concepts=["permutation_inverse"], ver="exhaustive",
           deps=["cycles"], marking=[["Zweizeilenschreibweise", 0.5], ["Zykelschreibweise", 0.5]]),
        mk(tx(r"Berechnen Sie $\sigma \circ «T»$ und $«T» \circ \sigma$ in kanonischer Zykelschreibweise. Was folgt "
              r"daraus für die Kommutativität von $(S_{«n»}, \circ)$?", T=T, n=n),
           r"$\sigma \circ " + T + " = " + _ctex(st, 1) + r"$, $" + T + r" \circ \sigma = " + _ctex(ts, 1)
           + r"$; nicht kommutativ",
           [tx(r"$(\sigma \circ «T»)(x) = \sigma(«T»(x))$: zuerst $«T»$, dann $\sigma$. Z.\,B. $(\sigma \circ «T»)(«i»)"
               r" = \sigma(«j») = «v»$.", T=T, i=i, j=j, v=s[j - 1]),
            r"$\sigma \circ " + T + " = " + F.two_line(dom, st) + " = " + _ctex(st, 1) + "$",
            r"$" + T + r" \circ \sigma = " + F.two_line(dom, ts) + " = " + _ctex(ts, 1) + "$",
            r"Die Ergebnisse sind verschieden, also ist $(S_{" + str(n) + r"}, \circ)$ nicht kommutativ."],
           key="compose", weight=4, ttype="COMPUTE", fine="PERM.OPS", concepts=["permutation_composition"],
           ver="exhaustive", marking=[["$\\sigma \\circ \\tau$", 0.4], ["$\\tau \\circ \\sigma$", 0.4],
                                      ["Schluss Nicht-Kommutativität", 0.2]]),
        mk(tx(r"Bestimmen Sie die Ordnung von $\sigma$ und berechnen Sie damit $\sigma^{«N»}$.", N=N),
           tx(r"Ordnung $«k»$; $\sigma^{«N»} = \sigma^{«r»} = «c»$", k=order, N=N, r=N % order, c=_ctex(pw, 1)),
           [tx(r"Ordnung $= \operatorname{kgV}(«ls») = «k»$ (Zykellängen aus @@ref:cycles@@).",
               ls=", ".join(str(x) for x in lens), k=order),
            tx(r"$«N» = «q» \cdot «k» + «r»$, also $\sigma^{«N»} = (\sigma^{«k»})^{«q»} \circ \sigma^{«r»} = "
               r"\sigma^{«r»} = «c»$.", N=N, q=N // order, k=order, r=N % order, c=_ctex(pw, 1))],
           key="power", weight=3, ttype="COMPUTE", fine="PERM.OPS", concepts=["permutation_order"], ver="exhaustive",
           deps=["cycles"], opt=1, marking=[["Ordnung", 0.4], ["Reduktion des Exponenten", 0.3], ["Ergebnis", 0.3]]),
        mk(r"Schreiben Sie $\sigma$ als Verkettung von Transpositionen und bestimmen Sie das Signum von $\sigma$.",
           r"$\sigma = " + tr_tex + r"$, $\operatorname{sgn}(\sigma) = " + str(sign) + "$",
           [r"Jeder Zykel $(a_1\; a_2\; \dots\; a_k) = \tau_{a_1,a_k} \circ \dots \circ \tau_{a_1,a_2}$; Fixpunkte "
            r"liefern keine Transposition: $\sigma = " + tr_tex + "$.",
            tx(r"$«t»$ Transpositionen, also $\operatorname{sgn}(\sigma) = (-1)^{«t»} = «s»$.", t=len(transp), s=sign)],
           key="sign", weight=3, ttype="COMPUTE", fine="PERM.OPS", concepts=["transposition", "sign"],
           ver="exhaustive", deps=["cycles"], opt=2, marking=[["Zerlegung", 0.6], ["Signum", 0.4]]),
    ]
    parts = trim(parts, budget)
    sol = {"sigma": s, "cycles": cyc, "inverse": inv, "tau": [i, j], "s_tau": st, "tau_s": ts, "order": order, "N": N,
           "power": pw, "transpositions": [list(t) for t in transp], "sign": sign}
    return Compound("permutation_chain", "BC", intro, {"n": n}, sol, parts, "P3",
                    ["cycle_decomposition", "permutation_composition", "permutation_inverse", "permutation_two_line",
                     "sign_parity", "transposition_decomposition"], ["PERM"], {"n": n, "order": order}, "medium")


def c_permutation_chain(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    n = p["n"]
    sig = {x: s["sigma"][x - 1] for x in range(1, n + 1)}
    i, j = s["tau"]
    tau = {x: (j if x == i else i if x == j else x) for x in sig}
    probs = []
    if sorted(sig.values()) != list(range(1, n + 1)) or sorted(s["tau"]) != s["tau"] or not 1 <= i < j <= n:
        return "exhaustive", ["permutation property"], ["sigma/tau is not a permutation/transposition of 1..n"]
    if _cycles_bf(sig) != s["cycles"]:
        probs.append("cycles wrong")
    if any(sig[s["inverse"][x - 1]] != x for x in sig):
        probs.append("inverse wrong")
    if [sig[tau[x]] for x in sig] != s["s_tau"] or [tau[sig[x]] for x in sig] != s["tau_s"] or s["s_tau"] == s["tau_s"]:
        probs.append("compositions wrong")
    if _order_bf(sig) != s["order"]:
        probs.append("order wrong")
    cur = {x: x for x in sig}
    for _ in range(s["N"]):
        cur = {x: sig[cur[x]] for x in sig}
    if [cur[x] for x in sig] != s["power"]:
        probs.append("power wrong")
    prod = {x: x for x in sig}
    for a, b in reversed(s["transpositions"]):           # rightmost transposition acts first
        prod = {x: (b if prod[x] == a else a if prod[x] == b else prod[x]) for x in sig}
    if prod != sig:
        probs.append("transposition product wrong")
    inversions = sum(1 for x in sig for y in sig if x < y and sig[x] > sig[y])
    if (-1) ** inversions != s["sign"]:
        probs.append("sign wrong")
    return "exhaustive", ["cycles, inverse, compositions and powers by following the maps",
                          "transposition product composed back", "sign via inversion count"], probs


# --------------------------------------------------------------------------- P12
LETTERS = ["p", "q", "r", "s", "t", "u", "v"]


def g_function_modification(rng: random.Random, budget: int) -> Compound:
    n = rng.choice([5, 6, 7])
    A, B = list(range(1, n + 1)), LETTERS[:n]
    while True:
        f = [rng.choice(B) for _ in A]
        k = len(set(f))
        if k in (n - 2, n - 1) and any(f.count(y) >= 2 for y in B):
            break
    img = [y for y in B if y in f]
    missing = [y for y in B if y not in f]
    y1 = next(y for y in B if f.count(y) >= 2)
    z = missing[0]
    pre = [x for x in A if f[x - 1] == y1]
    sub = A[:3]
    f_sub = [y for y in B if y in {f[x - 1] for x in sub}]
    pre_set = [x for x in A if f[x - 1] in (y1, z)]
    # minimal modification: keep the first preimage of every value, re-assign the others to missing values
    ft, todo, seen = list(f), list(missing), set()
    changed = []
    for x in A:
        y = f[x - 1]
        if y in seen:
            ft[x - 1] = todo.pop(0)
            changed.append(x)
        seen.add(y)
    ftinv = {y: x for x, y in zip(A, ft)}
    Aset, Bset = F.set_of(A), r"\{" + ", ".join(B) + r"\}"
    intro = tx(r"Es seien $A := «A»$ und $B := «B»$. Die Abbildung $f\colon A \to B$ ist durch die folgende Wertetabelle "
               r"gegeben:\[«T»\]", A=Aset, B=Bset, T=F.value_rows(A, [("f(x)", f)]))
    parts = [
        mk(tx(r"Bestimmen Sie $f(A)$, $f(«S»)$, $f^{-1}(\{«y»\})$, $f^{-1}(\{«z»\})$ und $f^{-1}(\{«y», «z»\})$.",
              S=F.set_of(sub), y=y1, z=z),
           r"$f(A) = \{" + ", ".join(img) + r"\}$, $f(" + F.set_of(sub) + r") = \{" + ", ".join(f_sub) + r"\}$, "
           r"$f^{-1}(\{" + y1 + r"\}) = " + F.set_of(pre) + r"$, $f^{-1}(\{" + z + r"\}) = \emptyset$, $f^{-1}(\{"
           + y1 + ", " + z + r"\}) = " + F.set_of(pre_set) + "$",
           [r"Bild: Menge der Funktionswerte, $f(A) = \{" + ", ".join(img) + r"\} \subsetneq B$.",
            r"$f^{-1}(C) = \{x \in A \mid f(x) \in C\}$; da $" + z + r" \notin f(A)$, ist $f^{-1}(\{" + z
            + r"\}) = \emptyset$ und $f^{-1}(\{" + y1 + ", " + z + r"\}) = f^{-1}(\{" + y1 + r"\}) = " + F.set_of(pre_set)
            + "$."],
           key="image", weight=3, ttype="COMPUTE", fine="FUNC.DEF", concepts=["image", "preimage"], ver="exhaustive",
           marking=[["Bildmengen", 0.4], ["Urbildmengen (inkl. leere Menge)", 0.6]]),
        mk(r"Ist $f$ injektiv, surjektiv oder bijektiv? Begründen Sie Ihre Antworten.",
           r"weder injektiv noch surjektiv (also nicht bijektiv)",
           [tx(r"Nicht injektiv: $f(«a») = f(«b») = «y»$ mit $«a» \neq «b»$. Nicht surjektiv: $«z» \in B$, aber "
               r"$«z» \notin f(A)$. Also nicht bijektiv.", a=pre[0], b=pre[1], y=y1, z=z)],
           key="classify", weight=2, ttype="CLASSIFY", fine="FUNC.PROP", concepts=["injective", "surjective"],
           ver="exhaustive", marking=[["injektiv mit Gegenbeispiel", 0.5], ["surjektiv mit fehlendem Wert", 0.5]]),
        mk(r"Ändern Sie möglichst wenige Funktionswerte von $f$ so ab, dass eine bijektive Abbildung $\tilde f\colon A "
           r"\to B$ entsteht. Geben Sie ein solches $\tilde f$ an und begründen Sie, warum weniger Änderungen nicht "
           r"ausreichen.",
           tx(r"mindestens $«k»$ Änderungen, z.\,B. $\tilde f$: ", k=len(missing)) + "$" + ",\\ ".join(
               rf"{x} \mapsto {ft[x - 1]}" for x in changed) + "$ (Rest wie $f$)",
           [tx(r"$|B \setminus f(A)| = «k»$ Werte ($«M»$) werden nicht getroffen; jede Änderung eines Funktionswerts fügt "
               r"dem Bild höchstens ein neues Element hinzu. Also sind mindestens $«k»$ Änderungen nötig.",
               k=len(missing), M=", ".join(missing)),
            r"Es genügen $" + str(len(missing)) + r"$: $" + ",\\ ".join(rf"{x} \mapsto {ft[x - 1]}" for x in changed)
            + r"$, d.\,h. \[" + F.value_rows(A, [(r"\tilde f(x)", ft)]) + r"\]",
            r"Jedes Element von $B$ wird jetzt genau einmal getroffen; $\tilde f$ ist bijektiv. (Andere Lösungen "
            r"möglich.)"],
           key="modify", weight=4, ttype="CONSTRUCT", fine="FUNC.PROP", concepts=["bijective", "construction"],
           ver="exhaustive", deps=["classify"],
           marking=[["gültige bijektive Abänderung", 0.5], ["Minimalitätsbegründung", 0.5]]),
        mk(r"Die Abbildung $f'\colon A \to f(A)$, $x \mapsto f(x)$, unterscheidet sich von $f$ nur in der Zielmenge. Ist "
           r"$f'$ surjektiv? Ist $f'$ injektiv?",
           r"$f'$ ist surjektiv, aber nicht injektiv",
           [r"Surjektiv: Jedes Element der neuen Zielmenge $f(A)$ ist nach Definition ein Funktionswert. Injektivität "
            r"hängt nicht von der Zielmenge ab: weiterhin $f'(" + str(pre[0]) + ") = f'(" + str(pre[1]) + r")$."],
           key="codomain", weight=2, ttype="EXPLAIN", fine="FUNC.PROP", concepts=["codomain", "surjective"],
           ver="exhaustive", deps=["classify"], opt=2, marking=[["Surjektivität", 0.5], ["Injektivität", 0.5]]),
        mk(r"Bestimmen Sie die Umkehrabbildung $\tilde f^{-1}\colon B \to A$ Ihrer Abbildung aus @@ref:modify@@ als "
           r"Wertetabelle.",
           r"\[" + F.value_rows(B, [(r"\tilde f^{-1}(y)", [ftinv[y] for y in B])], head="y") + r"\]",
           [r"Für das $\tilde f$ der Musterlösung: \[" + F.value_rows(B, [(r"\tilde f^{-1}(y)", [ftinv[y] for y in B])],
                                                                        head="y") + r"\]",
            r"Bei einem anderen (korrekten) $\tilde f$ ist dessen Umkehrabbildung zu bewerten (Folgefehler)."],
           key="inverse", weight=2, ttype="COMPUTE", fine="FUNC.PROP", concepts=["inverse_function"], ver="exhaustive",
           deps=["modify"], opt=1, marking=[["Umkehrabbildung korrekt", 1.0]]),
    ]
    parts = trim(parts, budget)
    sol = {"f": f, "image": img, "f_sub": f_sub, "pre_y1": pre, "pre_set": pre_set, "y1": y1, "z": z,
           "min_changes": len(missing), "f_tilde": ft, "f_tilde_inv": [ftinv[y] for y in B]}
    return Compound("function_modification", "BC", intro, {"n": n}, sol, parts, "P12",
                    ["injective_surjective_check", "function_table_graph", "inverse_function"], ["FUNC"],
                    {"domain_size": n}, "medium")


def c_function_modification(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    n = p["n"]
    A, B = list(range(1, n + 1)), LETTERS[:n]
    f = dict(zip(A, s["f"]))
    probs = []
    img = {f[x] for x in A}
    if s["image"] != [y for y in B if y in img] or set(s["f_sub"]) != {f[x] for x in A[:3]}:
        probs.append("image wrong")
    if s["pre_y1"] != [x for x in A if f[x] == s["y1"]] or s["z"] in img or len(s["pre_y1"]) < 2:
        probs.append("preimage wrong")
    if s["pre_set"] != [x for x in A if f[x] in (s["y1"], s["z"])]:
        probs.append("preimage of the pair wrong")
    best = min(sum(1 for x in A if f[x] != perm[x - 1]) for perm in permutations(B))
    ft = dict(zip(A, s["f_tilde"]))
    if best != s["min_changes"] or sorted(ft.values()) != sorted(B) or sum(ft[x] != f[x] for x in A) != best:
        probs.append("modification not minimal or not bijective")
    if any(ft[s["f_tilde_inv"][B.index(y)]] != y for y in B):
        probs.append("inverse wrong")
    return "exhaustive", ["image/preimages by enumeration", f"minimum over all {math.factorial(n)} bijections",
                          "inverse checked for every element"], probs


register(TemplateSpec("mod_function_permutation", "BC", ["FUNC", "PERM"],
                      ["FUNC.DEF", "FUNC.PROP", "PERM.NOTATION", "PERM.OPS"], "P2",
                      ["function_table_graph", "injective_surjective_check", "inverse_function", "cycle_decomposition"],
                      g_mod_function_permutation, c_mod_function_permutation, (10, 26),
                      "Funktionen und Permutationen"))
register(TemplateSpec("permutation_chain", "BC", ["PERM"], ["PERM.NOTATION", "PERM.OPS"], "P3",
                      ["cycle_decomposition", "permutation_composition", "permutation_inverse", "permutation_two_line",
                       "sign_parity", "transposition_decomposition"], g_permutation_chain, c_permutation_chain, (8, 22),
                      "Permutationen"))
register(TemplateSpec("function_modification", "BC", ["FUNC"], ["FUNC.DEF", "FUNC.PROP"], "P12",
                      ["injective_surjective_check", "function_table_graph", "inverse_function"],
                      g_function_modification, c_function_modification, (7, 16), "Abbildungen"))
