"""Non-regularity proof families (pumping lemma, Myhill-Nerode) with certified instance conditions.

Validation level ``template_certified``: the German proof text is a fixed template; every instantiated claim
(witness membership, block structure, non-membership for all splits / all index pairs) is certified by the
linear certificates in ``nonregular`` and cross-checked exhaustively for small parameters. This is not a
general proof checker; the record says so.
"""
from __future__ import annotations

import random
from math import gcd
from typing import Any

import sympy as sp

from exampredict.capabilities import nonregular as NR
from exampredict.capabilities.tasks import (GenerationError, Notation, Part, TaskInstance, check_rubric,
                                            validation_record)

VERSION = "1"
_TEX = {"=": "=", "<": "<", "<=": r"\leq", ">": ">", ">=": r"\geq"}
_NEG = {"=": r"\neq", "<": r"\geq", "<=": ">", ">": r"\leq", ">=": "<"}


def relation_tex(L: NR.LinearLanguage, kname: str, mname: str) -> str:
    k, m = sp.Symbol(kname), sp.Symbol(mname)
    lhs, rhs, op = _oriented(L, k, m)
    return f"{sp.latex(lhs)} {_TEX[op]} {sp.latex(rhs)}"


def _oriented(L: NR.LinearLanguage, k, m):
    """Return (lhs, rhs, op) with  lhs OP rhs  equivalent to  α k + β m + γ OP' 0, b-count on the left."""
    e_k = L.alpha * k + L.gamma
    if L.beta < 0:          # α k + γ OP |β| m   <=>  |β| m  REV(OP)  α k + γ
        rev = {"=": "=", "<": ">", "<=": ">=", ">": "<", ">=": "<="}[L.op]
        return -L.beta * m, e_k, rev
    # β m + α k + γ OP 0  <=>  β m OP -(α k + γ)
    return L.beta * m, -e_k, L.op


def language_tex(L: NR.LinearLanguage) -> str:
    a, b = L.letters
    if L.family == "block":
        return (rf"L := \{{ {a}^k {b}^m \mid k, m \in \mathbb{{N}}_0,\ {relation_tex(L, 'k', 'm')} \}}")
    rel = relation_tex(L, "K", "M").replace("K", rf"|w|_{{{a}}}").replace("M", rf"|w|_{{{b}}}")
    return rf"L := \{{ w \in \{{{a},{b}\}}^\ast \mid {rel} \}}"


def _gen_language(rng: random.Random, spec: dict[str, Any], letters: tuple[str, str], avoid: set) -> NR.LinearLanguage:
    fams = spec.get("families") or ["block", "count"]
    for _ in range(500):
        fam = rng.choice(fams)
        alpha = rng.choice((1, 1, 2, 3))
        beta = rng.choice((-1, -1, -2, -3))
        gamma = rng.choice((-2, -1, 0, 0, 1, 2))
        op = rng.choice(spec.get("ops") or ("=", "=", "<", "<=", ">", ">="))
        if gcd(gcd(alpha, abs(beta)), abs(gamma)) != 1 or (alpha > 1 and abs(beta) > 1):
            continue
        L = NR.LinearLanguage(fam, alpha, beta, gamma, op, letters)
        canon = L.canonical()
        swapped = NR.LinearLanguage(fam, beta, alpha, gamma, op, letters).canonical()
        if canon in avoid or swapped in avoid or (fam, canon[1:]) in avoid:
            continue
        members = NR.enumerate_members(L, 6, 4)
        if len(members) < 3:
            continue
        return L
    raise GenerationError("no language")


# =========================================================================== pumping lemma
def build_pumping(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    letters = tuple(spec.get("letters") or nt.alphabet_letters)
    total = spec.get("points") or 10
    for _ in range(200):
        L = _gen_language(rng, spec, letters, avoid)
        w = NR.find_pumping_witness(L)
        if w is None or not _clear_pumping_difference(L, w):
            continue
        break
    else:
        raise GenerationError("no pumping instance")
    sem = {"language": L.to_dict(), "witness": w.to_dict(), "canonical": list(L.canonical())}
    return _render_pumping(sem, total, nt)


def _clear_pumping_difference(L: NR.LinearLanguage, w: NR.PumpingWitness) -> bool:
    """Prefer instances whose violated condition depends on j only (readable argument)."""
    n, j = sp.symbols("n j", positive=True, integer=True)
    K, M = sp.Symbol("k"), sp.Symbol("m")
    lhs, rhs, _ = _oriented(L, K, M)
    kp, mb = w.r * n + w.u0 + (w.i - 1) * j, w.s * n + w.t
    d = sp.expand(lhs.subs({K: kp, M: mb}) - rhs.subs({K: kp, M: mb}))
    if not d.free_symbols <= {j}:
        return False
    return L.op != "=" or d.subs(j, 0) == 0


def _render_pumping(sem: dict, total: int, nt: Notation) -> TaskInstance:
    L = NR.LinearLanguage(**{k: (tuple(v) if k == "letters" else v) for k, v in sem["language"].items()})
    w = NR.PumpingWitness(**sem["witness"])
    a, b = L.letters
    n, j = sp.symbols("n j", positive=True, integer=True)
    ka, mb = w.r * n + w.u0, w.s * n + w.t
    lhs, rhs, op = _oriented(L, sp.Symbol("k"), sp.Symbol("m"))
    kx = sp.Symbol("k")
    mx = sp.Symbol("m")
    lhs0, rhs0 = sp.expand(lhs.subs({kx: ka, mx: mb})), sp.expand(rhs.subs({kx: ka, mx: mb}))
    kp = ka + (w.i - 1) * j
    lhs1, rhs1 = sp.expand(lhs.subs({kx: kp, mx: mb})), sp.expand(rhs.subs({kx: kp, mx: mb}))
    diff = sp.expand(lhs1 - rhs1)
    xw = rf"{a}^{{{sp.latex(ka)}}} {b}^{{{sp.latex(mb)}}}"
    pumped = rf"{a}^{{{sp.latex(sp.expand(kp))}}} {b}^{{{sp.latex(mb)}}}"
    count_note = ""
    if L.family == "count":
        count_note = (rf" Hier ist $|x|_{{{a}}} = {sp.latex(ka)}$ und $|x|_{{{b}}} = {sp.latex(mb)}$.")
    member_line = rf"${sp.latex(lhs0)} {_TEX[op]} {sp.latex(rhs0)}$"
    viol = (rf"Für $i = {w.i}$ ist $u v^{{{w.i}}} w = {pumped}$. Einsetzen in die Bedingung ergibt links "
            rf"${sp.latex(lhs1)}$ und rechts ${sp.latex(rhs1)}$, die Differenz (links minus rechts) ist "
            rf"${sp.latex(diff)}$. Wegen $1 \leq j \leq n$ gilt ${sp.latex(diff)} {_NEG[op]} 0$, d.h. die Bedingung "
            rf"$\text{{links}} {_TEX[op]} \text{{rechts}}$ ist verletzt, also $u v^{{{w.i}}} w \notin L$.")
    sol = (r"\begin{enumerate}[label=(\arabic*),leftmargin=*]"
           r"\item Angenommen, $L$ ist regulär. Dann gibt es nach dem Pumping-Lemma eine Zahl $n \in \mathbb{N}$, "
           r"so dass sich jedes $x \in L$ mit $|x| \geq n$ zerlegen lässt als $x = uvw$ mit $|v| \geq 1$, "
           r"$|uv| \leq n$ und $uv^iw \in L$ für alle $i \geq 0$."
           rf"\item Wähle $x := {xw}$.{count_note} Es gilt $x \in L$, denn {member_line} ist erfüllt, und "
           rf"$|x| \geq {sp.latex(ka)} \geq n$."
           rf"\item Sei $x = uvw$ eine \emph{{beliebige}} Zerlegung mit $|v| \geq 1$ und $|uv| \leq n$. Die ersten "
           rf"${sp.latex(ka)} \geq n$ Symbole von $x$ sind alle ${a}$, also besteht $uv$ nur aus ${a}$'s, d.h. "
           rf"$v = {a}^j$ mit $1 \leq j \leq n$."
           rf"\item {viol}"
           r"\item Das widerspricht dem Pumping-Lemma (für jede zulässige Zerlegung). Also ist $L$ nicht regulär."
           r"\end{enumerate}"
           r"\textit{Hinweis:} Andere Wahlen von $x$ bzw. $i$ sind möglich, sofern die Zerlegung für \emph{alle} "
           r"zulässigen $u, v, w$ zum Widerspruch geführt wird.")
    rub = [("Annahme und Pumping-Lemma korrekt formuliert", 2), ("geeignetes $x \\in L$ mit $|x| \\geq n$", 2),
           ("alle Zerlegungen betrachtet ($v = " + a + "^j$, $1 \\leq j \\leq n$)", 2),
           ("Pumpen und Rechnung korrekt", 3), ("Widerspruch und Schluss", 1)]
    rub = _fit(rub, total)
    letters_tex = rf"$|w|_{{{a}}}$ bzw.\ $|w|_{{{b}}}$ bezeichnet die Anzahl der Symbole ${a}$ bzw.\ ${b}$ in $w$." \
        if L.family == "count" else ""
    intro = rf"Sei $\Sigma := \{{{a}, {b}\}}$ und \[{language_tex(L)}.\] {letters_tex}"
    parts = [Part("a", total, r"Führen Sie die Annahme, $L$ sei regulär, mit dem Pumping-Lemma zum Widerspruch.", sol, rub,
                  max(9.0, total * 0.9), "pumping_lemma_proof")]
    examples = NR.enumerate_members(L, 6, 3)
    sem["examples"] = examples
    return TaskInstance("pumping_proof", VERSION, "Nichtregularität (Pumping-Lemma)", intro, parts, sem,
                        fingerprints={"language": [list(L.canonical())]})


def _fit(rub: list[tuple[str, int]], total: int) -> list[tuple[str, int]]:
    s = sum(p for _, p in rub)
    pts = [max(1, round(p * total / s)) for _, p in rub]
    while sum(pts) > total:
        pts[pts.index(max(pts))] -= 1
    while sum(pts) < total:
        pts[pts.index(max(pts))] += 1
    return [(t, p) for (t, _), p in zip(rub, pts)]


def check_pumping(ti: TaskInstance) -> dict:
    sem = ti.semantic
    L = NR.LinearLanguage(**{k: (tuple(v) if k == "letters" else v) for k, v in sem["language"].items()})
    w = NR.PumpingWitness(**sem["witness"])
    cert = NR.certify_pumping(L, w)
    ex = NR.exhaustive_pumping(L, w, 10)
    checks = [{"check": "linear certificate (witness in L for all n; a-block >= n; pumped word outside L for all "
                        "n >= 1 and all 1 <= j <= n)", "ok": cert["ok"], "detail": cert},
              {"check": "exhaustive cross-check of every split u,v,w for n <= 10 (string predicate)",
               "ok": ex["ok"], "detail": ex, "level": "bounded"},
              {"check": "language not regular-trivial: examples in L", "ok": all(L.member(x) for x in sem["examples"])}]
    # the solution text uses exactly the certified witness
    a, b = L.letters
    txt = ti.parts[0].solution
    checks.append({"check": "solution text names the certified witness and exponent",
                   "ok": f"i = {w.i}" in txt and f"{a}^j" in txt})
    for p in ti.parts:
        rb = check_rubric(p)
        checks.append({"check": f"rubric part {p.label}", "ok": not rb, "problems": rb})
    rec = validation_record("template_certified", checks)
    rec["limitations"] = ("Fixed proof template; the instantiated conditions are certified by linear arithmetic "
                          "over the parameter cone and cross-checked for small n. No general proof checker.")
    return rec


# =========================================================================== Myhill-Nerode
def build_mn(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    letters = tuple(spec.get("letters") or nt.alphabet_letters)
    total = spec.get("points") or 10
    for _ in range(200):
        L = _gen_language(rng, spec, letters, avoid)
        w = NR.find_mn_witness(L)
        if w is None:
            continue
        break
    else:
        raise GenerationError("no Myhill-Nerode instance")
    sem = {"language": L.to_dict(), "witness": w.to_dict(), "canonical": list(L.canonical())}
    return _render_mn(sem, total, nt)


def _render_mn(sem: dict, total: int, nt: Notation) -> TaskInstance:
    L = NR.LinearLanguage(**{k: (tuple(v) if k == "letters" else v) for k, v in sem["language"].items()})
    w = NR.MNWitness(**sem["witness"])
    a, b = L.letters
    k, l = sp.symbols("k l", integer=True, nonnegative=True)
    zexp = w.s * k + w.t
    lhs, rhs, op = _oriented(L, sp.Symbol("K"), sp.Symbol("M"))
    K, M = sp.Symbol("K"), sp.Symbol("M")
    own_l, own_r = sp.expand(lhs.subs({K: k, M: zexp})), sp.expand(rhs.subs({K: k, M: zexp}))
    oth_l, oth_r = sp.expand(lhs.subs({K: l, M: zexp})), sp.expand(rhs.subs({K: l, M: zexp}))
    order = r"k < l" if w.direction == "up" else r"l < k"
    rng_txt = rf"k \geq {w.k0}" if w.k0 else r"k \in \mathbb{N}_0"
    sol = (r"\begin{enumerate}[label=(\arabic*),leftmargin=*]"
           rf"\item Wir betrachten die unendlich vielen Wörter $x_k := {a}^k$ mit ${rng_txt}$ und zeigen, dass sie "
           r"paarweise nicht $R_L$-äquivalent sind."
           rf"\item Seien $k \neq l$ (beide $\geq {w.k0}$), o.B.d.A.\ ${order}$. Wähle das Suffix "
           rf"$z := {b}^{{{sp.latex(zexp)}}}$."
           rf"\item ${a}^k z \in L$: Einsetzen ergibt ${sp.latex(own_l)} {_TEX[op]} {sp.latex(own_r)}$, die Bedingung "
           r"ist erfüllt."
           rf"\item ${a}^l z \notin L$: Einsetzen ergibt links ${sp.latex(oth_l)}$ und rechts ${sp.latex(oth_r)}$; "
           rf"wegen ${order}$ (ganzzahlig) gilt ${sp.latex(oth_l)} {_NEG[op]} {sp.latex(oth_r)}$."
           rf"\item Also unterscheidet $z$ die Wörter ${a}^k$ und ${a}^l$, d.h. $\neg({a}^k \, R_L \, {a}^l)$. Damit "
           r"hat $R_L$ unendlich viele Äquivalenzklassen, $\mathrm{Index}(R_L) = \infty$. Nach dem Satz von "
           r"Myhill–Nerode (eine reguläre Sprache hat endlichen Index) ist $L$ nicht regulär."
           r"\end{enumerate}")
    rub = _fit([("unendliche Menge von Wörtern gewählt", 2), ("trennendes Suffix angegeben", 2),
                ("$x_k z \\in L$ nachgewiesen", 2), ("$x_l z \\notin L$ nachgewiesen", 2),
                ("Schluss über Index und Satz", 2)], total)
    letters_tex = rf"$|w|_{{{a}}}$ bzw.\ $|w|_{{{b}}}$ bezeichnet die Anzahl der Symbole ${a}$ bzw.\ ${b}$ in $w$." \
        if L.family == "count" else ""
    intro = rf"Sei $\Sigma := \{{{a}, {b}\}}$ und \[{language_tex(L)}.\] {letters_tex}"
    parts = [Part("a", total, r"Zeigen Sie mit Hilfe des Satzes von Myhill–Nerode, dass $L$ nicht regulär ist.", sol,
                  rub, max(9.0, total * 0.9), "myhill_nerode_proof")]
    sem["examples"] = NR.enumerate_members(L, 6, 3)
    return TaskInstance("myhill_nerode_proof", VERSION, "Nichtregularität (Myhill–Nerode)", intro, parts, sem,
                        fingerprints={"language": [list(L.canonical())]})


def check_mn(ti: TaskInstance) -> dict:
    sem = ti.semantic
    L = NR.LinearLanguage(**{k: (tuple(v) if k == "letters" else v) for k, v in sem["language"].items()})
    w = NR.MNWitness(**sem["witness"])
    cert = NR.certify_mn(L, w)
    ex = NR.exhaustive_mn(L, w, 14)
    checks = [{"check": "linear certificate (a^k z_k in L for all k; a^l z_k outside L for all ordered pairs)",
               "ok": cert["ok"], "detail": cert},
              {"check": "exhaustive cross-check k, l <= 14 (string predicate)", "ok": ex["ok"], "detail": ex,
               "level": "bounded"},
              {"check": "examples in L", "ok": all(L.member(x) for x in sem["examples"])}]
    for p in ti.parts:
        rb = check_rubric(p)
        checks.append({"check": f"rubric part {p.label}", "ok": not rb, "problems": rb})
    rec = validation_record("template_certified", checks)
    rec["limitations"] = ("Fixed proof template; instantiated membership conditions certified by linear arithmetic "
                          "over the index-pair cone and cross-checked for small k, l. No general proof checker.")
    return rec
