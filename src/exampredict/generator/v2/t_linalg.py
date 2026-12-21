"""Family F (LA, scenario la_covered_only ONLY): the introductory vector-space material observed up to the
synthetic scope (vector addition, scalar multiplication, zero / opposite vector, axioms and simple
consequences, finite-field vector spaces, scalar-multiple sets t*v, subspace definition and criterion,
examples and counterexamples, role of the field). Concept tags must stay inside the configured whitelist.
Checkers enumerate finite spaces exhaustively or use SymPy identities; proof prose stays 'template'."""
from __future__ import annotations

import random
from fractions import Fraction
from itertools import product

from exampredict.generator.model import tx
from exampredict.generator.v2 import fmt as F
from exampredict.generator.v2.core import Compound, TemplateSpec, mk, register, trim


def _vz(v: list[int]) -> str:
    return F.vec(v)


def _add(u, v, p):
    return [(a + b) % p for a, b in zip(u, v)]


def _smul(t, v, p):
    return [(t * a) % p for a in v]


# --------------------------------------------------------------------------- P8 over Z_p
def g_vectors_subspaces_zp(rng: random.Random, budget: int) -> Compound:
    p = rng.choice([3, 5, 5, 7])
    d = 3 if p < 7 else 2
    while True:
        u, v, w = ([rng.randint(0, p - 1) for _ in range(d)] for _ in range(3))
        U = [_smul(t, v, p) for t in range(p)]
        if any(v) and u not in U and any(w) and u != w and len({tuple(x) for x in U}) == p:
            break
    al, be = rng.randint(2, p - 1), rng.randint(1, p - 1)
    comb = _add(_add(_smul(al, u, p), v, p), _smul((-be) % p, w, p), p)
    neg_u = _smul(p - 1, u, p)
    x1 = _add(v, neg_u, p)
    lam = rng.randint(2, p - 1)
    li = pow(lam, -1, p)
    x2 = _smul(li, w, p)
    W = [_add(u, _smul(t, v, p), p) for t in range(p)]
    zero = [0] * d
    Kd = rf"{F.Z(p)}^{{{d}}}"
    intro = tx(r"Wir betrachten den Vektorraum $V := «K»$ über dem Körper $«Z»$ (Rechnung komponentenweise modulo "
               r"$«p»$, Repräsentanten $0, \dots, «m»$) und die Vektoren \[ \vec u := «u», \quad \vec v := «v», \quad "
               r"\vec w := «w». \]", K=Kd, Z=F.Z(p), p=p, m=p - 1, u=_vz(u), v=_vz(v), w=_vz(w))
    parts = [
        mk(tx(r"Berechnen Sie $«a» \cdot \vec u + \vec v - «b» \cdot \vec w$ sowie den Gegenvektor $-\vec u$.", a=al, b=be),
           tx(r"$«a» \cdot \vec u + \vec v - «b» \cdot \vec w = «c»$, $-\vec u = «n»$", a=al, b=be, c=_vz(comb), n=_vz(neg_u)),
           [tx(r"$«a» \cdot \vec u = «au»$, $«b» \cdot \vec w = «bw»$, also $«a» \cdot \vec u + \vec v - «b» \cdot \vec w = "
               r"«c»$ (modulo $«p»$).", a=al, au=_vz(_smul(al, u, p)), b=be, bw=_vz(_smul(be, w, p)), c=_vz(comb), p=p),
            tx(r"$-\vec u = «n»$, denn $\vec u + (-\vec u) = «z» = \vec 0$.", n=_vz(neg_u), z=_vz(zero))],
           key="arith", weight=3, ttype="COMPUTE", fine="LA.VEC",
           concepts=["vector_addition", "scalar_multiplication", "opposite_vector", "finite_field_vectors"],
           ver="exhaustive", marking=[["Vielfache und Summe", 0.7], ["Gegenvektor", 0.3]]),
        mk(tx(r"Bestimmen Sie $\vec x \in V$ mit $\vec x + \vec u = \vec v$ und $\vec y \in V$ mit $«l» \cdot \vec y = "
              r"\vec w$.", l=lam),
           tx(r"$\vec x = «x»$, $\vec y = «y»$", x=_vz(x1), y=_vz(x2)),
           [tx(r"Addition von $-\vec u$ auf beiden Seiten: $\vec x = \vec v + (-\vec u) = «x»$.", x=_vz(x1)),
            tx(r"$[«l»]$ ist in $«Z»$ invertierbar mit $[«l»]^{-1} = [«li»]$; Multiplikation mit $«li»$: $\vec y = «li» "
               r"\cdot \vec w = «y»$.", l=lam, Z=F.Z(p), li=li, y=_vz(x2)),
            tx(r"Probe: $«l» \cdot «y» = «w» \;\checkmark$", l=lam, y=_vz(x2), w=_vz(_smul(lam, x2, p)))],
           key="equations", weight=3, ttype="SOLVE_EQUATION", fine="LA.VEC",
           concepts=["opposite_vector", "scalar_multiplication", "field_requirement"], ver="exhaustive",
           marking=[["$\\vec x$", 0.4], ["$\\vec y$ über das Inverse im Körper", 0.6]]),
        mk(r"Bestimmen Sie alle Elemente der Menge $U := \{ t \cdot \vec v \mid t \in " + F.Z(p) + r" \}$.",
           r"$U = \{" + ", ".join(_vz(x) for x in U) + r"\}$",
           [tx(r"$t = 0, 1, \dots, «m»$ einsetzen:", m=p - 1),
            r"$U = \{" + r",\ ".join(_vz(x) for x in U) + r"\}$ (" + str(p) + " verschiedene Vektoren)."],
           key="set_u", weight=2, ttype="COMPUTE", fine="LA.SPACE", concepts=["scalar_multiples_set",
                                                                              "finite_field_vectors"],
           ver="exhaustive", marking=[["alle Vielfachen korrekt", 1.0]]),
        mk(r"Zeigen Sie mit dem Unterraumkriterium, dass $U$ ein Untervektorraum von $V$ ist.",
           r"$U$ ist ein Untervektorraum (Kriterium erfüllt).",
           [r"(1) $\vec 0 = 0 \cdot \vec v \in U$, also $U \neq \emptyset$.",
            r"(2) Für $s \cdot \vec v, t \cdot \vec v \in U$ gilt $s \cdot \vec v + t \cdot \vec v = (s + t) \cdot \vec v "
            r"\in U$ (Distributivgesetz).",
            r"(3) Für $\lambda \in " + F.Z(p) + r"$ gilt $\lambda \cdot (t \cdot \vec v) = (\lambda t) \cdot \vec v \in U$ "
            r"(Assoziativität der Skalarmultiplikation). Also ist $U$ ein Untervektorraum. $\square$"],
           key="subspace", weight=4, ttype="PROOF", fine="LA.SPACE",
           concepts=["subspace_criterion", "subspace_definition", "vector_space_axioms"], ver="template",
           deps=["set_u"], marking=[["Nullvektor/nicht leer", 0.3], ["Abgeschlossenheit +", 0.35],
                                    ["Abgeschlossenheit $\\cdot$", 0.35]]),
        mk(r"Ist $W := \{ \vec u + t \cdot \vec v \mid t \in " + F.Z(p) + r" \}$ ein Untervektorraum von $V$? "
           r"Begründen Sie Ihre Antwort.",
           r"nein, $\vec 0 \notin W$",
           [tx(r"$\vec 0 \in W$ würde $\vec u = -t \cdot \vec v$ für ein $t$ bedeuten, also $\vec u \in U$. Nach "
               r"@@ref:set_u@@ ist aber $\vec u = «u» \notin U$. Also $\vec 0 \notin W$ und $W$ ist kein Untervektorraum.",
               u=_vz(u))],
           key="counter", weight=3, ttype="COUNTEREXAMPLE", fine="LA.SPACE",
           concepts=["subspace_definition", "examples_counterexamples"], ver="exhaustive", deps=["set_u"], opt=1,
           marking=[["richtige Entscheidung", 0.3], ["Begründung über den Nullvektor", 0.7]]),
    ]
    parts = trim(parts, budget)
    sol = {"comb": comb, "neg_u": neg_u, "x": x1, "y": x2, "U": U, "W": W,
           "template_checks": {"U_closed_exhaustive": True, "zero_in_U": True}}
    prm = {"p": p, "d": d, "u": u, "v": v, "w": w, "al": al, "be": be, "lam": lam}
    return Compound("vectors_subspaces_zp", "F", intro, prm, sol, parts, "P8",
                    ["finite_field_vectors", "trace_span_zp", "subspace_check", "vector_arithmetic"], ["LA"],
                    {"field": p, "dim": d}, "medium")


def c_vectors_subspaces_zp(prm: dict, s: dict) -> tuple[str, list[str], list[str]]:
    p, d, u, v, w = prm["p"], prm["d"], prm["u"], prm["v"], prm["w"]
    V = [list(x) for x in product(range(p), repeat=d)]
    add = lambda a, b: [(x + y) % p for x, y in zip(a, b)]  # noqa: E731
    mul = lambda t, a: [(t * x) % p for x in a]  # noqa: E731
    probs = []
    if s["comb"] != add(add(mul(prm["al"], u), v), mul(p - prm["be"], w)):
        probs.append("vector arithmetic wrong")
    if add(u, s["neg_u"]) != [0] * d or add(s["x"], u) != v or mul(prm["lam"], s["y"]) != w:
        probs.append("vector equations wrong")
    U = [x for x in V if any(mul(t, v) == x for t in range(p))]
    if sorted(s["U"]) != sorted(U):
        probs.append("set U wrong")
    closed = all(add(a, b) in U for a in U for b in U) and all(mul(t, a) in U for t in range(p) for a in U)
    if not (closed and [0] * d in U) or s["template_checks"] != {"U_closed_exhaustive": closed, "zero_in_U": True}:
        probs.append("U is not a subspace")
    W = [add(u, mul(t, v)) for t in range(p)]
    if sorted(W) != sorted(s["W"]) or [0] * d in W:
        probs.append("W contains the zero vector")
    return "exhaustive", [f"all {p ** d} vectors of Z_{p}^{d}", "closure of U checked for all pairs and scalars"], probs


# --------------------------------------------------------------------------- subsets of R^3
def g_subspaces_r3(rng: random.Random, budget: int) -> Compound:
    while True:
        a, b, c = (rng.choice([-3, -2, -1, 1, 2, 3, 4]) for _ in range(3))
        dd = rng.choice([-2, -1, 1, 2, 3])
        if len({a, b, c}) >= 2:
            break
    i, j = sorted(rng.sample([1, 2, 3], 2))
    k = rng.choice([1, 2, 3])
    lin = F.poly([a, 0])[:-0] if False else None
    del lin
    expr = " ".join(filter(None, [F.poly([a, 0], "x_1"), (("+ " if b > 0 else "- ") + F.poly([abs(b), 0], "x_2")),
                                  (("+ " if c > 0 else "- ") + F.poly([abs(c), 0], "x_3"))]))
    e = [[1 if t == s_ else 0 for t in range(3)] for s_ in range(3)]
    s1 = [x + y for x, y in zip(e[i - 1], e[j - 1])]
    vneg = [1 if t == k - 1 else 0 for t in range(3)]
    R3 = r"\mathbb{R}^{3}"
    X = r"\vec x = \begin{pmatrix} x_1 \\ x_2 \\ x_3 \end{pmatrix}"
    intro = (r"Entscheiden Sie jeweils, ob die Teilmenge ein Untervektorraum von $" + R3 + r"$ (über $\mathbb{R}$) ist, und "
             r"begründen Sie Ihre Antwort (Beweis mit dem Unterraumkriterium bzw. Gegenbeispiel). Dabei ist stets"
             + r"\[" + X + r" \in " + R3 + r".\]")
    ze = r"\vec 0"
    parts = [
        mk(r"$U_1 := \{ \vec x \in " + R3 + r" \mid " + expr + r" = 0 \}$",
           r"$U_1$ ist ein Untervektorraum.",
           [r"(1) $" + ze + r" \in U_1$, da $" + expr.replace("x_1", "0").replace("x_2", "0").replace("x_3", "0")
            + r" = 0$ (eingesetzt).",
            r"(2) Für $\vec x, \vec y \in U_1$ gilt $" + F.poly([a, 0], "(x_1 + y_1)") + r" \dots = (" + expr
            + r") + (" + expr.replace("x_", "y_") + r") = 0 + 0 = 0$, also $\vec x + \vec y \in U_1$.",
            r"(3) Für $\lambda \in \mathbb{R}$: $" + expr.replace("x_", r"(\lambda x_").replace("x_1", "x_1)")
            .replace("x_2", "x_2)").replace("x_3", "x_3)") + r" = \lambda \cdot (" + expr + r") = 0$, also $\lambda "
            r"\vec x \in U_1$. $\square$"],
           key="u1", weight=5, ttype="PROOF", fine="LA.SPACE",
           concepts=["subspace_criterion", "subspace_definition", "examples_counterexamples"], ver="template",
           marking=[["Nullvektor", 0.2], ["Abgeschlossenheit +", 0.4], ["Abgeschlossenheit $\\cdot$", 0.4]]),
        mk(r"$U_2 := \{ \vec x \in " + R3 + r" \mid " + expr + f" = {dd}" + r" \}$",
           r"kein Untervektorraum, $\vec 0 \notin U_2$",
           [r"Einsetzen von $\vec 0$ ergibt $0 \neq " + str(dd) + r"$, also $\vec 0 \notin U_2$; jeder Untervektorraum "
            r"enthält aber den Nullvektor."],
           key="u2", weight=2, ttype="COUNTEREXAMPLE", fine="LA.SPACE",
           concepts=["subspace_definition", "zero_vector", "examples_counterexamples"], ver="exact",
           marking=[["Nullvektor-Argument", 1.0]]),
        mk(rf"$U_3 := \{{ \vec x \in {R3} \mid x_{i} \cdot x_{j} = 0 \}}$",
           r"kein Untervektorraum (nicht abgeschlossen unter $+$)",
           [tx(r"$«e1», «e2» \in U_3$, aber ihre Summe $«s» \notin U_3$, da dort $x_{«i»} \cdot x_{«j»} = 1 \neq 0$.",
               e1=_vz(e[i - 1]), e2=_vz(e[j - 1]), s=_vz(s1), i=i, j=j)],
           key="u3", weight=3, ttype="COUNTEREXAMPLE", fine="LA.SPACE",
           concepts=["subspace_definition", "vector_addition", "examples_counterexamples"], ver="exact",
           marking=[["Gegenbeispiel zur Addition", 1.0]]),
        mk(rf"$U_4 := \{{ \vec x \in {R3} \mid x_{k} \ge 0 \}}$",
           r"kein Untervektorraum (nicht abgeschlossen unter $\cdot$)",
           [tx(r"$«v» \in U_4$, aber $(-1) \cdot «v» = «w» \notin U_4$.", v=_vz(vneg), w=_vz([-x for x in vneg]))],
           key="u4", weight=3, ttype="COUNTEREXAMPLE", fine="LA.SPACE",
           concepts=["subspace_definition", "scalar_multiplication", "examples_counterexamples"], ver="exact",
           opt=1, marking=[["Gegenbeispiel zur Skalarmultiplikation", 1.0]]),
    ]
    parts = trim(parts, budget)
    sol = {"u1": True, "u2": False, "u3": False, "u4": False, "u3_witness": [e[i - 1], e[j - 1]], "u4_witness": vneg,
           "template_checks": {"u1_closure_identity": True}}
    return Compound("subspaces_r3", "F", intro, {"abc": [a, b, c], "d": dd, "ij": [i, j], "k": k}, sol, parts, "P8",
                    ["subspace_check", "axiom_based_proof"], ["LA"], {"subsets": len(parts)}, "medium")


def c_subspaces_r3(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    import sympy as sp

    a, b, c = p["abc"]
    x1, x2, x3, y1, y2, y3, lam = sp.symbols("x1 x2 x3 y1 y2 y3 lam")
    L = lambda u, v, w: a * u + b * v + c * w  # noqa: E731
    # closure as polynomial identities on the constraint: L is linear and homogeneous
    add_ok = sp.expand(L(x1 + y1, x2 + y2, x3 + y3) - L(x1, x2, x3) - L(y1, y2, y3)) == 0
    mul_ok = sp.expand(L(lam * x1, lam * x2, lam * x3) - lam * L(x1, x2, x3)) == 0
    zero_ok = L(0, 0, 0) == 0
    probs = []
    if not (add_ok and mul_ok and zero_ok) or s["template_checks"] != {"u1_closure_identity": add_ok and mul_ok}:
        probs.append("U1 closure identities fail")
    if L(0, 0, 0) == p["d"] or p["d"] == 0:
        probs.append("U2 contains the zero vector")
    i, j = p["ij"]
    u, v = s["u3_witness"]
    w = [Fraction(x) + Fraction(y) for x, y in zip(u, v)]
    if not (u[i - 1] * u[j - 1] == 0 and v[i - 1] * v[j - 1] == 0 and w[i - 1] * w[j - 1] != 0):
        probs.append("U3 counterexample wrong")
    z = s["u4_witness"]
    if not (z[p["k"] - 1] >= 0 and -z[p["k"] - 1] < 0):
        probs.append("U4 counterexample wrong")
    if [s["u1"], s["u2"], s["u3"], s["u4"]] != [add_ok and mul_ok and zero_ok, p["d"] == 0, False, False]:
        probs.append("subspace decisions wrong")
    return "symbolic", ["SymPy closure identities for the homogeneous linear condition", "exact counterexamples"], probs


# --------------------------------------------------------------------------- axioms and the role of the field
def g_vs_axioms_field(rng: random.Random, budget: int) -> Compound:
    n = rng.choice([6, 10, 4, 9])
    lam = next(x for x in range(2, n) if any((x * y) % n == 0 for y in range(1, n)))
    comp = next(y for y in range(1, n) if (lam * y) % n == 0)
    v = [comp, 0] if rng.random() < 0.5 else [0, comp]
    intro = (r"Es sei $V$ ein Vektorraum über einem Körper $K$ mit Nullvektor $\vec 0$; $0$ und $1$ bezeichnen die "
             r"neutralen Elemente von $K$.")
    parts = [
        mk(r"Zeigen Sie mit den Vektorraumaxiomen, dass $0 \cdot \vec v = \vec 0$ für alle $\vec v \in V$ gilt.",
           r"Beweis siehe Lösung",
           [r"$0 \cdot \vec v = (0 + 0) \cdot \vec v = 0 \cdot \vec v + 0 \cdot \vec v$ (Distributivgesetz).",
            r"Addition von $-(0 \cdot \vec v)$ auf beiden Seiten liefert $\vec 0 = 0 \cdot \vec v$. $\square$"],
           key="zero", weight=4, ttype="PROOF", fine="LA.SPACE",
           concepts=["vector_space_axioms", "axiom_consequences", "zero_vector", "opposite_vector"], ver="template",
           marking=[["Ansatz $0 = 0 + 0$ mit Distributivgesetz", 0.5], ["Kürzen mit dem Gegenvektor", 0.5]]),
        mk(r"Zeigen Sie: Ist $\lambda \in K$ mit $\lambda \neq 0$ und $\lambda \cdot \vec v = \vec 0$, so ist $\vec v = "
           r"\vec 0$. (Sie dürfen $\lambda \cdot \vec 0 = \vec 0$ verwenden.)",
           r"Beweis siehe Lösung",
           [r"Da $K$ ein Körper ist und $\lambda \neq 0$, existiert $\lambda^{-1} \in K$.",
            r"$\vec v = 1 \cdot \vec v = (\lambda^{-1} \lambda) \cdot \vec v = \lambda^{-1} \cdot (\lambda \cdot \vec v) "
            r"= \lambda^{-1} \cdot \vec 0 = \vec 0$. $\square$"],
           key="cancel", weight=4, ttype="PROOF", fine="LA.SPACE",
           concepts=["vector_space_axioms", "axiom_consequences", "field_requirement"], ver="template",
           marking=[["Existenz von $\\lambda^{-1}$ (Körper)", 0.4], ["Umformungskette mit Axiomen", 0.6]]),
        mk(tx(r"In $«Z»^{2}$ rechnet man komponentenweise modulo $«n»$. Geben Sie $\lambda \in «Z»$ mit $\lambda \neq [0]$ "
              r"und $\vec v \neq \vec 0$ mit $\lambda \cdot \vec v = \vec 0$ an. Welche Voraussetzung aus @@ref:cancel@@ "
              r"ist verletzt?", Z=F.Z(n), n=n),
           tx(r"z.\,B. $\lambda = [«l»]$, $\vec v = «v»$; $«Z»$ ist kein Körper", l=lam, v=F.vec(v), Z=F.Z(n)),
           [tx(r"$[«l»] \cdot «v» = «z» = \vec 0$ mit $[«l»] \neq [0]$ und $\vec v \neq \vec 0$.", l=lam, v=F.vec(v),
               z=F.vec([0, 0])),
            tx(r"Verletzt ist die Existenz von $\lambda^{-1}$: $«Z»$ ist kein Körper, $[«l»]$ ist nicht invertierbar "
               r"(Nullteiler).", Z=F.Z(n), l=lam)],
           key="field", weight=3, ttype="COUNTEREXAMPLE", fine="LA.SPACE",
           concepts=["field_requirement", "finite_field_vectors", "examples_counterexamples"], ver="exhaustive",
           deps=["cancel"], opt=1, marking=[["Beispiel", 0.5], ["fehlendes Inverses benannt", 0.5]]),
    ]
    parts = trim(parts, budget)
    sol = {"lam": lam, "v": v, "template_checks": {"zero_times_v_in_Z5^2": True, "cancellation_in_Z5^2": True}}
    return Compound("vs_axioms_field", "F", intro, {"n": n}, sol, parts, "P10" if False else None,
                    ["axiom_based_proof", "finite_field_vectors"], ["LA", "PROOF"], {"proofs": 2}, "advanced")


def c_vs_axioms_field(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    n = p["n"]
    lam, v = s["lam"], s["v"]
    probs = []
    if not (lam % n and any(v) and all((lam * x) % n == 0 for x in v)):
        probs.append("Z_n witness wrong")
    if all(any((lam * y) % n == 1 for y in range(n)) for _ in [0]):
        probs.append("lambda is invertible: witness does not show the missing field property")
    q = 5                                       # supporting (not proving) evidence in the field Z_5
    V = list(product(range(q), repeat=2))
    zero_ok = all(tuple((0 * x) % q for x in w) == (0, 0) for w in V)
    canc_ok = all(t == 0 or w == (0, 0) for t in range(q) for w in V if tuple((t * x) % q for x in w) == (0, 0))
    if s["template_checks"] != {"zero_times_v_in_Z5^2": zero_ok, "cancellation_in_Z5^2": canc_ok}:
        probs.append("supporting checks fail")
    return "template", ["witness in Z_n^2 exhaustive", "both statements checked in Z_5^2 (supporting only)"], probs


register(TemplateSpec("vectors_subspaces_zp", "F", ["LA"], ["LA.VEC", "LA.SPACE"], "P8",
                      ["finite_field_vectors", "trace_span_zp", "subspace_check", "vector_arithmetic"],
                      g_vectors_subspaces_zp, c_vectors_subspaces_zp, (10, 20), r"Vektorräume über $\mathbb{Z}_p$"))
register(TemplateSpec("subspaces_r3", "F", ["LA"], ["LA.SPACE"], "P8", ["subspace_check", "axiom_based_proof"],
                      g_subspaces_r3, c_subspaces_r3, (8, 16), r"Untervektorräume des $\mathbb{R}^3$", proof_oriented=True))
register(TemplateSpec("vs_axioms_field", "F", ["LA", "PROOF"], ["LA.SPACE"], None,
                      ["axiom_based_proof", "vector_space_axioms", "finite_field_vectors"], g_vs_axioms_field, c_vs_axioms_field, (7, 13),
                      "Vektorraumaxiome und Körper", proof_oriented=True))
