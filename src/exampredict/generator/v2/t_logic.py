"""Family G (LOGIC, SETS): power set of a set with a nested element, quantifier negation, set operations,
divisor sets -> predicate -> negation -> set (P9). All finite; every claimed truth value is stored as a
structured statement and re-evaluated by the checker on the reconstructed sets."""
from __future__ import annotations

import random
from itertools import combinations

from exampredict.generator.model import tx
from exampredict.generator.v2 import fmt as F
from exampredict.generator.v2.core import Compound, TemplateSpec, mk, register, trim


def _pset(items) -> list[frozenset]:
    items = list(items)
    return [frozenset(c) for k in range(len(items) + 1) for c in combinations(items, k)]


def _key(x) -> tuple:
    return (1, len(x), sorted(map(str, x))) if isinstance(x, frozenset) else (0, x, [])


def _settex(x) -> str:
    if isinstance(x, frozenset):
        return r"\emptyset" if not x else r"\{" + ", ".join(_settex(y) for y in sorted(x, key=_key)) + r"\}"
    return str(x)


def _items_json(items) -> list:
    return [sorted(x) if isinstance(x, frozenset) else x for x in items]


def _items_back(js) -> list:
    return [frozenset(x) if isinstance(x, list) else x for x in js]


def _eval_stmt(st: list, M: frozenset) -> bool:
    """['in', x] -> x in M; ['sub', [..]] -> set subset of M; ['pin', [..]] -> set in P(M) (= subset);
    ['pin_set', [[..]]] -> {set} in P(M). Elements given as int or list (= nested set)."""
    op, arg = st
    conv = (lambda e: frozenset(e) if isinstance(e, list) else e)
    if op == "in":
        return conv(arg) in M
    if op in ("sub", "pin"):
        return frozenset(conv(e) for e in arg) <= M
    raise ValueError(op)


# --------------------------------------------------------------------------- power set with a nested element
def g_power_set_nested(rng: random.Random, budget: int) -> Compound:
    b0, b1 = sorted(rng.sample(range(1, 8), 2))
    inner = frozenset({b0, b1})
    extra = rng.choice([x for x in range(1, 9) if x not in (b0, b1)])
    items = sorted([b0, extra], key=_key) + [inner]
    M = frozenset(items)
    P = sorted(_pset(items), key=lambda s: (len(s), sorted(map(_key, s))))
    Mtex = r"\{" + ", ".join(_settex(x) for x in items) + r"\}"
    I = _settex(inner)
    stmts = [
        (["in", b0], rf"{b0} \in M"),
        (["in", b1], rf"{b1} \in M"),
        (["sub", [b0, b1]], rf"{I} \subseteq M"),
        (["sub", [sorted(inner)]], rf"\{{{I}\}} \subseteq M"),
    ]
    rng.shuffle(stmts)
    truth = [_eval_stmt(s, M) for s, _ in stmts]
    why = {
        f"in{b0}": tx(r"$«a» \in M$ ist wahr: $«a»$ steht direkt in $M$.", a=b0),
        f"in{b1}": tx(r"$«b» \in M$ ist falsch: $«b»$ ist nur Element des Elements $«I»$, nicht von $M$ selbst.",
                      b=b1, I=I),
        "sub_inner": tx(r"$«I» \subseteq M$ ist falsch, da $«b» \in «I»$, aber $«b» \notin M$.", I=I, b=b1),
        "sub_set": tx(r"$\{«I»\} \subseteq M$ ist wahr, da das einzige Element $«I»$ in $M$ liegt.", I=I),
    }
    wkey = lambda s: (f"in{s[1]}" if s[0] == "in" else "sub_inner" if s[1] == [b0, b1] else "sub_set")  # noqa: E731
    intro = tx(r"Es sei $M := «M»$.", M=Mtex)
    q_pin = [["pin", [b0, b1]], ["pin", [sorted(inner)]]]
    t_pin = [_eval_stmt(s, M) for s in q_pin]
    parts = [
        mk(r"Wie viele Elemente hat $M$? Zählen Sie sie einzeln auf.",
           f"$|M| = {len(items)}$, nämlich $" + ",\\ ".join(_settex(x) for x in items) + "$",
           [tx(r"$M$ hat genau $«n»$ Elemente; die Menge $«I»$ zählt als EIN Element von $M$.", n=len(items), I=I)],
           key="count", weight=1, ttype="COMPUTE", fine="SETS.POWER", concepts=["set_cardinality"], ver="exhaustive",
           marking=[["Anzahl mit Aufzählung", 1.0]]),
        mk(r"Entscheiden Sie (mit kurzer Begründung), welche Aussagen wahr sind: $" + r"$;\quad $".join(
            t for _, t in stmts) + "$.",
           "; ".join(f"${t}$: " + ("wahr" if v else "falsch") for (_, t), v in zip(stmts, truth)),
           [why[wkey(s)] for s, _ in stmts],
           key="membership", weight=2, ttype="TRUE_FALSE", fine="SETS.POWER", concepts=["set_membership", "subset"],
           ver="exhaustive", marking=[["je Aussage Entscheidung mit Begründung", 1.0]]),
        mk(r"Bestimmen Sie die Potenzmenge $\mathcal{P}(M)$ und ihre Mächtigkeit.",
           r"$|\mathcal{P}(M)| = " + str(len(P)) + r"$, \[ \mathcal{P}(M) = \{" + r",\ ".join(_settex(s) for s in P)
           + r"\} \]",
           [tx(r"Nach @@ref:count@@ ist $|M| = «n»$, also $|\mathcal{P}(M)| = 2^{«n»} = «p»$. Teilmengen nach Größe "
               r"aufzählen:", n=len(items), p=len(P)),
            r"\[ \mathcal{P}(M) = \{" + r",\ ".join(_settex(s) for s in P) + r"\} \]"],
           key="powerset", weight=3, ttype="COMPUTE", fine="SETS.POWER", concepts=["power_set"], ver="exhaustive",
           deps=["count"], marking=[["Mächtigkeit $2^{|M|}$", 0.3], ["alle Teilmengen", 0.7]]),
        mk(tx(r"Gilt $«I» \in \mathcal{P}(M)$? Gilt $\{«I»\} \in \mathcal{P}(M)$?", I=I),
           tx(r"$«I» \in \mathcal{P}(M)$: «a»; $\{«I»\} \in \mathcal{P}(M)$: «b»", I=I,
              a="wahr" if t_pin[0] else "falsch", b="wahr" if t_pin[1] else "falsch"),
           [r"$X \in \mathcal{P}(M) \Leftrightarrow X \subseteq M$; mit @@ref:membership@@: "
            + tx(r"$«I» \not\subseteq M$, aber $\{«I»\} \subseteq M$.", I=I)],
           key="nested", weight=2, ttype="EXPLAIN", fine="SETS.POWER", concepts=["power_set", "subset"],
           ver="exhaustive", deps=["membership", "powerset"], opt=1,
           marking=[["erste Aussage", 0.5], ["zweite Aussage", 0.5]]),
    ]
    parts = trim(parts, budget)
    sol = {"n": len(items), "powerset": [_items_json(s) for s in P], "statements": [s for s, _ in stmts],
           "truth": truth, "pin": q_pin, "pin_truth": t_pin}
    return Compound("power_set_nested", "G", intro, {"items": _items_json(items)}, sol, parts, None,
                    ["power_set"], ["SETS"], {"n": len(items)}, "medium")


def c_power_set_nested(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    items = _items_back(p["items"])
    M = frozenset(items)
    probs = []
    if len(M) != s["n"]:
        probs.append("cardinality wrong")
    claimed = {frozenset(_items_back(x)) for x in s["powerset"]}
    brute = {frozenset(e for i, e in enumerate(items) if mask >> i & 1) for mask in range(2 ** len(items))}
    if claimed != brute or len(s["powerset"]) != len(brute):
        probs.append("power set wrong")
    if [_eval_stmt(st, M) for st in s["statements"]] != s["truth"] or len(set(s["truth"])) < 2:
        probs.append("membership truth values wrong")
    if [_eval_stmt(st, M) for st in s["pin"]] != s["pin_truth"]:
        probs.append("power-set membership wrong")
    return "exhaustive", ["power set by bit masks", "every membership/subset statement re-evaluated"], probs


# --------------------------------------------------------------------------- quantifier negation
def g_quantifier_negation(rng: random.Random, budget: int) -> Compound:
    n = rng.choice([6, 8, 10, 12])
    M = list(range(1, n + 1))
    kind = rng.choice(["forall_exists", "exists_forall", "forall_impl"])
    k = d = None
    if kind == "forall_exists":                     # for all x there is y with x + y = n + 1 ... (true)
        k = rng.choice([n + 1, n + 2])
        stmt = tx(r"\forall x \in M\; \exists y \in M\colon x + y = «k»", k=k)
        neg = tx(r"\exists x \in M\; \forall y \in M\colon x + y \neq «k»", k=k)
        truth = all(any(x + y == k for y in M) for x in M)
        wit = next((x for x in M if not any(x + y == k for y in M)), None)
        just = (tx(r"wahr: zu $x$ wählt man $y := «k» - x \in M$.", k=k) if truth else
                tx(r"falsch: für $x = «w»$ wäre $y = «k» - «w» = «r» \notin M$.", w=wit, k=k, r=k - wit))
    elif kind == "exists_forall":
        d = rng.choice([2, 3])
        stmt = tx(r"\exists x \in M\; \forall y \in M\colon x \cdot y \text{ ist durch } «d» \text{ teilbar}", d=d)
        neg = tx(r"\forall x \in M\; \exists y \in M\colon x \cdot y \text{ ist nicht durch } «d» \text{ teilbar}", d=d)
        truth = any(all(x * y % d == 0 for y in M) for x in M)
        wit = next((x for x in M if x % d == 0), None)
        just = tx(r"wahr: $x = «w»$ ist durch $«d»$ teilbar, also auch jedes $«w» \cdot y$.", w=wit, d=d)
    else:
        d = rng.choice([2, 3, 4])
        stmt = tx(r"\forall x \in M\colon (x^{2} \text{ gerade} \Rightarrow «d» \mid x)", d=d)
        neg = tx(r"\exists x \in M\colon (x^{2} \text{ gerade} \wedge «d» \nmid x)", d=d)
        truth = all(x * x % 2 or x % d == 0 for x in M)
        wit = next((x for x in M if x * x % 2 == 0 and x % d), None)
        just = ("wahr: aus $x^{2}$ gerade folgt $x$ gerade, also $2 \\mid x$." if truth else
                tx(r"falsch: Gegenbeispiel $x = «w»$: $«w»^{2} = «s»$ ist gerade, aber $«d» \nmid «w»$.", w=wit,
                   s=wit * wit, d=d))
    intro = tx(r"Es sei $M := «M»$ und $A$ die Aussage \[ A\colon\quad «S». \]", M=F.set_of(M), S=stmt)
    parts = [
        mk(r"Bilden Sie die Negation $\neg A$ so, dass das Zeichen $\neg$ nicht mehr vor einem Quantor steht.",
           r"$\neg A\colon\; " + neg + "$",
           [r"Regeln $\neg \forall x\colon P(x) \Leftrightarrow \exists x\colon \neg P(x)$ und $\neg \exists x\colon "
            r"P(x) \Leftrightarrow \forall x\colon \neg P(x)$, außerdem $\neg (P \Rightarrow Q) \Leftrightarrow "
            r"P \wedge \neg Q$: $\neg A\colon\; " + neg + "$."],
           key="negate", weight=2, ttype="FORMALIZE", fine="LOGIC.PRED", concepts=["quantifier_negation"], ver="exact",
           marking=[["Quantoren getauscht", 0.5], ["Aussageform korrekt negiert", 0.5]]),
        mk(r"Ist $A$ wahr oder falsch? Begründen Sie Ihre Antwort.", "wahr" if truth else "falsch", [just],
           key="truth", weight=2, ttype="TRUE_FALSE", fine="LOGIC.PRED", concepts=["quantifier_truth"],
           ver="exhaustive", marking=[["Entscheidung", 0.4], ["Begründung/Gegenbeispiel", 0.6]]),
    ]
    parts = trim(parts, budget)
    sol = {"truth": truth, "witness": wit}
    return Compound("quantifier_negation", "G", intro, {"n": n, "kind": kind, "k": k, "d": d}, sol, parts, "P9",
                    ["quantifier_negation"], ["LOGIC"], {"n": n}, "medium")


def c_quantifier_negation(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    n, kind, k, d = p["n"], p["kind"], p["k"], p["d"]
    M = range(1, n + 1)
    if kind == "forall_exists":
        truth = all(any(x + y == k for y in M) for x in M)
    elif kind == "exists_forall":
        truth = any(all((x * y) % d == 0 for y in M) for x in M)
    else:
        truth = all(not (x * x % 2 == 0) or x % d == 0 for x in M)
    probs = [] if truth == s["truth"] else ["truth value wrong"]
    w = s["witness"]
    if kind == "forall_exists":
        ok = w is None if truth else (w in M and not any(w + y == k for y in M))
    elif kind == "exists_forall":
        ok = truth and w in M and all((w * y) % d == 0 for y in M)
    else:
        ok = w is None if truth else (w in M and w * w % 2 == 0 and w % d != 0)
    if not ok:
        probs.append("witness / counterexample wrong")
    return "exhaustive", [f"all (x, y) in M x M (|M| = {n})", "witness / counterexample re-checked"], probs


# --------------------------------------------------------------------------- set operations
def g_set_operations(rng: random.Random, budget: int) -> Compound:
    n = rng.choice([8, 9, 10])
    U = list(range(1, n + 1))
    k = rng.choice([2, 3])
    A = frozenset(x for x in U if x % k == 0)
    B = frozenset(rng.sample(U, rng.randint(3, n - 3)))
    if not (A & B and A - B and B - A):
        return g_set_operations(rng, budget)
    cap, cup, dAB = A & B, A | B, A - B
    comp, sym = frozenset(U) - A, (A - B) | (B - A)
    intro = tx(r"Es seien $M := «U»$, $A := \{ x \in M \mid «k» \mid x \}$ und $B := «B»$.", U=F.set_of(U), k=k,
               B=F.set_of(B))
    parts = [
        mk(r"Geben Sie $A$ in aufzählender Form an und bestimmen Sie $A \cap B$, $A \cup B$ und $A \setminus B$.",
           "$A = " + F.set_of(A) + r"$, $A \cap B = " + F.set_of(cap) + r"$, $A \cup B = " + F.set_of(cup)
           + r"$, $A \setminus B = " + F.set_of(dAB) + "$",
           ["$A = " + F.set_of(A) + r"$; $A \cap B = " + F.set_of(cap) + r"$; $A \cup B = " + F.set_of(cup)
            + r"$; $A \setminus B = " + F.set_of(dAB) + "$."],
           key="basic", weight=3, ttype="COMPUTE", fine="SETS.OPS", concepts=["set_operations"], ver="exhaustive",
           marking=[["$A$", 0.25], ["Durchschnitt", 0.25], ["Vereinigung", 0.25], ["Differenz", 0.25]]),
        mk(r"Bestimmen Sie $M \setminus A$ und $(A \setminus B) \cup (B \setminus A)$.",
           r"$M \setminus A = " + F.set_of(comp) + r"$, $(A \setminus B) \cup (B \setminus A) = " + F.set_of(sym) + "$",
           [r"$B \setminus A = " + F.set_of(B - A) + r"$, mit @@ref:basic@@: $(A \setminus B) \cup (B \setminus A) = "
            + F.set_of(sym) + r"$; $M \setminus A = " + F.set_of(comp) + "$."],
           key="derived", weight=2, ttype="COMPUTE", fine="SETS.OPS", concepts=["set_operations"], ver="exhaustive",
           deps=["basic"], opt=1, marking=[["Komplement", 0.5], ["symmetrische Differenz", 0.5]]),
    ]
    parts = trim(parts, budget)
    sol = {"A": sorted(A), "cap": sorted(cap), "cup": sorted(cup), "diffAB": sorted(dAB), "comp": sorted(comp),
           "sym": sorted(sym)}
    return Compound("set_operations", "G", intro, {"U": U, "k": k, "B": sorted(B)}, sol, parts, None,
                    ["set_operations"], ["SETS"], {"n": n}, "easy")


def c_set_operations(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    U, B = set(p["U"]), set(p["B"])
    A = {x for x in U if x % p["k"] == 0}
    probs = []
    if set(s["A"]) != A or set(s["cap"]) != A & B or set(s["cup"]) != A | B or set(s["diffAB"]) != A - B:
        probs.append("basic set operations wrong")
    if set(s["comp"]) != U - A or set(s["sym"]) != A ^ B:
        probs.append("complement/symmetric difference wrong")
    return "exhaustive", ["sets recomputed from their definitions"], probs


# --------------------------------------------------------------------------- P9 divisor sets
def g_divisor_sets_predicate(rng: random.Random, budget: int) -> Compound:
    n = rng.choice([24, 30, 36, 40, 42, 48])
    k = rng.choice([x for x in range(2, 8) if n % x == 0])
    mode = rng.choice(["or", "gt"])
    T = [x for x in range(1, n + 1) if n % x == 0]
    if mode == "or":
        S = [x for x in T if x % k == 0 or k % x == 0]
        words = tx(r"„$x$ ist ein Teiler von $«n»$, der $«k»$ teilt oder durch $«k»$ teilbar ist“", n=n, k=k)
        form = tx(r"x \mid «n» \wedge (x \mid «k» \vee «k» \mid x)", n=n, k=k)
        neg = tx(r"x \nmid «n» \vee (x \nmid «k» \wedge «k» \nmid x)", n=n, k=k)
    else:
        S = [x for x in T if x > k * k]
        words = tx(r"„$x$ ist ein Teiler von $«n»$ und größer als $«k»^{2}$“", n=n, k=k)
        form = tx(r"x \mid «n» \wedge x > «kk»", n=n, kk=k * k)
        neg = tx(r"x \nmid «n» \vee x \le «kk»", n=n, kk=k * k)
    comp = [x for x in T if x not in S]
    intro = tx(r"Es sei $T_{«n»} := \{ x \in \mathbb{N} \mid x \mid «n» \}$ und $P(x)$ die Aussageform «w» "
               r"($x \in \mathbb{N}$).", n=n, w=words)
    parts = [
        mk(tx(r"Bestimmen Sie $T_{«n»}$ in aufzählender Form.", n=n), "$T_{" + str(n) + "} = " + F.set_of(T) + "$",
           [tx(r"Teilerpaare $d \cdot \tfrac{«n»}{d}$ durchgehen: $T_{«n»} = «S»$.", n=n, S=F.set_of(T))],
           key="divisors", weight=2, ttype="COMPUTE", fine="DIV.BASIC", concepts=["divisor_set"], ver="exhaustive",
           marking=[["alle Teiler", 1.0]]),
        mk(r"Formalisieren Sie $P(x)$ mit den Zeichen $\mid$, $\wedge$, $\vee$ (bzw. Vergleichen).",
           "$P(x) :\\Leftrightarrow " + form + "$",
           ["$P(x) :\\Leftrightarrow " + form + "$."],
           key="predicate", weight=1, ttype="FORMALIZE", fine="LOGIC.PRED", concepts=["predicate"], ver="exact",
           marking=[["korrekte Formalisierung", 1.0]]),
        mk(r"Negieren Sie $P(x)$ formal (ohne $\neg$ vor Klammern).", r"$\neg P(x) \Leftrightarrow " + neg + "$",
           [r"De Morgan auf die Formel aus @@ref:predicate@@: $\neg P(x) \Leftrightarrow " + neg + "$."],
           key="negate", weight=2, ttype="FORMALIZE", fine="LOGIC.PRED", concepts=["negation"], ver="exact",
           deps=["predicate"], opt=1, marking=[["korrekte Negation", 1.0]]),
        mk(r"Bestimmen Sie $S := \{ x \in \mathbb{N} \mid P(x) \}$ in aufzählender Form.",
           "$S = " + F.set_of(S) + "$",
           [tx(r"Nur Teiler aus @@ref:divisors@@ kommen in Frage; davon erfüllen $«S»$ die Bedingung (nicht: $«C»$).",
               S=F.set_of(S), C=F.set_of(comp))],
           key="result", weight=2, ttype="COMPUTE", fine="DIV.BASIC", concepts=["divisor_set"], ver="exhaustive",
           deps=["divisors"], marking=[["richtige Auswahl", 1.0]]),
    ]
    parts = trim(parts, budget)
    sol = {"divisors": T, "S": S}
    return Compound("divisor_sets_predicate", "G", intro, {"n": n, "k": k, "mode": mode}, sol, parts, "P9",
                    ["divisor_set"], ["DIV", "LOGIC"], {"n": n, "divisors": len(T)}, "easy")


def c_divisor_sets_predicate(p: dict, s: dict) -> tuple[str, list[str], list[str]]:
    n, k = p["n"], p["k"]
    T = [x for x in range(1, n + 1) if n % x == 0]
    S = [x for x in T if x % k == 0 or k % x == 0] if p["mode"] == "or" else [x for x in T if x > k * k]
    probs = []
    if s["divisors"] != T:
        probs.append("divisor set wrong")
    if s["S"] != S or not S:
        probs.append("predicate set wrong")
    return "exhaustive", [f"all divisors of {n} tested against the predicate"], probs


register(TemplateSpec("power_set_nested", "G", ["SETS"], ["SETS.POWER"], None, ["element_vs_subset", "cardinality"], g_power_set_nested,
                      c_power_set_nested, (4, 9), "Mengen und Potenzmenge"))
register(TemplateSpec("quantifier_negation", "G", ["LOGIC"], ["LOGIC.PRED"], "P9",
                      ["quantifier_negation", "predicate_evaluation"],
                      g_quantifier_negation, c_quantifier_negation, (3, 6), "Quantoren und Negation"))
register(TemplateSpec("set_operations", "G", ["SETS"], ["SETS.OPS"], None, ["set_operations"], g_set_operations,
                      c_set_operations, (3, 7), "Mengenoperationen"))
register(TemplateSpec("divisor_sets_predicate", "G", ["DIV", "LOGIC"], ["DIV.BASIC", "LOGIC.PRED"], "P9",
                      ["divisor_set", "predicate_evaluation", "logic_equivalence_transform"], g_divisor_sets_predicate, c_divisor_sets_predicate, (4, 9),
                      "Teilermengen und Aussageformen"))
