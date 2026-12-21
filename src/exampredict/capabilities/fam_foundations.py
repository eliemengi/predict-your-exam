"""Task families on mathematical foundations: propositional logic, relations, sets, word languages, Landau
notation and grammar classification (locale: de). Builders construct claims; checkers re-derive them with
independent methods (SymPy satisfiability, Warshall matrices, bitmasks, Thompson automata, SymPy limits,
sentential-form search)."""
from __future__ import annotations

import itertools
import random
from fractions import Fraction
from typing import Any

from exampredict.capabilities import asymptotics as AS
from exampredict.capabilities import fa_verify as V
from exampredict.capabilities import logic as LG
from exampredict.capabilities import regex as RX
from exampredict.capabilities import relations as RL
from exampredict.capabilities.tasks import (GenerationError, Notation, Part, TaskInstance, check_rubric,
                                            validation_record)

VERSION = "1"


def _fit(items: list[tuple[str, float]], total: int) -> list[tuple[str, int]]:
    s = sum(w for _, w in items)
    pts = [max(1, round(w * total / s)) for _, w in items]
    while sum(pts) > total:
        pts[pts.index(max(pts))] -= 1
    while sum(pts) < total:
        pts[pts.index(min(pts))] += 1
    return [(t, p) for (t, _), p in zip(items, pts) if p > 0]


def _split(total: int, weights: list[float]) -> list[int]:
    s = sum(weights)
    pts = [max(1, int(total * w / s)) for w in weights]
    i = 0
    while sum(pts) < total:
        pts[i % len(pts)] += 1
        i += 1
    while sum(pts) > total:
        pts[pts.index(max(pts))] -= 1
    return pts


def _set_tex(xs) -> str:
    xs = list(xs)
    return r"\{" + ", ".join(str(x) for x in xs) + r"\}" if xs else r"\emptyset"


# =========================================================================== propositional logic
_SOUND = ["imp_elim", "contra", "demorgan_and", "demorgan_or", "iff_split", "distrib_and", "distrib_or", "curry"]
_MISTAKE = ["converse", "inverse", "bad_demorgan", "bad_curry"]


def _rewrite(f: LG.Formula, rule: str) -> LG.Formula | None:
    k = f[0]
    if rule == "imp_elim" and k == "imp":
        return LG.disj(LG.neg(f[1]), f[2])
    if rule == "contra" and k == "imp":
        return LG.imp(LG.neg(f[2]), LG.neg(f[1]))
    if rule == "demorgan_and" and k == "not" and f[1][0] == "and":
        return LG.disj(LG.neg(f[1][1]), LG.neg(f[1][2]))
    if rule == "demorgan_or" and k == "not" and f[1][0] == "or":
        return LG.conj(LG.neg(f[1][1]), LG.neg(f[1][2]))
    if rule == "iff_split" and k == "iff":
        return LG.conj(LG.imp(f[1], f[2]), LG.imp(f[2], f[1]))
    if rule == "distrib_and" and k == "and" and f[2][0] == "or":
        return LG.disj(LG.conj(f[1], f[2][1]), LG.conj(f[1], f[2][2]))
    if rule == "distrib_or" and k == "or" and f[2][0] == "and":
        return LG.conj(LG.disj(f[1], f[2][1]), LG.disj(f[1], f[2][2]))
    if rule == "curry" and k == "imp" and f[1][0] == "and":
        return LG.imp(f[1][1], LG.imp(f[1][2], f[2]))
    if rule == "converse" and k == "imp":
        return LG.imp(f[2], f[1])
    if rule == "inverse" and k == "imp":
        return LG.imp(LG.neg(f[1]), LG.neg(f[2]))
    if rule == "bad_demorgan" and k == "not" and f[1][0] in ("and", "or"):
        op = LG.conj if f[1][0] == "and" else LG.disj
        return op(LG.neg(f[1][1]), LG.neg(f[1][2]))
    if rule == "bad_curry" and k == "imp" and f[1][0] == "and":
        return LG.conj(LG.imp(f[1][1], f[2]), LG.imp(f[1][2], f[2]))
    return None


def _random_formula(rng: random.Random, vars_: list[str], depth: int) -> LG.Formula:
    if depth == 0:
        v = LG.var(rng.choice(vars_))
        return LG.neg(v) if rng.random() < 0.25 else v
    op = rng.choice(["and", "or", "imp", "imp", "iff", "not"])
    if op == "not":
        inner = _random_formula(rng, vars_, depth - 1)
        if inner[0] in ("and", "or"):
            return LG.neg(inner)
        return _random_formula(rng, vars_, depth)
    return (op, _random_formula(rng, vars_, depth - 1), _random_formula(rng, vars_, depth - 1))


def _tt_key(f: LG.Formula, vars_: list[str]) -> tuple:
    return tuple(LG.evaluate(f, dict(zip(vars_, vals))) for vals in itertools.product((True, False), repeat=len(vars_)))


def logic_fingerprint(f: LG.Formula, g: LG.Formula) -> tuple:
    vs = sorted(set(LG.variables(f)) | set(LG.variables(g)))
    best = None
    for perm in itertools.permutations(vs):
        ren = dict(zip(vs, perm))
        key = (_tt_key(_ren(f, ren), vs), _tt_key(_ren(g, ren), vs))
        key = tuple(sorted(key))
        best = key if best is None or key < best else best
    return ("logic", len(vs), best)


def _ren(f: LG.Formula, ren: dict[str, str]) -> LG.Formula:
    if f[0] == "var":
        return LG.var(ren[f[1]])
    return (f[0], *(_ren(x, ren) for x in f[1:]))


def build_logic(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    total = spec.get("points") or 6
    vars_ = ["A", "B", "C"]
    pairs = []
    for want in (True, False):
        for _ in range(3000):
            f = _random_formula(rng, vars_, 2)
            if len(LG.variables(f)) != 3:
                continue
            rule = rng.choice(_SOUND if want else _MISTAKE)
            g = _rewrite(f, rule)
            if g is None:
                continue
            same = _tt_key(f, vars_) == _tt_key(g, vars_)
            if same != want:
                continue
            if len(set(_tt_key(f, vars_))) < 2:        # no tautologies / contradictions
                continue
            fp = logic_fingerprint(f, g)
            if fp in avoid or any(fp == p[3] for p in pairs):
                continue
            pairs.append((f, g, want, fp))
            break
        else:
            raise GenerationError("no logic pair")
    rng.shuffle(pairs)
    sem = {"pairs": [{"f": LG.to_dict(f), "g": LG.to_dict(g), "equivalent": eq} for f, g, eq, _ in pairs],
           "vars": vars_}
    return _render_logic(sem, pairs, total, nt)


def _from_dict(d) -> LG.Formula:
    if d[0] == "var":
        return LG.var(d[1])
    return (d[0], *(_from_dict(x) for x in d[1:]))


def _render_logic(sem: dict, pairs, total: int, nt: Notation) -> TaskInstance:
    W, F = nt.true_false
    vars_ = sem["vars"]
    pts = _split(total, [1, 1])
    parts = []
    for i, ((f, g, eq, _), p) in enumerate(zip(pairs, pts)):
        cols = [x for x in LG.subformulas(f)] + [x for x in LG.subformulas(g) if x not in LG.subformulas(f)]
        rows = LG.truth_table(cols, vars_)
        head = " & ".join(f"${v}$" for v in vars_) + " & " + " & ".join(f"${LG.to_latex(c)}$" for c in cols)
        body = []
        idx_f, idx_g = cols.index(f), cols.index(g)
        diff_rows = []
        for r in rows:
            vals = [W if r["env"][v] else F for v in vars_] + [W if x else F for x in r["values"]]
            if r["values"][idx_f] != r["values"][idx_g]:
                diff_rows.append(r["env"])
            body.append(" & ".join(vals) + r" \\")
        tab = (r"{\small\begin{tabular}{" + "c" * len(vars_) + "|" + "c" * len(cols) + "}" + head + r" \\ \hline " +
               "\n".join(body) + r"\end{tabular}}")
        if eq:
            concl = (rf"Die Spalten von ${LG.to_latex(f)}$ und ${LG.to_latex(g)}$ stimmen in allen "
                     r"$8$ Zeilen überein, also sind die Aussagen äquivalent.")
        else:
            env = diff_rows[0]
            assign = ", ".join(f"${v} = {W if env[v] else F}$" for v in vars_)
            concl = (rf"Die Spalten unterscheiden sich, z.B. für {assign}: dort ist ${LG.to_latex(f)}$ "
                     rf"{'wahr' if LG.evaluate(f, env) else 'falsch'}, ${LG.to_latex(g)}$ aber "
                     rf"{'wahr' if LG.evaluate(g, env) else 'falsch'}. Also sind die Aussagen nicht äquivalent.")
        sol = r"\begin{center}\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{" + tab + r"}\end{center}" + concl
        parts.append(Part("ab"[i], p, rf"${LG.to_latex(f)}$ \quad und \quad ${LG.to_latex(g)}$", sol,
                          _fit([("Wahrheitstafel korrekt", 2), ("richtige Schlussfolgerung", 1)], p),
                          5.5, "truth_table_equivalence"))
    intro = (rf"Prüfen Sie jeweils mit Hilfe einer Wahrheitstafel (Werte ${W}$/${F}$), ob die beiden Aussagen "
             r"äquivalent sind. Geben Sie bei Nicht-Äquivalenz eine Belegung an, für die sich die Wahrheitswerte "
             r"unterscheiden.")
    return TaskInstance("logic_equivalence", VERSION, "Aussagenlogik", intro, parts, sem,
                        fingerprints={"logic": [repr(p[3]) for p in pairs]})


def check_logic(ti: TaskInstance) -> dict:
    checks = []
    for i, pr in enumerate(ti.semantic["pairs"]):
        f, g = _from_dict(pr["f"]), _from_dict(pr["g"])
        eq, model = LG.check_equivalence(f, g)
        checks.append({"check": f"pair {i + 1}: equivalence claim (SymPy satisfiability of ¬(f⇔g))",
                       "ok": eq == pr["equivalent"]})
        if not eq:
            checks.append({"check": f"pair {i + 1}: counterexample separates (SymPy evaluation)",
                           "ok": LG.check_row(f, model) != LG.check_row(g, model)})
        rows = LG.truth_table([f, g], ti.semantic["vars"])
        ok_rows = all(LG.check_row(f, r["env"]) == r["values"][0] and LG.check_row(g, r["env"]) == r["values"][1]
                      for r in rows)
        checks.append({"check": f"pair {i + 1}: all 8 truth-table rows (SymPy substitution)", "ok": ok_rows})
    for p in ti.parts:
        rb = check_rubric(p)
        checks.append({"check": f"rubric part {p.label}", "ok": not rb, "problems": rb})
    return validation_record("exact", checks)


# =========================================================================== relations
def relation_fingerprint(A: list[int], R: set) -> tuple:
    best = None
    for perm in itertools.permutations(A):
        ren = dict(zip(A, perm))
        key = (len(A), tuple(sorted((ren[a], ren[b]) for a, b in R)))
        best = key if best is None or key < best else best
    return ("relation", best)


def build_relation(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    total = spec.get("points") or 6
    n = spec.get("size") or 4
    A = list(range(1, n + 1))
    allp = [(a, b) for a in A for b in A]
    for _ in range(5000):
        R = set(rng.sample(allp, rng.randint(4, 5)))
        pr = RL.properties(A, R)
        if pr["reflexive"] or sum(pr.values()) > 2 or sum(pr.values()) == 0 and rng.random() < 0.5:
            continue
        E = RL.equivalence_closure(A, R)
        cls = RL.classes(A, E)
        if not 2 <= len(cls) <= 3:
            continue
        fp = relation_fingerprint(A, R)
        if fp in avoid:
            continue
        break
    else:
        raise GenerationError("no relation")
    sem = {"A": A, "R": sorted(R), "properties": pr, "witnesses": RL.property_witnesses(A, R),
           "closure": sorted(E), "classes": cls}
    pa, pb = _split(total, [1, 1])
    rtex = _set_tex(f"({a},{b})" for a, b in sorted(R))
    names = {"reflexive": "reflexiv", "symmetric": "symmetrisch", "transitive": "transitiv",
             "antisymmetric": "antisymmetrisch"}
    lines = []
    w = sem["witnesses"]
    for key in ("reflexive", "symmetric", "transitive", "antisymmetric"):
        if pr[key]:
            lines.append(rf"\item {names[key]}: ja.")
        else:
            if key == "reflexive":
                why = rf"$({w[key][0]},{w[key][0]}) \notin R$"
            elif key == "symmetric":
                x, y = w[key][0]
                why = rf"$({x},{y}) \in R$, aber $({y},{x}) \notin R$"
            elif key == "transitive":
                x, y, z = w[key][0]
                why = rf"$({x},{y}), ({y},{z}) \in R$, aber $({x},{z}) \notin R$"
            else:
                x, y = w[key][0]
                why = rf"$({x},{y}), ({y},{x}) \in R$ mit ${x} \neq {y}$"
            lines.append(rf"\item {names[key]}: nein, denn {why}.")
    sol_a = r"\begin{itemize}" + "".join(lines) + r"\end{itemize}"
    added = sorted(set(E) - R)
    sol_b = (r"Man ergänzt zuerst alle Paare $(x,x)$ (Reflexivität), dann symmetrische Paare und schließt transitiv "
             r"ab, bis sich nichts mehr ändert. Ergebnis: \[R' = " + _set_tex(f"({a},{b})" for a, b in sorted(E)) +
             r".\] Hinzugekommen sind " + _set_tex(f"({a},{b})" for a, b in added) +
             r". Äquivalenzklassen: " + ", ".join("$" + _set_tex(c) + "$" for c in cls) + ".")
    parts = [Part("a", pa, r"Prüfen Sie, ob $R$ reflexiv, symmetrisch, transitiv bzw.\ antisymmetrisch ist. "
                  r"Begründen Sie jede negative Antwort mit einem Gegenbeispiel.", sol_a,
                  _fit([("je Eigenschaft korrekt mit Begründung", 1)] * 2, pa), 4.0, "relation_properties"),
             Part("b", pb, r"Bestimmen Sie die kleinste Äquivalenzrelation $R' \supseteq R$ über $A$ und geben Sie "
                  r"ihre Äquivalenzklassen an.", sol_b,
                  _fit([("Abschluss korrekt", 2), ("Äquivalenzklassen korrekt", 1)], pb), 4.5,
                  "equivalence_closure")]
    intro = rf"Sei $A := {_set_tex(A)}$ und $R := {rtex} \subseteq A \times A$."
    return TaskInstance("relation_closure", VERSION, "Relationen", intro, parts, sem,
                        fingerprints={"relation": [repr(fp)]})


def check_relation(ti: TaskInstance) -> dict:
    s = ti.semantic
    A, R = s["A"], {tuple(p) for p in s["R"]}
    E = {tuple(p) for p in s["closure"]}
    checks = [{"check": "properties (matrix scans)", "ok": RL.check_properties(A, R) == s["properties"]}]
    probs = RL.check_equivalence_closure(A, R, E)
    checks.append({"check": "equivalence closure = Warshall closure of the reflexive-symmetric hull", "ok": not probs,
                   "problems": probs})
    # classes: rows of the closure matrix
    rows = {frozenset(b for b in A if (a, b) in E) for a in A}
    checks.append({"check": "classes = distinct rows of the closure", "ok": rows == {frozenset(c) for c in s["classes"]}})
    w = s["witnesses"]
    ok_w = True
    for k, v in w.items():
        if not s["properties"][k]:
            x = v[0]
            if k == "reflexive":
                ok_w &= (x, x) not in R
            elif k == "symmetric":
                ok_w &= tuple(x) in R and (x[1], x[0]) not in R
            elif k == "transitive":
                ok_w &= (x[0], x[1]) in R and (x[1], x[2]) in R and (x[0], x[2]) not in R
            else:
                ok_w &= (x[0], x[1]) in R and (x[1], x[0]) in R and x[0] != x[1]
    checks.append({"check": "every stated counterexample is valid", "ok": bool(ok_w)})
    for p in ti.parts:
        rb = check_rubric(p)
        checks.append({"check": f"rubric part {p.label}", "ok": not rb, "problems": rb})
    return validation_record("exact", checks)


# =========================================================================== sets
def build_sets(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    total = spec.get("points") or 6
    U = list(range(1, 10))
    for _ in range(2000):
        A = sorted(rng.sample(U, rng.randint(3, 4)))
        Bs = sorted(rng.sample(U, rng.randint(3, 4)))
        C = sorted(rng.sample(U, 3))
        if not set(A) & set(Bs) or set(A) <= set(Bs) or set(Bs) <= set(A):
            continue
        fp = ("sets", tuple(A), tuple(Bs))
        if fp in avoid or ("sets", tuple(Bs), tuple(A)) in avoid:
            continue
        break
    else:
        raise GenerationError("no sets")
    D = sorted(rng.sample(["a", "b", "c"], 2))
    res = {"inter": sorted(set(A) & set(Bs)), "union": sorted(set(A) | set(Bs)), "AminusB": sorted(set(A) - set(Bs)),
           "BminusA": sorted(set(Bs) - set(A)), "complA": sorted(set(U) - set(A)),
           "prod": [[x, y] for x in A[:2] for y in D], "power": RL.power_set(C)}
    sem = {"U": U, "A": A, "B": Bs, "C": C, "D": D, "A2": A[:2], "results": res}
    pa, pb, pc = _split(total, [2, 1, 1.4])
    sol_a = (rf"$A \cap B = {_set_tex(res['inter'])}$, $A \cup B = {_set_tex(res['union'])}$, "
             rf"$A \setminus B = {_set_tex(res['AminusB'])}$, $B \setminus A = {_set_tex(res['BminusA'])}$, "
             rf"$\overline{{A}} = U \setminus A = {_set_tex(res['complA'])}$.")
    prod = ", ".join(f"({x},{y})" for x, y in res["prod"])
    sol_b = rf"$\{{{A[0]},{A[1]}\}} \times \{{{D[0]},{D[1]}\}} = \{{{prod}\}}$ (also $2 \cdot 2 = 4$ Paare)."
    pw = ", ".join(_set_tex(s) for s in res["power"])
    sol_c = rf"$\mathcal{{P}}(C) = \{{{pw}\}}$, also $|\mathcal{{P}}(C)| = 2^3 = 8$."
    parts = [Part("a", pa, r"Bestimmen Sie $A \cap B$, $A \cup B$, $A \setminus B$, $B \setminus A$ sowie das "
                  r"Komplement $\overline{A}$ bezüglich $U$.", sol_a, _fit([("je Menge korrekt", 1)] * 2, pa), 3.0,
                  "set_operations"),
             Part("b", pb, rf"Bestimmen Sie das kartesische Produkt $\{{{A[0]},{A[1]}\}} \times \{{{D[0]},{D[1]}\}}$.",
                  sol_b, [("Produkt korrekt", pb)], 1.8, "cartesian_product"),
             Part("c", pc, r"Bestimmen Sie die Potenzmenge $\mathcal{P}(C)$ und ihre Mächtigkeit.", sol_c,
                  _fit([("alle Teilmengen", 2), ("Mächtigkeit", 1)], pc), 2.5, "power_set")]
    intro = (rf"Sei $U := \{{1, 2, \dots, 9\}}$ sowie $A := {_set_tex(A)}$, $B := {_set_tex(Bs)}$ und "
             rf"$C := {_set_tex(C)}$.")
    return TaskInstance("set_operations", VERSION, "Mengen", intro, parts, sem, fingerprints={"sets": [repr(fp)]})


def check_sets(ti: TaskInstance) -> dict:
    s = ti.semantic
    bit = lambda xs: sum(1 << x for x in xs)                                        # noqa: E731
    unbit = lambda m: [x for x in range(16) if m >> x & 1]                           # noqa: E731
    A, Bm, U = bit(s["A"]), bit(s["B"]), bit(s["U"])
    r = s["results"]
    checks = [{"check": "A∩B", "ok": unbit(A & Bm) == r["inter"]}, {"check": "A∪B", "ok": unbit(A | Bm) == r["union"]},
              {"check": "A\\B", "ok": unbit(A & ~Bm) == r["AminusB"]}, {"check": "B\\A", "ok": unbit(Bm & ~A) == r["BminusA"]},
              {"check": "complement", "ok": unbit(U & ~A) == r["complA"]},
              {"check": "cartesian product (count and members)",
               "ok": sorted(map(tuple, r["prod"])) == sorted(itertools.product(s["A2"], s["D"]))},
              {"check": "power set (bitmask enumeration)", "ok": not RL.check_power_set(s["C"], r["power"])}]
    for p in ti.parts:
        rb = check_rubric(p)
        checks.append({"check": f"rubric part {p.label}", "ok": not rb, "problems": rb})
    return validation_record("exact", checks)


# =========================================================================== word languages (concatenation)
def build_concat(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    total = spec.get("points") or 4
    al = tuple(spec.get("alphabet") or nt.alphabet_letters)
    short = ["".join(t) for n in (1, 2) for t in itertools.product(al, repeat=n)]
    for _ in range(2000):
        L1 = sorted(set([""] + rng.sample(short, 2)), key=lambda w: (len(w), w))
        L2 = sorted(set(rng.sample(short, 2)), key=lambda w: (len(w), w))
        if len(L1) != 3 or len(L2) != 2:
            continue
        c12 = {x + y for x in L1 for y in L2}
        c21 = {y + x for x in L1 for y in L2}
        if len(c12) == 6 and len(c21) == 6:      # want at least one collision somewhere (instructive)
            continue
        fp = ("concat", tuple(L1), tuple(L2))
        if fp in avoid:
            continue
        break
    else:
        raise GenerationError("no concat")
    key = lambda w: (len(w), w)                                                   # noqa: E731
    r12, r21 = sorted(c12, key=key), sorted(c21, key=key)
    plus = sorted({"".join(t) for k in (1, 2, 3, 4) for t in itertools.product(L2, repeat=k) if len("".join(t)) <= 3},
                  key=key)
    sem = {"alphabet": list(al), "L1": L1, "L2": L2, "L1L2": r12, "L2L1": r21, "L2plus_le3": plus}
    w = lambda x: x if x else r"\varepsilon"                                        # noqa: E731
    st = lambda xs: r"\{" + ", ".join(w(x) for x in xs) + r"\}"                     # noqa: E731
    pa, pb = _split(total, [2, 1])
    sol_a = (rf"$L_1 L_2 = {st(r12)}$ ({len(r12)} Wörter) und $L_2 L_1 = {st(r21)}$ ({len(r21)} Wörter). "
             r"Doppelt entstehende Wörter werden nur einmal aufgeführt; im Allgemeinen ist $L_1L_2 \neq L_2L_1$.")
    sol_b = rf"$\{{x \in L_2^{{+}} : |x| \leq 3\}} = {st(plus)}$."
    parts = [Part("a", pa, r"Berechnen Sie $L_1 L_2$ und $L_2 L_1$.", sol_a, _fit([("$L_1L_2$", 1), ("$L_2L_1$", 1)], pa),
                  2.5, "language_concatenation"),
             Part("b", pb, r"Geben Sie alle Wörter aus $L_2^{+}$ an, die höchstens die Länge $3$ haben.", sol_b,
                  [("Wörter vollständig und korrekt", pb)], 1.8, "kleene_plus")]
    intro = rf"Gegeben sind die Sprachen $L_1 := {st(L1)}$ und $L_2 := {st(L2)}$ über $\Sigma = \{{{','.join(al)}\}}$."
    return TaskInstance("language_concat", VERSION, "Formale Sprachen", intro, parts, sem,
                        fingerprints={"concat": [repr(fp)]})


def check_concat(ti: TaskInstance) -> dict:
    s = ti.semantic
    al = tuple(s["alphabet"])
    from exampredict.capabilities.fa import words

    def lang(*ls):
        return RX.cat(*(RX.alt(*(RX.word(x) for x in L)) for L in ls))
    a12, a21 = V.regex_acceptor(lang(s["L1"], s["L2"]), al), V.regex_acceptor(lang(s["L2"], s["L1"]), al)
    maxl = 4
    got12 = [x for x in words(al, maxl) if V.accepts(a12, x)]
    got21 = [x for x in words(al, maxl) if V.accepts(a21, x)]
    aplus = V.regex_acceptor(RX.plus(RX.alt(*(RX.word(x) for x in s["L2"]))), al)
    gotp = [x for x in words(al, 3) if V.accepts(aplus, x)]
    key = lambda w: (len(w), w)                                                   # noqa: E731
    checks = [{"check": "L1L2 via Thompson automaton enumeration", "ok": sorted(got12, key=key) == s["L1L2"]},
              {"check": "L2L1 via Thompson automaton enumeration", "ok": sorted(got21, key=key) == s["L2L1"]},
              {"check": "L2+ words up to length 3 via automaton", "ok": sorted(gotp, key=key) == s["L2plus_le3"]}]
    for p in ti.parts:
        rb = check_rubric(p)
        checks.append({"check": f"rubric part {p.label}", "ok": not rb, "problems": rb})
    return validation_record("exact", checks)


# =========================================================================== Landau notation
_CLASSES = [(1, Fraction(1, 3), 0), (1, Fraction(1, 2), 0), (1, Fraction(0), 1), (1, Fraction(1), 0),
            (1, Fraction(1), 1), (1, Fraction(3, 2), 0), (1, Fraction(2), 0), (1, Fraction(2), 1),
            (1, Fraction(3), 0), (2, Fraction(0), 0), (3, Fraction(0), 0), (1, Fraction(0), 2)]


def build_landau(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    total = spec.get("points") or 5
    k = spec.get("count") or 5
    for _ in range(500):
        cls = rng.sample(_CLASSES, k)
        fp = ("landau", tuple(sorted(cls)))
        if fp in avoid:
            continue
        break
    else:
        raise GenerationError("no landau")
    funcs = []
    for (b, d, l) in cls:
        main = AS.Term(Fraction(rng.choice([2, 3, 5, 7, 1, 1]), rng.choice([1, 1, 1, 2, 4])), d, l, b,
                       rng.choice([2, 2, 3, 10]) if l else 2)
        lower = [c for c in _CLASSES if (c[0], c[1], c[2]) < (b, d, l) and c[0] == 1 and c[1] <= d]
        terms = [main]
        if lower and rng.random() < 0.8:
            lb, ld, ll = rng.choice(lower)
            terms.append(AS.Term(Fraction(rng.choice([1, 3, 4, 6, 9, 12])), ld, ll, lb, 2))
        rng.shuffle(terms)
        funcs.append(terms)
    order = sorted(range(k), key=lambda i: AS.class_key(funcs[i]))
    sem = {"functions": [[t.to_dict() for t in f] for f in funcs], "order": order,
           "classes": [AS.class_tex(f) for f in funcs]}
    labels = [f"f_{{{i + 1}}}(n)" for i in range(k)]
    cells = [f"{labels[i]} &= {AS.expr_tex(f)}" for i, f in enumerate(funcs)]
    rows = [r",\qquad & ".join(cells[j:j + 2]) for j in range(0, len(cells), 2)]
    lst = r"\begin{aligned}" + r"\\ ".join(rows) + r"\end{aligned}"
    simp = ", ".join(f"${labels[i]} = O({sem['classes'][i]})$" for i in range(k))
    chain = r" \prec ".join(f"f_{{{i + 1}}}" for i in order)
    pa, pb = _split(total, [1, 1])
    parts = [Part("a", pa, r"Vereinfachen Sie jede Funktion mit der $O$-Notation so weit wie möglich.",
                  simp + r". Begründung: Konstante Faktoren und Summanden kleinerer Ordnung entfallen.",
                  [("vereinfachte Ordnungen korrekt", pa)], 2.5, "landau_simplify"),
             Part("b", pb, r"Ordnen Sie die Funktionen nach wachsender Komplexität (ohne Beweis).",
                  rf"Wachsende Ordnung: ${chain}$ (dabei bedeutet $f \prec g$: $f = O(g)$, aber nicht $g = O(f)$).",
                  [("Reihenfolge korrekt", pb)], 2.0, "landau_order", ["a"])]
    intro = rf"Gegeben sind die folgenden Funktionen $\mathbb{{N}}_0 \to \mathbb{{R}}$: \[{lst}\]"
    return TaskInstance("landau_order", VERSION, "O-Kalkül", intro, parts, sem, fingerprints={"landau": [repr(fp)]})


def check_landau(ti: TaskInstance) -> dict:
    s = ti.semantic
    funcs = [[AS.Term(Fraction(t["coef"]), Fraction(t["d"]), t["l"], t["b"], t["log_base"]) for t in f]
             for f in s["functions"]]
    chain = [funcs[i] for i in s["order"]]
    probs = AS.check_order(chain)
    checks = [{"check": "strict growth order via SymPy limits of consecutive quotients", "ok": not probs,
               "problems": probs}]
    for i, f in enumerate(funcs):
        t = AS.dominant(f)
        g = [AS.Term(Fraction(1), t.d, t.l, t.b, 2)]
        pr = AS.check_theta(f, g)
        checks.append({"check": f"f{i + 1} ∈ Θ(claimed class) via SymPy limit", "ok": not pr, "problems": pr})
    for p in ti.parts:
        rb = check_rubric(p)
        checks.append({"check": f"rubric part {p.label}", "ok": not rb, "problems": rb})
    return validation_record("exact", checks)
