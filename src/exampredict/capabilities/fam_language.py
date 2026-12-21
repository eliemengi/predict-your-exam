"""Task family ``language_chain`` (locale: de): one regular language given in words, then
(a) a regular expression, (b) a DFA, (c) a regular grammar with L(G) = L \\ {ε} built from the DFA,
(d) k pairwise R_L-inequivalent words and (e) k' distinct, pairwise R_L-equivalent words (both "ohne Beweis").

R_L is the Myhill–Nerode relation: x R_L y  :<=>  for all z: xz ∈ L <=> yz ∈ L.

The independent checker never trusts the claimed minimal DFA for the R_L parts: equivalence of two words is
decided exactly on the *property* automaton (``LangProp.dfa``, a different construction) by comparing the
residual languages from the states the words reach (product BFS), and cross-checked by brute force over all
suffixes up to a bound with the string predicate. Every stated distinguishing suffix is checked with the
predicate. No course data: the course passes notation, alphabet, points and an originality corpus (``avoid``).
"""
from __future__ import annotations

import itertools
import random
from typing import Any

from exampredict.capabilities import fa_build as B
from exampredict.capabilities import fa_verify as V
from exampredict.capabilities import langprops as LP
from exampredict.capabilities import regex as RX
from exampredict.capabilities.fa import DFA, dfa_from_dict, words
from exampredict.capabilities.fam_automata import (_fa_figure, _grammar_nfa_independent, _redundant_union,
                                                   _scale, _split_rubric, _without_epsilon, _word_tex,
                                                   dfa_fingerprints, random_atom)
from exampredict.capabilities.render_fa import check_render, state_tex, tikz_automaton, transition_table
from exampredict.capabilities.tasks import (GenerationError, Notation, Part, TaskInstance, check_rubric,
                                            validation_record)

VERSION = "1"
CHAIN_POINTS = {"regex": 4, "dfa": 5, "grammar": 4, "inequivalent": 4, "equivalent": 3}
_VARS = ["S", "A", "B", "C", "D", "F", "H", "K"]
_NUM_DE = {2: "zwei", 3: "drei", 4: "vier", 5: "fünf"}
SUFFIX_BOUND = 8


def _min_dfa(lp: LP.LangProp) -> DFA:
    return B.moore_minimize(B.complete(B.restrict_reachable(lp.dfa()), "__t")).dfa


def _has_dead_state(d: DFA) -> bool:
    """A state from which no final state is reachable (a trap)."""
    for q in d.states:
        seen, todo = {q}, [q]
        while todo:
            s = todo.pop()
            for a in d.alphabet:
                t = d.step(s, a)
                if t is not None and t not in seen:
                    seen.add(t)
                    todo.append(t)
        if not seen & set(d.finals):
            return True
    return False


def _class_words(d: DFA, max_len: int) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {q: [] for q in d.states}
    for w in words(d.alphabet, max_len):
        out[d.run(w)].append(w)
    return out


def _distinguishing_suffix(d: DFA, p: str, q: str) -> str:
    """Shortest z with exactly one of δ*(p,z), δ*(q,z) final (BFS over state pairs of the claimed DFA)."""
    seen = {(p, q)}
    todo = [((p, q), "")]
    while todo:
        (x, y), z = todo.pop(0)
        if (x in d.finals) != (y in d.finals):
            return z
        for a in d.alphabet:
            nxt = (d.step(x, a), d.step(y, a))
            if nxt not in seen:
                seen.add(nxt)
                todo.append((nxt, z + a))
    raise GenerationError("states are not distinguishable")


def build_language_chain(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    al = tuple(spec.get("alphabet") or nt.alphabet_binary)
    pts = _scale(CHAIN_POINTS, spec.get("points"))
    kinds = spec.get("atom_kinds") or ["contains", "ends", "nth_from_end", "count_mod"]
    lo, hi = spec.get("dfa_states", (4, 5))
    k_ineq, k_eq = spec.get("k_inequivalent", 4), spec.get("k_equivalent", 3)
    for _ in range(2000):
        a1 = random_atom(rng, al, kinds)
        lp = a1
        if rng.random() < 0.7:
            a2 = random_atom(rng, al, kinds)
            if a2.kind == a1.kind or a2 == a1:
                continue
            lp = LP.any_of(a1, a2)
            if _redundant_union(lp):
                continue
        if not lp.has_regex():
            continue
        m = _min_dfa(lp)
        if not lo <= len(m.states) <= hi or len(m.states) < k_ineq or _has_dead_state(m):
            continue
        if not m.finals or len(m.finals) == len(m.states):
            continue
        fps = dfa_fingerprints(m)
        if fps & avoid:
            continue
        cls = _class_words(m, 6)
        big = [q for q in m.states if len(cls[q]) >= k_eq]
        if not big:
            continue
        break
    else:
        raise GenerationError("no language-chain instance")
    names = B.canonical_bfs_names(m, nt.state_prefix)
    m = B.rename(m, names)
    m = DFA.make(sorted(m.states, key=lambda q: int(q[len(nt.state_prefix):])), al, m.transitions(), m.start, m.finals)
    pred = lp.predicate()
    # example words for the statement (two in L, two not in L; short, nonempty)
    pool = [w for w in words(al, 5, 1)]
    rng.shuffle(pool)
    ex_in = sorted([w for w in pool if pred(w)][:2], key=lambda w: (len(w), w))
    ex_out = sorted([w for w in pool if not pred(w)][:2], key=lambda w: (len(w), w))
    # (d) one shortest representative per class (BFS order), k of them
    reps: dict[str, str] = {m.start: ""}
    queue = [m.start]
    while queue:
        s = queue.pop(0)
        for a in al:
            t = m.step(s, a)
            if t not in reps:
                reps[t] = reps[s] + a
                queue.append(t)
    chosen = sorted(rng.sample(sorted(m.states), k_ineq), key=lambda q: m.states.index(q))
    ineq = [reps[q] for q in chosen]
    dist = {f"{i}|{j}": _distinguishing_suffix(m, chosen[i], chosen[j]) for i, j in itertools.combinations(range(k_ineq), 2)}
    # (e) k' distinct words of one class (shortest words of a class with enough short members)
    cls = _class_words(m, 6)
    cands = [q for q in m.states if len(cls[q]) >= k_eq]
    qe = rng.choice(cands)
    eq = cls[qe][:k_eq]
    var = {q: _VARS[i] for i, q in enumerate(m.states)}
    gdfa = B.rename(m, var)
    grammar = B.dfa_to_regular_grammar(gdfa)
    sem = {"langprop": lp.to_dict(), "min_dfa": m.to_dict(), "regex": RX.to_text(lp.regex()), "alphabet": list(al),
           "examples_in": ex_in, "examples_out": ex_out, "grammar": grammar.to_dict(), "state_vars": var,
           "inequivalent": ineq, "inequivalent_states": chosen, "distinguishing": dist,
           "equivalent": eq, "equivalent_state": qe, "epsilon_in_L": pred("")}
    return _render(sem, pts, nt, fps)


def _render(sem: dict, pts: dict[str, int], nt: Notation, fps: set) -> TaskInstance:
    al = tuple(sem["alphabet"])
    lp = LP.from_dict(sem["langprop"])
    m = dfa_from_dict(sem["min_dfa"])
    alph = r"\{" + ",".join(al) + r"\}"
    k_ineq, k_eq = len(sem["inequivalent"]), len(sem["equivalent"])
    ex = (r" Beispielsweise sind " + " und ".join(f"${w}$" for w in sem["examples_in"]) + r" in $L$ enthalten, " +
          " und ".join(f"${w}$" for w in sem["examples_out"]) + r" aber nicht.")
    intro = (rf"Sei $\Sigma := {alph}$ und $L$ die Sprache aller Wörter $w \in \Sigma^\ast$, für die gilt: "
             rf"{lp.describe_de()}." + ex)
    nt_rx = RX.RegexNotation(union=nt.regex_union, star=nt.regex_star)
    r = RX.parse(sem["regex"], al)
    parts: list[Part] = []
    sol_a = (rf"\[\gamma = {RX.to_latex(r, nt_rx)}\]" +
             (r"Die Teilausdrücke beschreiben die durch „oder“ verbundenen Bedingungen; $\mid$ bildet die Vereinigung. "
              if lp.kind == "or" else r"Der Ausdruck setzt die Bedingung direkt um. ") +
             r"(Jeder äquivalente Ausdruck ist richtig.)")
    parts.append(Part("a", pts["regex"], rf"Geben Sie einen regulären Ausdruck $\gamma \in {nt.regex_set}(\Sigma)$ mit "
                      rf"${nt.regex_lang}(\gamma) = L$ an.", sol_a,
                      _split_rubric(pts["regex"], [("Ausdruck korrekt", 3), ("Teilideen erkennbar", 1)]), 3.0,
                      "regex_construct"))
    fig = _fa_figure(m.states, m.delta, [m.start], m.finals)
    sol_b = (r"Minimaler totaler DEA $M$ (Zustandsgraph):" + fig + r"\begin{center}" +
             transition_table(list(m.states), al, lambda q, a: state_tex(m.step(q, a)), [m.start], m.finals) +
             r"\end{center}Jeder andere DEA mit derselben Sprache ist ebenfalls richtig.")
    parts.append(Part("b", pts["dfa"], r"Zeichnen Sie den Zustandsgraphen eines DEAs $M$ mit $L(M) = L$.", sol_b,
                      _split_rubric(pts["dfa"], [("Zustandsidee", 1.5), ("Übergänge korrekt", 2.5),
                                                ("Start/Endzustände", 1)]), 6.0, "dfa_construct"))
    g = sem["grammar"]
    var = sem["state_vars"]
    by: dict[str, list[str]] = {}
    for lhs, rhs in g["productions"]:
        by.setdefault(lhs[0], []).append("".join(rhs))
    rows = r",\\ ".join(rf"{v} &\rightarrow " + r" \mid ".join(by[v]) for v in g["variables"] if v in by)
    ren = ", ".join(rf"${state_tex(q)} \mapsto {var[q]}$" for q in m.states)
    eps = (r" Wegen $\varepsilon \in L$ erzeugt $G$ genau $L \setminus \{\varepsilon\}$." if sem["epsilon_in_L"] else
           r" Wegen $\varepsilon \notin L$ gilt sogar $L(G) = L$.")
    sol_c = (rf"Konstruktion aus dem DEA (Variablen = Zustände: {ren}; Startvariable $S$): für jeden Übergang "
             r"$\delta(q,a) = q'$ die Regel $q \rightarrow a\,q'$ und zusätzlich $q \rightarrow a$, falls $q'$ ein "
             r"Endzustand ist:\[\begin{aligned}" + rows + r".\end{aligned}\]" + eps)
    parts.append(Part("c", pts["grammar"], r"Wandeln Sie $M$ in eine passende reguläre Grammatik $G$ mit "
                      r"$L(G) = L \setminus \{\varepsilon\}$ um.", sol_c,
                      _split_rubric(pts["grammar"], [("Regeln $q \\rightarrow a q'$ vollständig", 2),
                                                     ("Abschlussregeln $q \\rightarrow a$ korrekt", 2)]),
                      4.0, "dfa_to_regular_grammar", ["b"]))
    ineq = sem["inequivalent"]
    pairs = []
    for key, z in sem["distinguishing"].items():
        i, j = (int(x) for x in key.split("|"))
        u, v = ineq[i], ineq[j]
        inside = u + z if lp.predicate()(u + z) else v + z
        pairs.append(rf"${_word_tex(u)}$/${_word_tex(v)}$: $z = {_word_tex(z)}$ (nur ${_word_tex(inside)} \in L$)")
    sol_d = (r"Zum Beispiel " + ", ".join(f"${_word_tex(w)}$" for w in ineq) + r" (sie führen im minimalen DEA in "
             r"paarweise verschiedene Zustände " + ", ".join(f"${state_tex(q)}$" for q in sem["inequivalent_states"]) +
             r"). Trennende Suffixe: " + "; ".join(pairs) + r". (Andere korrekte Antworten sind möglich.)")
    parts.append(Part("d", pts["inequivalent"], rf"Geben Sie (ohne Beweis) {_NUM_DE[k_ineq]} Wörter aus "
                      r"$\Sigma^\ast$ an, die paarweise $R_L$-inäquivalent sind.", sol_d,
                      _split_rubric(pts["inequivalent"], [("Wörter paarweise inäquivalent", 1)] * 2), 2.0,
                      "rl_inequivalent_words"))
    sol_e = (r"Zum Beispiel " + ", ".join(f"${_word_tex(w)}$" for w in sem["equivalent"]) +
             rf": alle führen im minimalen DEA in denselben Zustand ${state_tex(sem['equivalent_state'])}$, haben also "
             r"für jedes Suffix $z$ dasselbe Verhalten ($xz \in L \Leftrightarrow yz \in L$). "
             r"(Andere korrekte Antworten sind möglich.)")
    parts.append(Part("e", pts["equivalent"], rf"Geben Sie (ohne Beweis) {_NUM_DE[k_eq]} paarweise verschiedene Wörter "
                      r"aus $\Sigma^\ast$ an, die paarweise $R_L$-äquivalent sind.", sol_e,
                      _split_rubric(pts["equivalent"], [("Wörter verschieden und paarweise äquivalent", 1)]), 2.0,
                      "rl_equivalent_words"))
    return TaskInstance("language_chain", VERSION, "Reguläre Sprache: Ausdruck, Automat, Grammatik, Äquivalenzklassen",
                        intro, parts, sem, fingerprints={"language": sorted(map(repr, fps))[:1]})


def _residual_acceptor(d: DFA, q: str) -> V.Acceptor:
    return V.dfa_acceptor(DFA.make(d.states, d.alphabet, d.transitions(), q, d.finals))


def check_language_chain(ti: TaskInstance) -> dict:
    s = ti.semantic
    al = tuple(s["alphabet"])
    lp = LP.from_dict(s["langprop"])
    pred = lp.predicate()
    prop = lp.dfa()                       # independent construction (product of atom automata)
    m = dfa_from_dict(s["min_dfa"])
    checks: list[dict] = []
    checks.append({"check": "example words (string predicate)",
                   "ok": all(pred(w) for w in s["examples_in"]) and not any(pred(w) for w in s["examples_out"])})
    r = RX.parse(s["regex"], al)
    ok, ce = V.equivalent(V.regex_acceptor(r, al), V.dfa_acceptor(prop))
    checks.append({"check": "φ(γ) = L (Thompson vs property DFA, product BFS)", "ok": ok, "counterexample": ce})
    b, bce, _ = V.bounded_agree(pred, lambda w: V.regex_accepts(r, w, al), al, 9)
    checks.append({"check": "φ(γ) vs string predicate |w| <= 9", "ok": b, "counterexample": bce, "level": "bounded"})
    ok, ce = V.equivalent(V.dfa_acceptor(m), V.dfa_acceptor(prop))
    checks.append({"check": "L(M) = L (claimed DFA vs property DFA)", "ok": ok, "counterexample": ce})
    b, bce, _ = V.bounded_agree(pred, m.accepts, al, 10)
    checks.append({"check": "L(M) vs string predicate |w| <= 10", "ok": b, "counterexample": bce, "level": "bounded"})
    k, _ = V.brzozowski_minimal(V.dfa_as_nfa(m))
    checks.append({"check": "M is total and minimal (Brzozowski size)", "ok": m.is_total() and k == len(m.states)})
    # grammar
    g = s["grammar"]
    prods = [(tuple(lhs), tuple(rhs)) for lhs, rhs in g["productions"]]
    var = s["state_vars"]
    expect = set()
    for (q, a), t in m.transitions().items():
        expect.add(((var[q],), (a, var[t])))
        if t in m.finals:
            expect.add(((var[q],), (a,)))
    checks.append({"check": "grammar follows the DFA->grammar construction", "ok": set(prods) == expect and
                   g["start"] == var[m.start]})
    checks.append({"check": "grammar is type 3", "ok": V.chomsky_type_check(prods, set(g["variables"]),
                                                                              set(g["terminals"])) == 3})
    ok, ce = V.equivalent(_grammar_nfa_independent(g), _without_epsilon(V.dfa_acceptor(prop)))
    checks.append({"check": "L(G) = L \\ {ε} exactly (grammar automaton vs property DFA)", "ok": ok,
                   "counterexample": ce})
    gw = V.grammar_words_bounded(prods, g["start"], tuple(g["terminals"]), 7)
    lw = {w for w in words(al, 7) if w and pred(w)}
    checks.append({"check": "L(G) = L \\ {ε} for |w| <= 7 (derivation search vs predicate)", "ok": gw == lw,
                   "level": "bounded"})
    checks.append({"check": "ε-statement", "ok": s["epsilon_in_L"] == pred("")})
    # R_L parts, decided on the property DFA (not on the claimed minimal DFA)
    ineq, eq = s["inequivalent"], s["equivalent"]
    sufs = list(words(al, SUFFIX_BOUND))
    ok_in = len(set(ineq)) == len(ineq)
    for i, j in itertools.combinations(range(len(ineq)), 2):
        u, v = ineq[i], ineq[j]
        same, _ = V.equivalent(_residual_acceptor(prop, prop.run(u)), _residual_acceptor(prop, prop.run(v)))
        z = s["distinguishing"].get(f"{i}|{j}")
        ok_in = ok_in and not same and z is not None and pred(u + z) != pred(v + z)
    checks.append({"check": "pairwise R_L-inequivalent (exact residual comparison + stated suffixes)", "ok": ok_in})
    ok_eq = len(set(eq)) == len(eq) >= 2
    ok_eq_b = ok_eq
    for u, v in itertools.combinations(eq, 2):
        same, _ = V.equivalent(_residual_acceptor(prop, prop.run(u)), _residual_acceptor(prop, prop.run(v)))
        ok_eq = ok_eq and same
        ok_eq_b = ok_eq_b and all(pred(u + z) == pred(v + z) for z in sufs)
    checks.append({"check": "pairwise R_L-equivalent and distinct (exact residual comparison)", "ok": ok_eq})
    checks.append({"check": f"pairwise R_L-equivalent: all suffixes |z| <= {SUFFIX_BOUND} (predicate)", "ok": ok_eq_b,
                   "level": "bounded"})
    pic, _ = tikz_automaton(list(m.states), m.delta, [m.start], m.finals)
    rp = check_render(pic, list(m.states), m.delta, [m.start], m.finals)
    checks.append({"check": "drawn DFA = semantic DFA", "ok": not rp, "problems": rp})
    for p in ti.parts:
        rb = check_rubric(p)
        checks.append({"check": f"rubric part {p.label}", "ok": not rb, "problems": rb})
    return validation_record("exact", checks)
