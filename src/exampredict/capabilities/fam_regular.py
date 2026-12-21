"""Task families: regular grammar -> NFA -> DFA, DFA design from a structured description, and regular-expression
simplification with an exhaustive minimality check (locale: de)."""
from __future__ import annotations

import itertools
import random
from typing import Any

from exampredict.capabilities import fa_build as B
from exampredict.capabilities import fa_verify as V
from exampredict.capabilities import langprops as LP
from exampredict.capabilities import regex as RX
from exampredict.capabilities.fa import DFA, NFA, dfa_from_dict, nfa_from_dict, words
from exampredict.capabilities.fam_automata import (_fa_figure, _redundant_union, _set_tex, _split_rubric, _word_tex,
                                                   dfa_fingerprints, random_atom)
from exampredict.capabilities.render_fa import check_render, state_tex, tikz_automaton, transition_table
from exampredict.capabilities.tasks import (GenerationError, Notation, Part, TaskInstance, check_rubric,
                                            validation_record)

VERSION = "2"
_VARS = ["S", "A", "B", "C", "D", "F", "H", "K"]


def _scale(default: dict[str, int], total: int | None) -> dict[str, int]:
    from exampredict.capabilities.fam_automata import _scale as sc
    return sc(default, total)


# =========================================================================== regular grammar -> NFA -> DFA
G2D_POINTS = {"type": 2, "derivations": 2, "nfa": 4, "subset": 7}


def _single_start(n: NFA, fresh: str) -> NFA:
    """Merge a start-state set into one fresh start state (copies the outgoing edges), keep reachable states."""
    if len(n.starts) == 1:
        return n
    delta: dict[tuple[str, str], set[str]] = {}
    for q, a, t in n.delta:
        delta.setdefault((q, a), set()).add(t)
        if q in n.starts:
            delta.setdefault((fresh, a), set()).add(t)
    seen, todo = {fresh}, [fresh]
    while todo:
        q = todo.pop()
        for (p, a), ts in delta.items():
            if p == q:
                for t in ts - seen:
                    seen.add(t)
                    todo.append(t)
    states = [fresh] + [q for q in n.states if q in seen]
    finals = [q for q in states if q in n.finals] + ([fresh] if n.starts & n.finals else [])
    return NFA.make(states, n.alphabet, {k: v for k, v in delta.items() if k[0] in seen}, [fresh], finals)


def _nfa_to_grammar(n: NFA, reserved: str = "") -> tuple[B.Grammar, dict[str, str]]:
    start = next(iter(n.starts))
    order = [start] + [q for q in n.states if q != start]
    has_out = {q for q, _, _ in n.delta}
    useful = [q for q in order if q in has_out]
    pool = [v for v in _VARS if v != reserved and v not in n.alphabet]
    if len(useful) > len(pool):
        raise GenerationError("too many variables")
    names = {q: pool[i] for i, q in enumerate(useful)}
    prods = []
    for q, a, t in n.delta:
        if q not in names:
            continue
        if t in names:
            prods.append(((names[q],), (a, names[t])))
        if t in n.finals:
            prods.append(((names[q],), (a,)))
    rank = {v: i for i, v in enumerate(names.values())}
    prods = sorted(set(prods), key=lambda p: (rank[p[0][0]], len(p[1]), p[1]))
    return B.Grammar(tuple(names[q] for q in useful), n.alphabet, tuple(prods), names[start]), names


def build_grammar_to_dfa(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    al = tuple(spec.get("alphabet") or nt.alphabet_binary)
    pts = _scale(G2D_POINTS, spec.get("points"))
    kinds = spec.get("atom_kinds") or ["contains", "ends", "nth_from_end"]
    lo, hi = spec.get("dfa_states", (4, 7))
    for _ in range(500):
        lp = random_atom(rng, al, kinds)
        if rng.random() < 0.35:
            other = random_atom(rng, al, ["contains", "ends"])
            if other.kind == lp.kind:
                continue
            lp = LP.any_of(lp, other)
        if lp.kind == "or" and _redundant_union(lp):
            continue
        n0 = _single_start(lp.nfa("p"), "ps")
        if len({q for q, _, _ in n0.delta}) > len(_VARS):
            continue
        try:
            g, _ = _nfa_to_grammar(n0, nt.new_final_name)
        except GenerationError:
            continue
        gn = B.regular_grammar_to_nfa(g, nt.new_final_name)
        sub = B.subset_construction(gn, keep_empty=True)
        if not lo <= len(sub.dfa.states) <= hi:
            continue
        fps = dfa_fingerprints(sub.dfa)
        if fps & avoid:
            continue
        break
    else:
        raise GenerationError("no grammar instance")
    qn = {s: f"q{i}" for i, s in enumerate(sub.dfa.states)}
    dfa = B.rename(sub.dfa, qn)
    subsets = {qn[s]: sorted(v, key=gn.states.index) for s, v in sub.subsets.items()}
    ws = sorted({w for w in words(al, 6, 3) if gn.accepts(w)}, key=lambda w: (len(w), w))
    rng.shuffle(ws)
    dws = sorted(ws[:2], key=lambda w: (len(w), w))
    derivs = [[list(f) for f in B.leftmost_regular_derivation(g, w)] for w in dws]
    sem = {"langprop": lp.to_dict(), "grammar": g.to_dict(), "nfa": gn.to_dict(), "dfa": dfa.to_dict(),
           "subsets": subsets, "derivation_words": dws, "derivations": derivs, "alphabet": list(al)}
    return _render_g2d(sem, pts, nt, fps)


def _grammar_tex(g: dict) -> str:
    by: dict[str, list[str]] = {}
    for lhs, rhs in g["productions"]:
        by.setdefault(lhs[0], []).append("".join(rhs))
    rows = [rf"{v} &\rightarrow " + r" \mid ".join(by[v]) for v in g["variables"] if v in by]
    return r"\begin{aligned}" + r",\\ ".join(rows) + r"\end{aligned}"


def _render_g2d(sem: dict, pts: dict[str, int], nt: Notation, fps: set) -> TaskInstance:
    g, gn, dfa = sem["grammar"], nfa_from_dict(sem["nfa"]), dfa_from_dict(sem["dfa"])
    al = tuple(sem["alphabet"])
    intro = (rf"Gegeben ist die Grammatik $G = (V, \Sigma, P, {g['start']})$ mit $V = {_set_tex(g['variables'])}$, "
             rf"$\Sigma = \{{{','.join(al)}\}}$ und der Regelmenge $P$ mit den Regeln \[{_grammar_tex(g)}\]")
    parts = []
    sol_a = (r"Alle Regeln haben links genau eine Variable und rechts entweder ein Terminalzeichen oder ein "
             r"Terminalzeichen gefolgt von einer Variablen; alle Regeln sind nicht verkürzend. Also ist $G$ vom "
             r"Typ $3$ (regulär) und damit auch vom Typ $2$, $1$ und $0$.")
    parts.append(Part("a", pts["type"], r"Ordnen Sie $G$ in die Chomsky-Hierarchie ein: Von welchen Typen "
                      r"($0$ bis $3$) ist $G$? Begründen Sie kurz.", sol_a,
                      _split_rubric(pts["type"], [("Typ 3 mit Begründung", 1), ("Inklusion Typ 2/1/0", 1)]),
                      2.0, "chomsky_type"))
    der = [r" \Rightarrow ".join("".join(f) for f in d) for d in sem["derivations"]]
    ws = " und ".join(f"${w}$" for w in sem["derivation_words"])
    parts.append(Part("b", pts["derivations"], rf"Geben Sie für die Wörter {ws} jeweils eine Ableitung in $G$ an.",
                      r"\[" + r"\]\[".join(der) + r"\]",
                      _split_rubric(pts["derivations"], [("je Ableitung korrekt", 1)] * 2), 3.0,
                      "grammar_derivation"))
    nfig = _fa_figure(gn.states, gn.delta, gn.starts, gn.finals)
    sol_c = (rf"Konstruktion: $Z := V \cup \{{{nt.new_final_name}\}}$ mit neuem Zustand ${nt.new_final_name}$, "
             rf"$S := \{{{g['start']}\}}$, $E := \{{{nt.new_final_name}\}}$; aus $A \rightarrow aB$ wird "
             rf"$B \in \delta(A,a)$, aus $A \rightarrow a$ wird ${nt.new_final_name} \in \delta(A,a)$:" + nfig +
             r"\begin{center}" + transition_table(list(gn.states), al, lambda q, a: _set_tex(
                 sorted(gn.succ(q, a), key=gn.states.index)), gn.starts, gn.finals) + r"\end{center}")
    parts.append(Part("c", pts["nfa"], r"Konstruieren Sie mit dem Verfahren aus der Vorlesung einen NEA $M$ mit "
                      r"$L(M) = L(G)$ (Zustandsgraph).", sol_c,
                      _split_rubric(pts["nfa"], [("Zustände, Start, Endzustand", 1.5), ("Übergänge korrekt", 2.5)]),
                      6.0, "regular_grammar_to_nfa"))
    qlab = {q: rf"q_{{{q[1:]}}}" for q in dfa.states}
    rows = [r"\begin{tabular}{ll" + "l" * len(al) + "l}", r"\toprule",
            r"Zustand & Teilmenge & " + " & ".join(f"$\\delta'(\\cdot,{a})$" for a in al) + r" & Endzust.? \\",
            r"\midrule"]
    for q in dfa.states:
        rows.append(f"${qlab[q]}$ & ${_set_tex(sem['subsets'][q])}$ & " +
                    " & ".join(f"${qlab[dfa.step(q, a)]}$" for a in al) +
                    (r" & ja \\" if q in dfa.finals else r" & nein \\"))
    rows += [r"\bottomrule", r"\end{tabular}"]
    dfig = _fa_figure(dfa.states, dfa.delta, [dfa.start], dfa.finals, label=lambda q: qlab[q])
    empty = [q for q in dfa.states if not sem["subsets"][q]]
    partial = (rf" Der Zustand ${qlab[empty[0]]} = \emptyset$ ist ein nicht akzeptierender Fangzustand; er darf auch "
               r"weggelassen werden (dann ist $\delta'$ partiell)." if empty else "")
    sol_d = (rf"Start mit $q_0 = \{{{g['start']}\}}$; nur erreichbare Teilmengen:\par\medskip\begin{{center}}" +
             "\n".join(rows) + r"\end{center}" + dfig + partial)
    parts.append(Part("d", pts["subset"], r"Wandeln Sie $M$ mit der Potenzmengenkonstruktion in einen äquivalenten "
                      r"DEA um (nur erreichbare Zustände; Übergangstabelle und Zustandsgraph).", sol_d,
                      _split_rubric(pts["subset"], [("Startzustand", 1), ("Übergänge", 4), ("Endzustände", 1.5),
                                                    ("nur erreichbare Zustände", 0.5)]),
                      8.0, "subset_construction", ["c"]))
    return TaskInstance("grammar_to_dfa", VERSION, "Reguläre Grammatik und Automaten", intro, parts, sem,
                        fingerprints={"language": sorted(map(repr, fps))[:1]})


def check_grammar_to_dfa(ti: TaskInstance) -> dict:
    s = ti.semantic
    al = tuple(s["alphabet"])
    g = s["grammar"]
    prods = [(tuple(l), tuple(r)) for l, r in g["productions"]]
    gn, dfa = nfa_from_dict(s["nfa"]), dfa_from_dict(s["dfa"])
    lp = LP.from_dict(s["langprop"])
    checks = [{"check": "grammar is type 3 (independent classification)",
               "ok": V.chomsky_type_check(prods, set(g["variables"]), set(g["terminals"])) == 3}]
    gw = V.grammar_words_bounded(prods, g["start"], al, 8)
    lw = {w for w in words(al, 8) if w and lp.predicate()(w)}
    checks.append({"check": "L(G) = L \\ {ε} for |w| <= 8 (sentential-form search vs predicate)", "ok": gw == lw,
                   "level": "bounded"})
    # NFA follows the construction exactly
    X = [q for q in gn.states if q not in g["variables"]]
    expect = set()
    for l, r in prods:
        expect.add((l[0], r[0], r[1] if len(r) == 2 else X[0]))
    checks.append({"check": "NFA = construction (Z = V ∪ {X}, S = {S}, E = {X}, rules -> edges)",
                   "ok": len(X) == 1 and set(gn.delta) == expect and set(gn.starts) == {g["start"]} and
                   set(gn.finals) == set(X)})
    from exampredict.capabilities.fam_automata import _grammar_nfa_independent, _without_epsilon
    ok, ce = V.equivalent(V.nfa_acceptor(gn), _grammar_nfa_independent(g))
    checks.append({"check": "L(M) = L(G) (independent grammar automaton, product BFS)", "ok": ok, "counterexample": ce})
    ok2, ce2 = V.equivalent(V.nfa_acceptor(gn), _without_epsilon(V.dfa_acceptor(lp.dfa())))
    checks.append({"check": "L(G) = L(property) \\ {ε} exactly", "ok": ok2, "counterexample": ce2})
    probs = V.check_subset_construction(gn, dfa, s["subsets"])
    checks.append({"check": "subset construction", "ok": not probs, "problems": probs})
    ok3, ce3 = V.equivalent(V.dfa_acceptor(dfa), V.nfa_acceptor(gn))
    checks.append({"check": "L(DFA) = L(M)", "ok": ok3, "counterexample": ce3})
    for w, d in zip(s["derivation_words"], s["derivations"]):
        forms = [tuple(f) for f in d]
        dp = V.check_derivation(prods, forms)
        checks.append({"check": f"derivation of {w}", "ok": not dp and "".join(forms[-1]) == w and
                       forms[0] == (g["start"],)})
    pic, _ = tikz_automaton(list(gn.states), gn.delta, gn.starts, gn.finals)
    rp = check_render(pic, list(gn.states), gn.delta, gn.starts, gn.finals)
    checks.append({"check": "drawn NFA = semantic NFA", "ok": not rp, "problems": rp})
    for p in ti.parts:
        rb = check_rubric(p)
        checks.append({"check": f"rubric part {p.label}", "ok": not rb, "problems": rb})
    return validation_record("exact", checks)


# =========================================================================== DFA design + regex
DESIGN_POINTS = {"words": 2, "dfa": 5, "regex": 4}


def build_dfa_design(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    al = tuple(spec.get("alphabet") or nt.alphabet_binary)
    pts = _scale(DESIGN_POINTS, spec.get("points"))
    for _ in range(800):
        a1 = random_atom(rng, al, ["count_mod", "len_mod"])
        a2 = random_atom(rng, al, ["ends", "starts", "contains", "nth"])
        lp = LP.all_of(a1, a2)
        m = B.moore_minimize(B.complete(B.restrict_reachable(lp.dfa()), "__t")).dfa
        if not 4 <= len(m.states) <= 6:
            continue
        fps = dfa_fingerprints(m)
        if fps & avoid:
            continue
        r1 = random_atom(rng, al, ["contains", "ends", "starts", "nth_from_end", "count_mod"])
        r2 = random_atom(rng, al, ["contains", "ends", "starts", "nth"])
        lr = LP.any_of(r1, r2) if r1.kind != r2.kind and rng.random() < 0.8 else r1
        if lr.kind == "or":
            from exampredict.capabilities.fam_automata import _redundant_union
            if _redundant_union(lr):
                continue
        fr = dfa_fingerprints(lr.dfa())
        if fr & avoid or fr & fps:
            continue
        break
    else:
        raise GenerationError("no design instance")
    names = B.canonical_bfs_names(m, nt.state_prefix)
    m = B.rename(m, names)
    m = DFA.make(sorted(m.states, key=lambda q: int(q[len(nt.state_prefix):])), al, m.transitions(), m.start, m.finals)
    pred = lp.predicate()
    yes = [w for w in words(al, 7) if pred(w)][:3]
    # near misses: each violates exactly one of the two conditions
    p1, p2 = (x.predicate() for x in lp.parts)
    no = [next(w for w in words(al, 7, 2) if p1(w) and not p2(w)),
          next(w for w in words(al, 7, 2) if p2(w) and not p1(w))]
    sem = {"langprop": lp.to_dict(), "min_dfa": m.to_dict(), "regex_lang": lr.to_dict(),
           "regex": RX.to_text(lr.regex()), "yes": yes, "no": no, "alphabet": list(al)}
    return _render_design(sem, pts, nt, fps | fr)


def _render_design(sem: dict, pts: dict[str, int], nt: Notation, fps: set) -> TaskInstance:
    al = tuple(sem["alphabet"])
    lp, lr = LP.from_dict(sem["langprop"]), LP.from_dict(sem["regex_lang"])
    m = dfa_from_dict(sem["min_dfa"])
    alph = r"\{" + ",".join(al) + r"\}"
    intro = (rf"Sei $\Sigma = {alph}$. Wir betrachten die Sprachen" + r"\begin{itemize}" +
             rf"\item $L_1$ ist die Menge aller Wörter $w \in \Sigma^\ast$, für die gilt: {lp.describe_de()}." +
             rf"\item $L_2$ ist die Menge aller Wörter $w \in \Sigma^\ast$, für die gilt: {lr.describe_de()}." +
             r"\end{itemize}")
    sol_a = (r"Zum Beispiel " + ", ".join(f"${_word_tex(w)}$" for w in sem["yes"]) + r" $\in L_1$ und " +
             ", ".join(f"${_word_tex(w)}$" for w in sem["no"]) + r" $\notin L_1$ (jeweils direkt nachprüfbar).")
    parts = [Part("a", pts["words"], r"Geben Sie drei Wörter aus $L_1$ und zwei Wörter aus $\Sigma^\ast \setminus L_1$ "
                  r"an.", sol_a, _split_rubric(pts["words"], [("Wörter korrekt", 1)] * 2), 1.8, "language_words")]
    reps = {}
    q0 = [m.start]
    reps[m.start] = ""
    while q0:
        s = q0.pop(0)
        for a in al:
            t = m.step(s, a)
            if t not in reps:
                reps[t] = reps[s] + a
                q0.append(t)
    fig = _fa_figure(m.states, m.delta, [m.start], m.finals)
    sol_b = (r"Der Automat merkt sich gleichzeitig beide Bedingungen (Produktidee) und wird anschließend minimiert. "
             r"Minimaler totaler DEA:" + fig + r"\begin{center}" +
             transition_table(list(m.states), al, lambda q, a: state_tex(m.step(q, a)), [m.start], m.finals) +
             r"\end{center}" + r"Bedeutung der Zustände (jeweils ein kürzestes Wort, das hineinführt): " +
             ", ".join(rf"${state_tex(q)}$: ${_word_tex(reps[q])}$" for q in m.states) +
             r". Jeder andere DEA mit derselben Sprache ist ebenfalls richtig; ein nicht akzeptierender "
             r"Fangzustand darf bei partieller Übergangsfunktion weggelassen werden.")
    parts.append(Part("b", pts["dfa"], r"Zeichnen Sie einen deterministischen endlichen Automaten $M$, der genau $L_1$ erkennt.",
                      sol_b, _split_rubric(pts["dfa"], [("Zustandsidee", 1.5), ("Übergänge korrekt", 2.5),
                                                        ("Start/Endzustände", 1)]), 7.5, "dfa_construct"))
    r = RX.parse(sem["regex"], al)
    nt_rx = RX.RegexNotation(union=nt.regex_union, star=nt.regex_star)
    sol_c = (rf"\[\gamma = {RX.to_latex(r, nt_rx)}\]" + r"(Jeder äquivalente Ausdruck ist richtig.) " +
             (r"Die beiden Teilausdrücke beschreiben die beiden durch „oder“ verbundenen Bedingungen; "
              r"$\mid$ bildet die Vereinigung." if lr.kind == "or" else
              r"Der Ausdruck setzt die Bedingung direkt um."))
    parts.append(Part("c", pts["regex"], rf"Geben Sie einen regulären Ausdruck $\gamma \in {nt.regex_set}(\Sigma)$ mit "
                      rf"${nt.regex_lang}(\gamma) = L_2$ an.", sol_c,
                      _split_rubric(pts["regex"], [("Ausdruck korrekt", 3), ("Teilideen erkennbar", 1)]),
                      3.5, "regex_construct"))
    return TaskInstance("dfa_design", VERSION, "Automaten und reguläre Ausdrücke entwerfen", intro, parts, sem,
                        fingerprints={"language": sorted(map(repr, fps))[:2]})


def check_dfa_design(ti: TaskInstance) -> dict:
    s = ti.semantic
    al = tuple(s["alphabet"])
    lp, lr = LP.from_dict(s["langprop"]), LP.from_dict(s["regex_lang"])
    m = dfa_from_dict(s["min_dfa"])
    checks = []
    ok, ce = V.equivalent(V.dfa_acceptor(m), V.dfa_acceptor(lp.dfa()))
    checks.append({"check": "L(M) = L1 (product-construction DFA, product BFS)", "ok": ok, "counterexample": ce})
    b_ok, b_ce, n = V.bounded_agree(lp.predicate(), m.accepts, al, 10)
    checks.append({"check": "L(M) vs string predicate |w| <= 10", "ok": b_ok, "counterexample": b_ce, "level": "bounded"})
    k, _ = V.brzozowski_minimal(V.dfa_as_nfa(m))
    checks.append({"check": "claimed DFA is minimal (Brzozowski size)", "ok": k == len(m.states) and m.is_total()})
    checks.append({"check": "example words", "ok": all(lp.predicate()(w) for w in s["yes"]) and
                   not any(lp.predicate()(w) for w in s["no"])})
    r = RX.parse(s["regex"], al)
    ok2, ce2 = V.equivalent(V.regex_acceptor(r, al), V.dfa_acceptor(lr.dfa()))
    checks.append({"check": "φ(γ) = L2 (Thompson vs property DFA)", "ok": ok2, "counterexample": ce2})
    b2, _, _ = V.bounded_agree(lr.predicate(), lambda w: V.regex_accepts(r, w, al), al, 9)
    checks.append({"check": "φ(γ) vs string predicate |w| <= 9", "ok": b2, "level": "bounded"})
    pic, _ = tikz_automaton(list(m.states), m.delta, [m.start], m.finals)
    rp = check_render(pic, list(m.states), m.delta, [m.start], m.finals)
    checks.append({"check": "drawn DFA = semantic DFA", "ok": not rp, "problems": rp})
    for p in ti.parts:
        rb = check_rubric(p)
        checks.append({"check": f"rubric part {p.label}", "ok": not rb, "problems": rb})
    return validation_record("exact", checks)


# =========================================================================== regular-expression simplification
def enumerate_regexes(alphabet: tuple[str, ...], max_size: int):
    """All expression trees (binary cat/alt, unary star/plus) with size <= max_size."""
    by: dict[int, list] = {1: [RX.EMPTY, RX.EPS] + [RX.sym(a) for a in alphabet]}
    for s in range(2, max_size + 1):
        out = []
        for x in by[s - 1]:
            out.append(RX.star(x))
            out.append(RX.plus(x))
        for ls in range(1, s - 1):
            rs = s - 1 - ls
            for x in by[ls]:
                for y in by.get(rs, []):
                    out.append(("cat", (x, y)))
                    out.append(("alt", (x, y)))
        by[s] = out
    return by


def _smallest_equivalent_size(r: tuple, alphabet: tuple[str, ...], below: int) -> int | None:
    target = V.canonical_fingerprint(V.regex_acceptor(r, alphabet))
    by = enumerate_regexes(alphabet, below)
    for s in range(1, below + 1):
        for x in by[s]:
            if V.canonical_fingerprint(V.regex_acceptor(x, alphabet)) == target:
                return s
    return None


_RULE_TEX = {"union_empty": r"\gamma \mid \emptyset \equiv \gamma",
             "cat_empty": r"\gamma\,\emptyset \equiv \emptyset",
             "star_star": r"(\gamma^{\star})^{\star} \equiv \gamma^{\star}",
             "eps_union_star": r"(\varepsilon \mid \gamma)^{\star} \equiv \gamma^{\star}",
             "unroll_star": r"\varepsilon \mid \gamma\gamma^{\star} \equiv \gamma^{\star}",
             "absorb_union": r"\gamma \mid \gamma^{\star} \equiv \gamma^{\star}",
             "split_star": r"(\gamma^{\star}\delta^{\star})^{\star} \equiv (\gamma \mid \delta)^{\star}",
             "prefix_star": r"\gamma^{\star}(\gamma \mid \delta)^{\star} \equiv (\gamma \mid \delta)^{\star}",
             "dup_union": r"\gamma \mid \gamma \equiv \gamma",
             "star_twice": r"\gamma^{\star}\gamma^{\star} \equiv \gamma^{\star}",
             "cat_eps": r"\varepsilon\gamma \equiv \gamma"}
_INFLATE = list(_RULE_TEX)


def _inflate_once(rng: random.Random, r: tuple, used: set[str], al: tuple[str, ...]) -> tuple[tuple, str] | None:
    """Apply one language-preserving expansion (a rule not used before) at a random position."""
    pos = _positions(r)
    options = [(i, rule) for i, (_, node) in enumerate(pos) for rule in _INFLATE
               if rule not in used and _expand(node, rule, al[0]) is not None]
    if not options:
        return None
    i, rule = rng.choice(options)
    path, node = pos[i]
    return _replace(r, path, _expand(node, rule, rng.choice(al))), rule


def _expand(x: tuple, rule: str, letter: str) -> tuple | None:
    """One expansion step; reading the result right-to-left is an application of ``_RULE_TEX[rule]``."""
    if rule == "union_empty" and x[0] != "empty":
        return ("alt", (x, RX.EMPTY))
    if rule == "cat_empty" and x[0] == "empty":
        return ("cat", (RX.sym(letter), x))
    if rule == "dup_union" and x[0] in ("sym", "cat") and RX.size(x) <= 3:
        return ("alt", (x, x))
    if rule == "cat_eps" and x[0] == "sym":
        return ("cat", (RX.EPS, x))
    if x[0] != "star":
        return None
    g = x[1]
    if rule == "star_star":
        return RX.star(x)
    if rule == "eps_union_star":
        return RX.star(("alt", (RX.EPS, g)))
    if rule == "unroll_star" and RX.size(g) <= 3:
        return ("alt", (RX.EPS, ("cat", (g, x))))
    if rule == "absorb_union" and RX.size(g) <= 3:
        return ("alt", (g, x))
    if rule == "star_twice":
        return ("cat", (x, x))
    if g[0] == "alt" and len(g[1]) == 2:
        u, v = g[1]
        if rule == "split_star":
            return RX.star(("cat", (RX.star(u), RX.star(v))))
        if rule == "prefix_star":
            return ("cat", (RX.star(u), x))
    return None


def _positions(r: tuple, path: tuple = ()) -> list:
    out = [(path, r)]
    if r[0] in ("cat", "alt"):
        for i, x in enumerate(r[1]):
            out += _positions(x, path + (i,))
    elif r[0] in ("star", "plus"):
        out += _positions(r[1], path + (0,))
    return out


def _replace(r: tuple, path: tuple, new: tuple) -> tuple:
    if not path:
        return new
    i = path[0]
    if r[0] in ("cat", "alt"):
        items = list(r[1])
        items[i] = _replace(items[i], path[1:], new)
        return (r[0], tuple(items))
    return (r[0], _replace(r[1], path[1:], new))


def build_regex_simplify(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    al = tuple(spec.get("alphabet") or nt.alphabet_letters)
    total = spec.get("points") or 4
    pool = enumerate_regexes(al, 5)
    cands = [x for s in (4, 5) for x in pool[s] if RX.EMPTY not in _leaves(x) and RX.EPS not in _leaves(x)
             and "star" in repr(x) and len(RX.symbols_used(x)) == 2 and "plus" not in repr(x)]
    for _ in range(300):
        target = rng.choice(cands)
        fp = V.canonical_fingerprint(V.regex_acceptor(target, al))
        if ("lang", fp) in avoid or any(("lang", f) in avoid for f in _renamed_fps(target, al)):
            continue
        small = _smallest_equivalent_size(target, al, RX.size(target) - 1)
        if small is not None:
            continue
        steps = [target]
        rules: list[str] = []
        cur = target
        for _k in range(rng.choice((3, 4))):
            res = _inflate_once(rng, cur, set(rules), al)
            if res is None:
                break
            cur, rule = res
            steps.append(cur)
            rules.append(rule)
        language_rules = {"split_star", "prefix_star", "unroll_star", "absorb_union", "eps_union_star", "star_twice"}
        if len(rules) < 3 or not set(rules) & language_rules or not 12 <= RX.size(cur) <= 22:
            continue
        break
    else:
        raise GenerationError("no simplification instance")
    chain = list(reversed(steps))
    sem = {"alphabet": list(al), "original": RX.to_text(cur), "chain": [RX.to_text(x) for x in chain],
           "rules": list(reversed(rules)), "result": RX.to_text(target), "result_size": RX.size(target)}
    nt_rx = RX.RegexNotation(union=nt.regex_union, star=nt.regex_star)
    lines = []
    for i in range(1, len(chain)):
        lines.append(rf"&\equiv {RX.to_latex(chain[i], nt_rx)} && \text{{wegen }} {_RULE_TEX[sem['rules'][i - 1]]}")
    sol = (r"\begin{align*}" + RX.to_latex(chain[0], nt_rx) + r"\\" + r"\\".join(lines) + r"\end{align*}" +
           rf"Ergebnis: ${RX.to_latex(target, nt_rx)}$. Es gibt keinen kürzeren äquivalenten Ausdruck "
           rf"(alle Ausdrücke mit weniger als {RX.size(target)} Symbolen und Operatoren wurden geprüft).")
    parts = [Part("a", total, rf"Vereinfachen Sie den regulären Ausdruck \[\gamma = {RX.to_latex(cur, nt_rx)}\] "
                  r"so weit wie möglich. Geben Sie die verwendeten Regeln an.", sol,
                  _split_rubric(total, [("Umformungen korrekt und begründet", 2),
                                        ("äquivalenter Ausdruck minimaler Länge (jede Form gleicher Länge zählt)", 2)]),
                  4.0, "regex_simplify")]
    return TaskInstance("regex_simplify", VERSION, "Reguläre Ausdrücke vereinfachen",
                        rf"Sei $\Sigma = \{{{','.join(al)}\}}$.", parts, sem,
                        fingerprints={"regex": [sem["original"]], "language": [repr(("lang", fp))]})


def _leaves(x: tuple) -> list:
    if x[0] in ("cat", "alt"):
        return [l for y in x[1] for l in _leaves(y)]
    if x[0] in ("star", "plus"):
        return _leaves(x[1])
    return [x]


def _renamed_fps(r: tuple, al: tuple[str, ...]) -> list:
    out = []
    for perm in itertools.permutations(al):
        ren = dict(zip(al, perm))
        out.append(V.canonical_fingerprint(V.regex_acceptor(_rename_rx(r, ren), al)))
    return out


def _rename_rx(r: tuple, ren: dict[str, str]) -> tuple:
    if r[0] == "sym":
        return RX.sym(ren[r[1]])
    if r[0] in ("cat", "alt"):
        return (r[0], tuple(_rename_rx(x, ren) for x in r[1]))
    if r[0] in ("star", "plus"):
        return (r[0], _rename_rx(r[1], ren))
    return r


def check_regex_simplify(ti: TaskInstance) -> dict:
    s = ti.semantic
    al = tuple(s["alphabet"])
    chain = [RX.parse(x, al) for x in s["chain"]]
    checks = []
    for i in range(len(chain) - 1):
        ok, ce = V.equivalent(V.regex_acceptor(chain[i], al), V.regex_acceptor(chain[i + 1], al))
        checks.append({"check": f"step {i + 1} preserves the language (Thompson, product BFS)", "ok": ok,
                       "counterexample": ce})
    ok, ce = V.equivalent(V.regex_acceptor(chain[0], al), V.regex_acceptor(chain[-1], al))
    checks.append({"check": "original ≡ result", "ok": ok, "counterexample": ce})
    res = chain[-1]
    small = _smallest_equivalent_size(res, al, RX.size(res) - 1)
    checks.append({"check": f"no equivalent expression with size < {RX.size(res)} (exhaustive enumeration)",
                   "ok": small is None})
    checks.append({"check": "result is strictly shorter than the original",
                   "ok": RX.size(res) < RX.size(chain[0])})
    for p in ti.parts:
        rb = check_rubric(p)
        checks.append({"check": f"rubric part {p.label}", "ok": not rb, "problems": rb})
    return validation_record("exact", checks)
