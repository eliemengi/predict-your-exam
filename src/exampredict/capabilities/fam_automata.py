"""Task families on finite automata, regular grammars and regular expressions (locale: de).

Each family has ``build(rng, spec, nt, avoid)`` (construct an instance with claimed solutions) and
``check(instance)`` (independent validation from the stored semantic objects only). No course data: the
course passes notation, alphabet, point split and an originality corpus (``avoid``: language fingerprints).
"""
from __future__ import annotations

import itertools
import random
from typing import Any

from exampredict.capabilities import fa_build as B
from exampredict.capabilities import fa_verify as V
from exampredict.capabilities import langprops as LP
from exampredict.capabilities import regex as RX
from exampredict.capabilities.fa import DFA, NFA, dfa_from_dict, nfa_from_dict, words
from exampredict.capabilities.render_fa import check_render, state_tex, tikz_automaton, transition_table
from exampredict.capabilities.tasks import (GenerationError, Notation, Part, TaskInstance, check_rubric,
                                            validation_record)

VERSION = "2"


# --------------------------------------------------------------------------- helpers
def fingerprints_modulo_renaming(acc_builder, alphabet: tuple[str, ...]) -> set:
    """Language fingerprints for every bijective renaming of the alphabet (cosmetic renaming is no novelty)."""
    out = set()
    for perm in itertools.permutations(alphabet):
        out.add(acc_builder(dict(zip(alphabet, perm))))
    return out


def lang_fingerprint_dfa(d: DFA, ren: dict[str, str] | None = None) -> tuple:
    if ren:
        d = DFA.make(d.states, d.alphabet, {(q, ren[a]): t for (q, a), t in d.transitions().items()}, d.start,
                     d.finals)
    fp = V.canonical_fingerprint(V.dfa_acceptor(d))
    return ("lang", fp)


def dfa_fingerprints(d: DFA) -> set:
    return {lang_fingerprint_dfa(d, dict(zip(d.alphabet, p))) for p in itertools.permutations(d.alphabet)}


def regex_fingerprint(r: tuple, alphabet: tuple[str, ...]) -> tuple:
    return ("lang", V.canonical_fingerprint(V.regex_acceptor(r, alphabet)))


def _rename_nfa(n: NFA, prefix: str) -> tuple[NFA, dict[str, str]]:
    names = {q: f"{prefix}{i}" for i, q in enumerate(n.states)}
    delta: dict[tuple[str, str], set[str]] = {}
    for q, a, t in n.delta:
        delta.setdefault((names[q], a), set()).add(names[t])
    return NFA.make([names[q] for q in n.states], n.alphabet, delta, [names[q] for q in n.starts],
                    [names[q] for q in n.finals]), names


def _set_tex(items: list[str], f=state_tex) -> str:
    return r"\{" + ", ".join(f(x) for x in items) + r"\}" if items else r"\emptyset"


def _word_tex(w: str) -> str:
    return w if w else r"\varepsilon"


def _nfa_table(n: NFA) -> str:
    return transition_table(list(n.states), n.alphabet,
                            lambda q, a: _set_tex([t for t in n.states if t in n.succ(q, a)]),
                            n.starts, n.finals)


def _dfa_table(d: DFA, label=state_tex) -> str:
    return transition_table(list(d.states), d.alphabet,
                            lambda q, a: label(d.step(q, a)) if d.step(q, a) is not None else "-",
                            [d.start], d.finals, label=label)


def _fa_figure(states, edges, starts, finals, label=state_tex, font="") -> str:
    pic, _ = tikz_automaton(list(states), edges, starts, finals, label=label, font=font)
    return r"\begin{center}" + "\n" + pic + "\n" + r"\end{center}"


def _scale(default: dict[str, int], total: int | None) -> dict[str, int]:
    if total is None:
        return dict(default)
    s = sum(default.values())
    raw = {k: v * total / s for k, v in default.items()}
    out = {k: max(1, int(v)) for k, v in raw.items()}
    rest = total - sum(out.values())
    for k in sorted(raw, key=lambda k: raw[k] - int(raw[k]), reverse=True):
        if rest <= 0:
            break
        out[k] += 1
        rest -= 1
    while sum(out.values()) > total:
        k = max(out, key=out.get)
        out[k] -= 1
    return out


def _split_rubric(total: int, items: list[tuple[str, float]]) -> list[tuple[str, int]]:
    s = sum(w for _, w in items)
    pts = [max(0, int(total * w / s)) for _, w in items]
    i = 0
    while sum(pts) < total:
        pts[i % len(pts)] += 1
        i += 1
    while sum(pts) > total:
        j = max(range(len(pts)), key=lambda k: pts[k])
        pts[j] -= 1
    return [(t, p) for (t, _), p in zip(items, pts) if p > 0]


def random_atom(rng: random.Random, alphabet: tuple[str, ...], kinds: list[str]) -> LP.LangProp:
    k = rng.choice(kinds)
    if k in ("contains", "ends", "starts"):
        n = rng.choice((2, 2, 3)) if k != "starts" else 2
        u = "".join(rng.choice(alphabet) for _ in range(n))
        return LP.atom(k, alphabet, u)
    if k == "nth_from_end":
        return LP.atom(k, alphabet, rng.choice((2, 3)), rng.choice(alphabet))
    if k == "count_mod":
        m = rng.choice((2, 3))
        return LP.atom(k, alphabet, rng.choice(alphabet), m, rng.randrange(m))
    if k == "len_mod":
        m = rng.choice((2, 3))
        return LP.atom(k, alphabet, m, rng.randrange(m))
    if k == "nth":
        return LP.atom(k, alphabet, rng.choice((2, 3)), rng.choice(alphabet))
    raise ValueError(k)


def _redundant_union(lp: LP.LangProp) -> bool:
    """True if one operand of a union contains another (the union would hide a trivial part)."""
    u = V.dfa_acceptor(lp.dfa())
    return any(V.equivalent(u, V.dfa_acceptor(p.dfa()))[0] for p in lp.parts)


def _min_total(d: DFA) -> B.MooreResult:
    return B.moore_minimize(B.complete(B.restrict_reachable(d), "__trap"))


# =========================================================================== family: NFA chain
NFA_CHAIN_POINTS = {"why_not_dfa": 2, "words": 3, "subset": 8, "grammar": 4, "derivation": 2, "regex": 5}


def build_nfa_chain(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    al = tuple(spec.get("alphabet") or nt.alphabet_binary)
    pts = _scale(NFA_CHAIN_POINTS, spec.get("points"))
    kinds = spec.get("atom_kinds") or ["contains", "ends", "starts", "nth_from_end"]
    lo, hi = spec.get("dfa_states", (4, 6))
    for _ in range(400):
        a1, a2 = random_atom(rng, al, kinds), random_atom(rng, al, kinds)
        if a1.kind == a2.kind or a1 == a2:
            continue
        lp = LP.any_of(a1, a2)
        if _redundant_union(lp):
            continue
        nfa0 = lp.nfa("p")
        nfa, _ = _rename_nfa(nfa0, nt.state_prefix)
        sub = B.subset_construction(nfa, keep_empty=True)
        if not lo <= len(sub.dfa.states) <= hi:
            continue
        fps = dfa_fingerprints(sub.dfa)
        if fps & avoid:
            continue
        if "{}" in sub.subsets:
            continue
        break
    else:
        raise GenerationError("no NFA instance within the size constraints")
    # rename DFA states q0.. in discovery order
    qn = {s: f"q{i}" for i, s in enumerate(sub.dfa.states)}
    dfa = B.rename(sub.dfa, qn)
    subsets = {qn[s]: sorted(v, key=nfa.states.index) for s, v in sub.subsets.items()}
    grammar = B.dfa_to_regular_grammar(dfa)
    # test words: one accepted, one rejected, one more (length 3..6), distinct
    pool = [w for w in words(al, 6, 3)]
    rng.shuffle(pool)
    acc = [w for w in pool if nfa.accepts(w)]
    rej = [w for w in pool if not nfa.accepts(w)]
    tests = [acc[0], rej[0], rng.choice([w for w in pool if w not in (acc[0], rej[0])])]
    rng.shuffle(tests)
    dw = next(w for w in sorted(acc, key=lambda w: (len(w), w)) if len(w) >= 4)
    deriv = B.leftmost_regular_derivation(grammar, dw)
    regex = lp.regex()
    eps_in = nfa.accepts("")
    sem = {"langprop": lp.to_dict(), "nfa": nfa.to_dict(), "dfa": dfa.to_dict(), "subsets": subsets,
           "grammar": grammar.to_dict(), "tests": tests, "derivation_word": dw,
           "derivation": [list(f) for f in deriv] if deriv else None, "regex": RX.to_text(regex),
           "epsilon_in_L": eps_in, "alphabet": list(al)}
    return _render_nfa_chain(sem, pts, nt, fps)


def _render_nfa_chain(sem: dict, pts: dict[str, int], nt: Notation, fps: set) -> TaskInstance:
    nfa, dfa = nfa_from_dict(sem["nfa"]), dfa_from_dict(sem["dfa"])
    al = tuple(sem["alphabet"])
    alph = r"\{" + ",".join(al) + r"\}"
    fig = _fa_figure(nfa.states, nfa.delta, nfa.starts, nfa.finals)
    intro = (rf"Gegeben ist der NEA $M = {nt.nfa_tuple}$ mit $\Sigma = {alph}$, "
             rf"$Z = {_set_tex(list(nfa.states))}$, $S = {_set_tex(sorted(nfa.starts, key=nfa.states.index))}$ und "
             rf"$E = {_set_tex(sorted(nfa.finals, key=nfa.states.index))}$. Die Übergangsfunktion $\delta$ ist durch "
             r"den folgenden Zustandsgraphen gegeben (fehlende Übergänge führen in die leere Menge):")
    parts: list[Part] = []
    # (a) why not a DFA
    wit = nfa.nondeterminism_witnesses()
    reasons = []
    if "start_set" in wit:
        reasons.append(rf"$M$ besitzt mit $S = {_set_tex(sorted(nfa.starts, key=nfa.states.index))}$ mehr als einen "
                       r"Startzustand; ein DEA hat genau einen Startzustand $z_0$.")
    for w in wit:
        if w != "start_set":
            q, a = w.split(":")
            reasons.append(rf"$\delta({state_tex(q)}, {a}) = {_set_tex(sorted(nfa.succ(q, a), key=nfa.states.index))}$ "
                           r"enthält mehr als einen Folgezustand.")
    parts.append(Part("a", pts["why_not_dfa"], r"Begründen Sie, warum $M$ kein DEA ist.",
                      " ".join(reasons[:2]) + " (Jeder dieser Gründe genügt.)",
                      [("ein korrekter Grund (Startzustandsmenge oder mehrdeutiger Übergang)", pts["why_not_dfa"])],
                      2.0, "nfa_nondeterminism"))
    # (b) membership
    lines = []
    for w in sem["tests"]:
        cur = set(nfa.starts)
        trace = [_set_tex(sorted(cur, key=nfa.states.index))]
        for a in w:
            cur = {t for q in cur for t in nfa.succ(q, a)}
            trace.append(_set_tex(sorted(cur, key=nfa.states.index)))
        ok = bool(cur & nfa.finals)
        seq = trace[0] + "".join(rf" \xrightarrow{{{a}}} {t}" for a, t in zip(w, trace[1:]))
        lines.append(rf"\item $w = {w}$: ${seq}$; " +
                     (r"die letzte Menge enthält einen Endzustand, also $w \in L(M)$." if ok else
                      r"die letzte Menge enthält keinen Endzustand, also $w \notin L(M)$."))
    sol_b = r"Man verfolgt die Menge der erreichbaren Zustände $\delta^\ast(S, \cdot)$:" + \
        r"\begin{itemize}" + "".join(lines) + r"\end{itemize}"
    ws = ", ".join(f"${x}$" for x in sem["tests"])
    parts.append(Part("b", pts["words"], rf"Entscheiden Sie für die Wörter {ws}, ob sie in $L(M)$ liegen. "
                      r"Begründen Sie Ihre Antwort jeweils mit der Folge der erreichbaren Zustandsmengen.",
                      sol_b, _split_rubric(pts["words"], [("je Wort richtige Entscheidung mit Begründung", 1)] * 3),
                      3.0, "nfa_membership"))
    # (c) subset construction
    qlab = {q: rf"q_{{{q[1:]}}}" for q in dfa.states}
    rows = [r"\begin{tabular}{lll" + "l" * len(al) + "}", r"\toprule",
            r"neuer Zustand & Teilmenge von $Z$ & " + " & ".join(f"$\\delta'(\\cdot,{a})$" for a in al) + r" & Endzust.? \\",
            r"\midrule"]
    for q in dfa.states:
        rows.append(f"${qlab[q]}$ & ${_set_tex(sem['subsets'][q])}$ & " +
                    " & ".join(f"${qlab[dfa.step(q, a)]}$" for a in al) +
                    (r" & ja \\" if q in dfa.finals else r" & nein \\"))
    rows += [r"\bottomrule", r"\end{tabular}"]
    dfig = _fa_figure(dfa.states, dfa.delta, [dfa.start], dfa.finals, label=lambda q: qlab[q])
    sol_c = (rf"Start mit $q_0 := S = {_set_tex(sem['subsets']['q0'])}$; für jede neu entstehende Teilmenge $T$ und jedes "
             r"Symbol $a$ wird $\delta'(T,a) = \bigcup_{z\in T}\delta(z,a)$ berechnet. Endzustände sind alle Teilmengen, "
             r"die einen Endzustand von $M$ enthalten. Es entstehen nur die folgenden erreichbaren Zustände:"
             r"\par\medskip\begin{center}" + "\n".join(rows) + r"\end{center}" + dfig +
             rf"Der DEA $M' = (\{{{', '.join(qlab[q] for q in dfa.states)}\}}, \Sigma, \delta', q_0, "
             rf"\{{{', '.join(qlab[q] for q in dfa.states if q in dfa.finals)}\}})$ ist total und erfüllt $L(M') = L(M)$. "
             r"(Andere Zustandsnamen sind natürlich zulässig.)")
    parts.append(Part("c", pts["subset"], r"Wandeln Sie $M$ mit der Potenzmengenkonstruktion (Rabin–Scott) in einen "
                      r"äquivalenten DEA $M'$ um. Erzeugen Sie dabei nur von der Startmenge aus erreichbare Zustände. "
                      r"Geben Sie die Übergangstabelle und den Zustandsgraphen von $M'$ an.",
                      sol_c, _split_rubric(pts["subset"], [("Startzustand $S$ korrekt", 1), ("alle Übergänge korrekt", 4),
                                                           ("nur erreichbare Zustände, vollständig", 1.5),
                                                           ("Endzustände korrekt", 1.5)]),
                      8.0, "subset_construction"))
    # (d) grammar
    gram = sem["grammar"]
    by_var: dict[str, list[str]] = {}
    for (lhs, rhs) in gram["productions"]:
        by_var.setdefault(lhs[0], []).append("".join(rhs[:1]) + (qlab[rhs[1]] if len(rhs) == 2 else ""))
    prod_tex = r",\\ ".join(rf"{qlab[v]} &\rightarrow " + r" \mid ".join(by_var[v]) for v in dfa.states if v in by_var)
    eps_note = (r" Da $\varepsilon \in L(M')$ gilt, erzeugt $G$ genau $L(M') \setminus \{\varepsilon\}$ "
                r"(eine reguläre Grammatik kann $\varepsilon$ nicht erzeugen)." if sem["epsilon_in_L"] else
                r" Da $\varepsilon \notin L(M')$, gilt sogar $L(G) = L(M')$.")
    sol_d = (r"Konstruktion: $V := Z'$, Startvariable $q_0$; für jeden Übergang $\delta'(q,a) = q'$ die Regel "
             r"$q \rightarrow a\,q'$ und zusätzlich $q \rightarrow a$, falls $q'$ ein Endzustand ist:"
             r"\[\begin{aligned}" + prod_tex + r".\end{aligned}\]" + eps_note)
    parts.append(Part("d", pts["grammar"], r"Wandeln Sie $M'$ mit dem Verfahren aus der Vorlesung in eine reguläre "
                      r"Grammatik $G = " + nt.grammar_tuple.strip("()").join(["(", ")"]) + r"$ um. Welche Sprache erzeugt $G$ "
                      r"(im Vergleich zu $L(M')$)?", sol_d,
                      _split_rubric(pts["grammar"], [("Regeln $q \\rightarrow a q'$ vollständig", 2),
                                                     ("Abschlussregeln $q \\rightarrow a$ korrekt", 1),
                                                     ("Aussage zu $\\varepsilon$ / $L(G)$", 1)]),
                      5.0, "dfa_to_regular_grammar", ["c"]))
    # (e) derivation
    forms = sem["derivation"]
    der = r" \Rightarrow ".join("".join(qlab.get(s, s) for s in f) for f in forms)
    parts.append(Part("e", pts["derivation"], rf"Geben Sie für das Wort $w = {sem['derivation_word']}$ eine Ableitung in "
                      r"$G$ an.", rf"\[{der}\]", [("korrekte Ableitung (jeder Schritt eine Regel aus $P$)",
                                                    pts["derivation"])], 2.5, "grammar_derivation", ["d"]))
    # (f) regex
    r = RX.parse(sem["regex"], al)
    nt_rx = RX.RegexNotation(union=nt.regex_union, star=nt.regex_star)
    lp = LP.from_dict(sem["langprop"])
    pieces = [rf"$\varphi({RX.to_latex(p.regex(), nt_rx)})$ = alle Wörter, für die gilt: {p.describe_de()}"
              for p in lp.parts]
    sol_f = (rf"\[\gamma = {RX.to_latex(r, nt_rx)}\]" + r"Begründung: $M$ ist die Vereinigung zweier Teilautomaten "
             r"(je einer pro Startzustand); es gilt " + "; ".join(pieces) + r". Die Vereinigung entspricht dem "
             r"Operator $\mid$. (Jeder äquivalente Ausdruck ist richtig.)")
    parts.append(Part("f", pts["regex"], rf"Geben Sie einen regulären Ausdruck $\gamma \in {nt.regex_set}(\Sigma)$ mit "
                      rf"${nt.regex_lang}(\gamma) = L(M)$ an.", sol_f,
                      _split_rubric(pts["regex"], [("Teilausdrücke korrekt", 3), ("korrekte Kombination", 2)]),
                      4.0, "regex_construct"))
    return TaskInstance("nfa_chain", VERSION, "Endliche Automaten, Grammatik und regulärer Ausdruck", intro, parts,
                        sem, fingerprints={"language": sorted(map(repr, fps))[:1]}, figure=fig)


def check_nfa_chain(ti: TaskInstance) -> dict:
    sem = ti.semantic
    al = tuple(sem["alphabet"])
    nfa, dfa = nfa_from_dict(sem["nfa"]), dfa_from_dict(sem["dfa"])
    lp = LP.from_dict(sem["langprop"])
    checks: list[dict] = []
    # independent formalisations of the language
    ok, ce = V.equivalent(V.nfa_acceptor(nfa), V.dfa_acceptor(lp.dfa()))
    checks.append({"check": "NFA ≡ property DFA (product BFS)", "ok": ok, "counterexample": ce})
    b_ok, b_ce, n = V.bounded_agree(lp.predicate(), nfa.accepts, al, 10)
    checks.append({"check": "NFA vs string predicate, all words |w| <= 10", "ok": b_ok, "counterexample": b_ce,
                   "words": n, "level": "bounded"})
    checks.append({"check": "M is not deterministic", "ok": not nfa.is_deterministic()})
    acc = V.nfa_acceptor(nfa)
    for w in sem["tests"]:
        checks.append({"check": f"membership {w}", "ok": V.accepts(acc, w) == lp.predicate()(w)})
    probs = V.check_subset_construction(nfa, dfa, sem["subsets"])
    checks.append({"check": "subset construction (start, transitions, finals, reachability)", "ok": not probs,
                   "problems": probs})
    k, _ = V.brzozowski_minimal(nfa)
    ok2, ce2 = V.equivalent(V.dfa_acceptor(dfa), V.nfa_acceptor(nfa))
    checks.append({"check": "L(M') = L(M) (product BFS)", "ok": ok2, "counterexample": ce2})
    checks.append({"check": "Brzozowski minimal size <= |Z'|", "ok": k <= len(dfa.states) + 1, "minimal": k})
    g = sem["grammar"]
    prods = [(tuple(l), tuple(r)) for l, r in g["productions"]]
    # structural: exactly the construction rules
    expect = set()
    for (q, a), t in dfa.transitions().items():
        expect.add(((q,), (a, t)))
        if t in dfa.finals:
            expect.add(((q,), (a,)))
    checks.append({"check": "grammar follows the DFA->grammar construction", "ok": set(prods) == expect})
    checks.append({"check": "grammar is type 3", "ok": V.chomsky_type_check(prods, set(g["variables"]),
                                                                              set(g["terminals"])) == 3})
    # language of the grammar via bounded derivation search vs L(M) \ {ε}
    gw = V.grammar_words_bounded(prods, g["start"], tuple(g["terminals"]), 7)
    lw = {w for w in words(al, 7) if w and nfa.accepts(w)}
    checks.append({"check": "L(G) = L(M) \\ {ε} for |w| <= 7 (derivation search)", "ok": gw == lw,
                   "level": "bounded"})
    # exact: grammar -> NFA (independent bitmask acceptor) vs DFA minus ε
    gn = _grammar_nfa_independent(g)
    ok3, ce3 = V.equivalent(gn, _without_epsilon(V.dfa_acceptor(dfa)))
    checks.append({"check": "L(G) = L(M') \\ {ε} exactly (grammar automaton vs product)", "ok": ok3,
                   "counterexample": ce3})
    forms = [tuple(f) for f in sem["derivation"]]
    dp = V.check_derivation(prods, forms)
    checks.append({"check": "derivation steps valid and end in the word", "ok": not dp and
                   "".join(forms[-1]) == sem["derivation_word"] and forms[0] == (g["start"],), "problems": dp})
    r = RX.parse(sem["regex"], al)
    ok4, ce4 = V.equivalent(V.regex_acceptor(r, al), V.nfa_acceptor(nfa))
    checks.append({"check": "φ(γ) = L(M) (Thompson + product BFS)", "ok": ok4, "counterexample": ce4})
    # render consistency of the drawn NFA
    pic, _ = tikz_automaton(list(nfa.states), nfa.delta, nfa.starts, nfa.finals)
    rp = check_render(pic, list(nfa.states), nfa.delta, nfa.starts, nfa.finals)
    checks.append({"check": "drawn NFA = semantic NFA (nodes, labels, start, final, edges)", "ok": not rp,
                   "problems": rp})
    for p in ti.parts:
        rb = check_rubric(p)
        checks.append({"check": f"rubric part {p.label}", "ok": not rb, "problems": rb})
    return validation_record("exact", checks)


def _grammar_nfa_independent(g: dict) -> V.Acceptor:
    """Grammar -> bitmask acceptor (own code; new final state index = |V|)."""
    vs = list(g["variables"])
    idx = {v: i for i, v in enumerate(vs)}
    fin = len(vs)
    succ: dict[tuple[int, str], int] = {}
    for lhs, rhs in g["productions"]:
        tgt = fin if len(rhs) == 1 else idx[rhs[1]]
        succ[(idx[lhs[0]], rhs[0])] = succ.get((idx[lhs[0]], rhs[0]), 0) | (1 << tgt)
    return V._bitmask_determinize(len(vs) + 1, tuple(g["terminals"]), succ, 1 << idx[g["start"]], 1 << fin)


def _without_epsilon(acc: V.Acceptor) -> V.Acceptor:
    """Acceptor for L \\ {ε}: tag the start configuration."""
    START = 10 ** 9

    def step(s: int, a: str) -> int:
        return acc.step(acc.start if s == START else s, a)
    return V.Acceptor(acc.alphabet, START, step, lambda s: s != START and s != -1 and acc.accepting(s))


# =========================================================================== family: DFA minimisation
MIN_POINTS = {"table": 6, "min_dfa": 4, "classes": 4}


def build_min(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    al = tuple(spec.get("alphabet") or nt.alphabet_binary)
    pts = _scale(MIN_POINTS, spec.get("points"))
    kinds = spec.get("atom_kinds") or ["contains", "ends", "count_mod", "len_mod", "starts", "nth"]
    lo, hi = spec.get("min_states", (3, 4))
    tot = spec.get("total_states", (5, 6))
    for _ in range(600):
        lp = random_atom(rng, al, kinds)
        if rng.random() < 0.5:
            other = random_atom(rng, al, kinds)
            if other.kind == lp.kind:
                continue
            lp = LP.any_of(lp, other) if rng.random() < 0.5 else LP.all_of(lp, other)
        mr = _min_total(lp.dfa())
        m = mr.dfa
        if not lo <= len(m.states) <= hi:
            continue
        extra = rng.randint(tot[0] - len(m.states), tot[1] - len(m.states))
        if extra < 1:
            continue
        try:
            infl, _ = _inflate_states(rng, m, extra)
        except GenerationError:
            continue
        if set(B.reachable_states(infl)) != set(infl.states):
            continue
        # shuffle names: start -> z0, others random order
        others = [q for q in infl.states if q != infl.start]
        rng.shuffle(others)
        names = {infl.start: f"{nt.state_prefix}0", **{q: f"{nt.state_prefix}{i + 1}" for i, q in enumerate(others)}}
        d = B.rename(infl, names)
        d = DFA.make(sorted(d.states, key=lambda s: int(s[len(nt.state_prefix):])), d.alphabet, d.transitions(),
                     d.start, d.finals)
        fps = dfa_fingerprints(d)
        if fps & avoid:
            continue
        if len(B.moore_minimize(d).dfa.states) != len(m.states):
            continue
        break
    else:
        raise GenerationError("no minimisation instance")
    mo = B.moore_minimize(d)
    dw = B.shortest_distinguishing_words(d)
    sem = {"dfa": d.to_dict(), "classes": [list(c) for c in mo.classes], "min_dfa": mo.dfa.to_dict(),
           "distinguishing": {"|".join(sorted(p, key=d.states.index)): w for p, w in dw.items()},
           "alphabet": list(al), "langprop": lp.to_dict()}
    return _render_min(sem, pts, nt, fps)


def _inflate_states(rng: random.Random, m: DFA, extra: int) -> tuple[DFA, None]:
    states = list(m.states)
    delta = m.transitions()
    finals = set(m.finals)
    for k in range(extra):
        cands = []
        for q in states:
            inc = [(p, a) for (p, a), t in delta.items() if t == q]
            if len(inc) >= 2:
                cands.append((q, inc))
        if not cands:
            raise GenerationError("cannot inflate")
        q, inc = rng.choice(cands)
        copy = f"c{k}"
        states.append(copy)
        for a in m.alphabet:
            delta[(copy, a)] = delta[(q, a)]
        if q in finals:
            finals.add(copy)
        for (p, a) in rng.sample(inc, max(1, len(inc) // 2)):
            delta[(p, a)] = copy
    return DFA.make(states, m.alphabet, delta, m.start, finals), None


def _render_min(sem: dict, pts: dict[str, int], nt: Notation, fps: set) -> TaskInstance:
    d = dfa_from_dict(sem["dfa"])
    al = tuple(sem["alphabet"])
    alph = r"\{" + ",".join(al) + r"\}"
    fig = _fa_figure(d.states, d.delta, [d.start], d.finals)
    intro = (rf"Gegeben ist der (totale) DEA $M = {nt.dfa_tuple}$ über $\Sigma = {alph}$ mit dem folgenden "
             rf"Zustandsgraphen; es gilt $E = {_set_tex(sorted(d.finals, key=d.states.index))}$. Sei $L := L(M)$.")
    st = list(d.states)
    # triangular table: rows st[1:], columns st[:-1]
    head = r"\begin{tabular}{c|" + "c" * (len(st) - 1) + "}"
    rows = [head]
    for i in range(1, len(st)):
        cells = []
        for j in range(len(st) - 1):
            if j < i:
                w = sem["distinguishing"]["|".join([st[j], st[i]])]
                cells.append(r"$\times$\,{\scriptsize$" + _word_tex(w) + "$}" if w is not None else r"$\cdot$")
            else:
                cells.append("")
        rows.append(f"${state_tex(st[i])}$ & " + " & ".join(cells) + r" \\")
    rows.append(r"\hline")
    rows.append(" & " + " & ".join(f"${state_tex(q)}$" for q in st[:-1]) + r" \\")
    rows.append(r"\end{tabular}")
    classes = sem["classes"]
    sol_a = (r"Schritt 1: Paare aus End- und Nichtendzustand markieren (trennendes Wort $\varepsilon$). Schritt 2 "
             r"(wiederholt): ein unmarkiertes Paar $\{z,z'\}$ wird markiert, wenn es ein $a\in\Sigma$ gibt, so dass "
             r"$\{\delta(z,a),\delta(z',a)\}$ bereits markiert ist. Ergebnis (im Kästchen zusätzlich ein kürzestes "
             r"trennendes Wort $x$, d.h. genau einer der beiden Zustände akzeptiert nach Lesen von $x$; "
             r"$\cdot$ = unmarkiert):\par\medskip\begin{center}" + "\n".join(rows) + r"\end{center}" +
             r"Unmarkierte Paare sind äquivalent. Äquivalenzklassen: " +
             ", ".join("$" + _set_tex(c) + "$" for c in classes) + ".")
    parts = [Part("a", pts["table"], r"Bestimmen Sie mit dem Markierungsalgorithmus die Tabelle der paarweise "
                  r"inäquivalenten Zustände von $M$. Welche Zustände sind äquivalent?", sol_a,
                  _split_rubric(pts["table"], [("Anfangsmarkierung End-/Nichtendzustände", 1.5),
                                               ("weitere Markierungen korrekt", 3), ("äquivalente Paare korrekt", 1.5)]),
                  7.0, "dfa_minimize_table")]
    m = dfa_from_dict(sem["min_dfa"])
    names = {q: "[" + q.strip("{}").split(",")[0] + "]" for q in m.states}
    lab = {q: r"[" + state_tex(q.strip("{}").split(",")[0]) + r"]" for q in m.states}
    mfig = _fa_figure(m.states, m.delta, [m.start], m.finals, label=lambda q: lab[q])
    sol_b = (r"Jede Äquivalenzklasse wird ein Zustand (benannt nach einem Repräsentanten); die Übergänge werden "
             r"repräsentantenweise übernommen:" + mfig +
             r"\begin{center}" + transition_table(list(m.states), m.alphabet, lambda q, a: lab[m.step(q, a)],
                                                   [m.start], m.finals, label=lambda q: lab[q]) + r"\end{center}" +
             rf"Der minimale DEA hat {len(m.states)} Zustände.")
    parts.append(Part("b", pts["min_dfa"], r"Konstruieren Sie den zugehörigen minimalen DEA (Zustandsgraph).", sol_b,
                      _split_rubric(pts["min_dfa"], [("Zustände = Äquivalenzklassen", 1), ("Übergänge korrekt", 2),
                                                     ("Start- und Endzustände korrekt", 1)]),
                      6.0, "dfa_minimize_quotient", ["a"]))
    # (c) Myhill-Nerode classes: representatives = shortest words reaching each class
    reps = _class_representatives(m)
    sep_lines = []
    ms = list(m.states)
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            if len(sep_lines) >= 3:
                break
            z = _separating_suffix(m, reps[ms[i]], reps[ms[j]])
            sep_lines.append(rf"${_word_tex(reps[ms[i]])}$ und ${_word_tex(reps[ms[j]])}$ werden durch $z = {_word_tex(z)}$ "
                             r"getrennt")
    sol_c = (rf"Da $M_L$ minimal und total ist, gilt $\mathrm{{Index}}(R_L) = {len(m.states)}$ (Satz von Myhill–Nerode: "
             r"die Klassen von $R_L$ entsprechen genau den Zuständen des Minimalautomaten). Repräsentanten (kürzeste "
             r"Wörter, die in den jeweiligen Zustand führen): " +
             ", ".join(f"${_word_tex(reps[q])}$" for q in ms) + r". Zum Beispiel: " + "; ".join(sep_lines) +
             r" (genau eines der beiden Wörter $xz$, $yz$ liegt in $L$).")
    parts.append(Part("c", pts["classes"], r"Wie viele Äquivalenzklassen hat die Relation $R_L$? Geben Sie zu jeder "
                      r"Klasse einen Repräsentanten an und begründen Sie für zwei Ihrer Repräsentanten mit einem "
                      r"trennenden Wort, dass sie in verschiedenen Klassen liegen.", sol_c,
                      _split_rubric(pts["classes"], [("Index korrekt mit Begründung", 1.5), ("Repräsentanten", 1.5),
                                                     ("trennendes Wort korrekt", 1)]),
                      4.0, "myhill_nerode_classes", ["b"]))
    sem["representatives"] = {q: reps[q] for q in ms}
    sem["separations"] = [[reps[ms[i]], reps[ms[j]], _separating_suffix(m, reps[ms[i]], reps[ms[j]])]
                          for i in range(len(ms)) for j in range(i + 1, len(ms))][:3]
    return TaskInstance("dfa_minimize", VERSION, "Minimierung und Myhill–Nerode-Klassen", intro, parts, sem,
                        fingerprints={"language": sorted(map(repr, fps))[:1]}, figure=fig)


def _class_representatives(m: DFA) -> dict[str, str]:
    reps = {m.start: ""}
    q = [m.start]
    while q:
        s = q.pop(0)
        for a in m.alphabet:
            t = m.step(s, a)
            if t is not None and t not in reps:
                reps[t] = reps[s] + a
                q.append(t)
    return reps


def _separating_suffix(m: DFA, x: str, y: str) -> str:
    for z in words(m.alphabet, 8):
        if m.accepts(x + z) != m.accepts(y + z):
            return z
    raise GenerationError("no separating suffix found")


def check_min(ti: TaskInstance) -> dict:
    sem = ti.semantic
    d, m = dfa_from_dict(sem["dfa"]), dfa_from_dict(sem["min_dfa"])
    checks: list[dict] = []
    checks.append({"check": "input DFA total and all states reachable", "ok": d.is_total() and
                   _all_reachable(d)})
    tf = V.table_filling(d)
    claimed = sorted(tuple(c) for c in sem["classes"])
    checks.append({"check": "equivalence classes = marking algorithm (independent)", "ok":
                   sorted(tuple(c) for c in tf.classes) == claimed})
    # every claimed distinguishing word separates; unmarked pairs (None) are exactly the unmarked table pairs
    ok_w = True
    for key, w in sem["distinguishing"].items():
        u, v = key.split("|")
        p = frozenset((u, v))
        if w is None:
            ok_w &= p not in tf.marked
        else:
            ok_w &= p in tf.marked and (_acc_from(d, u, w) != _acc_from(d, v, w)) and tf.marked[p][0] == len(w)
    checks.append({"check": "table entries: marks, separating words and rounds agree with the marking algorithm",
                   "ok": bool(ok_w)})
    k, _ = V.brzozowski_minimal(V.dfa_as_nfa(d))
    checks.append({"check": "minimal DFA size = Brzozowski size", "ok": len(m.states) == k and m.is_total()})
    ok, ce = V.equivalent(V.dfa_acceptor(m), V.dfa_acceptor(d))
    checks.append({"check": "L(minimal DFA) = L(M) (product BFS)", "ok": ok, "counterexample": ce})
    reps = sem["representatives"]
    acc = V.dfa_acceptor(d)
    distinct = True
    rl = list(reps.values())
    for i in range(len(rl)):
        for j in range(i + 1, len(rl)):
            distinct &= not _same_class_bruteforce(acc, rl[i], rl[j], d.alphabet, 6)
    checks.append({"check": "representatives pairwise R_L-inequivalent (separating suffix found, |z| <= 6)",
                   "ok": bool(distinct) and len(rl) == k})
    for x, y, z in sem["separations"]:
        checks.append({"check": f"suffix {z!r} separates {x!r}/{y!r}", "ok": V.accepts(acc, x + z) != V.accepts(acc, y + z)})
    pic, _ = tikz_automaton(list(d.states), d.delta, [d.start], d.finals)
    rp = check_render(pic, list(d.states), d.delta, [d.start], d.finals)
    checks.append({"check": "drawn DFA = semantic DFA", "ok": not rp, "problems": rp})
    for p in ti.parts:
        rb = check_rubric(p)
        checks.append({"check": f"rubric part {p.label}", "ok": not rb, "problems": rb})
    return validation_record("exact", checks)


def _acc_from(d: DFA, q: str, w: str) -> bool:
    s: str | None = q
    for a in w:
        s = d.step(s, a)
    return s is not None and s in d.finals


def _all_reachable(d: DFA) -> bool:
    seen, todo = {d.start}, [d.start]
    while todo:
        q = todo.pop()
        for a in d.alphabet:
            t = d.step(q, a)
            if t is not None and t not in seen:
                seen.add(t)
                todo.append(t)
    return seen == set(d.states)


def _same_class_bruteforce(acc: V.Acceptor, x: str, y: str, al: tuple[str, ...], n: int) -> bool:
    return all(V.accepts(acc, x + z) == V.accepts(acc, y + z) for z in words(al, n))
