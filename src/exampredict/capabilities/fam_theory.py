"""Task families on properties of regular and context-free languages and on discrete foundations.

* statement bank on closure properties (true with a fixed proof, false with a counterexample) – *template_certified*: the
  counterexample languages and the constructions are re-checked on concrete languages, the proof text is a template;
* product automaton, decision problems, analysis of an automaton, pumping decomposition – *exact*;
* classification in the Chomsky hierarchy – *template_certified*;
* equivalence relations with classes, properties of functions, quantified statements on finite sets."""
from __future__ import annotations

import itertools
import random
from collections.abc import Callable
from typing import Any

from exampredict.capabilities import fa_verify as V
from exampredict.capabilities import langprops as LP
from exampredict.capabilities import nonregular as NR
from exampredict.capabilities import regex as RX
from exampredict.capabilities.fa import DFA, dfa_from_dict, words
from exampredict.capabilities.fa_build import canonical_bfs_names, moore_minimize, rename, restrict_reachable
from exampredict.capabilities.fam_automata import _dfa_table, _fa_figure, _word_tex, dfa_fingerprints, random_atom
from exampredict.capabilities.fam_contextfree import _ok, _part, _rubrics, _scale, triple_fails
from exampredict.capabilities.fam_proofs import language_tex
from exampredict.capabilities.render_fa import check_render, state_tex
from exampredict.capabilities.tasks import GenerationError, Notation, TaskInstance, validation_record

VERSION = "1"
N = 8                                    # word length for bounded cross-checks


# =========================================================================== statement bank
# A fact is re-evaluated by the checker. Languages are named predicates; "nonreg"/"noncf" need a certificate below.
def _anbn(w: str) -> bool:
    return w == "a" * (len(w) // 2) + "b" * (len(w) // 2) and len(w) >= 2


def _count3(w: str) -> bool:
    n = len(w) // 3
    return n >= 1 and w == "a" * n + "b" * n + "c" * n


LANGS: dict[str, tuple[Callable[[str], bool], str, Any]] = {   # predicate, class, evidence
    "empty": (lambda w: False, "reg", None),
    "all": (lambda w: True, "reg", "(a|b)*"),
    "a*b*": (lambda w: "ba" not in w, "reg", "a*b*"),
    "anbn": (_anbn, "nonreg", ("block", 1, -1, 0)),
    "bnan": (lambda w: _anbn(w[::-1]), "nonreg", ("rev", "anbn")),
    "co_anbn": (lambda w: not _anbn(w), "nonreg", ("co", "anbn")),
    "anbn_ab": (lambda w: _anbn(w) or w in ("a", "b"), "nonreg", ("finite", "anbn")),
    "a*b*c*": (lambda w: list(w) == sorted(w), "cf", "a*b*c*"),
    "anbncn": (_count3, "noncf", [[1, 0], [1, 0], [1, 0]]),
    "anbncm": (lambda w: (n := w.count("a")) >= 1 and w == "a" * n + "b" * n + "c" * (len(w) - 2 * n) and len(w) > 2 * n, "cf",
               ("S -> AC", "A -> aAb|ab", "C -> cC|c")),
    "ambncn": (lambda w: (n := w.count("c")) >= 1 and w == "a" * (len(w) - 2 * n) + "b" * n + "c" * n and len(w) > 2 * n, "cf",
               ("S -> AC", "A -> aA|a", "C -> bCc|bc")),
}
_NB = r"\{a^nb^n \mid n \geq 1\}"
_TRIPLE = r"\{a^nb^nc^n \mid n \geq 1\}"

# id: (scope, value, statement, reasoning, facts)
STATEMENTS: dict[str, tuple[str, bool, str, str, list[tuple[Any, ...]]]] = {
    "minus_word": ("reg", True, r"Ist {L} regulär und $x$ ein Wort, so ist auch ${L} \setminus \{x\}$ regulär.",
                   r"$\{x\}$ ist endlich, also regulär. Es ist ${L} \setminus \{x\} = {L} \cap \overline{\{x\}}$, und reguläre Sprachen sind unter "
                   r"Komplement und Durchschnitt abgeschlossen.", [("closure", "diff")]),
    "plus_finite": ("reg", True, r"Ist {L} regulär und $F$ endlich, so ist ${L} \cup F$ regulär.",
                    r"Jede endliche Sprache ist regulär, und reguläre Sprachen sind unter Vereinigung abgeschlossen.", [("closure", "union")]),
    "co_nonreg": ("reg", True, r"Ist {L} nicht regulär, so ist auch $\overline{{L}}$ nicht regulär.",
                  r"Wäre $\overline{{L}}$ regulär, so wäre wegen des Abschlusses unter Komplement auch $\overline{\overline{{L}}} = {L}$ regulär, "
                  r"im Widerspruch zur Voraussetzung.", [("closure", "compl")]),
    "disjoint_union": ("reg", True, r"Ist {L} regulär, {M} nicht regulär und ${L} \cap {M} = \emptyset$, so ist ${L} \cup {M}$ nicht regulär.",
                       r"Wegen ${L} \cap {M} = \emptyset$ ist ${M} = ({L} \cup {M}) \setminus {L}$. Wäre ${L} \cup {M}$ regulär, so wäre {M} als "
                       r"Differenz zweier regulärer Sprachen regulär, Widerspruch.", [("closure", "diff")]),
    "right_letter": ("reg", True, r"Ist ${L} \cdot \{a\}$ regulär, so ist auch {L} regulär.",
                     r"Sei $M$ ein DEA für ${L} \cdot \{a\}$. Man macht genau die Zustände $z$ mit $\delta(z, a) \in E$ zu Endzuständen. Der neue "
                     r"Automat akzeptiert $w$ genau dann, wenn $wa \in {L} \cdot \{a\}$, d.h.\ wenn $w \in {L}$.", [("closure", "quot_a")]),
    "symdiff": ("reg", True, r"Sind {L} und {M} regulär, so ist auch $({L} \setminus {M}) \cup ({M} \setminus {L})$ regulär.",
                r"Es ist ${L} \setminus {M} = {L} \cap \overline{{M}}$; reguläre Sprachen sind unter Komplement, Durchschnitt und Vereinigung "
                r"abgeschlossen.", [("closure", "symdiff")]),
    "reverse": ("reg", True, r"Ist {L} regulär, so ist auch die Sprache der gespiegelten Wörter ${L}^R := \{w^R \mid w \in {L}\}$ regulär.",
                r"In einem Automaten für {L} vertauscht man Start- und Endzustände und dreht alle Übergänge um. Der entstehende NEA akzeptiert "
                r"genau ${L}^R$, und jede von einem NEA akzeptierte Sprache ist regulär.", [("closure", "reverse")]),
    "even_part": ("reg", True, r"Ist {L} regulär, so ist auch die Menge aller Wörter gerader Länge aus {L} regulär.",
                  r"Die Sprache $G$ aller Wörter gerader Länge ist regulär (DEA mit zwei Zuständen), und die gesuchte Menge ist ${L} \cap G$.",
                  [("closure", "inter")]),
    "split": ("reg", True, r"Sind ${L} \setminus {M}$ und ${L} \cap {M}$ regulär, so ist auch {L} regulär.",
              r"Es ist ${L} = ({L} \setminus {M}) \cup ({L} \cap {M})$, und reguläre Sprachen sind unter Vereinigung abgeschlossen.",
              [("closure", "union")]),
    "inf_union": ("reg", False, r"Sind $A_1, A_2, A_3, \ldots$ regulär, so ist auch $\bigcup_{i \geq 1} A_i$ regulär.",
                  rf"Gegenbeispiel: $A_i := \{{a^ib^i\}}$ ist endlich, also regulär, aber $\bigcup_{{i \geq 1}} A_i = {_NB}$ ist nicht regulär.",
                  [("class", "anbn", "nonreg")]),
    "subset": ("reg", False, r"Jede Teilmenge einer regulären Sprache ist regulär.",
               rf"Gegenbeispiel: ${_NB}$ ist nicht regulär, aber Teilmenge der regulären Sprache $\{{a,b\}}^\ast$.",
               [("class", "anbn", "nonreg"), ("class", "all", "reg"), ("subset", "anbn", "all")]),
    "union_back": ("reg", False, r"Ist ${L} \cup {M}$ regulär, so sind auch {L} und {M} regulär.",
                   rf"Gegenbeispiel: ${{L}} := {_NB}$ und ${{M}} := \overline{{{{L}}}}$ sind nicht regulär, aber ${{L}} \cup {{M}} = \Sigma^\ast$ ist regulär.",
                   [("class", "anbn", "nonreg"), ("class", "co_anbn", "nonreg"), ("equal", "union", "anbn", "co_anbn", "all")]),
    "concat_back": ("reg", False, r"Ist ${L} \cdot {M}$ regulär, so sind auch {L} und {M} regulär.",
                    rf"Gegenbeispiel: ${{L}} := \emptyset$ und ${{M}} := {_NB}$. Dann ist ${{L}} \cdot {{M}} = \emptyset$ regulär, {{M}} aber nicht.",
                    [("class", "anbn", "nonreg"), ("equal", "concat", "empty", "anbn", "empty")]),
    "star_back": ("reg", False, r"Ist ${L}^\ast$ regulär, so ist auch {L} regulär.",
                  rf"Gegenbeispiel: ${{L}} := \{{a, b\}} \cup {_NB}$ ist nicht regulär (bis auf zwei Wörter ist es ${_NB}$), aber ${{L}}^\ast = "
                  r"\{a,b\}^\ast$ ist regulär.", [("class", "anbn_ab", "nonreg"), ("equal", "star", "anbn_ab", None, "all")]),
    "inter_non": ("reg", False, r"Sind {L} und {M} nicht regulär, so ist auch ${L} \cap {M}$ nicht regulär.",
                  rf"Gegenbeispiel: ${{L}} := {_NB}$ und ${{M}} := \{{b^na^n \mid n \geq 1\}}$ sind nicht regulär, aber ${{L}} \cap {{M}} = \emptyset$ "
                  r"ist regulär.", [("class", "anbn", "nonreg"), ("class", "bnan", "nonreg"), ("equal", "inter", "anbn", "bnan", "empty")]),
    "union_mixed": ("reg", False, r"Ist {L} regulär und {M} nicht regulär, so ist ${L} \cup {M}$ nicht regulär.",
                    rf"Gegenbeispiel: ${{L}} := \Sigma^\ast$ und ${{M}} := {_NB}$. Dann ist ${{L}} \cup {{M}} = \Sigma^\ast$ regulär.",
                    [("class", "anbn", "nonreg"), ("equal", "union", "all", "anbn", "all")]),
    "diff_back": ("reg", False, r"Sind {M} und ${L} \setminus {M}$ regulär, so ist auch {L} regulär.",
                  rf"Gegenbeispiel: ${{M}} := \Sigma^\ast$ und ${{L}} := {_NB}$. Dann ist ${{L}} \setminus {{M}} = \emptyset$ regulär, {{L}} aber nicht.",
                  [("class", "anbn", "nonreg"), ("equal", "diff", "anbn", "all", "empty")]),
    "cf_union": ("cf", True, r"Sind {L} und {M} kontextfrei, so ist auch ${L} \cup {M}$ kontextfrei.",
                 r"Seien $G_1$, $G_2$ kontextfreie Grammatiken für {L} und {M} mit disjunkten Variablenmengen und Startvariablen $S_1$, $S_2$. "
                 r"Mit einer neuen Startvariablen $S$ und den zusätzlichen Regeln $S \to S_1 \mid S_2$ entsteht eine kontextfreie Grammatik für "
                 r"${L} \cup {M}$.", [("cfclosure", "union")]),
    "cf_concat": ("cf", True, r"Sind {L} und {M} kontextfrei, so ist auch ${L} \cdot {M}$ kontextfrei.",
                  r"Man vereinigt zwei kontextfreie Grammatiken mit disjunkten Variablenmengen und Startvariablen $S_1$, $S_2$ und ergänzt die neue "
                  r"Startvariable $S$ mit der Regel $S \to S_1S_2$.", [("cfclosure", "concat")]),
    "cf_reg_inter": ("cf", True, r"Ist {L} kontextfrei und {M} regulär, so ist ${L} \setminus {M}$ kontextfrei.",
                     r"Es ist ${L} \setminus {M} = {L} \cap \overline{{M}}$. Mit {M} ist auch $\overline{{M}}$ regulär, und der Durchschnitt einer "
                     r"kontextfreien mit einer regulären Sprache ist kontextfrei.", [("cfclosure", "reg_diff")]),
    "cf_from_inter": ("cf", True, r"Ist {M} regulär und ${L} \cap {M}$ nicht kontextfrei, so ist {L} nicht kontextfrei.",
                      r"Wäre {L} kontextfrei, so wäre ${L} \cap {M}$ als Durchschnitt einer kontextfreien mit einer regulären Sprache kontextfrei, "
                      r"Widerspruch.", [("cfclosure", "reg_diff")]),
    "cf_minus_finite": ("cf", True, r"Ist {L} kontextfrei und $F$ endlich, so ist ${L} \setminus F$ kontextfrei.",
                        r"$F$ ist regulär, also auch $\overline{F}$, und ${L} \setminus F = {L} \cap \overline{F}$ ist der Durchschnitt einer "
                        r"kontextfreien mit einer regulären Sprache.", [("cfclosure", "reg_diff")]),
    "cf_inter": ("cf", False, r"Sind {L} und {M} kontextfrei, so ist auch ${L} \cap {M}$ kontextfrei.",
                 rf"Gegenbeispiel: ${{L}} := \{{a^nb^nc^m \mid n, m \geq 1\}}$ und ${{M}} := \{{a^mb^nc^n \mid n, m \geq 1\}}$ sind kontextfrei, "
                 rf"aber ${{L}} \cap {{M}} = {_TRIPLE}$ ist nicht kontextfrei.",
                 [("class", "anbncm", "cf"), ("class", "ambncn", "cf"), ("class", "anbncn", "noncf"), ("equal", "inter", "anbncm", "ambncn", "anbncn")]),
    "cf_compl": ("cf", False, r"Ist {L} kontextfrei, so ist auch $\overline{{L}}$ kontextfrei.",
                 r"Kontextfreie Sprachen sind unter Vereinigung abgeschlossen. Wären sie auch unter Komplement abgeschlossen, so wegen ${L} \cap {M} = "
                 rf"\overline{{\overline{{{{L}}}} \cup \overline{{{{M}}}}}}$ auch unter Durchschnitt. Das ist falsch: $\{{a^nb^nc^m\}} \cap \{{a^mb^nc^n\}} = {_TRIPLE}$ "
                 r"(jeweils $n, m \geq 1$) ist nicht kontextfrei.",
                 [("class", "anbncn", "noncf"), ("equal", "inter", "anbncm", "ambncn", "anbncn"), ("morgan", "anbncm", "ambncn")]),
    "cf_subset": ("cf", False, r"Jede Teilmenge einer kontextfreien Sprache ist kontextfrei.",
                  rf"Gegenbeispiel: ${_TRIPLE}$ ist nicht kontextfrei, aber Teilmenge der (sogar regulären) Sprache $\{{a\}}^\ast\{{b\}}^\ast\{{c\}}^\ast$.",
                  [("class", "anbncn", "noncf"), ("subset", "anbncn", "a*b*c*")]),
    "cf_union_back": ("cf", False, r"Ist ${L} \cup {M}$ kontextfrei, so sind auch {L} und {M} kontextfrei.",
                      rf"Gegenbeispiel: ${{L}} := \Sigma^\ast$ und ${{M}} := {_TRIPLE}$ über $\Sigma = \{{a,b,c\}}$. Die Vereinigung $\Sigma^\ast$ ist regulär, "
                      r"also kontextfrei, {M} aber nicht.", [("class", "anbncn", "noncf"), ("equal", "union", "all", "anbncn", "all")]),
    "cf_regular": ("cf", False, r"Der Durchschnitt zweier kontextfreier Sprachen, die beide nicht regulär sind, ist nie regulär.",
                   rf"Gegenbeispiel: ${_NB}$ und $\{{b^na^n \mid n \geq 1\}}$ sind kontextfrei und nicht regulär, ihr Durchschnitt $\emptyset$ ist regulär.",
                   [("class", "anbn", "nonreg"), ("class", "bnan", "nonreg"), ("equal", "inter", "anbn", "bnan", "empty")]),
}


def _words_of(name: str, alphabet: tuple[str, ...], n: int) -> set[str]:
    p = LANGS[name][0]
    return {w for w in words(alphabet, n) if p(w)}


def _combine(op: str, x: set[str], y: set[str], universe: set[str], n: int) -> set[str]:
    if op == "union":
        return x | y
    if op == "inter":
        return x & y
    if op == "diff":
        return x - y
    if op == "concat":
        return {u + v for u in x for v in y if len(u + v) <= n}
    if op == "star":
        out, layer = {""}, {""}
        while layer:
            layer = {u + v for u in layer for v in x if v and len(u + v) <= n} - out
            out |= layer
        return out
    raise ValueError(op)


def _nonregular(L: NR.LinearLanguage) -> bool:
    """Certificate for L or for its mirror image with exchanged letters (regular languages are closed under both)."""
    for x in (L, NR.LinearLanguage(L.family, L.beta, L.alpha, L.gamma, L.op, L.letters)):
        w = NR.find_mn_witness(x)
        if w is not None and NR.certify_mn(x, w)["ok"]:
            return True
    return False


def _class_ok(name: str, cls: str) -> bool:
    """Evidence for the class of a named language: regular expression, linear certificate, grammar or pumping splits."""
    pred, have, ev = LANGS[name]
    if have != cls:
        return False
    if ev is None:
        return True
    if cls == "reg" or (cls == "cf" and isinstance(ev, str)):
        al = ("a", "b") if "c" not in ev else ("a", "b", "c")
        acc = V.regex_acceptor(RX.parse(ev, al), al)
        return all(V.accepts(acc, w) == pred(w) for w in words(al, 6))
    if cls == "nonreg":
        if ev[0] == "block":
            L = NR.LinearLanguage("block", *ev[1:], "=")
            shifted = {w for w in words(("a", "b"), N) if L.member(w) and w}
            return _nonregular(L) and shifted == _words_of(name, ("a", "b"), N)
        base = _words_of(ev[1], ("a", "b"), N)
        mine, full = _words_of(name, ("a", "b"), N), set(words(("a", "b"), N))
        rel = {"rev": {w[::-1] for w in base} == mine, "co": full - base == mine, "finite": len(base ^ mine) == 2}[ev[0]]
        return rel and _class_ok(ev[1], "nonreg")
    if cls == "noncf":
        p = {"letters": ["a", "b", "c"], "coeff": ev}
        return not any(triple_fails(p, n) for n in (1, 2, 3, 4))
    from exampredict.capabilities import cfg as C, cfg_verify as CV
    rules = [(r.split(" -> ")[0], x) for r in ev for x in r.split(" -> ")[1].split("|")]
    return CV.compare(C.make(rules, ("a", "b", "c")), pred, N)[0]


def _random_dfa(rng: random.Random, k: int, alphabet: tuple[str, ...] = ("a", "b")) -> DFA:
    qs = [f"q{i}" for i in range(k)]
    return DFA.make(qs, alphabet, {(q, a): rng.choice(qs) for q in qs for a in alphabet}, "q0", [q for q in qs if rng.random() < 0.5])


def _product(x: DFA, y: DFA, op: Callable[[bool, bool], bool], sep: str = ",") -> tuple[DFA, dict[str, tuple[str, str]]]:
    start = (x.start, y.start)
    todo, seen, delta = [start], {start}, {}
    for p in todo:
        for a in x.alphabet:
            t = (x.step(p[0], a), y.step(p[1], a))
            delta[p, a] = t
            if t not in seen:
                seen.add(t)
                todo.append(t)
    nm = {p: f"{p[0]}{sep}{p[1]}" for p in todo}
    d = DFA.make([nm[p] for p in todo], x.alphabet, {(nm[p], a): nm[t] for (p, a), t in delta.items()}, nm[start],
                 [nm[p] for p in todo if op(p[0] in x.finals, p[1] in y.finals)])
    return d, {nm[p]: p for p in todo}


def _closure_ok(op: str) -> bool:
    """The construction named in the reasoning, run on fixed random automata and compared with the set operation."""
    rng = random.Random(20260101)
    for _ in range(6):
        x, y = _random_dfa(rng, 4), _random_dfa(rng, 3)
        lx, ly = {w for w in words(("a", "b"), 7) if x.accepts(w)}, {w for w in words(("a", "b"), 7) if y.accepts(w)}
        full = set(words(("a", "b"), 7))
        if op in ("union", "inter", "diff", "symdiff"):
            f = {"union": lambda p, q: p or q, "inter": lambda p, q: p and q, "diff": lambda p, q: p and not q, "symdiff": lambda p, q: p != q}[op]
            d = _product(x, y, f)[0]
            want = {"union": lx | ly, "inter": lx & ly, "diff": lx - ly, "symdiff": lx ^ ly}[op]
        elif op == "compl":
            d, want = DFA.make(x.states, x.alphabet, x.transitions(), x.start, [q for q in x.states if q not in x.finals]), full - lx
        elif op == "quot_a":
            d = DFA.make(x.states, x.alphabet, x.transitions(), x.start, [q for q in x.states if x.step(q, "a") in x.finals])
            want = {w for w in full if x.accepts(w + "a")}
        else:                                               # reverse: simulate the reversed transition relation
            cur = {w: _rev_accepts(x, w) for w in full}
            if {w for w, ok in cur.items() if ok} != {w[::-1] for w in lx}:
                return False
            continue
        if {w for w in full if d.accepts(w)} != want:
            return False
    return True


def _rev_accepts(d: DFA, w: str) -> bool:
    cur = set(d.finals)
    for a in w:
        cur = {q for q in d.states if d.step(q, a) in cur}
    return d.start in cur


def _cf_closure_ok(op: str) -> bool:
    from exampredict.capabilities import cfg as C, cfg_verify as CV
    g1 = [("P", "aPb"), ("P", "ab")]
    g2 = [("Q", "bQa"), ("Q", "bQ"), ("Q", "ba")]
    l1, l2 = CV.language(C.make(g1, "ab", "P"), N)["P"], CV.language(C.make(g2, "ab", "Q"), N)["Q"]
    if op in ("union", "concat"):
        start = [("S", "P"), ("S", "Q")] if op == "union" else [("S", "PQ")]
        got = CV.language(C.make(start + g1 + g2, "ab"), N)["S"]
        return got == _combine(op, l1, l2, set(), N)
    # L \ M for a regular M: variables (p, A, q) of the product with a complement automaton
    m = _random_dfa(random.Random(7), 3)
    co = {q for q in m.states if q not in m.finals}
    vs, rules = {}, []

    def var(p: str, a: str, q: str) -> str:
        return vs.setdefault((p, a, q), f"{a}_{p}{q}")
    for a, r in g1:
        for path in itertools.product(m.states, repeat=len(r) + 1):
            if all(r[i].isupper() or m.step(path[i], r[i]) == path[i + 1] for i in range(len(r))):
                rules.append((var(path[0], a, path[-1]), tuple(var(path[i], x, path[i + 1]) if x.isupper() else x for i, x in enumerate(r))))
    rules += [("S", (var(m.start, "P", q),)) for q in sorted(co)]
    g = C.CFG(("S", *vs.values()), ("a", "b"), "S", tuple(dict.fromkeys(rules)))
    return CV.language(g, N)["S"] == {w for w in l1 if not m.accepts(w)}


_FACTS: dict[tuple[Any, ...], bool] = {}


def fact_ok(f: tuple[Any, ...]) -> bool:
    f = tuple(f)
    if f not in _FACTS:
        n = 7
        al = ("a", "b", "c") if any("c" in str(x) and str(x) not in ("co_anbn", "concat", "class", "closure") for x in f[1:]) else ("a", "b")
        full = set(words(al, n))
        if f[0] == "closure":
            r = _closure_ok(f[1])
        elif f[0] == "cfclosure":
            r = _cf_closure_ok(f[1])
        elif f[0] == "class":
            r = _class_ok(f[1], f[2])
        elif f[0] == "subset":
            r = _words_of(f[1], al, n) <= _words_of(f[2], al, n)
        elif f[0] == "morgan":
            x, y = _words_of(f[1], al, n), _words_of(f[2], al, n)
            r = full - ((full - x) | (full - y)) == x & y
        else:
            x, y = _words_of(f[2], al, n), _words_of(f[3], al, n) if f[3] else set()
            r = _combine(f[1], x, y, full, n) == _words_of(f[4], al, n)
        _FACTS[f] = r
    return _FACTS[f]


def _fill(t: str, names: tuple[str, str]) -> str:
    """{L}/{M}: names; outside formulas they are set in math mode."""
    out = []
    for i, seg in enumerate(t.split("$")):
        for k, v in zip(("{L}", "{M}"), names):
            seg = seg.replace(k, v if i % 2 else f"${v}$")
        out.append(seg)
    return "$".join(out).replace("$$", "$ $")


def _statement_task(rng: random.Random, spec: dict[str, Any], avoid: set, scope: str, name: str, title: str, method: str) -> TaskInstance:
    total = spec.get("points") or 8
    k = max(2, min(5, round(total / 2.5)))
    ids = [i for i, s in STATEMENTS.items() if s[0] == scope and ("stmt", i) not in avoid]
    t, f = [i for i in ids if STATEMENTS[i][1]], [i for i in ids if not STATEMENTS[i][1]]
    n_true = rng.randint(1, k - 1)
    if len(t) < n_true or len(f) < k - n_true:
        raise GenerationError("not enough unused statements")
    pick = rng.sample(t, n_true) + rng.sample(f, k - n_true)
    rng.shuffle(pick)
    names = rng.choice((("L", "M"), ("L_1", "L_2"), ("K", "L")))
    pts = _scale({str(i): 2 for i in range(k)}, total)
    parts = []
    for i, sid in enumerate(pick):
        _, val, text, why, _ = STATEMENTS[sid]
        parts.append(_part("abcde"[i], pts[str(i)], _fill(text, names), rf"\textbf{{{'Wahr' if val else 'Falsch'}.}} " + _fill(why, names),
                           [("richtige Entscheidung", 1), ("Begründung bzw. Gegenbeispiel", 2)], 3.0, method))
    kind = "regulären" if scope == "reg" else "kontextfreien"
    return TaskInstance(name, VERSION, title, rf"Entscheiden Sie für jede Aussage über Sprachen über einem Alphabet $\Sigma$ mit $a, b{', c' if scope == 'cf' else ''} \in \Sigma$, "
                        rf"ob sie wahr oder falsch ist. Begründen Sie jeweils mit den Abschlusseigenschaften der {kind} Sprachen oder geben Sie ein "
                        r"Gegenbeispiel an. Dass $\{a^nb^n \mid n \geq 1\}$ nicht regulär" + (r" und $\{a^nb^nc^n \mid n \geq 1\}$ nicht kontextfrei" if scope == "cf" else "") +
                        " ist, dürfen Sie verwenden.", parts, {"statements": pick, "names": list(names)})


def _check_statements(ti: TaskInstance) -> dict:
    ch, names = [], tuple(ti.semantic["names"])
    for p, sid in zip(ti.parts, ti.semantic["statements"]):
        _, val, text, why, facts = STATEMENTS[sid]
        ch.append(_ok(f"statement {p.label} and reasoning belong to the certified entry", [] if p.prompt == _fill(text, names) and
                      p.solution.startswith(r"\textbf{Wahr" if val else r"\textbf{Falsch") and _fill(why, names) in p.solution else ["text"]))
        ch.append(_ok(f"facts of {p.label}", [str(f) for f in facts if not fact_ok(f)]))
    if len(set(ti.semantic["statements"])) != len(ti.parts):
        ch.append(_ok("statements", ["repeated"]))
    rec = validation_record("template_certified", ch + _rubrics(ti))
    rec["limitations"] = ("The reasoning is a template. Counterexample languages are certified; constructions of true statements are run on "
                          "sample automata, which is evidence and no proof.")
    return rec


def build_closure_reg(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    return _statement_task(rng, spec, avoid, "reg", "closure_regular", "Eigenschaften regulärer Sprachen", "closure_reasoning")


def build_closure_cf(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    return _statement_task(rng, spec, avoid, "cf", "closure_contextfree", "Eigenschaften kontextfreier Sprachen", "closure_reasoning_cf")


# =========================================================================== automata: product, decisions, analysis
def _small(rng: random.Random, al: tuple[str, ...], kinds: list[str], prefix: str) -> tuple[LP.LangProp, DFA]:
    p = random_atom(rng, al, kinds)
    d = p.dfa()
    return p, rename(d, canonical_bfs_names(d, prefix))


def _edges(d: DFA) -> list[tuple[str, str, str]]:
    return [(q, a, t) for (q, a), t in d.transitions().items()]


def _figure(d: DFA) -> str:
    return _fa_figure(d.states, _edges(d), [d.start], d.finals)


_OPS: dict[str, tuple[str, Callable[[bool, bool], bool], str]] = {
    "inter": (r"L(M_1) \cap L(M_2)", lambda p, q: p and q, "beide Komponenten Endzustände sind"),
    "union": (r"L(M_1) \cup L(M_2)", lambda p, q: p or q, "mindestens eine Komponente ein Endzustand ist"),
    "diff": (r"L(M_1) \setminus L(M_2)", lambda p, q: p and not q, "die erste Komponente ein Endzustand ist und die zweite nicht")}


def build_product(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    al = tuple(rng.choice((nt.alphabet_letters, nt.alphabet_binary)))
    for _ in range(300):
        (_, x), (_, y) = _small(rng, al, ["ends", "count_mod", "contains"], "p"), _small(rng, al, ["count_mod", "len_mod", "starts"], "q")
        op = rng.choice(sorted(_OPS))
        d, pairs = _product(x, y, _OPS[op][1], "|")
        if not (2 <= len(x.states) <= 3 and 2 <= len(y.states) <= 3 and 4 <= len(d.states) <= 8 and d.finals and len(d.finals) < len(d.states)):
            continue
        if dfa_fingerprints(d) & avoid or len(moore_minimize(d).dfa.states) < 3:
            continue
        break
    else:
        raise GenerationError("no product automaton")
    tex, _, cond = _OPS[op]
    lab = _pair_label
    pts = _scale({"a": 6}, spec.get("points"))
    part = _part("a", pts["a"], rf"Konstruieren Sie mit der Produktkonstruktion einen DEA für ${tex}$. Geben Sie nur die erreichbaren Zustände an.",
                 rf"Zustände sind Paare; Start ist ${lab(d.start)}$, Endzustände sind die Paare, bei denen {cond}:" + r"\par\smallskip " + _dfa_table(d, lab),
                 [("erreichbare Paare", 2), ("Übergänge", 3), ("Start- und Endzustände", 1)], 7.0, "product_construct")
    return TaskInstance("product_automaton", VERSION, "Produktautomat", rf"Gegeben sind über $\Sigma = \{{{', '.join(al)}\}}$ die DEAs $M_1$ und $M_2$:"
                        r"\par\smallskip $M_1$: " + _dfa_table(x) + r"\qquad $M_2$: " + _dfa_table(y), [part],
                        {"x": x.to_dict(), "y": y.to_dict(), "op": op, "dfa": d.to_dict()})


def _pair_label(q: str) -> str:
    a, b = q.split("|")
    return f"({state_tex(a)},{state_tex(b)})"


def check_product(ti: TaskInstance) -> dict:
    s = ti.semantic
    x, y, d = dfa_from_dict(s["x"]), dfa_from_dict(s["y"]), dfa_from_dict(s["dfa"])
    tex, f, _ = _OPS[s["op"]]
    bad = []
    for q in d.states:                          # exact: local conditions on every pair plus reachability by construction order
        a, b = q.split("|")
        if (q in d.finals) != f(a in x.finals, b in y.finals):
            bad.append(f"final {q}")
        bad += [f"edge {q}" for c in d.alphabet if d.step(q, c) != f"{x.step(a, c)}|{y.step(b, c)}"]
    if d.start != f"{x.start}|{y.start}" or not d.is_total():
        bad.append("start or total")
    diff = [w for w in words(d.alphabet, 8) if d.accepts(w) != f(x.accepts(w), y.accepts(w))]
    ch = [_ok("product conditions on every state", bad), _ok("agrees with the word sets up to length 8", diff[:3], level="bounded"),
          _ok("text shows both automata, the operation and the table", [] if _dfa_table(x) in ti.intro and _dfa_table(y) in ti.intro and
              tex in ti.parts[0].prompt and _dfa_table(d, _pair_label) in ti.parts[0].solution else ["text"])]
    return validation_record("exact", ch + _rubrics(ti))


def _live(d: DFA) -> set[str]:
    reach, todo = {d.start}, [d.start]
    while todo:
        q = todo.pop()
        for a in d.alphabet:
            t = d.step(q, a)
            if t is not None and t not in reach:
                reach.add(t)
                todo.append(t)
    co = set(d.finals)
    while True:
        new = {q for q in d.states if q not in co and any(d.step(q, a) in co for a in d.alphabet)}
        if not new:
            return reach & co
        co |= new


def _pump_word(d: DFA) -> tuple[str, str, str] | None:
    """u, v, w with v a cycle on a useful state: the language is infinite iff such a word exists."""
    n = len(d.states)
    for x in sorted((w for w in words(d.alphabet, min(2 * n, 9), n) if d.accepts(w)), key=lambda w: (len(w), w)):
        path = [d.start]
        for a in x:
            path.append(d.step(path[-1], a))
        for j in range(1, len(path)):
            if path[j] in path[:j]:
                i = path.index(path[j])
                return x[:i], x[i:j], x[j:]
    return None


def build_decision(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    al = tuple(rng.choice((nt.alphabet_letters, nt.alphabet_binary)))
    want_inf, want_eq = rng.random() < 0.5, rng.random() < 0.5
    for _ in range(4000):
        n = rng.choice((4, 5))
        qs = [f"{nt.state_prefix}{i}" for i in range(n)]
        d = DFA.make(qs, al, {(q, a): qs[rng.randrange(min(i + 1, n - 1) if not want_inf else 0, n)] for i, q in enumerate(qs) for a in al},
                     qs[0], rng.sample(qs[:-1], rng.choice((1, 2))))
        if len(_reach(d)) != n:
            continue
        live = _live(d)
        inf = any(_on_cycle(d, q, live) for q in live)
        acc = [w for w in words(al, 5) if d.accepts(w)]
        if inf != want_inf or len(live) == n or len(acc) < 2 or dfa_fingerprints(d) & avoid:
            continue
        e = _variant(rng, d, want_eq)
        if e is None:
            continue
        break
    else:
        raise GenerationError("no automaton for the decision problems")
    eq, cx = V.equivalent(V.dfa_acceptor(d), V.dfa_acceptor(e))
    pts = _scale({"a": 3, "b": 4}, spec.get("points"))
    pre = nt.state_prefix
    if inf:
        u, v, w = _pump_word(d)
        sa = (rf"$L(M_1)$ ist unendlich: Beim Lesen von ${u + v + w}$ wird mit ${v}$ ein Kreis durchlaufen, von dem aus ein Endzustand erreichbar ist. "
              rf"Also liegen alle Wörter ${_word_tex(u)}\,({v})^i\,{_word_tex(w)}$ mit $i \geq 0$ in $L(M_1)$.".replace(r"\varepsilon\,", "").replace(r"\,\varepsilon", ""))
        ev = [u, v, w]
    else:
        fin = sorted((w for w in words(al, n) if d.accepts(w)), key=lambda w: (len(w), w))
        sa = (r"$L(M_1)$ ist endlich: Kein Zustand, der auf einem Kreis liegt, führt noch zu einem Endzustand. Es ist $L(M_1) = \{" +
              ", ".join(_word_tex(x) for x in fin) + r"\}$.")
        ev = fin
    sb = (r"Man durchläuft die gemeinsam erreichbaren Zustandspaare. In jedem Paar sind entweder beide oder keiner der Zustände Endzustand; "
          rf"also gilt $L(M_1) = L(M_2)$. Paare: ${_pairs_tex(d, e)}$." if eq else
          rf"Das Wort ${_word_tex(cx)}$ wird von genau einem der beiden Automaten akzeptiert (von $M_{1 if d.accepts(cx) else 2}$). Also ist $L(M_1) \neq L(M_2)$.")
    parts = [_part("a", pts["a"], r"Ist $L(M_1)$ endlich oder unendlich? Begründen Sie.", sa, [("Entscheidung", 1), ("Begründung über Kreise", 2)], 3.5, "decision_finiteness"),
             _part("b", pts["b"], r"Entscheiden Sie, ob $L(M_1) = L(M_2)$ gilt. Begründen Sie mit einem allgemein anwendbaren Verfahren.", sb,
                   [("Verfahren", 2), ("Ergebnis mit Begründung", 2)], 5.0, "decision_equivalence")]
    return TaskInstance("decision_problems", VERSION, "Entscheidungsprobleme", rf"Gegeben sind über $\Sigma = \{{{', '.join(al)}\}}$ die DEAs"
                        r"\par\smallskip $M_1$: " + _dfa_table(d) + r"\qquad $M_2$: " + _dfa_table(e), parts,
                        {"dfa": d.to_dict(), "other": e.to_dict(), "infinite": inf, "evidence": ev, "equal": eq, "counterexample": cx, "prefix": pre})


def _reach(d: DFA) -> set[str]:
    seen, todo = {d.start}, [d.start]
    while todo:
        q = todo.pop()
        for a in d.alphabet:
            t = d.step(q, a)
            if t not in seen:
                seen.add(t)
                todo.append(t)
    return seen


def _on_cycle(d: DFA, q: str, live: set[str]) -> bool:
    seen, todo = set(), [q]
    while todo:
        p = todo.pop()
        for a in d.alphabet:
            t = d.step(p, a)
            if t == q:
                return True
            if t in live and t not in seen:
                seen.add(t)
                todo.append(t)
    return False


def _variant(rng: random.Random, d: DFA, equal: bool) -> DFA | None:
    m = moore_minimize(d).dfa
    if not equal:
        tr = m.transitions()
        k = rng.choice(sorted(tr))
        tr[k] = rng.choice(m.states)
        m = DFA.make(m.states, m.alphabet, tr, m.start, m.finals)
    m = rename(m, canonical_bfs_names(m, "p"))
    same, cx = V.equivalent(V.dfa_acceptor(d), V.dfa_acceptor(m))
    if same != equal or len(m.states) < 3 or (not equal and len(cx) < 2) or len(_reach(m)) != len(m.states):
        return None
    if equal and len(m.states) == len(d.states):
        return None
    return m


def _pair_list(d: DFA, e: DFA) -> list[tuple[str, str]]:
    seen = [(d.start, e.start)]
    for p, q in seen:
        for a in d.alphabet:
            t = (d.step(p, a), e.step(q, a))
            if t not in seen:
                seen.append(t)
    return seen


def _pairs_tex(d: DFA, e: DFA) -> str:
    return ", ".join(f"({state_tex(p)},{state_tex(q)})" for p, q in _pair_list(d, e))


def check_decision(ti: TaskInstance) -> dict:
    s = ti.semantic
    d, e = dfa_from_dict(s["dfa"]), dfa_from_dict(s["other"])
    n = len(d.states)
    # finite iff no accepted word with n <= |w| < 2n (independent of the cycle search of the builder)
    layer, inf = {d.start: 1}, False
    for k in range(2 * n):
        if k >= n and any(q in d.finals for q in layer):
            inf = True
        layer = {d.step(q, a): 1 for q in layer for a in d.alphabet}
    ev, sa, sb = s["evidence"], ti.parts[0].solution, ti.parts[1].solution
    if inf:
        u, v, w = ev
        ok = v != "" and all(d.accepts(u + v * i + w) for i in range(n + 2)) and "unendlich" in sa and f"({v})^i" in sa
    else:
        ok = set(ev) == {w for w in words(d.alphabet, n) if d.accepts(w)} and "ist endlich" in sa and ", ".join(_word_tex(x) for x in ev) in sa
    same = all((p in d.finals) == (q in e.finals) for p, q in _pair_list(d, e))
    cx = s["counterexample"]
    ok2 = same == s["equal"] and ((_pairs_tex(d, e) in sb and "also gilt" in sb) if same else
                                  (d.accepts(cx) != e.accepts(cx) and rf"${_word_tex(cx)}$" in sb and rf"M_{1 if d.accepts(cx) else 2}$)" in sb))
    ch = [_ok("finiteness by accepted lengths n..2n-1", [] if inf == s["infinite"] and ok else ["finiteness"]),
          _ok("equivalence by joint state pairs", [] if ok2 else ["equivalence"]),
          _ok("both automata shown and total", [] if _dfa_table(d) in ti.intro and _dfa_table(e) in ti.intro and d.is_total() and e.is_total() else ["text"])]
    return validation_record("exact", ch + _rubrics(ti))


def build_analysis(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    al = tuple(rng.choice((nt.alphabet_letters, nt.alphabet_binary)))
    minimal = rng.random() < 0.5
    for _ in range(400):
        p = random_atom(rng, al, ["contains", "ends", "count_mod", "nth_from_end", "nth", "starts"])
        if rng.random() < 0.4:
            q = random_atom(rng, al, ["len_mod", "count_mod"])
            if q.kind != p.kind:
                p = LP.all_of(p, q)
        base = moore_minimize(restrict_reachable(p.dfa())).dfa
        if not 3 <= len(base.states) <= 6 or dfa_fingerprints(base) & avoid:
            continue
        d = base if minimal else _split_state(rng, base)
        if d is None or len(d.states) > 7:
            continue
        d = rename(d, canonical_bfs_names(d, nt.state_prefix))
        if check_render(_figure(d), list(d.states), _edges(d), [d.start], d.finals):
            continue
        acc = [w for w in words(al, 6) if d.accepts(w)][:3]
        rej = [w for w in words(al, 6) if w and not d.accepts(w)][:3]
        if len(acc) == 3 and len(rej) == 3:
            break
    else:
        raise GenerationError("no automaton to analyse")
    pts = _scale({"a": 2, "b": 3, "c": 4}, spec.get("points"))
    sc, sem_c = _minimality_solution(d)
    parts = [_part("a", pts["a"], r"Geben Sie drei möglichst kurze Wörter aus $L(M)$ und drei möglichst kurze nichtleere Wörter aus $\Sigma^\ast \setminus L(M)$ an.",
                   "Zum Beispiel $" + ", ".join(map(_word_tex, acc)) + r" \in L(M)$ und $" + ", ".join(rej) + r" \notin L(M)$.", [("je drei richtige Wörter", 1)], 2.0, "language_words"),
             _part("b", pts["b"], r"Beschreiben Sie $L(M)$ möglichst einfach in Worten.",
                   rf"$L(M)$ ist die Menge aller Wörter $w \in \{{{', '.join(al)}\}}^\ast$ mit der Eigenschaft: " + p.describe_de() + ".",
                   [("zutreffende Beschreibung", 2), ("keine Wörter vergessen", 1)], 2.5, "describe_language"),
             _part("c", pts["c"], r"Ist $M$ minimal? Begründen Sie Ihre Antwort.", sc, [("Entscheidung", 1), ("Begründung für alle Zustandspaare bzw. äquivalente Zustände", 3)],
                   5.0, "minimality_check")]
    return TaskInstance("dfa_analysis", VERSION, "Analyse eines endlichen Automaten", r"Gegeben sei der folgende deterministische endliche Automat $M$:",
                        parts, {"dfa": d.to_dict(), "langprop": p.to_dict(), "accepted": acc, "rejected": rej, **sem_c}, figure=_figure(d))


def _split_state(rng: random.Random, d: DFA) -> DFA | None:
    """An equivalent automaton with one duplicated state (both copies reachable)."""
    tr = d.transitions()
    into: dict[str, list[tuple[str, str]]] = {}
    for k, t in tr.items():
        into.setdefault(t, []).append(k)
    cand = [q for q in d.states if len(into.get(q, [])) >= 2]
    if not cand:
        return None
    q, new = rng.choice(cand), "x"
    for k in rng.sample(into[q], rng.randint(1, len(into[q]) - 1)):
        tr[k] = new
    tr |= {(new, a): tr[q, a] for a in d.alphabet}
    e = DFA.make([*d.states, new], d.alphabet, tr, d.start, [*d.finals, *([new] if q in d.finals else [])])
    return e if len(_reach(e)) == len(e.states) else None


def _shortest_split(d: DFA, p: str, q: str) -> str | None:
    seen, todo = {(p, q)}, [(p, q, "")]
    for x, y, w in todo:
        if (x in d.finals) != (y in d.finals):
            return w
        for a in d.alphabet:
            t = (d.step(x, a), d.step(y, a))
            if t not in seen:
                seen.add(t)
                todo.append((*t, w + a))
    return None


def _minimality_solution(d: DFA) -> tuple[str, dict[str, Any]]:
    pairs = [(p, q, _shortest_split(d, p, q)) for p, q in itertools.combinations(d.states, 2)]
    same = [(p, q) for p, q, w in pairs if w is None]
    if same:
        tex = ", ".join(f"{state_tex(p)} \\equiv {state_tex(q)}" for p, q in same)
        return (rf"\textbf{{Nein.}} Es gibt äquivalente Zustände: ${tex}$. Von ihnen aus werden genau dieselben Wörter akzeptiert, sie können "
                rf"verschmolzen werden; der minimale DEA hat {len(d.states) - len(_merge(d.states, same))} Zustände.", {"minimal": False, "equivalent": [list(x) for x in same]})
    items = ", ".join(rf"$({state_tex(p)},{state_tex(q)})\colon {_word_tex(w)}$" for p, q, w in pairs)
    return (r"\textbf{Ja.} Alle Zustände sind erreichbar, und je zwei Zustände lassen sich durch ein Wort trennen, das nur von einem der beiden aus "
            rf"zu einem Endzustand führt: {items}.", {"minimal": True, "separators": [[p, q, w] for p, q, w in pairs]})


def _merge(states: tuple[str, ...], same: list[tuple[str, str]]) -> set[str]:
    """States that disappear when equivalent states are merged."""
    rep = {q: q for q in states}
    for p, q in same:
        rep[q] = min(rep[q], rep[p], key=list(states).index)
    return {q for q in states if rep[q] != q}


def check_analysis(ti: TaskInstance) -> dict:
    s = ti.semantic
    d, p = dfa_from_dict(s["dfa"]), LP.from_dict(s["langprop"])
    pred = p.predicate()
    eq = V.equivalent(V.dfa_acceptor(d), V.dfa_acceptor(p.dfa()))[0] and all(d.accepts(w) == pred(w) for w in words(d.alphabet, 8))
    k = len(V.table_filling(d).classes)
    mini = V.brzozowski_minimal(V.dfa_as_nfa(d))[0]
    sol = ti.parts[2].solution
    if s["minimal"]:
        sep = {(a, b): w for a, b, w in s["separators"]}
        good = len(sep) == len(d.states) * (len(d.states) - 1) // 2 and all((_from(d, a, w) in d.finals) != (_from(d, b, w) in d.finals) for (a, b), w in sep.items())
        good = good and sol.startswith(r"\textbf{Ja") and _reach(d) == set(d.states)
    else:
        good = k < len(d.states) and sol.startswith(r"\textbf{Nein") and f"hat {k} Zustände" in sol and all(
            V.equivalent(V.dfa_acceptor(_restart(d, a)), V.dfa_acceptor(_restart(d, b)))[0] for a, b in s["equivalent"])
    acc, rej = s["accepted"], s["rejected"]
    ch = [_ok("description, automaton and predicate describe the same language", [] if eq and p.describe_de() in ti.parts[1].solution else ["language"]),
          _ok("words", [] if len(set(acc)) == 3 and len(set(rej)) == 3 and all(map(d.accepts, acc)) and not any(map(d.accepts, rej)) and
              ", ".join(map(_word_tex, acc)) in ti.parts[0].solution and ", ".join(rej) in ti.parts[0].solution else ["words"]),
          _ok("minimality", [] if good and (len(d.states) <= mini + (0 if s["minimal"] else 1)) else ["minimality"]),
          _ok("figure", list(check_render(ti.figure, list(d.states), _edges(d), [d.start], d.finals)))]
    return validation_record("exact", ch + _rubrics(ti))


def _from(d: DFA, q: str, w: str) -> str:
    for a in w:
        q = d.step(q, a)
    return q


def _restart(d: DFA, q: str) -> DFA:
    return DFA.make(d.states, d.alphabet, d.transitions(), q, d.finals)


def build_decompose(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    """The language is regular: find the pumping constant from the automaton and a decomposition of a given word."""
    al = tuple(rng.choice((nt.alphabet_letters, nt.alphabet_binary)))
    for _ in range(400):
        p = random_atom(rng, al, ["contains", "ends", "nth_from_end", "count_mod"])
        d = moore_minimize(restrict_reachable(p.dfa())).dfa
        d = rename(d, canonical_bfs_names(d, nt.state_prefix))
        n = len(d.states)
        ws = [w for w in words(al, n + 1, n) if d.accepts(w)]
        if not 3 <= n <= 5 or not ws or dfa_fingerprints(d) & avoid or check_render(_figure(d), list(d.states), _edges(d), [d.start], d.finals):
            continue
        w = rng.choice(ws)
        i, j, path = _first_repeat(d, w)
        if i > 0:
            break
    else:
        raise GenerationError("no word with a repeated state")
    u, v, z = w[:i], w[i:j], w[j:]
    pts = _scale({"a": 2, "b": 4}, spec.get("points"))
    pth = r" \to ".join(state_tex(q) for q in path)
    parts = [_part("a", pts["a"], r"Geben Sie eine Zahl $n$ an, für die das Pumping-Lemma mit $L(M)$ erfüllt ist, und begründen Sie Ihre Wahl mit dem Automaten.",
                   rf"$n = {n}$, die Anzahl der Zustände: Beim Lesen eines Wortes mit mindestens ${n}$ Symbolen werden mindestens ${n + 1}$ Zustände besucht, also "
                   r"tritt nach dem Schubfachprinzip innerhalb der ersten " + rf"${n}$ Symbole ein Zustand zweimal auf.", [("Zahl", 1), ("Begründung", 1)], 3.0, "pumping_constant"),
             _part("b", pts["b"], rf"Zerlegen Sie das Wort $x = {w}$ so in $x = uvw$, wie es das Pumping-Lemma verlangt, und zeigen Sie, dass $uv^iw \in L(M)$ für alle $i \geq 0$ gilt.",
                   rf"Zustandsfolge: ${pth}$. Der Zustand ${state_tex(path[i])}$ tritt zuerst doppelt auf. Also $u = {_word_tex(u)}$, $v = {v}$, $w = {_word_tex(z)}$ mit "
                   rf"$|v| = {len(v)} \geq 1$ und $|uv| = {len(u + v)} \leq {n}$. Das Teilwort $v$ führt von ${state_tex(path[i])}$ nach ${state_tex(path[i])}$ zurück; es kann "
                   r"beliebig oft gelesen oder weggelassen werden, danach führt $w$ in denselben Endzustand.",
                   [("Zustandsfolge", 1), ("Zerlegung mit Bedingungen", 2), ("Begründung für alle $i$", 1)], 4.5, "pumping_decompose", ["a"])]
    return TaskInstance("pumping_satisfy", VERSION, "Pumping-Lemma an einem Automaten", r"Gegeben sei der folgende deterministische endliche Automat $M$:", parts,
                        {"dfa": d.to_dict(), "word": w, "split": [u, v, z]}, figure=_figure(d))


def _first_repeat(d: DFA, w: str) -> tuple[int, int, list[str]]:
    path = [d.start]
    for a in w:
        path.append(d.step(path[-1], a))
    j = next(j for j in range(1, len(path)) if path[j] in path[:j])
    return path.index(path[j]), j, path


def check_decompose(ti: TaskInstance) -> dict:
    s = ti.semantic
    d, w, (u, v, z) = dfa_from_dict(s["dfa"]), s["word"], s["split"]
    n, q, sol = len(d.states), _from(d, d.start, s["split"][0]), ti.parts[1].solution
    ch = [_ok("word long enough and accepted", [] if d.accepts(w) and len(w) >= n and w in ti.parts[1].prompt and d.is_total() else ["word"]),
          _ok("split satisfies all conditions; v returns to the same state", [] if u + v + z == w and v and len(u + v) <= n and _from(d, q, v) == q
              and _from(d, q, z) in d.finals else ["split"]),
          _ok("solution text", [] if f"$n = {n}$" in ti.parts[0].solution and f"$v = {v}$" in sol and f"$u = {_word_tex(u)}$" in sol else ["text"]),
          _ok("figure", list(check_render(ti.figure, list(d.states), _edges(d), [d.start], d.finals)))]
    return validation_record("exact", ch + _rubrics(ti))


# =========================================================================== Chomsky hierarchy
def _lin(alpha: int, beta: int, gamma: int, op: str, fam: str = "block") -> dict[str, Any]:
    return {"family": fam, "alpha": alpha, "beta": beta, "gamma": gamma, "op": op}


def _classify_entry(rng: random.Random, kind: str, letters: tuple[str, ...]) -> dict[str, Any]:
    a, b, c = letters
    if kind == "reg":
        k, m, r = rng.choice((2, 3)), rng.choice((2, 3)), rng.choice((0, 1))
        if rng.random() < 0.5:
            return {"kind": kind, "tex": rf"\{{ {a}^{{{k}n}} {b}^m \mid n, m \in \mathbb{{N}}_0,\ m \geq {r + 1} \}}",
                    "regex": f"({a * k})*" + b * (r + 1) + f"{b}*", "block": [k, r + 1], "why": r"ein regulärer Ausdruck ist ${rx}$; $n$ und $m$ sind unabhängig"}
        return {"kind": kind, "tex": rf"\{{ {a}^n {b}^m \mid n + m \text{{ gerade}} \}}", "regex": f"({a}{a})*({b}{b})*|{a}({a}{a})*{b}({b}{b})*", "parity": True,
                "why": r"ein regulärer Ausdruck ist ${rx}$; ein endlicher Automat muss sich nur die Parität merken"}
    if kind == "cf":
        L = _lin(*rng.choice(((1, -1, 1), (2, -1, 0), (1, -2, 0), (1, -1, 2), (3, -1, 0), (1, -3, 0))), rng.choice(("=", "=", "<=")))
        return {"kind": kind, "tex": language_tex(NR.LinearLanguage(**L, letters=(a, b)))[len("L := "):], "linear": L,
                "why": "die Beziehung zwischen den beiden Anzahlen lässt sich mit einem Keller prüfen, aber nicht mit endlich vielen Zuständen "
                       "(Pumping-Lemma bzw.\\ unendlich viele Myhill-Nerode-Klassen)"}
    co = rng.choice(([[1, 0], [2, 0], [1, 0]], [[1, 0], [1, 1], [1, 0]], [[2, 0], [1, 0], [1, 0]], [[1, 0], [1, 0], [2, 0]], [[1, 1], [1, 0], [1, 0]]))
    ex = [("" if k == 1 else str(k)) + "n" + (f"+{s}" if s else "") for k, s in co]
    return {"kind": "cs", "tex": r"\{ " + " ".join(f"{q}^{{{e}}}" for q, e in zip(letters, ex)) + r" \mid n \geq 1 \}", "coeff": co,
            "why": "drei Anzahlen müssen gleichzeitig zueinander passen; das Pumping-Lemma für kontextfreie Sprachen liefert einen Widerspruch. "
                   "Ein linear beschränkter Automat kann die drei Blöcke symbolweise abgleichen"}


_TYPE = {"reg": (3, "regulär"), "cf": (2, "kontextfrei, aber nicht regulär"), "cs": (1, "kontextsensitiv, aber nicht kontextfrei")}


def build_classify(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    letters = (*nt.alphabet_letters, next(x for x in "cde" if x not in nt.alphabet_letters))
    total = spec.get("points") or 6
    k = 4 if total >= 8 else 3
    for _ in range(200):
        kinds = ["reg", "cf", "cs", *rng.sample(["reg", "cf"], k - 3)]
        rng.shuffle(kinds)
        es = [_classify_entry(rng, x, letters) for x in kinds]
        if len({e["tex"] for e in es}) == k and not {("classify", tuple(sorted(e["tex"] for e in es)))} & avoid:
            break
    else:
        raise GenerationError("no unused languages")
    pts = _scale({str(i): 2 for i in range(k)}, total)
    parts = []
    for i, e in enumerate(es):
        ty, name = _TYPE[e["kind"]]
        why = e["why"].replace("{rx}", RX.to_latex(RX.parse(e["regex"], letters[:2])) if "regex" in e else "")
        parts.append(_part("abcd"[i], pts[str(i)], rf"$L_{i + 1} := {e['tex']}$", rf"Typ {ty} ({name}): {why}.", [("richtiger Typ", 1), ("Begründung", 1)], 2.0, "language_classify"))
    return TaskInstance("language_classify", VERSION, "Einordnung in die Chomsky-Hierarchie", r"Ordnen Sie jede Sprache dem höchstmöglichen Typ der "
                        r"Chomsky-Hierarchie (3, 2 oder 1) zu und begründen Sie kurz.", parts, {"entries": es, "letters": list(letters)})


def check_classify(ti: TaskInstance) -> dict:
    ch, letters = [], tuple(ti.semantic["letters"])
    a, b = letters[:2]
    for p, e in zip(ti.parts, ti.semantic["entries"]):
        bad: list[str] = []
        if e["kind"] == "reg":
            acc = V.regex_acceptor(RX.parse(e["regex"], (a, b)), (a, b))
            for w in words((a, b), 8):
                blk = b + a not in w
                n, m = w.count(a), w.count(b)
                want = blk and ((n + m) % 2 == 0 if e.get("parity") else n % e["block"][0] == 0 and m >= e["block"][1])
                if V.accepts(acc, w) != want:
                    bad.append(w)
        elif e["kind"] == "cf":
            L = NR.LinearLanguage(**e["linear"], letters=(a, b))
            if not _nonregular(L):
                bad.append("not certified as non-regular")
            if language_tex(L)[len("L := "):] != e["tex"]:
                bad.append("text")
        elif any(triple_fails({"letters": list(letters), "coeff": e["coeff"]}, n) for n in (1, 2, 3)):
            bad.append("a split survives pumping")
        rx = RX.to_latex(RX.parse(e["regex"], (a, b))) if e["kind"] == "reg" else ""
        if e["tex"] not in p.prompt or not p.solution.startswith(f"Typ {_TYPE[e['kind']][0]} ") or rx not in p.solution:
            bad.append("text")
        ch.append(_ok(f"class of {p.label}", bad[:3]))
    rec = validation_record("template_certified", ch + _rubrics(ti))
    rec["limitations"] = "Upper bounds (one linear relation between two blocks is context-free; three blocks are context-sensitive) are used as theorems."
    return rec


# =========================================================================== non-regularity by closure
def build_closure_nonreg(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    a, b = nt.alphabet_letters
    pool = [(1, -1, 1), (2, -1, 0), (1, -2, 0), (3, -1, 0), (1, -1, 2), (1, -1, -1), (1, -3, 0), (2, -1, 1)]
    rng.shuffle(pool)
    for co in pool:
        L = NR.LinearLanguage("count", *co, "=", (a, b))
        if L.canonical() not in avoid and NR.LinearLanguage("count", co[1], co[0], co[2], "=", (a, b)).canonical() not in avoid:
            break
    else:
        raise GenerationError("no unused language")
    K = NR.LinearLanguage("block", *co, "=", (a, b))
    pts = _scale({"a": 6}, spec.get("points"))
    ktex = language_tex(K)[len("L := "):]
    part = _part("a", pts["a"], r"Zeigen Sie mit Hilfe der Abschlusseigenschaften, dass $L$ nicht regulär ist. Verwenden Sie dabei \emph{nicht} das Pumping-Lemma.",
                 rf"Angenommen, $L$ ist regulär. Die Sprache $R := \{{{a}\}}^\ast\{{{b}\}}^\ast$ ist regulär. Reguläre Sprachen sind unter Durchschnitt abgeschlossen, "
                 rf"also wäre auch $L \cap R$ regulär. In $R$ stehen alle ${a}$ vor allen ${b}$, also ist $L \cap R = {ktex} = K$. $K$ ist nach Voraussetzung nicht regulär, "
                 r"Widerspruch. Also ist $L$ nicht regulär.",
                 [("geeignete reguläre Sprache", 2), ("Durchschnitt korrekt bestimmt", 2), ("Abschlusseigenschaft und Widerspruch", 2)], 6.0, "closure_nonregularity")
    intro = (rf"Sei $\Sigma := \{{{a}, {b}\}}$ und \[{language_tex(L)}.\] Die Sprache $K := {ktex}$ ist nicht regulär; das dürfen Sie ohne Beweis verwenden.")
    return TaskInstance("closure_nonregular", VERSION, "Nichtregularität durch Abschlusseigenschaften", intro, [part], {"language": L.to_dict()})


def check_closure_nonreg(ti: TaskInstance) -> dict:
    d = ti.semantic["language"]
    L = NR.LinearLanguage(**{**d, "letters": tuple(d["letters"])})
    K = NR.LinearLanguage(**{**d, "family": "block", "letters": tuple(d["letters"])})
    a, b = L.letters
    bad = [w for w in words((a, b), 9) if (L.member(w) and b + a not in w) != K.member(w)]
    kt = language_tex(K)[len("L := "):]
    ch = [_ok("K is not regular (linear certificate)", [] if _nonregular(K) else ["witness"]),
          _ok("L cut with a*b* is K for all words up to length 9", bad[:3], level="bounded"),
          _ok("text", [] if language_tex(L) in ti.intro and kt in ti.intro and kt in ti.parts[0].solution else ["text"])]
    return validation_record("template_certified", ch + _rubrics(ti))


# =========================================================================== relations, functions, quantifiers
_KEYS: dict[str, tuple[str, Callable[[int, int], int]]] = {
    "mod": (r"x - y \text{ ist durch } {m} \text{ teilbar}", lambda x, m: x % m),
    "square": (r"x^2 - y^2 \text{ ist durch } {m} \text{ teilbar}", lambda x, m: x * x % m),
    "floor": (r"\lfloor x/{m} \rfloor = \lfloor y/{m} \rfloor", lambda x, m: x // m),
    "abs": (r"|x - {m}| = |y - {m}|", lambda x, m: abs(x - m)),
    "digit": (r"x^2 + x \text{ und } y^2 + y \text{ haben bei Division durch } {m} \text{ denselben Rest}", lambda x, m: (x * x + x) % m)}


def _classes(M: list[int], kind: str, m: int) -> list[list[int]]:
    out: dict[int, list[int]] = {}
    for x in M:
        out.setdefault(_KEYS[kind][1](x, m), []).append(x)
    return sorted(out.values())


def _sets_tex(cs: list[list[int]]) -> str:
    return ",\\ ".join(r"\{" + ", ".join(map(str, c)) + r"\}" for c in cs)


def build_classes(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    for _ in range(300):
        kind, m = rng.choice(sorted(_KEYS)), rng.choice((3, 4, 5, 6))
        lo = rng.choice((0, 1, -2, -3))
        M = list(range(lo, lo + rng.choice((7, 8, 9))))
        cs = _classes(M, kind, m)
        if 3 <= len(cs) <= 6 and max(map(len, cs)) >= 2 and ("classes", kind, m) not in avoid:
            break
    else:
        raise GenerationError("no relation")
    pts = _scale({"a": 3, "b": 3}, spec.get("points"))
    fx = {"mod": "x \\bmod {m}", "square": "x^2 \\bmod {m}", "floor": "\\lfloor x/{m} \\rfloor", "abs": "|x - {m}|", "digit": "(x^2+x) \\bmod {m}"}[kind].replace("{m}", str(m))
    parts = [_part("a", pts["a"], r"Zeigen Sie, dass $\sim$ eine Äquivalenzrelation auf $M$ ist.",
                   rf"Mit $f(x) := {fx}$ gilt $x \sim y \Leftrightarrow f(x) = f(y)$. Reflexiv: $f(x) = f(x)$. Symmetrisch: Aus $f(x) = f(y)$ folgt $f(y) = f(x)$. "
                   r"Transitiv: Aus $f(x) = f(y)$ und $f(y) = f(z)$ folgt $f(x) = f(z)$.", [("reflexiv", 1), ("symmetrisch", 1), ("transitiv", 1)], 4.0, "equivalence_proof"),
             _part("b", pts["b"], r"Geben Sie alle Äquivalenzklassen von $\sim$ an.", rf"Die Klassen sind ${_sets_tex(cs)}$.",
                   [("Klassen vollständig", 2), ("disjunkt und korrekt", 1)], 3.0, "equivalence_classes")]
    return TaskInstance("relation_classes", VERSION, "Äquivalenzklassen", rf"Auf der Menge $M := \{{{', '.join(map(str, M))}\}}$ sei die Relation $\sim$ erklärt durch "
                        rf"\[x \sim y :\Leftrightarrow {_KEYS[kind][0].replace('{m}', str(m))}.\]", parts, {"kind": kind, "m": m, "M": M, "classes": cs})


def _related(kind: str, m: int, x: int, y: int) -> bool:
    """The defining condition itself, evaluated without the key function."""
    return {"mod": (x - y) % m == 0, "square": (x * x - y * y) % m == 0, "floor": x // m == y // m, "abs": abs(x - m) == abs(y - m),
            "digit": (x * x + x - y * y - y) % m == 0}[kind]


def check_classes(ti: TaskInstance) -> dict:
    s = ti.semantic
    M, cs = s["M"], s["classes"]
    R = {(x, y) for x in M for y in M if _related(s["kind"], s["m"], x, y)}
    eq = all((x, x) in R for x in M) and all((y, x) in R for x, y in R) and all((x, z) in R for x, y in R for z in M if (y, z) in R)
    part = sorted(x for c in cs for x in c) == sorted(M) and {(x, y) for c in cs for x in c for y in c} == R
    ch = [_ok("equivalence relation (all triples)", [] if eq else ["axioms"]), _ok("classes are the partition", [] if part and _sets_tex(cs) in ti.parts[1].solution else ["classes"]),
          _ok("statement", [] if _KEYS[s["kind"]][0].replace("{m}", str(s["m"])) in ti.intro else ["text"])]
    return validation_record("exact", ch + _rubrics(ti))


_DOM = {"N": r"\mathbb{N}_0", "Z": r"\mathbb{Z}"}


def _fn(kind: str, k: int, c: int) -> tuple[str, Callable[[int], int], str, str]:
    """term, function, domain, codomain"""
    pm = f"+{c}" if c > 0 else str(c) if c else ""
    return {"linear": (f"{k}x{pm}", lambda x: k * x + c, "Z", "Z"), "shift": (f"{c}-x" if c else "-x", lambda x: c - x, "Z", "Z"),
            "square": (f"x^2{pm}", lambda x: x * x + c, "Z", "Z"), "square_n": (f"x^2+{abs(c)}x" if c else "x^2", lambda x: x * x + abs(c) * x, "N", "N"),
            "floor": (rf"\lfloor x/{k} \rfloor", lambda x: x // k, "Z", "Z"), "floor_n": (rf"\lfloor x/{k} \rfloor{'+' + str(abs(c)) if c else ''}", lambda x: x // k + abs(c), "N", "N")}[kind]


def _fn_facts(kind: str, k: int, c: int) -> dict[str, Any]:
    _, f, dom, cod = _fn(kind, k, c)
    xs = range(0 if dom == "N" else -12, 13)
    coll = next(((x, y) for x in sorted(xs, key=abs) for y in sorted(xs, key=abs) if x < y and f(x) == f(y)), None)
    inj = kind in ("linear", "shift", "square_n")
    sur = kind in ("shift", "floor") or (kind == "floor_n" and c == 0)
    big = {f(x) for x in range(0 if dom == "N" else -400, 401)}
    miss = None if sur else next(y for y in sorted(range(0 if cod == "N" else -8, 9), key=lambda y: (abs(y), y)) if y not in big)
    return {"injective": inj, "surjective": sur, "collision": list(coll) if coll and not inj else None, "missing": miss}


def _fn_text(kind: str, k: int, c: int, r: dict[str, Any]) -> tuple[str, str]:
    t, f, _, _ = _fn(kind, k, c)
    if r["injective"]:
        why = {"linear": rf"Aus $f(x) = f(y)$ folgt ${k}x = {k}y$, also $x = y$.", "shift": "Aus $f(x) = f(y)$ folgt $-x = -y$, also $x = y$.",
               "square_n": r"Für $x < y$ in $\mathbb{N}_0$ ist $f(x) < f(y)$ (beide Summanden wachsen, $x^2 < y^2$); $f$ ist also streng monoton."}[kind]
        a = r"\textbf{Injektiv.} " + why
    else:
        x, y = r["collision"]
        a = rf"\textbf{{Nicht injektiv}}, denn $f({x}) = f({y}) = {f(x)}$."
    if r["surjective"]:
        why = {"shift": rf"Zu $y \in \mathbb{{Z}}$ ist $x := {t.replace('x', 'y')}$ ein Urbild.", "floor": rf"Zu $y$ ist $x := {k}y$ ein Urbild.",
               "floor_n": rf"Zu $y$ ist $x := {k}y$ ein Urbild."}[kind]
        b = r"\textbf{Surjektiv.} " + why
    else:
        m = r["missing"]
        why = {"linear": rf"${k}x = {m - c}$ hat keine ganzzahlige Lösung", "square": rf"$x^2 = {m - c}$ hat keine ganzzahlige Lösung",
               "square_n": rf"die Werte sind streng monoton, und zwischen zwei aufeinanderfolgenden Werten wird ${m}$ ausgelassen",
               "floor_n": rf"alle Werte sind mindestens ${abs(c)}$"}[kind]
        b = rf"\textbf{{Nicht surjektiv}}: ${m}$ hat kein Urbild, denn {why}."
    return a, b


def build_functions(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    fs: list[list[Any]] = []
    kinds = rng.sample(["linear", "shift", "square", "square_n", "floor", "floor_n"], 6)
    for kd in kinds:
        k, c = rng.choice((2, 3, 4, 5)), rng.choice((-3, -2, -1, 0, 1, 2, 3))
        r = _fn_facts(kd, k, c)
        if ("fn", kd, k, c) in avoid or (kd == "square" and c == 0):
            continue
        if len(fs) == 1 and (r["injective"], r["surjective"]) == tuple(fs[0][3].values())[:2]:
            continue
        fs.append([kd, k, c, r])
        if len(fs) == 2:
            break
    if len(fs) < 2:
        raise GenerationError("no pair of functions")
    pts = _scale({"a": 3, "b": 3}, spec.get("points"))
    parts = []
    for lab, (kd, k, c, r) in zip("ab", fs):
        t, _, dom, cod = _fn(kd, k, c)
        parts.append(_part(lab, pts[lab], rf"$f \colon {_DOM[dom]} \to {_DOM[cod]},\ f(x) := {t}$", " ".join(_fn_text(kd, k, c, r)),
                           [("Injektivität mit Begründung", 1), ("Surjektivität mit Begründung", 1)], 3.0, "function_properties"))
    return TaskInstance("function_properties", VERSION, "Eigenschaften von Funktionen", "Untersuchen Sie die folgenden Funktionen auf Injektivität und Surjektivität. "
                        "Begründen Sie jeweils bzw. geben Sie ein Gegenbeispiel an.", parts, {"functions": fs})


def check_functions(ti: TaskInstance) -> dict:
    ch = []
    for p, (kd, k, c, r) in zip(ti.parts, ti.semantic["functions"]):
        t, f, dom, cod = _fn(kd, k, c)
        lo = 0 if dom == "N" else -200
        xs = range(lo, 201)
        vals = [f(x) for x in xs]
        inj, tgt = len(set(vals)) == len(vals), range(0 if cod == "N" else -30, 31)
        sur = set(tgt) <= set(vals)
        bad = [] if inj == r["injective"] and sur == r["surjective"] else ["claim"]
        if r["collision"]:
            x, y = r["collision"]
            bad += [] if x != y and f(x) == f(y) and min(x, y) >= lo else ["collision"]
        if r["missing"] is not None and (r["missing"] in vals or (cod == "N" and r["missing"] < 0)):
            bad.append("missing value")
        if f"f(x) := {t}$" not in p.prompt or (r"\textbf{Injektiv.}" in p.solution) != inj or (r"\textbf{Surjektiv.}" in p.solution) != sur:
            bad.append("text")
        ch.append(_ok(f"function {p.label}: claims and witnesses", bad))
    rec = validation_record("template_certified", ch + _rubrics(ti))
    rec["limitations"] = "General claims follow fixed arguments per function type and are cross-checked on a finite range."
    return rec


_PRED: dict[str, tuple[str, str, Callable[[int, int, int], bool]]] = {
    "sum": (r"x + y = {c}", r"x + y \neq {c}", lambda x, y, c: x + y == c), "less": (r"x < y + {c}", r"x \geq y + {c}", lambda x, y, c: x < y + c),
    "divides": (r"x + y \text{ ist durch } {c} \text{ teilbar}", r"x + y \text{ ist nicht durch } {c} \text{ teilbar}", lambda x, y, c: (x + y) % c == 0),
    "prod": (r"x \cdot y > {c}", r"x \cdot y \leq {c}", lambda x, y, c: x * y > c), "diff": (r"|x - y| = {c}", r"|x - y| \neq {c}", lambda x, y, c: abs(x - y) == c)}
_Q = {"A": r"\forall", "E": r"\exists"}


def _q_eval(M: list[int], q: str, kind: str, c: int) -> bool:
    f = _PRED[kind][2]
    agg = {"A": all, "E": any}
    return agg[q[0]](agg[q[1]](f(x, y, c) for y in M) for x in M)


def _q_tex(q: str, kind: str, c: int, neg: bool = False) -> str:
    body = _PRED[kind][1 if neg else 0].replace("{c}", str(c))
    if neg:
        q = q.translate(str.maketrans("AE", "EA"))
    return rf"{_Q[q[0]]} x \in M\ {_Q[q[1]]} y \in M\colon {body}"


def _q_why(M: list[int], q: str, kind: str, c: int) -> str:
    f, val = _PRED[kind][2], _q_eval(M, q, kind, c)
    inner = {"A": all, "E": any}[q[1]]
    if (q[0] == "E") == val:                                  # a single x decides
        x = next(x for x in M if inner(f(x, y, c) for y in M) == val)
        if q[1] == "A" and val:
            return rf"\textbf{{Wahr}}: $x = {x}$ erfüllt die Bedingung mit jedem $y \in M$."
        if q[1] == "E" and not val:
            return rf"\textbf{{Falsch}}: Für $x = {x}$ gibt es kein passendes $y \in M$."
        y = next(y for y in M if f(x, y, c) == val)
        return rf"\textbf{{{'Wahr' if val else 'Falsch'}}}: ein Beleg ist $x = {x}$, $y = {y}$."
    ys = [(x, next(y for y in M if f(x, y, c) == val)) if (q[1] == "E") == val else (x, None) for x in M]
    if ys[0][1] is None:
        return rf"\textbf{{{'Wahr' if val else 'Falsch'}}}: Die Prüfung aller Paare $(x,y) \in M \times M$ zeigt, dass die Bedingung {'immer' if val else 'nie'} erfüllt ist."
    lst = ", ".join(f"({x},{y})" for x, y in ys)
    return (rf"\textbf{{Wahr}}: Zu jedem $x$ gibt es ein passendes $y$, z.B.\ $(x,y) = {lst}$." if val else
            rf"\textbf{{Falsch}}: Kein $x$ erfüllt die Bedingung für alle $y$; Gegenbeispiele sind $(x,y) = {lst}$.")


def build_quantified(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    for _ in range(500):
        lo = rng.choice((0, 1, 1, -2))
        M = list(range(lo, lo + rng.choice((4, 5))))
        items = []
        for q in rng.sample(["AE", "EA", "AA", "EE"], 3):
            kind = rng.choice(sorted(_PRED))
            items.append([q, kind, rng.choice((2, 3, 4, 5))])
        vals = [_q_eval(M, *i) for i in items]
        if 1 <= sum(vals) <= 2 and len({i[1] for i in items}) == 3 and ("quant", tuple(M), tuple(map(tuple, items))) not in avoid:
            break
    else:
        raise GenerationError("no statements")
    pts = _scale({"a": 3, "b": 2}, spec.get("points"))
    lst = r"\begin{enumerate}[label=(\roman*)]" + "".join(rf"\item ${_q_tex(*i)}$" for i in items) + r"\end{enumerate}"
    parts = [_part("a", pts["a"], r"Welche der Aussagen sind wahr? Begründen Sie jeweils kurz.",
                   " ".join(rf"({r})~{_q_why(M, *i)}" for r, i in zip(("i", "ii", "iii"), items)), [("Entscheidungen", 1), ("Begründungen", 1)], 4.0, "quantifier_truth"),
             _part("b", pts["b"], r"Bilden Sie die Negation jeder Aussage, ohne das Zeichen $\neg$ zu verwenden.",
                   " ".join(rf"({r})~${_q_tex(*i, neg=True)}$." for r, i in zip(("i", "ii", "iii"), items)), [("Quantoren vertauscht", 1), ("Bedingung negiert", 1)], 3.0, "quantifier_negation")]
    return TaskInstance("quantified_statements", VERSION, "Aussagen mit Quantoren", rf"Sei $M := \{{{', '.join(map(str, M))}\}}$. Betrachten Sie die Aussagen " + lst, parts,
                        {"M": M, "items": items, "values": vals})


def check_quantified(ti: TaskInstance) -> dict:
    s = ti.semantic
    M, bad = s["M"], []
    segs = ti.parts[0].solution.split(r"\textbf{")[1:]
    for (q, kind, c), v, seg in zip(s["items"], s["values"], segs):
        rows = [[_PRED[kind][2](x, y, c) for y in M] for x in M]                       # truth table, evaluated without quantifier helpers
        cnt = [sum(r) for r in rows]
        val = {"AE": min(cnt) > 0, "EA": max(cnt) == len(M), "AA": min(cnt) == len(M), "EE": max(cnt) > 0}[q]
        neg_true = not val
        if val != v or seg.startswith("Wahr") != val or _q_tex(q, kind, c) not in ti.intro or _q_tex(q, kind, c, True) not in ti.parts[1].solution:
            bad.append(f"{q} {kind}")
        nq = q.translate(str.maketrans("AE", "EA"))
        ncnt = [len(M) - x for x in cnt]
        if {"AE": min(ncnt) > 0, "EA": max(ncnt) == len(M), "AA": min(ncnt) == len(M), "EE": max(ncnt) > 0}[nq] != neg_true:
            bad.append("negation")
    ch = [_ok("truth values from the full table; negations have the opposite value", bad if len(segs) == 3 else ["text"])]
    return validation_record("exact", ch + _rubrics(ti))


# --------------------------------------------------------------------------- originality
def fingerprints(family: str, sem: dict[str, Any]) -> set:
    if family in ("closure_regular", "closure_contextfree"):
        return {("stmt", i) for i in sem["statements"]}
    if family in ("product_automaton", "decision_problems", "dfa_analysis", "pumping_satisfy"):
        return dfa_fingerprints(dfa_from_dict(sem["dfa"]))
    if family == "language_classify":
        return {("classify", tuple(sorted(e["tex"] for e in sem["entries"])))}
    if family == "closure_nonregular":
        d = {**sem["language"], "letters": tuple(sem["language"]["letters"])}
        return {NR.LinearLanguage(**d).canonical(), NR.LinearLanguage(**{**d, "alpha": d["beta"], "beta": d["alpha"]}).canonical()}
    if family == "relation_classes":
        return {("classes", sem["kind"], sem["m"])}
    if family == "function_properties":
        return {("fn", *f[:3]) for f in sem["functions"]}
    if family == "quantified_statements":
        return {("quant", tuple(sem["M"]), tuple(map(tuple, sem["items"])))}
    raise KeyError(family)
