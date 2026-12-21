"""Generator-side constructions on finite automata and regular grammars.

These follow the textbook constructions a course typically teaches (worklist subset construction from the
start-state set, Moore partition refinement, DFA -> regular grammar, regular grammar -> NFA with one new
final state). Independent checkers in ``fa_verify`` re-establish every claim with different algorithms.
"""
from __future__ import annotations

from dataclasses import dataclass

from exampredict.capabilities.fa import DFA, NFA, AutomatonError


# --------------------------------------------------------------------------- basic DFA operations
def reachable_states(d: DFA) -> list[str]:
    seen, order, queue = {d.start}, [d.start], [d.start]
    while queue:
        q = queue.pop(0)
        for a in d.alphabet:
            t = d.step(q, a)
            if t is not None and t not in seen:
                seen.add(t)
                order.append(t)
                queue.append(t)
    return order


def restrict_reachable(d: DFA) -> DFA:
    keep = reachable_states(d)
    ks = set(keep)
    delta = {k: v for k, v in d.transitions().items() if k[0] in ks}
    return DFA.make(keep, d.alphabet, delta, d.start, [f for f in d.finals if f in ks])


def complete(d: DFA, trap: str) -> DFA:
    if d.is_total():
        return d
    if trap in d.states:
        raise AutomatonError("trap state name already used")
    delta = d.transitions()
    for q in (*d.states, trap):
        for a in d.alphabet:
            delta.setdefault((q, a), trap)
    return DFA.make((*d.states, trap), d.alphabet, delta, d.start, d.finals)


def rename(d: DFA, names: dict[str, str]) -> DFA:
    return DFA.make([names[q] for q in d.states], d.alphabet,
                    {(names[q], a): names[t] for (q, a), t in d.transitions().items()},
                    names[d.start], [names[f] for f in d.finals])


def canonical_bfs_names(d: DFA, prefix: str, start_index: int = 0) -> dict[str, str]:
    order = reachable_states(d)
    rest = [q for q in d.states if q not in set(order)]
    return {q: f"{prefix}{i + start_index}" for i, q in enumerate(order + rest)}


# --------------------------------------------------------------------------- subset construction
@dataclass(frozen=True)
class SubsetResult:
    dfa: DFA                                  # states named by ``subset_name``
    subsets: dict[str, frozenset[str]]        # DFA state -> NFA state set (BFS discovery order)
    steps: list[tuple[str, str, str]]         # (subset, symbol, target subset) in worklist order


def subset_name(s: frozenset[str], order: dict[str, int]) -> str:
    return "{" + ",".join(sorted(s, key=lambda q: order[q])) + "}" if s else "{}"


def subset_construction(n: NFA, keep_empty: bool = True) -> SubsetResult:
    """Rabin-Scott construction started at the start-state set; only reachable subsets are generated. With
    ``keep_empty`` the empty set is kept as a (non-accepting) trap state if it is reached; otherwise its
    transitions are omitted (partial DFA)."""
    order = {q: i for i, q in enumerate(n.states)}
    start = frozenset(n.starts)
    names = {start: subset_name(start, order)}
    queue, discovered = [start], [start]
    delta: dict[tuple[str, str], str] = {}
    steps: list[tuple[str, str, str]] = []
    while queue:
        cur = queue.pop(0)
        for a in n.alphabet:
            nxt = frozenset(t for q in cur for t in n.succ(q, a))
            if not nxt and not keep_empty:
                steps.append((names[cur], a, "{}"))
                continue
            if nxt not in names:
                names[nxt] = subset_name(nxt, order)
                queue.append(nxt)
                discovered.append(nxt)
            delta[(names[cur], a)] = names[nxt]
            steps.append((names[cur], a, names[nxt]))
    finals = [names[s] for s in discovered if s & n.finals]
    dfa = DFA.make([names[s] for s in discovered], n.alphabet, delta, names[start], finals)
    return SubsetResult(dfa, {names[s]: s for s in discovered}, steps)


# --------------------------------------------------------------------------- Moore minimisation
@dataclass(frozen=True)
class MooreResult:
    dfa: DFA                                  # minimal DFA, states named by representative classes
    classes: list[tuple[str, ...]]            # equivalence classes of the input DFA (in input order)
    rounds: int


def moore_minimize(d: DFA) -> MooreResult:
    """Partition refinement on a total DFA without unreachable states."""
    if not d.is_total():
        raise AutomatonError("Moore minimisation needs a total DFA")
    if set(reachable_states(d)) != set(d.states):
        raise AutomatonError("Moore minimisation needs a DFA without unreachable states")
    block = {q: int(q in d.finals) for q in d.states}
    rounds = 0
    while True:
        sig = {q: (block[q], tuple(block[d.step(q, a)] for a in d.alphabet)) for q in d.states}  # type: ignore[index]
        ids: dict[tuple, int] = {}
        new = {}
        for q in d.states:
            new[q] = ids.setdefault(sig[q], len(ids))
        rounds += 1
        if len(set(new.values())) == len(set(block.values())):
            block = new
            break
        block = new
    groups: dict[int, list[str]] = {}
    for q in d.states:
        groups.setdefault(block[q], []).append(q)
    classes = [tuple(g) for g in sorted(groups.values(), key=lambda g: d.states.index(g[0]))]
    rep = {q: g[0] for g in classes for q in g}
    cname = {g[0]: "{" + ",".join(g) + "}" for g in classes}
    delta = {(cname[g[0]], a): cname[rep[d.step(g[0], a)]] for g in classes for a in d.alphabet}  # type: ignore[index]
    m = DFA.make([cname[g[0]] for g in classes], d.alphabet, delta, cname[rep[d.start]],
                 [cname[g[0]] for g in classes if g[0] in d.finals])
    return MooreResult(m, classes, rounds)


# --------------------------------------------------------------------------- regular grammars
@dataclass(frozen=True)
class Grammar:
    """G = (V, Σ, P, S). Productions are (lhs, rhs) with lhs/rhs as tuples of symbols (variables are names
    from V, terminals single characters from Σ)."""
    variables: tuple[str, ...]
    terminals: tuple[str, ...]
    productions: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]
    start: str

    def __post_init__(self) -> None:
        if set(self.variables) & set(self.terminals):
            raise AutomatonError("variables and terminals must be disjoint")
        if self.start not in self.variables:
            raise AutomatonError("start variable must be a variable")
        allowed = set(self.variables) | set(self.terminals)
        for lhs, rhs in self.productions:
            if not lhs or not set(lhs) | set(rhs) <= allowed:
                raise AutomatonError(f"invalid production {lhs}->{rhs}")
        if len(set(self.productions)) != len(self.productions):
            raise AutomatonError("duplicate production")

    def rules_for(self, v: str) -> list[tuple[str, ...]]:
        return [rhs for lhs, rhs in self.productions if lhs == (v,)]

    def to_dict(self) -> dict:
        return {"variables": list(self.variables), "terminals": list(self.terminals), "start": self.start,
                "productions": [[list(l), list(r)] for l, r in self.productions]}


def dfa_to_regular_grammar(d: DFA) -> Grammar:
    """V := Z, S := z0; δ(z,a)=z' gives z -> a z', and additionally z -> a if z' is final. Generates
    L(M) \\ {ε} (no ε-rules)."""
    prods: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    for q in d.states:
        for a in d.alphabet:
            t = d.step(q, a)
            if t is None:
                continue
            prods.append(((q,), (a, t)))
            if t in d.finals:
                prods.append(((q,), (a,)))
    return Grammar(tuple(d.states), d.alphabet, tuple(prods), d.start)


def regular_grammar_to_nfa(g: Grammar, final_name: str) -> NFA:
    """Z := V ∪ {X}, S := {S}, E := {X}; A -> aB gives B ∈ δ(A, a); A -> a gives X ∈ δ(A, a)."""
    if final_name in g.variables:
        raise AutomatonError("final state name collides with a variable")
    delta: dict[tuple[str, str], set[str]] = {}
    for lhs, rhs in g.productions:
        if len(lhs) != 1:
            raise AutomatonError("not a regular grammar")
        if len(rhs) == 2 and rhs[0] in g.terminals and rhs[1] in g.variables:
            delta.setdefault((lhs[0], rhs[0]), set()).add(rhs[1])
        elif len(rhs) == 1 and rhs[0] in g.terminals:
            delta.setdefault((lhs[0], rhs[0]), set()).add(final_name)
        else:
            raise AutomatonError("not a regular grammar")
    return NFA.make((*g.variables, final_name), g.terminals, delta, [g.start], [final_name])


def leftmost_regular_derivation(g: Grammar, w: str) -> list[tuple[str, ...]] | None:
    """A derivation S => ... => w in a regular grammar (sentential forms), found by search over prefixes."""
    if not w:
        return None
    # dynamic programming over (position, variable)
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def go(i: int, v: str) -> tuple[tuple[str, ...], ...] | None:
        for rhs in g.rules_for(v):
            if rhs[0] != w[i]:
                continue
            if len(rhs) == 1 and i == len(w) - 1:
                return ((),)
            if len(rhs) == 2 and i < len(w) - 1:
                rest = go(i + 1, rhs[1])
                if rest is not None:
                    return ((rhs[1],),) + rest
        return None

    path = go(0, g.start)
    if path is None:
        return None
    forms = [(g.start,)]
    for i, nxt in enumerate(path):
        forms.append(tuple(w[: i + 1]) + nxt)
    return forms


# --------------------------------------------------------------------------- distinguishing words (generator)
def shortest_distinguishing_words(d: DFA) -> dict[frozenset[str], str | None]:
    """For every pair of states of a total DFA: a shortest word z with δ*(p,z) ∈ E xor δ*(q,z) ∈ E (None if
    the states are equivalent). Computed by a backward breadth-first search over state pairs."""
    if not d.is_total():
        raise AutomatonError("needs a total DFA")
    from itertools import combinations

    pairs = [frozenset(p) for p in combinations(d.states, 2)]
    pre: dict[frozenset[str], list[tuple[frozenset[str], str]]] = {}
    for p in pairs:
        u, v = tuple(p)
        for a in d.alphabet:
            tu, tv = d.step(u, a), d.step(v, a)
            if tu != tv:
                pre.setdefault(frozenset((tu, tv)), []).append((p, a))     # type: ignore[arg-type]
    word: dict[frozenset[str], str | None] = {}
    queue = []
    for p in pairs:
        u, v = tuple(p)
        if (u in d.finals) != (v in d.finals):
            word[p] = ""
            queue.append(p)
    while queue:
        p = queue.pop(0)
        for q, a in pre.get(p, []):
            if q not in word:
                word[q] = a + word[p]                                       # type: ignore[operator]
                queue.append(q)
    return {p: word.get(p) for p in pairs}
