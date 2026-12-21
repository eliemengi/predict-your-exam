"""Independent checkers for finite-automaton, regular-expression and grammar claims.

Deliberately different algorithms from ``fa_build``/``regex``: bitmask determinisation, Thompson ε-NFAs,
Brzozowski double reversal, the marking-table (table-filling) algorithm, product-automaton equivalence with
shortest counterexamples, and derivation search over sentential forms. Only the low-level data types are
shared. Every function returns plain data so validation records can be stored.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Iterable

from exampredict.capabilities.fa import DFA, NFA, words


# --------------------------------------------------------------------------- generic acceptor interface
@dataclass
class Acceptor:
    """Deterministic view: integer states, ``step`` may return -1 (dead)."""
    alphabet: tuple[str, ...]
    start: int
    step: Callable[[int, str], int]
    accepting: Callable[[int], bool]


def dfa_acceptor(d: DFA) -> Acceptor:
    idx = {q: i for i, q in enumerate(d.states)}
    tab = {(idx[q], a): idx[t] for (q, a), t in d.transitions().items()}
    fin = {idx[f] for f in d.finals}
    return Acceptor(d.alphabet, idx[d.start], lambda s, a: -1 if s < 0 else tab.get((s, a), -1),
                    lambda s: s in fin)


def _bitmask_determinize(n_states: int, alphabet: tuple[str, ...], succ: dict[tuple[int, str], int],
                         start_mask: int, final_mask: int) -> Acceptor:
    """Lazy subset construction with integer bitmasks (independent of fa_build.subset_construction)."""
    def step(s: int, a: str) -> int:
        if s <= 0:
            return -1
        out, m, i = 0, s, 0
        while m:
            if m & 1:
                out |= succ.get((i, a), 0)
            m >>= 1
            i += 1
        return out if out else -1
    return Acceptor(alphabet, start_mask if start_mask else -1, step, lambda s: s > 0 and bool(s & final_mask))


def nfa_acceptor(n: NFA) -> Acceptor:
    idx = {q: i for i, q in enumerate(n.states)}
    succ: dict[tuple[int, str], int] = {}
    for q, a, t in n.delta:
        succ[(idx[q], a)] = succ.get((idx[q], a), 0) | (1 << idx[t])
    sm = sum(1 << idx[q] for q in n.starts)
    fm = sum(1 << idx[q] for q in n.finals)
    return _bitmask_determinize(len(n.states), n.alphabet, succ, sm, fm)


# --------------------------------------------------------------------------- Thompson construction
@dataclass
class EpsNFA:
    n: int
    edges: list[tuple[int, str | None, int]]
    start: int
    final: int


def thompson(r: tuple) -> EpsNFA:
    edges: list[tuple[int, str | None, int]] = []
    counter = [0]

    def new() -> int:
        counter[0] += 1
        return counter[0] - 1

    def build(e: tuple) -> tuple[int, int]:
        k = e[0]
        s, f = new(), new()
        if k == "empty":
            pass
        elif k == "eps":
            edges.append((s, None, f))
        elif k == "sym":
            edges.append((s, e[1], f))
        elif k == "cat":
            prev = s
            for x in e[1]:
                a, b = build(x)
                edges.append((prev, None, a))
                prev = b
            edges.append((prev, None, f))
        elif k == "alt":
            for x in e[1]:
                a, b = build(x)
                edges.append((s, None, a))
                edges.append((b, None, f))
        elif k in ("star", "plus"):
            a, b = build(e[1])
            edges.append((s, None, a))
            edges.append((b, None, f))
            edges.append((b, None, a))
            if k == "star":
                edges.append((s, None, f))
        else:
            raise ValueError(f"unknown node {k}")
        return s, f

    s, f = build(r)
    return EpsNFA(counter[0], edges, s, f)


def regex_acceptor(r: tuple, alphabet: tuple[str, ...]) -> Acceptor:
    t = thompson(r)
    eps: dict[int, list[int]] = {}
    sym: dict[tuple[int, str], list[int]] = {}
    for a, lab, b in t.edges:
        if lab is None:
            eps.setdefault(a, []).append(b)
        else:
            sym.setdefault((a, lab), []).append(b)

    def closure(mask: int) -> int:
        stack = [i for i in range(t.n) if mask >> i & 1]
        while stack:
            i = stack.pop()
            for j in eps.get(i, []):
                if not mask >> j & 1:
                    mask |= 1 << j
                    stack.append(j)
        return mask

    def step(s: int, a: str) -> int:
        if s <= 0:
            return -1
        out = 0
        for i in range(t.n):
            if s >> i & 1:
                for j in sym.get((i, a), []):
                    out |= 1 << j
        out = closure(out) if out else 0
        return out if out else -1

    start = closure(1 << t.start)
    return Acceptor(alphabet, start, step, lambda s: s > 0 and bool(s >> t.final & 1))


def regex_accepts(r: tuple, w: str, alphabet: tuple[str, ...]) -> bool:
    return accepts(regex_acceptor(r, alphabet), w)


# --------------------------------------------------------------------------- equivalence
def equivalent(x: Acceptor, y: Acceptor, limit: int = 200000) -> tuple[bool, str | None]:
    """Exact language equivalence by BFS over the product automaton (dead state = -1).
    Returns (True, None) or (False, shortest counterexample)."""
    if tuple(x.alphabet) != tuple(y.alphabet):
        raise ValueError("alphabets differ")
    start = (x.start, y.start)
    seen = {start: ""}
    q = deque([start])
    while q:
        s, t = q.popleft()
        if (s != -1 and x.accepting(s)) != (t != -1 and y.accepting(t)):
            return False, seen[(s, t)]
        for a in x.alphabet:
            n = (x.step(s, a) if s != -1 else -1, y.step(t, a) if t != -1 else -1)
            if n not in seen:
                if len(seen) > limit:
                    raise RuntimeError("product automaton too large")
                seen[n] = seen[(s, t)] + a
                q.append(n)
    return True, None


def accepts(acc: Acceptor, w: str) -> bool:
    s = acc.start
    for a in w:
        if s == -1:
            return False
        s = acc.step(s, a)
    return s != -1 and acc.accepting(s)


def bounded_agree(f: Callable[[str], bool], g: Callable[[str], bool], alphabet: tuple[str, ...],
                  max_len: int) -> tuple[bool, str | None, int]:
    n = 0
    for w in words(alphabet, max_len):
        n += 1
        if f(w) != g(w):
            return False, w, n
    return True, None, n


# --------------------------------------------------------------------------- explicit DFA from acceptor
def explore(acc: Acceptor, limit: int = 5000) -> tuple[list[int], dict[tuple[int, str], int], set[int]]:
    """Reachable part (dead state -1 included if reached) in BFS order."""
    order = [acc.start]
    seen = {acc.start}
    delta: dict[tuple[int, str], int] = {}
    q = deque([acc.start])
    while q:
        s = q.popleft()
        for a in acc.alphabet:
            t = acc.step(s, a) if s != -1 else -1
            delta[(s, a)] = t
            if t not in seen:
                if len(seen) > limit:
                    raise RuntimeError("automaton too large")
                seen.add(t)
                order.append(t)
                q.append(t)
    fin = {s for s in order if s != -1 and acc.accepting(s)}
    return order, delta, fin


# --------------------------------------------------------------------------- table filling (marking algorithm)
@dataclass
class TableResult:
    marked: dict[frozenset[str], tuple[int, str]]   # pair -> (round, reason: "final" or symbol)
    classes: list[tuple[str, ...]]


def table_filling(d: DFA) -> TableResult:
    """Marking algorithm on a total DFA without unreachable states: round 0 marks final/non-final pairs; each
    later round marks {z,z'} if some a leads to an already marked pair (pairs checked in table order)."""
    if not d.is_total():
        raise ValueError("table filling needs a total DFA")
    pairs = [frozenset(p) for p in combinations(d.states, 2)]
    marked: dict[frozenset[str], tuple[int, str]] = {}
    for p in pairs:
        u, v = tuple(p)
        if (u in d.finals) != (v in d.finals):
            marked[p] = (0, "final")
    rnd = 0
    while True:
        rnd += 1
        snapshot = dict(marked)
        changed = False
        for p in pairs:
            if p in marked:
                continue
            u, v = sorted(p, key=d.states.index)
            for a in d.alphabet:
                tu, tv = d.step(u, a), d.step(v, a)
                if tu != tv and frozenset((tu, tv)) in snapshot:
                    marked[p] = (rnd, a)
                    changed = True
                    break
        if not changed:
            break
    # classes = connected components of unmarked pairs (equivalence)
    parent = {q: q for q in d.states}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for p in pairs:
        if p not in marked:
            u, v = tuple(p)
            parent[find(u)] = find(v)
    groups: dict[str, list[str]] = {}
    for q in d.states:
        groups.setdefault(find(q), []).append(q)
    classes = sorted((tuple(g) for g in groups.values()), key=lambda g: d.states.index(g[0]))
    return TableResult(marked, classes)


# --------------------------------------------------------------------------- minimal DFA, canonical form
def brzozowski_minimal(n: NFA) -> tuple[int, Acceptor]:
    """Number of states of the minimal *total* DFA via reverse-determinise-reverse-determinise."""
    idx = {q: i for i, q in enumerate(n.states)}
    rev: dict[tuple[int, str], int] = {}
    for q, a, t in n.delta:
        rev[(idx[t], a)] = rev.get((idx[t], a), 0) | (1 << idx[q])
    r1 = _bitmask_determinize(len(n.states), n.alphabet, rev, sum(1 << idx[q] for q in n.finals),
                              sum(1 << idx[q] for q in n.starts))
    order, delta, fin = explore(r1)
    # reverse the determinised reverse automaton and determinise again
    k = {s: i for i, s in enumerate(order)}
    rev2: dict[tuple[int, str], int] = {}
    for (s, a), t in delta.items():
        rev2[(k[t], a)] = rev2.get((k[t], a), 0) | (1 << k[s])
    start2 = sum(1 << k[s] for s in fin)
    final2 = 1 << k[r1.start]
    r2 = _bitmask_determinize(len(order), n.alphabet, rev2, start2, final2)
    order2, _, _ = explore(r2)
    return len(order2), r2


def dfa_as_nfa(d: DFA) -> NFA:
    return NFA.make(d.states, d.alphabet, {(q, a): {t} for (q, a), t in d.transitions().items()}, [d.start],
                    d.finals)


def canonical_fingerprint(acc: Acceptor) -> tuple:
    """Canonical form of the minimal total DFA of the accepted language (BFS numbering, shortlex symbols).
    Equal fingerprints <=> equal languages (over the same alphabet)."""
    order, delta, fin = explore(acc)
    states = order
    # Moore-style refinement here is fine: the input is an arbitrary acceptor, the output only a fingerprint
    block = {s: int(s in fin) for s in states}
    while True:
        sig = {s: (block[s], tuple(block[delta[(s, a)]] for a in acc.alphabet)) for s in states}
        ids: dict[tuple, int] = {}
        new = {s: ids.setdefault(sig[s], len(ids)) for s in states}
        if len(set(new.values())) == len(set(block.values())):
            block = new
            break
        block = new
    # canonical BFS numbering of blocks
    num = {block[acc.start]: 0}
    q = deque([acc.start])
    rep = {block[acc.start]: acc.start}
    while q:
        s = q.popleft()
        for a in acc.alphabet:
            t = delta[(s, a)]
            if block[t] not in num:
                num[block[t]] = len(num)
                rep[block[t]] = t
                q.append(t)
    trans = tuple(tuple(num[block[delta[(rep[b], a)]]] for a in acc.alphabet)
                  for b, _ in sorted(num.items(), key=lambda kv: kv[1]))
    finals = tuple(sorted(num[b] for b in num if rep[b] in fin))
    return (tuple(acc.alphabet), trans, finals)


def isomorphic(x: DFA, y: DFA) -> bool:
    """Total DFAs without unreachable states: structural isomorphism by simultaneous BFS."""
    if not (x.is_total() and y.is_total()) or len(x.states) != len(y.states) or x.alphabet != y.alphabet:
        return False
    m = {x.start: y.start}
    q = deque([x.start])
    while q:
        s = q.popleft()
        if (s in x.finals) != (m[s] in y.finals):
            return False
        for a in x.alphabet:
            t, u = x.step(s, a), y.step(m[s], a)
            if t in m:
                if m[t] != u:
                    return False
            else:
                if u in m.values():
                    return False
                m[t] = u                  # type: ignore[index]
                q.append(t)              # type: ignore[arg-type]
    return len(m) == len(x.states)


# --------------------------------------------------------------------------- subset construction check
def check_subset_construction(n: NFA, d: DFA, subsets: dict[str, Iterable[str]]) -> list[str]:
    """Verify a claimed Rabin-Scott result: start = S, every transition is the union of the NFA successors,
    finals = subsets meeting E, every state reachable, every reachable non-empty subset present. Returns a
    list of problems (empty = ok)."""
    probs: list[str] = []
    sub = {k: frozenset(v) for k, v in subsets.items()}
    if set(sub) != set(d.states):
        probs.append("subset labels do not match DFA states")
        return probs
    if sub[d.start] != frozenset(n.starts):
        probs.append("start state is not the start-state set S")
    inv = {v: k for k, v in sub.items()}
    if len(inv) != len(sub):
        probs.append("two DFA states carry the same subset")
    for q in d.states:
        if (q in d.finals) != bool(sub[q] & n.finals):
            probs.append(f"final status wrong for {q}")
        for a in n.alphabet:
            expect: set[str] = set()
            for z in sub[q]:
                for (zz, aa, t) in n.delta:          # direct scan (no shared successor map)
                    if zz == z and aa == a:
                        expect.add(t)
            got = d.step(q, a)
            if not expect:
                if got is not None and sub.get(got) != frozenset():
                    probs.append(f"δ'({q},{a}) should be empty")
                continue
            if got is None or sub[got] != frozenset(expect):
                probs.append(f"δ'({q},{a}) wrong")
    seen, todo = {d.start}, [d.start]
    while todo:
        q = todo.pop()
        for a in d.alphabet:
            t = d.step(q, a)
            if t is not None and t not in seen:
                seen.add(t)
                todo.append(t)
    if seen != set(d.states):
        probs.append("unreachable DFA states present")
    return probs


# --------------------------------------------------------------------------- grammars
def check_derivation(productions: Iterable[tuple[tuple[str, ...], tuple[str, ...]]],
                     forms: list[tuple[str, ...]]) -> list[str]:
    """Each step α => β must satisfy α = γℓδ, β = γrδ for a production (ℓ, r) (general definition)."""
    prods = list(productions)
    probs = []
    for i in range(len(forms) - 1):
        a, b = forms[i], forms[i + 1]
        ok = False
        for l, r in prods:
            for k in range(len(a) - len(l) + 1):
                if a[k:k + len(l)] == l and a[:k] + r + a[k + len(l):] == b:
                    ok = True
                    break
            if ok:
                break
        if not ok:
            probs.append(f"step {i + 1} is not a single production application")
    return probs


def grammar_words_bounded(productions: Iterable[tuple[tuple[str, ...], tuple[str, ...]]], start: str,
                          terminals: tuple[str, ...], max_len: int, max_forms: int = 200000) -> set[str]:
    """All terminal words of length <= max_len derivable from ``start`` (non-contracting grammars only:
    sentential forms longer than max_len are pruned, which is sound when |l| <= |r| for all rules)."""
    prods = list(productions)
    if any(len(l) > len(r) for l, r in prods):
        raise ValueError("bounded enumeration needs a non-contracting grammar")
    tset = set(terminals)
    seen = {(start,)}
    q = deque([(start,)])
    out: set[str] = set()
    while q:
        f = q.popleft()
        if all(s in tset for s in f):
            out.add("".join(f))
            continue
        for l, r in prods:
            for k in range(len(f) - len(l) + 1):
                if f[k:k + len(l)] == l:
                    g = f[:k] + r + f[k + len(l):]
                    if len(g) <= max_len and g not in seen:
                        if len(seen) > max_forms:
                            raise RuntimeError("too many sentential forms")
                        seen.add(g)
                        q.append(g)
    return out


def chomsky_type_check(productions: Iterable[tuple[tuple[str, ...], tuple[str, ...]]], variables: set[str],
                       terminals: set[str]) -> int:
    """Highest Chomsky type (0..3) with the conventions: type 1 needs |ℓ| <= |r| for all rules; type 2 adds
    ℓ ∈ V; type 3 adds r ∈ Σ ∪ ΣV."""
    prods = list(productions)
    t = 0
    if all(len(l) <= len(r) for l, r in prods):
        t = 1
        if all(len(l) == 1 and l[0] in variables for l, _ in prods):
            t = 2
            if all((len(r) == 1 and r[0] in terminals) or (len(r) == 2 and r[0] in terminals and r[1] in variables)
                   for _, r in prods):
                t = 3
    return t
