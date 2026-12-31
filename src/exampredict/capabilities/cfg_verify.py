"""Independent checks for context-free grammars and pushdown automata.

Nothing here uses the algorithms of ``cfg``: derivability is decided on spans with a fixed point over arbitrary rules
(instead of the CYK recursion), languages are compared by growing the sets of derivable words, and automata are simulated
with sets of configurations. Equivalence of context-free grammars is undecidable, so language checks are exhaustive only
up to a stated word length."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from exampredict.capabilities.cfg import CFG, PDA, Rule
from exampredict.capabilities.fa import words


def spans(g: CFG, w: str) -> dict[tuple[int, int], set[str]]:
    """(i, j) -> variables that derive w[i:j]; any rules without empty right-hand sides."""
    n, vs = len(w), set(g.variables)
    t: dict[tuple[int, int], set[str]] = {(i, j): set() for i in range(n) for j in range(i + 1, n + 1)}

    def fits(rhs: tuple[str, ...], i: int, j: int) -> bool:
        ends = {i}
        for pos, x in enumerate(rhs):
            rest = len(rhs) - pos - 1
            ends = {e + 1 for e in ends if e < j - rest and w[e] == x} if x not in vs else \
                {f for e in ends for f in range(e + 1, j - rest + 1) if x in t[e, f]}
        return j in ends
    for size in range(1, n + 1):
        for i in range(n - size + 1):
            while True:
                new = {a for a, r in g.rules if a not in t[i, i + size] and fits(r, i, i + size)}
                if not new:
                    break
                t[i, i + size] |= new
    return t


def language(g: CFG, max_len: int, limit: int = 300000) -> dict[str, set[str]]:
    """All words up to ``max_len`` that each variable derives (least fixed point on finite sets)."""
    vs = set(g.variables)
    lang: dict[str, set[str]] = {v: set() for v in g.variables}
    changed = True
    while changed:
        changed = False
        for a, r in g.rules:
            acc = {""}
            for k, x in enumerate(r):
                rest = len(r) - k - 1
                acc = {u + v for u in acc for v in (lang[x] if x in vs else (x,)) if len(u) + len(v) + rest <= max_len}
            if len(acc) > limit:
                raise ValueError("language too large for the bound")
            if not acc <= lang[a]:
                lang[a] |= acc
                changed = True
    return lang


def compare(g: CFG, pred: Callable[[str], bool], max_len: int) -> tuple[bool, str | None, int]:
    """Do grammar and predicate agree on every word up to the bound? (ok, counterexample, number of words)"""
    have, n = language(g, max_len)[g.start], 0
    for w in words(g.terminals, max_len):
        n += 1
        if (w in have) != bool(pred(w)):
            return False, w, n
    return True, None, n


def leftmost_problems(g: CFG, forms: list[tuple[str, ...]], word: str) -> list[str]:
    vs, rules = set(g.variables), set(g.rules)
    if not forms or tuple(forms[0]) != (g.start,):
        return ["the derivation does not begin with the start symbol"]
    if "".join(forms[-1]) != word or any(x in vs for x in forms[-1]):
        return ["the derivation does not end with the word"]
    for a, b in zip(forms, forms[1:]):
        k = next((i for i, x in enumerate(a) if x in vs), None)
        if k is None or tuple(b[:k]) != tuple(a[:k]):
            return [f"step {a} -> {b} does not replace the leftmost variable"]
        tail = len(a) - k - 1
        mid = tuple(b[k:len(b) - tail])
        if tuple(b[len(b) - tail:]) != tuple(a[k + 1:]) or (a[k], mid) not in rules:
            return [f"step {a} -> {b} uses no rule"]
    return []


# --------------------------------------------------------------------------- automata
def _moves(m: PDA) -> dict[tuple[str, str], list[tuple[str, str, tuple[str, ...]]]]:
    out: dict[tuple[str, str], list[tuple[str, str, tuple[str, ...]]]] = {}
    for q, a, x, p, s in m.delta:
        out.setdefault((q, x), []).append((a, p, s))
    return out


def run_problems(m: PDA, run: list[Any], word: str) -> list[str]:
    conf = [(q, rest, tuple(st)) for q, rest, st in run]
    if not conf or conf[0] != (m.start, word, (m.bottom,)):
        return ["wrong initial configuration"]
    if conf[-1][1:] != ("", ()):
        return ["the run does not end with empty input and empty stack"]
    mv = _moves(m)
    for (q, r, s), (q2, r2, s2) in zip(conf, conf[1:]):
        if not s or not any(p == q2 and r == a + r2 and push + s[1:] == s2 for a, p, push in mv.get((q, s[0]), [])):
            return [f"no transition from {(q, r, s)} to {(q2, r2, s2)}"]
    return []


def accepts(m: PDA, w: str, slack: int = 3, limit: int = 100000) -> bool:
    """Simulation with a bound on the stack height (|rest of input| + slack symbols suffice for automata whose
    every stack symbol but ``slack`` consumes input)."""
    mv, todo = _moves(m), [(m.start, 0, (m.bottom,))]
    seen = set(todo)
    while todo:
        q, i, s = todo.pop()
        if not s:
            if i == len(w):
                return True
            continue
        for a, p, push in mv.get((q, s[0]), []):
            if a and w[i:i + 1] != a:
                continue
            c = (p, i + len(a), push + s[1:])
            if len(c[2]) <= len(w) - c[1] + slack and c not in seen:
                seen.add(c)
                todo.append(c)
                if len(seen) > limit:
                    raise ValueError("simulation limit reached")
    return False


def conflicts(m: PDA) -> list[tuple[str, str, str]]:
    """Violations of determinism: two moves for the same (state, symbol, top) or an empty move next to a reading one."""
    out = []
    for (q, x), ms in _moves(m).items():
        for a in ("", *m.alphabet):
            k = sum(b == a for b, _, _ in ms)
            if k > 1 or (a and k and any(b == "" for b, _, _ in ms)):
                out.append((q, a, x))
    return out


def grammar_pda_problems(g: CFG, m: PDA) -> list[str]:
    """Is ``m`` the one-state automaton of ``g``? Then N(m) = L(g) holds by the construction theorem."""
    if len(m.states) != 1 or m.bottom != g.start:
        return ["not the one-state automaton with the start symbol on the stack"]
    z = m.states[0]
    want = {(z, "", a, z, r) for a, r in g.rules} | {(z, t, t, z, ()) for t in g.terminals}
    if set(m.delta) != want or set(m.stack) != set(g.variables) | set(g.terminals):
        return ["the transitions do not match the rules"]
    return []


# --------------------------------------------------------------------------- normal form
def cnf_problems(g: CFG, c: CFG) -> list[str]:
    """Exact check of a conversion: (1) ``c`` is in normal form, (2) every new variable has exactly one rule, and replacing
    the new variables by their only right-hand side returns the rules of ``g`` without unit rules (closure over unit chains
    computed here). Both steps preserve the language."""
    vs, old = set(c.variables), set(g.variables)
    for a, r in c.rules:
        if not ((len(r) == 1 and r[0] in c.terminals) or (len(r) == 2 and set(r) <= vs)):
            return [f"rule {a} -> {r} is not in normal form"]
    if c.start != g.start or not old <= vs:
        return ["start symbol or variables changed"]
    only: dict[str, tuple[str, ...]] = {}
    for v in vs - old:
        rs = [r for a, r in c.rules if a == v]
        if len(rs) != 1:
            return [f"new variable {v} has {len(rs)} rules"]
        only[v] = rs[0]

    def unfold(r: tuple[str, ...], depth: int = 0) -> tuple[str, ...]:
        if depth > 20:
            raise ValueError("cyclic new variables")
        return tuple(y for x in r for y in (unfold(only[x], depth + 1) if x in only else (x,)))
    back = {(a, unfold(r)) for a, r in c.rules if a in old}
    reach = {a: {a} for a in old}
    for _ in old:
        for a, r in g.rules:
            if len(r) == 1 and r[0] in old:
                for b in old:
                    if a in reach[b]:
                        reach[b].add(r[0])
    want: set[Rule] = {(a, r) for a in old for b in reach[a] for x, r in g.rules if x == b and not (len(r) == 1 and r[0] in old)}
    used = {g.start}                                       # rules of unreachable variables may be dropped
    for _ in old:
        used |= {x for a, r in want if a in used for x in r if x in old}
    miss = {r for r in want if r[0] in used} - back
    return [f"rules lost {sorted(miss)[:2]}"] if miss else [f"rules added {sorted(back - want)[:2]}"] if back - want else []
