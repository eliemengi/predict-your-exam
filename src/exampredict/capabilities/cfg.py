"""Context-free grammars and pushdown automata: data types and the generator-side algorithms.

Variables are single upper-case letters, optionally with an index (``X_a``); terminals are single characters. The top of
the stack is written on the left. The independent checkers live in ``cfg_verify`` and use other algorithms."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

Rule = tuple[str, tuple[str, ...]]


class GrammarError(ValueError):
    pass


@dataclass(frozen=True)
class CFG:
    variables: tuple[str, ...]
    terminals: tuple[str, ...]
    start: str
    rules: tuple[Rule, ...]

    def __post_init__(self) -> None:
        vs, ts = set(self.variables), set(self.terminals)
        if vs & ts or self.start not in vs or len(vs) != len(self.variables) or len(ts) != len(self.terminals):
            raise GrammarError("variables and terminals must be distinct; the start symbol must be a variable")
        for a, rhs in self.rules:
            if a not in vs or not rhs or any(x not in vs | ts for x in rhs):
                raise GrammarError(f"invalid rule {a} -> {rhs}")
        if len(set(self.rules)) != len(self.rules):
            raise GrammarError("duplicate rule")

    def of(self, a: str) -> list[tuple[str, ...]]:
        return [r for v, r in self.rules if v == a]

    def is_cnf(self) -> bool:
        vs = set(self.variables)
        return all((len(r) == 1 and r[0] not in vs) or (len(r) == 2 and set(r) <= vs) for _, r in self.rules)

    def to_dict(self) -> dict[str, Any]:
        return {"variables": list(self.variables), "terminals": list(self.terminals), "start": self.start,
                "rules": [[a, list(r)] for a, r in self.rules]}


def make(rules: Iterable[tuple[str, str | tuple[str, ...]]], terminals: Iterable[str], start: str = "S",
         variables: Iterable[str] | None = None) -> CFG:
    """Rules as ``("S", "aSb")``: one character per symbol."""
    rs = tuple((a, tuple(r)) for a, r in rules)
    vs = tuple(variables) if variables else tuple(dict.fromkeys([start, *(a for a, _ in rs)]))
    return CFG(vs, tuple(terminals), start, rs)


def from_dict(d: dict[str, Any]) -> CFG:
    return CFG(tuple(d["variables"]), tuple(d["terminals"]), d["start"], tuple((a, tuple(r)) for a, r in d["rules"]))


# --------------------------------------------------------------------------- text
def sym_tex(s: str) -> str:
    base, _, idx = s.partition("_")
    return f"{base}_{{{idx}}}" if idx else base


def form_tex(form: Iterable[str]) -> str:
    return "".join(sym_tex(s) for s in form) or r"\varepsilon"


def rules_tex(g: CFG) -> str:
    out = []
    for a in g.variables:
        if g.of(a):
            out.append(sym_tex(a) + r" \to " + r" \mid ".join(form_tex(r) for r in g.of(a)))
    return r",\quad ".join(out)


def grammar_tex(g: CFG) -> str:
    vs, rows = ", ".join(sym_tex(v) for v in g.variables), rules_tex(g).split(r",\quad ")
    body = r",\quad ".join(rows) if len(rows) <= 2 else r"\begin{aligned} " + r",\\ ".join(r.replace(r" \to ", r" &\to ", 1) for r in rows) + r" \end{aligned}"
    return (rf"$G = (\{{{vs}\}},\allowbreak \{{{', '.join(g.terminals)}\}}, \allowbreak P, {sym_tex(g.start)})$ mit den Regeln "
            rf"\[ {body} \]")


# --------------------------------------------------------------------------- CYK and derivations
def cyk(g: CFG, w: str) -> dict[tuple[int, int], frozenset[str]]:
    """T[i, d]: variables that derive x_i … x_{i+d} (i from 1), as in the usual triangular table."""
    if not g.is_cnf():
        raise GrammarError("the grammar is not in Chomsky normal form")
    n, t = len(w), {}
    for i in range(1, n + 1):
        t[i, 0] = frozenset(a for a, r in g.rules if r == (w[i - 1],))
    for d in range(1, n):
        for i in range(1, n - d + 1):
            t[i, d] = frozenset(a for a, r in g.rules if len(r) == 2 and any(
                r[0] in t[i, k] and r[1] in t[i + k + 1, d - k - 1] for k in range(d)))
    return t


def cyk_table_tex(t: dict[tuple[int, int], frozenset[str]], w: str, order: tuple[str, ...]) -> str:
    n = len(w)

    def cell(i: int, d: int) -> str:
        if i + d > n:
            return ""
        s = [sym_tex(v) for v in order if v in t[i, d]]
        return "$" + (", ".join(s) if s else r"\emptyset") + "$"
    rows = [f"$d={d}$ & " + " & ".join(cell(i, d) for i in range(1, n + 1)) + r" \\" for d in range(n)]
    head = r"$i\rightarrow$ & " + " & ".join(str(i) for i in range(1, n + 1)) + r" \\ $x_i$ & " + \
        " & ".join(f"${c}$" for c in w) + r" \\ \hline "
    return r"{\small\begin{tabular}{c|" + "c" * n + "}" + head + "\n".join(rows) + r"\end{tabular}}"


def leftmost(g: CFG, w: str, limit: int = 200000) -> list[tuple[str, ...]] | None:
    """A shortest leftmost derivation of ``w`` (breadth-first; needs a grammar without empty rules)."""
    vs = set(g.variables)
    todo: list[tuple[tuple[str, ...], tuple[Any, ...] | None]] = [((g.start,), None)]
    seen, i = {(g.start,)}, 0
    while i < len(todo) and i < limit:
        form, _ = todo[i]
        k = next((j for j, s in enumerate(form) if s in vs), None)
        if k is None:
            if "".join(form) == w:
                out, p = [], todo[i]
                while p is not None:
                    out.append(p[0])
                    p = p[1]
                return out[::-1]
        else:
            for r in g.of(form[k]):
                f = form[:k] + r + form[k + 1:]
                pre = "".join(f[:next((j for j, s in enumerate(f) if s in vs), len(f))])
                if len(f) <= len(w) and w.startswith(pre) and f not in seen:
                    seen.add(f)
                    todo.append((f, todo[i]))
        i += 1
    return None


# --------------------------------------------------------------------------- pushdown automata (empty stack)
@dataclass(frozen=True)
class PDA:
    states: tuple[str, ...]
    alphabet: tuple[str, ...]
    stack: tuple[str, ...]
    delta: tuple[tuple[str, str, str, str, tuple[str, ...]], ...]    # state, symbol or "", top, new state, pushed (top first)
    start: str
    bottom: str

    def to_dict(self) -> dict[str, Any]:
        return {"states": list(self.states), "alphabet": list(self.alphabet), "stack": list(self.stack),
                "delta": [[*t[:4], list(t[4])] for t in self.delta], "start": self.start, "bottom": self.bottom}


def pda_from_dict(d: dict[str, Any]) -> PDA:
    return PDA(tuple(d["states"]), tuple(d["alphabet"]), tuple(d["stack"]),
               tuple((q, a, x, p, tuple(s)) for q, a, x, p, s in d["delta"]), d["start"], d["bottom"])


def one_state_pda(g: CFG) -> PDA:
    delta = [("z", "", a, "z", r) for a in g.variables for r in g.of(a)] + [("z", a, a, "z", ()) for a in g.terminals]
    return PDA(("z",), g.terminals, (*g.terminals, *g.variables), tuple(delta), "z", g.start)


def _state(q: str) -> str:
    return f"{q[0]}_{{{q[1:]}}}" if len(q) > 1 else q


def transition_tex(t: tuple[str, str, str, str, tuple[str, ...]]) -> str:
    q, a, x, p, s = t
    x = r"\#" if x == "#" else sym_tex(x)
    pushed = "".join(r"\#" if y == "#" else sym_tex(y) for y in s) or r"\varepsilon"
    return rf"{_state(q)}\,{a or chr(92) + 'varepsilon'}\,{x} \to {_state(p)}\,{pushed}"


def delta_tex(m: PDA) -> str:
    rows = [transition_tex(t) for t in m.delta]
    lines = [r",\quad ".join(rows[i:i + 3]) for i in range(0, len(rows), 3)]
    return r"\begin{gather*} " + r",\\ ".join(lines) + r" \end{gather*}"


def accepting_run(m: PDA, w: str, limit: int = 200000) -> list[tuple[str, str, tuple[str, ...]]] | None:
    """Shortest sequence of configurations (state, rest of the input, stack) that empties stack and input."""
    start = (m.start, w, (m.bottom,))
    todo: list[tuple[Any, Any]] = [(start, None)]
    seen, i = {start}, 0
    while i < len(todo) and i < limit:
        (q, rest, st), _ = todo[i]
        if not rest and not st:
            out, p = [], todo[i]
            while p is not None:
                out.append(p[0])
                p = p[1]
            return out[::-1]
        if st:
            for a, b, x, p, s in m.delta:
                if a == q and x == st[0] and (not b or rest[:1] == b):
                    c = (p, rest[1:] if b else rest, s + st[1:])
                    if len(c[2]) <= 2 * len(w) + 3 and c not in seen:
                        seen.add(c)
                        todo.append((c, todo[i]))
        i += 1
    return None


def run_tex(run: list[tuple[str, str, tuple[str, ...]]]) -> str:
    def conf(c: tuple[str, str, tuple[str, ...]]) -> str:
        st = "".join(r"\#" if y == "#" else sym_tex(y) for y in c[2]) or r"\varepsilon"
        return rf"({_state(c[0])}, {c[1] or chr(92) + 'varepsilon'}, {st})"
    parts = [conf(c) for c in run]
    lines = [r" \vdash ".join(parts[i:i + 3]) for i in range(0, len(parts), 3)]
    return r"\begin{align*} & " + r"\\ & \vdash ".join(lines) + r" \end{align*}"


# --------------------------------------------------------------------------- normal form
def to_cnf(g: CFG) -> dict[str, Any]:
    """Unit rules, terminals in long rules, long rules; every intermediate grammar is kept for the solution text."""
    vs = set(g.variables)
    order = list(g.variables)
    rules = {a: [tuple(r) for r in g.of(a)] for a in order}

    def unit(r: tuple[str, ...]) -> bool:
        return len(r) == 1 and r[0] in vs
    for _ in range(len(order)):
        for a in order:
            new: list[tuple[str, ...]] = []
            for r in rules[a]:
                new += [x for x in rules[r[0]] if x != (a,)] if unit(r) else [r]
            rules[a] = list(dict.fromkeys(new))
    if any(unit(r) for rs in rules.values() for r in rs):
        raise GrammarError("cyclic unit rules")
    step1 = CFG(g.variables, g.terminals, g.start, tuple((a, r) for a in order for r in rules[a]))
    used = sorted({x for a, r in step1.rules if len(r) > 1 for x in r if x not in vs})
    tv = {t: f"X_{t}" for t in used}
    r2 = [(a, r if len(r) == 1 else tuple(tv.get(x, x) for x in r)) for a, r in step1.rules] + [(tv[t], (t,)) for t in used]
    step2 = CFG((*g.variables, *tv.values()), g.terminals, g.start, tuple(r2))
    free = [c for c in "CDEFHKLMNPQRTUVWY" if c not in vs]
    names: dict[tuple[str, ...], str] = {}
    r3: list[Rule] = []

    def split(a: str, r: tuple[str, ...]) -> None:
        if len(r) <= 2:
            r3.append((a, r))
            return
        tail, new = r[1:], r[1:] not in names
        if new:
            if len(names) >= len(free):
                raise GrammarError("too many new variables")
            names[tail] = free[len(names)]
        r3.append((a, (r[0], names[tail])))
        if new:
            split(names[tail], tail)
    for a, r in step2.rules:
        split(a, r)
    out = CFG((*step2.variables, *names.values()), g.terminals, g.start, tuple(dict.fromkeys(r3)))
    return {"no_units": step1, "terminals": step2, "cnf": out}
