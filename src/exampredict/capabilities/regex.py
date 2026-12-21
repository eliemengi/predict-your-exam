"""Regular expressions as structured data: parser (internal ASCII-free syntax), notation-aware rendering,
size, and the *generator-side* conversion to a DFA via Brzozowski derivatives.

Internal syntax (never LaTeX): alphabet characters, ``ε`` (empty word), ``∅`` (empty language), ``|`` (union),
juxtaposition (concatenation), postfix ``*`` (Kleene star) and ``+`` (positive closure), parentheses.
The independent checker (Thompson construction) lives in ``fa_verify``.

AST nodes are tuples: ("empty",), ("eps",), ("sym", c), ("cat", (r1, ..)), ("alt", (r1, ..)), ("star", r),
("plus", r). Display trees keep the written order; ``norm_*`` constructors normalise (ACI) for derivatives.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from exampredict.capabilities.fa import DFA

EMPTY: tuple = ("empty",)
EPS: tuple = ("eps",)
Regex = tuple


class RegexError(ValueError):
    pass


def sym(c: str) -> Regex:
    return ("sym", c)


def cat(*rs: Regex) -> Regex:
    rs = tuple(rs)
    return rs[0] if len(rs) == 1 else ("cat", rs)


def alt(*rs: Regex) -> Regex:
    rs = tuple(rs)
    return rs[0] if len(rs) == 1 else ("alt", rs)


def star(r: Regex) -> Regex:
    return ("star", r)


def plus(r: Regex) -> Regex:
    return ("plus", r)


def word(w: str) -> Regex:
    return EPS if w == "" else cat(*(sym(c) for c in w))


# --------------------------------------------------------------------------- parser
def parse(text: str, alphabet: tuple[str, ...]) -> Regex:
    s = text.replace(" ", "")
    pos = 0

    def peek() -> str | None:
        return s[pos] if pos < len(s) else None

    def eat(ch: str) -> None:
        nonlocal pos
        if peek() != ch:
            raise RegexError(f"expected {ch!r} at {pos} in {text!r}")
        pos += 1

    def p_alt() -> Regex:
        items = [p_cat()]
        while peek() == "|":
            eat("|")
            items.append(p_cat())
        return alt(*items)

    def p_cat() -> Regex:
        items = []
        while peek() is not None and peek() not in "|)":
            items.append(p_post())
        if not items:
            raise RegexError(f"empty operand at {pos} in {text!r}")
        return cat(*items)

    def p_post() -> Regex:
        r = p_atom()
        while peek() in ("*", "+"):
            r = star(r) if peek() == "*" else plus(r)
            eat(peek())  # type: ignore[arg-type]
        return r

    def p_atom() -> Regex:
        nonlocal pos
        ch = peek()
        if ch == "(":
            eat("(")
            r = p_alt()
            eat(")")
            return r
        if ch == "ε":
            pos += 1
            return EPS
        if ch == "∅":
            pos += 1
            return EMPTY
        if ch is not None and ch in alphabet:
            pos += 1
            return sym(ch)
        raise RegexError(f"unexpected {ch!r} at {pos} in {text!r}")

    r = p_alt()
    if pos != len(s):
        raise RegexError(f"trailing input at {pos} in {text!r}")
    return r


# --------------------------------------------------------------------------- printing
_PREC = {"alt": 0, "cat": 1, "star": 2, "plus": 2, "sym": 3, "eps": 3, "empty": 3}


@dataclass(frozen=True)
class RegexNotation:
    """How a course writes regular expressions (LaTeX math mode)."""
    union: str = r"\mid"
    star: str = r"^{\star}"
    plus: str = r"^{+}"
    eps: str = r"\varepsilon"
    empty: str = r"\emptyset"


def to_text(r: Regex) -> str:
    """Internal syntax (round-trips through ``parse``)."""
    k = r[0]
    if k == "empty":
        return "∅"
    if k == "eps":
        return "ε"
    if k == "sym":
        return r[1]
    if k == "cat":
        return "".join(_wrap_text(x, 1) for x in r[1])
    if k == "alt":
        return "|".join(_wrap_text(x, 0) for x in r[1])
    inner = _wrap_text(r[1], 3) if not (r[1][0] in ("sym", "eps", "empty")) else to_text(r[1])
    return inner + ("*" if k == "star" else "+")


def _wrap_text(r: Regex, ctx: int) -> str:
    t = to_text(r)
    return f"({t})" if _PREC[r[0]] < ctx or (ctx == 3 and r[0] in ("star", "plus")) else t


def to_latex(r: Regex, nt: RegexNotation = RegexNotation()) -> str:
    k = r[0]
    if k == "empty":
        return nt.empty
    if k == "eps":
        return nt.eps
    if k == "sym":
        return r[1]
    if k == "cat":
        out = ""
        for x in r[1]:
            t = _wrap_tex(x, 1, nt)
            # a control word followed by a letter would merge (\varepsilon a -> \varepsilona)
            if out and out[-1].isalpha() and "\\" in out and out.rsplit("\\", 1)[-1].isalpha() and t[:1].isalpha():
                out += " "
            out += t
        return out
    if k == "alt":
        return f" {nt.union} ".join(_wrap_tex(x, 0, nt) for x in r[1])
    base = to_latex(r[1], nt) if r[1][0] in ("sym", "eps", "empty") else f"({to_latex(r[1], nt)})"
    return "{" + base + "}" + (nt.star if k == "star" else nt.plus)


def _wrap_tex(r: Regex, ctx: int, nt: RegexNotation) -> str:
    t = to_latex(r, nt)
    return f"({t})" if _PREC[r[0]] < ctx else t


def size(r: Regex) -> int:
    """Number of AST nodes after flattening (symbols, ε, ∅ and operators); parentheses are not counted."""
    k = r[0]
    if k in ("empty", "eps", "sym"):
        return 1
    if k in ("cat", "alt"):
        return sum(size(x) for x in r[1]) + len(r[1]) - 1
    return 1 + size(r[1])


def symbols_used(r: Regex) -> set[str]:
    k = r[0]
    if k == "sym":
        return {r[1]}
    if k in ("cat", "alt"):
        return set().union(*(symbols_used(x) for x in r[1]))
    if k in ("star", "plus"):
        return symbols_used(r[1])
    return set()


# --------------------------------------------------------------------------- normalised constructors
def norm_alt(rs: list[Regex]) -> Regex:
    flat: set[Regex] = set()
    for r in rs:
        if r[0] == "alt":
            flat |= set(r[1])
        elif r != EMPTY:
            flat.add(r)
    if not flat:
        return EMPTY
    items = tuple(sorted(flat, key=repr))
    return items[0] if len(items) == 1 else ("alt", items)


def norm_cat(rs: list[Regex]) -> Regex:
    flat: list[Regex] = []
    for r in rs:
        if r == EMPTY:
            return EMPTY
        if r == EPS:
            continue
        flat += list(r[1]) if r[0] == "cat" else [r]
    if not flat:
        return EPS
    return flat[0] if len(flat) == 1 else ("cat", tuple(flat))


def norm_star(r: Regex) -> Regex:
    if r in (EMPTY, EPS):
        return EPS
    if r[0] == "star":
        return r
    if r[0] == "plus":
        return norm_star(r[1])
    return ("star", r)


def normalize(r: Regex) -> Regex:
    k = r[0]
    if k in ("empty", "eps", "sym"):
        return r
    if k == "cat":
        return norm_cat([normalize(x) for x in r[1]])
    if k == "alt":
        return norm_alt([normalize(x) for x in r[1]])
    if k == "star":
        return norm_star(normalize(r[1]))
    inner = normalize(r[1])
    return norm_cat([inner, norm_star(inner)])          # r+ = r r*


def nullable(r: Regex) -> bool:
    k = r[0]
    if k in ("eps", "star"):
        return True
    if k in ("empty", "sym"):
        return False
    if k == "cat":
        return all(nullable(x) for x in r[1])
    if k == "alt":
        return any(nullable(x) for x in r[1])
    return nullable(r[1])                                   # plus


def derivative(r: Regex, a: str) -> Regex:
    """Brzozowski derivative of a *normalised* expression; the result is normalised."""
    k = r[0]
    if k in ("empty", "eps"):
        return EMPTY
    if k == "sym":
        return EPS if r[1] == a else EMPTY
    if k == "alt":
        return norm_alt([derivative(x, a) for x in r[1]])
    if k == "star":
        return norm_cat([derivative(r[1], a), r])
    if k == "plus":
        return norm_cat([derivative(r[1], a), norm_star(r[1])])
    head, tail = r[1][0], norm_cat(list(r[1][1:]))
    first = norm_cat([derivative(head, a), tail])
    return norm_alt([first, derivative(tail, a)]) if nullable(head) else first


def to_dfa_derivatives(r: Regex, alphabet: tuple[str, ...], max_states: int = 400) -> DFA:
    """Generator-side regex -> total DFA (states = derivatives, BFS order; names q0, q1, ...)."""
    start = normalize(r)
    index: dict[Regex, int] = {start: 0}
    queue = [start]
    delta: dict[tuple[str, str], str] = {}
    while queue:
        cur = queue.pop(0)
        for a in alphabet:
            d = derivative(cur, a)
            if d not in index:
                if len(index) >= max_states:
                    raise RegexError("derivative automaton too large")
                index[d] = len(index)
                queue.append(d)
            delta[(f"q{index[cur]}", a)] = f"q{index[d]}"
    states = [f"q{i}" for i in range(len(index))]
    finals = [f"q{i}" for e, i in index.items() if nullable(e)]
    return DFA.make(states, alphabet, delta, "q0", finals)


def as_dict(r: Regex) -> Any:
    return to_text(r)
