"""Boolean expressions of the constructing side: nested tuples, evaluation, LaTeX and minimal forms.

``("var", "a")``, ``("const", 0)``, ``("not", x)``, ``("and", x, y, …)``, ``("or", x, y, …)`` and the binary operators
``xor``, ``eqv``, ``imp``. The independent side (:mod:`.reader`, :mod:`.verify`) never imports this module: it reads the
formulas back from the printed LaTeX."""
from __future__ import annotations

import itertools
import random
from typing import Any, Iterable

Expr = tuple
BINARY = {"xor": r"\oplus", "eqv": r"\leftrightarrow", "imp": r"\rightarrow"}
Cube = tuple[int | None, ...]                    # one entry per variable: 0, 1 or None (free)


def var(name: str) -> Expr:
    return ("var", name)


def neg(x: Expr) -> Expr:
    return ("not", x)


def nand(x: Expr, y: Expr) -> Expr:
    return ("not", ("and", x, y))


def nor(x: Expr, y: Expr) -> Expr:
    return ("not", ("or", x, y))


def value(e: Expr, env: dict[str, int]) -> int:
    op = e[0]
    if op == "var":
        return env[e[1]]
    if op == "const":
        return e[1]
    v = [value(x, env) for x in e[1:]]
    return {"not": lambda: 1 - v[0], "and": lambda: int(all(v)), "or": lambda: int(any(v)), "xor": lambda: v[0] ^ v[1],
            "eqv": lambda: int(v[0] == v[1]), "imp": lambda: int(v[0] <= v[1])}[op]()


def variables(e: Expr) -> set[str]:
    return {e[1]} if e[0] == "var" else set() if e[0] == "const" else set().union(*(variables(x) for x in e[1:]))


def literals(e: Expr) -> int:
    return 1 if e[0] == "var" else 0 if e[0] == "const" else sum(literals(x) for x in e[1:])


def rows(n: int) -> list[tuple[int, ...]]:
    return list(itertools.product((0, 1), repeat=n))


def table(e: Expr, names: Iterable[str]) -> tuple[int, ...]:
    ns = list(names)
    return tuple(value(e, dict(zip(ns, r))) for r in rows(len(ns)))


def name_tex(v: str) -> str:
    return f"{v[0]}_{{{v[1:]}}}" if v[1:].isdigit() else v


def tex(e: Expr) -> str:
    """Conjunction by juxtaposition, negation as a bar, every compound operand of another operator in parentheses."""
    op = e[0]
    if op == "var":
        return name_tex(e[1])
    if op == "const":
        return str(e[1])
    if op == "not":
        return rf"\overline{{{tex(e[1])}}}"
    if op == "and":
        return r"\,".join(_wrap(x, ("var", "not", "const")) for x in e[1:])
    if op == "or":
        return r" \vee ".join(_wrap(x, ("var", "not", "const", "and")) for x in e[1:])
    return f" {BINARY[op]} ".join(_wrap(x, ("var", "not", "const")) for x in e[1:])


def _wrap(x: Expr, bare: tuple[str, ...]) -> str:
    return tex(x) if x[0] in bare else f"({tex(x)})"


def freeze(e: Any) -> Expr:
    return tuple(freeze(x) if isinstance(x, (list, tuple)) else x for x in e)


# ------------------------------------------------------------------- minimal forms (Quine-McCluskey, exact cover)
def covers(c: Cube, row: tuple[int, ...]) -> bool:
    return all(a is None or a == b for a, b in zip(c, row))


def primes(n: int, ones: set[tuple[int, ...]], free: set[tuple[int, ...]] = frozenset()) -> list[Cube]:  # type: ignore[assignment]
    level: set[Cube] = set(ones | free)
    out: set[Cube] = set()
    while level:
        used, nxt = set(), set()
        for a, b in itertools.combinations(sorted(level, key=repr), 2):
            d = [i for i in range(n) if a[i] != b[i]]
            if len(d) == 1 and None not in (a[d[0]], b[d[0]]):
                nxt.add(tuple(None if i == d[0] else x for i, x in enumerate(a)))
                used |= {a, b}
        out |= level - used
        level = nxt
    return sorted((c for c in out if any(covers(c, r) for r in ones)), key=_order)


def _order(c: Cube) -> tuple:
    return sum(x is not None for x in c), tuple((x is None, 0 if x is None else -x) for x in c)


def minimal_covers(n: int, ones: set[tuple[int, ...]], free: set[tuple[int, ...]] = frozenset()) -> list[list[Cube]]:  # type: ignore[assignment]
    """All covers with the fewest cubes and, among them, the fewest literals."""
    if not ones:
        return [[]]
    ps = primes(n, ones, free)
    for k in range(1, len(ps) + 1):
        found = [list(c) for c in itertools.combinations(ps, k) if all(any(covers(x, r) for x in c) for r in ones)]
        if found:
            best = min(sum(sum(v is not None for v in x) for x in c) for c in found)
            return [c for c in found if sum(sum(v is not None for v in x) for x in c) == best]
    raise ValueError("no cover")


def dnf(cubes: list[Cube], names: list[str]) -> Expr:
    terms = [_join("and", [var(v) if x else neg(var(v)) for v, x in zip(names, c) if x is not None], 1) for c in cubes]
    return _join("or", terms, 0)


def knf(cubes: list[Cube], names: list[str]) -> Expr:
    """``cubes`` cover the zeros; every cube gives one clause."""
    terms = [_join("or", [neg(var(v)) if x else var(v) for v, x in zip(names, c) if x is not None], 0) for c in cubes]
    return _join("and", terms, 1)


def _join(op: str, xs: list[Expr], empty: int) -> Expr:
    return ("const", empty) if not xs else xs[0] if len(xs) == 1 else (op, *xs)


def split(n: int, tab: Iterable[int | None]) -> tuple[set, set, set]:
    """(ones, zeros, free) of a table in the order of :func:`rows`; ``None`` is a free position."""
    out: tuple[set, set, set] = (set(), set(), set())
    for r, v in zip(rows(n), tab):
        out[2 if v is None else 0 if v else 1].add(r)
    return out


def random_expr(rng: random.Random, names: list[str], depth: int, ops: tuple[str, ...] = ("and", "or", "xor", "eqv", "imp")) -> Expr:
    if depth == 0:
        v = var(rng.choice(names))
        return neg(v) if rng.random() < 0.35 else v
    op = rng.choice(ops)
    a, b = random_expr(rng, names, depth - 1, ops), random_expr(rng, names, rng.choice((0, depth - 1)), ops)
    e = (op, a, b) if rng.random() < 0.5 else (op, b, a)
    return neg(e) if rng.random() < 0.15 else e


def func_key(tab: Iterable[int | None], n: int) -> tuple:
    """Originality key of a function: its table; for four variables the smallest table over all orders of the variables. (With
    three variables there are only 256 functions, so a coarser key would refuse nearly every new task.)"""
    t = [2 if x is None else x for x in tab]
    if n < 4:
        return ("func", n, tuple(t))
    rs = rows(n)
    pos = {r: i for i, r in enumerate(rs)}
    return ("func", n, min(tuple(t[pos[tuple(r[p] for p in perm)]] for r in rs) for perm in itertools.permutations(range(n))))
