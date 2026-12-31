"""Simplification of Boolean terms in single steps, each with the law and the replaced subterm (constructing side)."""
from __future__ import annotations

from typing import Any

from exampredict.capabilities.digital.expr import Expr, literals, tex

DUAL = {"and": "or", "or": "and"}


def flat(e: Expr) -> Expr:
    """Associativity is used silently: nested conjunctions and disjunctions are written without parentheses."""
    if e[0] in ("var", "const"):
        return e
    xs: list[Expr] = []
    for x in map(flat, e[1:]):
        xs += x[1:] if e[0] in DUAL and x[0] == e[0] else [x]
    return (e[0], *xs)


def _local(e: Expr) -> list[tuple[int, str, Expr, Expr, Expr]]:
    """(rank, law, printed left side, printed right side, replacement of the whole node ``e``)."""
    op, out = e[0], []
    if op == "not":
        x = e[1]
        if x[0] == "const":
            out.append((0, "Negation der Konstanten", e, ("const", 1 - x[1])))
        elif x[0] == "not":
            out.append((1, "Doppelte Negation", e, x[1]))
        elif x[0] in DUAL:
            out.append((7, "De Morgan", e, (DUAL[x[0]], *(("not", y) for y in x[1:]))))
        return [(*t, t[3]) for t in out]
    if op == "imp":
        return [(8, "Definition der Implikation", e, r := ("or", ("not", e[1]), e[2]), r)]
    if op in ("xor", "eqv"):
        a, b = e[1:]
        n = ("not", b), b
        r = ("or", ("and", a, n[0]), ("and", ("not", a), n[1])) if op == "xor" else ("or", ("and", a, b), ("and", ("not", a), ("not", b)))
        return [(8, "Definition der Antivalenz" if op == "xor" else "Definition der Äquivalenz", e, r, r)]
    if op not in DUAL:
        return []
    xs, du = list(e[1:]), DUAL[op]
    unit = ("const", int(op == "and"))
    zero = ("const", int(op == "or"))

    def add(rank: int, law: str, i: int, j: int, left: Expr, right: Expr) -> None:
        rest = [right if k == min(i, j) else x for k, x in enumerate(xs) if k != max(i, j)]
        out.append((rank, law, left, right, rest[0] if len(rest) == 1 else (op, *rest)))
    for i, x in enumerate(xs):
        for j, y in enumerate(xs):
            if i == j:
                continue
            if y == zero:
                add(0, "Nullelement" if op == "and" else "Einselement", i, j, (op, x, y), zero)
            if y == unit:
                add(0, "Neutrales Element", i, j, (op, x, y), x)
            if i < j and x == y:
                add(1, "Idempotenz", i, j, (op, x, y), x)
            if y == ("not", x):
                add(2, "Komplementgesetz", i, j, (op, x, y), zero)
            if y[0] == du:
                ys = list(y[1:])
                parts = list(x[1:]) if x[0] == du else [x]
                if all(p in ys for p in parts) and len(ys) > len(parts):
                    rest = [p for p in ys if p not in parts]
                    add(3, "Absorption", i, j, (op, x, (du, x, rest[0] if len(rest) == 1 else (du, *rest))), x)
                inv = x[1] if x[0] == "not" else ("not", x)
                if inv in ys:
                    rest = [p for p in ys if p != inv]
                    r = rest[0] if len(rest) == 1 else (du, *rest)
                    if rest:
                        add(4, "Erweiterte Absorption", i, j, (op, x, (du, inv, r)), (op, x, r))
                if x[0] == du and i < j:
                    a, b = [p for p in parts if p not in ys], [p for p in ys if p not in parts]
                    com = [p for p in parts if p in ys]
                    if len(a) == len(b) == 1 and com and (a[0] == ("not", b[0]) or b[0] == ("not", a[0])):
                        c = com[0] if len(com) == 1 else (du, *com)
                        p, q = (a[0], b[0]) if b[0] == ("not", a[0]) else (b[0], a[0])
                        add(5, "Distributivgesetz", i, j, (op, (du, c, p), (du, c, q)), (du, c, (op, p, q)))
    return out


def moves(e: Expr) -> list[tuple[int, str, Expr, Expr, Expr]]:
    """Every applicable step at any position: (rank, law, left, right, whole term afterwards)."""
    out = [(r, law, a, b, flat(n)) for r, law, a, b, n in _local(e)]
    if e[0] not in ("var", "const"):
        for i, x in enumerate(e[1:], 1):
            out += [(r, law, a, b, flat((*e[:i], n, *e[i + 1:]))) for r, law, a, b, n in moves(x)]
    return out


def simplify(e: Expr, goal: int, limit: int = 9) -> list[dict[str, Any]] | None:
    """Steps to a term with at most ``goal`` literals, or ``None``. Fixed strategy: cheapest law first, then the shortest term."""
    e, steps = flat(e), []
    seen = {e}
    while literals(e) > goal or any(m[0] < 6 for m in moves(e)):
        ms = [m for m in moves(e) if m[4] not in seen]
        if not ms or len(steps) == limit:
            return None
        r, law, a, b, e = min(ms, key=lambda m: (m[0], literals(m[4]), tex(m[4])))
        seen.add(e)
        steps.append({"law": law, "left": tex(a), "right": tex(b), "term": tex(e)})
    return steps
