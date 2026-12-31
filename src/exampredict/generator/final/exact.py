"""Exact linear algebra for task construction and worked solutions (integers and fractions only)."""
from __future__ import annotations

import random
from collections.abc import Sequence
from fractions import Fraction

from exampredict.generator.texfmt import frac
from exampredict.generator.v2.fmt import poly

Matrix = list[list[Fraction]]
ROMAN = ("I", "II", "III", "IV", "V")


def mat(rows: Sequence[Sequence]) -> Matrix:
    return [[Fraction(x) for x in r] for r in rows]


def mul(a: Sequence[Sequence], b: Sequence[Sequence]) -> Matrix:
    return [[sum((Fraction(a[i][k]) * Fraction(b[k][j]) for k in range(len(b))), Fraction(0))
             for j in range(len(b[0]))] for i in range(len(a))]


def apply(a: Sequence[Sequence], v: Sequence) -> list[Fraction]:
    return [sum((Fraction(x) * Fraction(y) for x, y in zip(r, v)), Fraction(0)) for r in a]


def ints(m: Sequence[Sequence]) -> list[list[int]]:
    return [[int(x) for x in r] for r in m]


def identity(n: int) -> Matrix:
    return [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]


def unit_lower(rng: random.Random, n: int, vals: Sequence[int] = (-2, -1, 1, 2, 3)) -> list[list[int]]:
    return [[1 if i == j else rng.choice(vals) if j < i else 0 for j in range(n)] for i in range(n)]


def unit_upper(rng: random.Random, n: int, vals: Sequence[int] = (-2, -1, 1, 2)) -> list[list[int]]:
    return [[1 if i == j else rng.choice(vals) if j > i else 0 for j in range(n)] for i in range(n)]


def unimodular(rng: random.Random, n: int) -> tuple[list[list[int]], list[list[int]]]:
    """Integer matrix with determinant 1 and its integer inverse."""
    s = ints(mul(unit_lower(rng, n, (-1, 0, 1)), unit_upper(rng, n, (-1, 0, 1, 2))))
    return s, ints(inverse(s)[0])


def _op(target: int, source: int, f: Fraction) -> str:
    c = abs(f)
    fac = "" if c == 1 else rf"{frac(c)} \cdot "
    return rf"\mathrm{{{ROMAN[target]}}} {'-' if f > 0 else '+'} {fac}\mathrm{{{ROMAN[source]}}}"


def gauss_jordan(m: Sequence[Sequence], ncols: int, upward: bool = True) -> tuple[list[tuple[Matrix, list[str]]], list[int]]:
    """Stages of the elimination: (matrix, operations applied to it, one entry per row). ``ncols`` = coefficient
    columns; pivots are scaled to 1 (only if ``upward``). Returns the stages and the pivot columns."""
    a = mat(m)
    n = len(a)
    stages: list[tuple[Matrix, list[str]]] = []
    piv: list[int] = []

    def push(ops: list[str]) -> None:
        stages.append(([r[:] for r in a], ops))

    r = 0
    for c in range(ncols):
        if r == n:
            break
        p = next((i for i in range(r, n) if a[i][c] != 0), None)
        if p is None:
            continue
        if p != r:
            ops = [""] * n
            ops[r], ops[p] = rf"\leftrightarrow \mathrm{{{ROMAN[p]}}}", rf"\leftrightarrow \mathrm{{{ROMAN[r]}}}"
            push(ops)
            a[r], a[p] = a[p], a[r]
        if upward and a[r][c] != 1:
            f = 1 / a[r][c]
            ops = [""] * n
            ops[r] = rf"\cdot {'(' + frac(f) + ')' if f < 0 else frac(f)}"
            push(ops)
            a[r] = [x * f for x in a[r]]
        ops = [""] * n
        for i in range(r + 1, n):
            if a[i][c] != 0:
                ops[i] = _op(i, r, a[i][c] / a[r][c])
        if any(ops):
            push(ops)
            for i in range(r + 1, n):
                f = a[i][c] / a[r][c]
                a[i] = [x - f * y for x, y in zip(a[i], a[r])]
        piv.append(c)
        r += 1
    if upward:
        for k in range(len(piv) - 1, 0, -1):
            ops = [""] * n
            for i in range(k):
                if a[i][piv[k]] != 0:
                    ops[i] = _op(i, k, a[i][piv[k]])
            if any(ops):
                push(ops)
                for i in range(k):
                    f = a[i][piv[k]]
                    a[i] = [x - f * y for x, y in zip(a[i], a[k])]
    push([""] * n)
    return stages, piv


def inverse(m: Sequence[Sequence]) -> tuple[Matrix, list[tuple[Matrix, list[str]]]]:
    n = len(m)
    aug = [list(map(Fraction, r)) + e for r, e in zip(m, identity(n))]
    stages, piv = gauss_jordan(aug, n)
    if piv != list(range(n)):
        raise ValueError("singular matrix")
    return [r[n:] for r in stages[-1][0]], stages


def det(m: Sequence[Sequence]) -> Fraction:
    a = mat(m)
    n, d = len(a), Fraction(1)
    for c in range(n):
        p = next((i for i in range(c, n) if a[i][c] != 0), None)
        if p is None:
            return Fraction(0)
        if p != c:
            a[c], a[p], d = a[p], a[c], -d
        d *= a[c][c]
        for i in range(c + 1, n):
            f = a[i][c] / a[c][c]
            a[i] = [x - f * y for x, y in zip(a[i], a[c])]
    return d


def poly_mul(p: Sequence, q: Sequence) -> list[Fraction]:
    """Descending coefficients."""
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            out[i + j] += Fraction(x) * Fraction(y)
    return out


# --------------------------------------------------------------------------- LaTeX
def pm(rows: Sequence[Sequence]) -> str:
    """Matrix with right-aligned columns; entries are numbers or ready LaTeX."""
    body = r" \\ ".join(" & ".join(x if isinstance(x, str) else frac(x) for x in r) for r in rows)
    return r"\left(\begin{array}{" + "r" * len(rows[0]) + "}" + body + r"\end{array}\right)"


def aug(rows: Sequence[Sequence], ncols: int, ops: Sequence[str] | None = None) -> str:
    body = r" \\ ".join(" & ".join(x if isinstance(x, str) else frac(x) for x in r) for r in rows)
    out = (r"\left(\begin{array}{" + "r" * ncols + ("|" if len(rows[0]) > ncols else "") + "r" * (len(rows[0]) - ncols) + "}" + body
           + r"\end{array}\right)")
    if ops and any(ops):
        out += r"\;\begin{array}{l}" + r" \\ ".join(f"{{}}{o}" for o in ops) + r"\end{array}"
    return out


def chain(stages: Sequence[tuple[Matrix, list[str]]], ncols: int) -> list[str]:
    """Elimination as display lines, two stages per line, joined by the equivalence sign of the course."""
    cells = [aug(m, ncols, ops) for m, ops in stages]
    per = 2 if len(stages[0][0][0]) <= 5 else 1
    lines = []
    for i in range(0, len(cells), per):
        lines.append(r"\[" + (r"\Leftrightarrow\; " if i else "") + r" \;\Leftrightarrow\; ".join(cells[i:i + per]) + r"\]")
    return lines


def pa(desc: Sequence, var: str = "a") -> str:
    return poly(desc, var)


def lin_comb(coeffs: Sequence, names: Sequence[str]) -> str:
    """'2x_1 - x_3'; '0' if every coefficient vanishes."""
    out = ""
    for c, n in zip(coeffs, names):
        c = Fraction(c)
        if c == 0:
            continue
        mag = "" if abs(c) == 1 else frac(abs(c))
        sign = "-" if c < 0 else "+"
        out += f" {sign} {mag}{n}" if out else f"{'-' if c < 0 else ''}{mag}{n}"
    return out or "0"


def affine(const: Fraction | int, coeffs: Sequence, names: Sequence[str]) -> str:
    """'3 - 2t', '-t', '3' ... (a constant plus a linear combination)."""
    rest = lin_comb(coeffs, names)
    if rest == "0":
        return frac(const)
    if const == 0:
        return rest
    return f"{frac(const)} - {rest[1:]}" if rest.startswith("-") else f"{frac(const)} + {rest}"


def xs(n: int) -> list[str]:
    return [f"x_{{{i + 1}}}" for i in range(n)]


def par(x: Fraction | int) -> str:
    return f"({frac(x)})" if Fraction(x) < 0 else frac(x)
