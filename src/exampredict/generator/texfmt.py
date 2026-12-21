"""LaTeX formatting helpers for generated mathematics (inputs are integers / internal data only)."""
from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction

from exampredict.generator.model import tx


def zn(n: int) -> str:
    return tx(r"\mathbb{Z}_{«n»}", n=n)


def ov(a: int) -> str:
    return tx(r"\overline{«a»}", a=a)


def set_tex(items: Iterable, sort: bool = True) -> str:
    xs = sorted(items) if sort else list(items)
    # long sets may break after a comma (inline maths does not break there by itself)
    sep = r", \allowbreak " if len(xs) > 3 else ", "
    return r"\emptyset" if not xs else r"\{" + sep.join(str(x) for x in xs) + r"\}"


def vec(v: Iterable[int]) -> str:
    return "(" + ", ".join(str(x) for x in v) + ")"


def frac(q: Fraction | int) -> str:
    q = Fraction(q)
    if q.denominator == 1:
        return str(q.numerator)
    sign = "-" if q < 0 else ""
    return tx(r"«s»\tfrac{«a»}{«b»}", s=sign, a=abs(q.numerator), b=q.denominator)


def signed(q: Fraction | int, first: bool = False) -> str:
    """'+ 3' / '- 3' (or '3' / '-3' if first)."""
    q = Fraction(q)
    if first:
        return frac(q)
    return ("- " if q < 0 else "+ ") + frac(abs(q))


def term(a: Fraction | int, var: str, first: bool = False) -> str:
    """Coefficient times variable: 'x', '-x', '2x', '+ 3y', '- y' (a != 0)."""
    a = Fraction(a)
    mag = "" if abs(a) == 1 else frac(abs(a)) + " "
    if first:
        return ("-" if a < 0 else "") + mag + var
    return ("- " if a < 0 else "+ ") + mag + var


def lin_factor(r: int) -> str:
    """Linear factor (X - r) for a root r (r >= 0)."""
    return "X" if r == 0 else f"X - {r}"


def product(*factors: str) -> str:
    """Product of factors; a bare 'X' needs no parentheses: X(X - 4)(X^{2} + 2)."""
    return "".join(f if f == "X" else f"({f})" for f in factors)


def lin(var: str, c: int) -> str:
    """'x - 3', 'x + 2', 'x'."""
    return var if c == 0 else f"{var} {'-' if c > 0 else '+'} {abs(c)}"


def poly(coeffs: list[int], var: str = "X") -> str:
    """Ascending coefficients (already reduced) -> 'X^{3} + 2X^{2} + 1'."""
    terms = []
    for k in range(len(coeffs) - 1, -1, -1):
        c = coeffs[k]
        if c == 0:
            continue
        mon = "" if k == 0 else var if k == 1 else f"{var}^{{{k}}}"
        cs = str(c) if (c != 1 or k == 0) else ""
        terms.append(f"{cs}{mon}")
    return " + ".join(terms) if terms else "0"


def tuple_tex(coeffs: list[int]) -> str:
    return "(" + ", ".join(str(c) for c in coeffs) + ")"


def two_line(arr: list[int]) -> str:
    n = len(arr)
    top = " & ".join(str(i) for i in range(1, n + 1))
    bottom = " & ".join(str(x) for x in arr)
    return r"\begin{pmatrix} " + top + r" \\ " + bottom + r" \end{pmatrix}"


def cycles_tex(cycles: list[list[int]]) -> str:
    if not cycles:
        return r"\mathrm{id}"
    return "".join("(" + r"\,".join(str(x) for x in c) + ")" for c in cycles)


def fn_table(dom: list, values: list, name: str = "f") -> str:
    head = r"$x$ & " + " & ".join(f"${x}$" for x in dom)
    row = f"${name}(x)$ & " + " & ".join(f"${y}$" for y in values)
    return (r"\begin{center}\begin{tabular}{c|" + "c" * len(dom) + "}" + head + r" \\ \hline " + row
            + r" \end{tabular}\end{center}")


def op_table(elems: list[str], table: dict[tuple[str, str], str], op: str = r"\ast") -> str:
    head = f"${op}$ & " + " & ".join(f"${e}$" for e in elems)
    rows = [f"${a}$ & " + " & ".join(f"${table[(a, b)]}$" for b in elems) for a in elems]
    return (r"\begin{center}\begin{tabular}{c|" + "c" * len(elems) + "}" + head + r" \\ \hline "
            + r" \\ ".join(rows) + r" \end{tabular}\end{center}")
