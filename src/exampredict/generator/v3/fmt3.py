"""Course notation of generator v3 (config/generator/v3/notation_v1.yaml), as LaTeX built from numbers only.

Polynomials: names p(X), m(X), q(X), r(X); written out with ordinary + and \\cdot; coefficients over Z_p as unique
representatives (no brackets, no minus); tuples descending, inline with commas, schemes without commas. Euclid: table M = q * m + r with alpha | beta columns and two start rows, 'Also:'
line and Probe. Cycles joined by \\circ incl. fixed points, smallest element first. Vectors as
columns with an arrow."""
from __future__ import annotations

from typing import Sequence

CHECK = r"\checkmark"


# ----------------------------------------------------------------------------------------------- numbers
def signed_terms(terms: Sequence[tuple[int, str]]) -> str:
    """'12 \\cdot 360 - 13 \\cdot 332' from [(12, '360'), (-13, '332')] (coefficient 1 written out)."""
    out = ""
    for i, (c, x) in enumerate(terms):
        sign = "-" if c < 0 else "+"
        body = f"{abs(c)} \\cdot {x}"
        out += (("-" if c < 0 else "") + body) if i == 0 else f" {sign} {body}"
    return out


def zset(n: int, start: int = 0) -> str:
    return r"\{" + ", ".join(str(i) for i in range(start, start + n)) + r"\}"


# ----------------------------------------------------------------------------------------------- polynomials
def poly_x(coeffs: Sequence[int], var: str = "X") -> str:
    """Written out with powers of X, descending; coefficients are representatives >= 0."""
    n = len(coeffs) - 1
    terms = []
    for i, c in enumerate(coeffs):
        e = n - i
        if c == 0:
            continue
        if e == 0:
            terms.append(str(c))
        else:
            cs = "" if c == 1 else str(c)
            terms.append(f"{cs}{var}" + (f"^{{{e}}}" if e > 1 else ""))
    return " + ".join(terms) if terms else "0"


def tup(coeffs: Sequence[int], commas: bool = True) -> str:
    sep = ", " if commas else r"\;\;"
    return "(" + sep.join(str(c) for c in coeffs) + ")"


def _row(cells: list[str], last: str = "") -> str:
    return " & ".join(cells) + (f" & {last}" if last is not None else "") + r" \\"


def division_scheme(p: Sequence[int], m: Sequence[int], mod: int, q: Sequence[int], r: Sequence[int],
                    steps: list[dict]) -> str:
    """Written tuple scheme (exercise-solution layout): dividend = divisor . quotient + remainder, then for each
    step the subtracted multiple '-(...)', an underline and the next working tuple. ``steps`` come from
    ``mathx.poly_divmod_steps`` (sub = subtracted tuple, rest = next working tuple, pos = start column)."""
    n = len(p) - 1
    k = len(m) - 1
    cols = n + 1
    lines = [r"\begin{array}{@{}" + "c" * cols + r"@{\;\;}l@{}}"]
    first = [str(c) for c in p]
    first[0] = "(" + first[0]
    first[-1] = first[-1] + ")"
    lines.append(_row(first, "= " + tup(m, False) + r" \cdot " + tup(q, False) + " + " + tup(r, False)))
    for st in steps:
        pos = st["pos"]
        cells = [""] * cols
        for j, v in enumerate(st["sub"]):
            cells[pos + j] = str(v)
        cells[pos] = "-(" + cells[pos]
        cells[pos + k] = cells[pos + k] + ")"
        lines.append(_row(cells, ""))
        lines.append(rf"\cline{{{pos + 1}-{pos + k + 1}}}")
        cells = [""] * cols
        rest = st["rest"]
        start = pos + 1
        for j, v in enumerate(rest):
            cells[start + j] = str(v)
        cells[start] = "(" + cells[start]
        cells[start + len(rest) - 1] = cells[start + len(rest) - 1] + ")"
        lines.append(_row(cells, ""))
    lines.append(r"\end{array}")
    return "\n".join(lines)


def product_scheme(m: Sequence[int], q: Sequence[int], r: Sequence[int], mod: int) -> str:
    """Probe in the tuple scheme: partial products q_j * m (shifted), their sum, + r, result (all mod p)."""
    k = len(m) - 1
    width = len(m) + len(q) - 1
    lines = [r"\begin{array}{@{}c" + "c" * width + r"@{\;\;}l@{}}"]
    lines.append(rf"\multicolumn{{{width + 1}}}{{l}}{{{tup(m, False)} \cdot {tup(q, False)}}} & \\ \hline")
    total = [0] * width
    for j in range(len(q) - 1, -1, -1):
        prod = [(q[j] * c) % mod for c in m]
        cells = [""] * width
        for t, v in enumerate(prod):
            cells[j + t] = str(v)
            total[j + t] = (total[j + t] + v) % mod
        lines.append(_row([""] + cells, CHECK if j == 0 else ""))
    lines.append(r"\hline")
    s = [str(v) for v in total]
    s[0], s[-1] = "(" + s[0], s[-1] + ")"
    lines.append(_row([""] + s, ""))
    cells = [""] * width
    for t, v in enumerate(r):
        cells[width - len(r) + t] = str(v)
    cells[width - len(r)] = "(" + cells[width - len(r)]
    cells[-1] = cells[-1] + ")"
    lines.append(_row(["+"] + cells, ""))
    lines.append(r"\hline")
    res = [(total[i] + (r[i - (width - len(r))] if i >= width - len(r) else 0)) % mod for i in range(width)]
    s = [str(v) for v in res]
    s[0], s[-1] = "(" + s[0], s[-1] + ")"
    lines.append(_row([""] + s, ""))
    lines.append(r"\end{array}")
    del k
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- Euclid
def euclid_table(rows: list[dict], a: int, b: int) -> str:
    """Rows from ``mathx.euclid_rows``: M, q, m, r, alpha, beta (alpha/beta None in the last row)."""
    out = [r"\begin{array}{rcrcrcr|rr}",
           r"M & = & q & \cdot & m & + & r & \alpha & \beta \\ \hline",
           rf"& & & & & & {a} & 1 & 0 \\",
           rf"& & & & & & {b} & 0 & 1 \\ \hline"]
    for rw in rows:
        ab = (f"{rw['alpha']} & {rw['beta']}" if rw["alpha"] is not None else "&")
        out.append(f"{rw['M']} & = & {rw['q']} & \\cdot & {rw['m']} & + & {rw['r']} & {ab} \\\\")
    out.append(r"\end{array}")
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------- maps
def cycles_tex(cycles: Sequence[Sequence[int]]) -> str:
    return r" \circ ".join("(" + r"\;".join(str(x) for x in c) + ")" for c in cycles)


def assignments_tex(images: Sequence[int], start: int = 1) -> str:
    return r",\quad ".join(f"{start + i} \\mapsto {y}" for i, y in enumerate(images))


def value_table(name: str, xs: Sequence[int], ys: Sequence[int]) -> str:
    cols = "c|" + "c" * len(xs)
    return (rf"\begin{{array}}{{{cols}}} x & " + " & ".join(map(str, xs)) + r" \\ \hline "
            + f"{name}(x) & " + " & ".join(map(str, ys)) + r" \end{array}")


def two_line(images: Sequence[int], start: int = 1) -> str:
    top = " & ".join(str(start + i) for i in range(len(images)))
    bot = " & ".join(str(y) for y in images)
    return rf"\begin{{pmatrix}} {top} \\ {bot} \end{{pmatrix}}"


# ----------------------------------------------------------------------------------------------- vectors
def vec(v: Sequence[int]) -> str:
    return r"\begin{pmatrix} " + r" \\ ".join(str(x) for x in v) + r" \end{pmatrix}"


def roman(i: int) -> str:
    return ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii"][i]
