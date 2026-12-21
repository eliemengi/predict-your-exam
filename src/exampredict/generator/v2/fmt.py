"""Course notation for v2 templates (style profile ``math1_hka_midterm@1``).

Conventions (sources in the style profile): residue classes ``[a]`` with ``\\oplus``/``\\ominus``/``\\odot``;
polynomial tuples with DESCENDING coefficients; canonical cycles INCLUDING fixed points; column vectors
with arrows; the extended Euclidean algorithm as the course table ``M = q * m + r | alpha beta``; written
long division in tuple notation with a 'Probe'. Inputs are integers / fractions computed by the
generators (never document text), so no escaping is needed."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction

from exampredict.generator.texfmt import frac


def rc(a: int) -> str:
    return f"[{a}]"


def Z(m: int) -> str:
    return rf"\mathbb{{Z}}_{{{m}}}"


def ring(m: int) -> str:
    return rf"({Z(m)}, \oplus, \odot)"


def ggt(a: int, b: int) -> str:
    return rf"\operatorname{{ggT}}({a}, {b})"


def num(x: int | Fraction) -> str:
    """A number as a factor: negative values in parentheses."""
    s = frac(x)
    return f"({s})" if Fraction(x) < 0 else s


def set_of(items: Iterable, sort: bool = True) -> str:
    xs = sorted(items) if sort else list(items)
    if not xs:
        return r"\emptyset"
    sep = r", \allowbreak " if len(xs) > 3 else ", "
    return r"\{" + sep.join(str(x) for x in xs) + r"\}"


def rc_set(items: Iterable[int]) -> str:
    return set_of([rc(x) for x in sorted(items)], sort=False)


# --------------------------------------------------------------------------- polynomials
def strip_desc(c: Sequence) -> list:
    out = list(c)
    while len(out) > 1 and out[0] == 0:
        out.pop(0)
    return out


def tup(desc: Sequence, sep: str = ", ") -> str:
    """Tuple notation with descending coefficients: 3X^4 + 5X + 2 = (3, 0, 0, 5, 2)."""
    return "(" + sep.join(frac(c) for c in desc) + ")"


def poly(desc: Sequence, var: str = "X") -> str:
    """Descending coefficients -> '3X^{4} - X^{2} + 5' (signs handled, integers or fractions)."""
    n = len(desc) - 1
    terms: list[str] = []
    for i, c in enumerate(desc):
        c = Fraction(c)
        k = n - i
        if c == 0:
            continue
        mon = "" if k == 0 else var if k == 1 else f"{var}^{{{k}}}"
        mag = abs(c)
        cs = "" if (mag == 1 and k > 0) else frac(mag)
        sign = "-" if c < 0 else "+"
        body = f"{cs}{mon}" if not (cs and "frac" in cs and mon) else f"{cs}\\,{mon}"
        if not terms:
            terms.append(("-" if c < 0 else "") + body)
        else:
            terms.append(f"{sign} {body}")
    return " ".join(terms) if terms else "0"


def long_division(f: Sequence, g: Sequence, p: int | None) -> tuple[list, list, list[dict]]:
    """Written long division in tuple notation (descending coefficients), as in the course solutions.

    Returns quotient, remainder (descending, length len(g)-1, leading zeros kept for the scheme) and the
    steps (window before the step, factor, subtracted tuple, window after). Over Z_p (p prime) or Q."""
    f, g = [Fraction(x) for x in f], [Fraction(x) for x in g]
    red = (lambda x: Fraction(int(x) % p)) if p else (lambda x: x)
    lead_inv = Fraction(pow(int(g[0]), -1, p)) if p else 1 / g[0]
    k, L = len(g), len(f)
    cur = [red(x) for x in f[:k]]
    q, steps = [], []
    for i in range(L - k + 1):
        c = red(cur[0] * lead_inv)
        sub = [red(c * x) for x in g]
        diff = [red(a - b) for a, b in zip(cur, sub)]
        nxt = diff[1:] + ([red(f[i + k])] if i + k < L else [])
        steps.append({"col": i, "window": cur, "factor": c, "sub": sub, "after": nxt})
        q.append(c)
        cur = nxt
    return q, cur, steps


def _cell(x: Fraction) -> str:
    return frac(x)


def division_scheme(f: Sequence, g: Sequence, p: int | None) -> str:
    """LaTeX array of the written division f = g * q + r in tuple notation (course scheme): the dividend tuple,
    then for every step the subtracted multiple '-( ... )' with a rule and the new window (plain numbers)."""
    q, r, steps = long_division(f, g, p)
    L, k = len(f), len(g)
    cols = L + 1
    rows: list[tuple[list[str], str]] = []

    def row(start: int, vals: Sequence, opener: str = "", closer: str = "") -> list[str]:
        cells = [""] * cols
        for j, v in enumerate(vals):
            s = _cell(Fraction(v))
            if j == 0:
                s = opener + s
            if j == len(vals) - 1:
                s = s + closer
            cells[start + j] = s
        return cells

    first = row(0, [Fraction(x) % p if p else Fraction(x) for x in f], "(", ")")
    first[L] = (r"\;=\; " + tup(strip_desc(g), r"\;\; ") + r" \cdot " + tup(strip_desc(q), r"\;\; ") + " + "
                + tup(strip_desc(r) if r else [0], r"\;\; "))
    rows.append((first, ""))
    for st in steps:
        i = st["col"]
        rows.append((row(i, st["sub"], "-(", ")"), rf"\cline{{{i + 1}-{i + k}}}"))
        rows.append((row(i + 1, st["after"]) if st["after"] else [""] * cols, ""))
    body = [" & ".join(cells) + r" \\" + (" " + rule if rule else "") for cells, rule in rows]
    return r"\begin{array}{" + "r" * L + "l}" + " ".join(body) + r"\end{array}"


def product_scheme(g: Sequence, q: Sequence, r: Sequence, p: int | None) -> str:
    """Written check g * q + r = f in tuple notation (course 'Probe'): written multiplication with one shifted
    row per quotient coefficient (leading coefficient first), then the remainder is added."""
    g, q, r = [Fraction(x) for x in strip_desc(g)], [Fraction(x) for x in strip_desc(q)], [Fraction(x) for x in r]
    red = (lambda x: Fraction(int(x) % p)) if p else (lambda x: x)
    n = len(g) + len(q) - 1
    prod = [Fraction(0)] * n
    partial = []
    for j in range(len(q)):
        vals = [red(q[j] * x) for x in g]
        partial.append((j, vals))
        for t, v in enumerate(vals):
            prod[j + t] += v
    prod = [red(x) for x in prod]
    total = prod[:]
    for t, v in enumerate(reversed(r)):
        total[n - 1 - t] = red(total[n - 1 - t] + v)
    out = [r"\multicolumn{" + str(n) + "}{l}{" + tup(g, r"\;\; ") + r" \cdot " + tup(q, r"\;\; ") + r"} \\"]
    for start, vals in partial:
        cells = [""] * n
        for t, v in enumerate(vals):
            cells[start + t] = _cell(v)
        out.append(" & ".join(cells) + r" \\")
    out.append(r"\hline")
    cells = [_cell(v) for v in prod]
    cells[0], cells[-1] = "(" + cells[0], cells[-1] + ")"
    out.append(" & ".join(cells) + r" \\")
    rr = strip_desc(r) if any(r) else [Fraction(0)]
    cells = [""] * n
    for t, v in enumerate(rr):
        cells[n - len(rr) + t] = _cell(v)
    cells[n - len(rr)] = r"+\;(" + cells[n - len(rr)]
    cells[-1] = cells[-1] + ")"
    out.append(" & ".join(cells) + r" \\ \hline")
    cells = [_cell(v) for v in total]
    cells[0], cells[-1] = "(" + cells[0], cells[-1] + r")\;\checkmark"
    out.append(" & ".join(cells))
    return r"\begin{array}{" + "r" * n + "}" + " ".join(out) + r"\end{array}"


def product_total(g: Sequence, q: Sequence, r: Sequence, p: int | None) -> list[Fraction]:
    """Coefficients of g * q + r (descending), as shown in the last row of ``product_scheme``."""
    g, q, r = [Fraction(x) for x in strip_desc(g)], [Fraction(x) for x in strip_desc(q)], [Fraction(x) for x in r]
    red = (lambda x: Fraction(int(x) % p)) if p else (lambda x: x)
    n = len(g) + len(q) - 1
    tot = [Fraction(0)] * n
    for j in range(len(q)):
        for t, x in enumerate(g):
            tot[j + t] += q[j] * x
    for t, v in enumerate(reversed(r)):
        tot[n - 1 - t] += v
    return [red(x) for x in tot]


# --------------------------------------------------------------------------- Euclid (course table)
def euclid_table_rows(a: int, b: int) -> list[tuple[int, int, int, int, int, int]]:
    """Rows (M, q, m, r, alpha, beta) with r = alpha*a + beta*b (the course's extended Euclid table)."""
    rows = []
    (r0, a0, b0), (r1, a1, b1) = (a, 1, 0), (b, 0, 1)
    while r1:
        q, r = divmod(r0, r1)
        a2, b2 = a0 - q * a1, b0 - q * b1
        rows.append((r0, q, r1, r, a2, b2))
        (r0, a0, b0), (r1, a1, b1) = (r1, a1, b1), (r, a2, b2)
    return rows


def euclid_table(a: int, b: int) -> str:
    rows = euclid_table_rows(a, b)
    out = [r"M & = & q & \cdot & m & + & r & \alpha & \beta \\ \hline",
           rf"& & & & & & {a} & 1 & 0 \\", rf"& & & & & & {b} & 0 & 1 \\ \hline"]
    for M, q, m, r, al, be in rows:
        coeff = rf"{al} & {be}" if r else "&"
        out.append(rf"{M} & = & {q} & \cdot & {m} & + & {r} & {coeff} \\")
    return r"\begin{array}{rcrcrcr|rr}" + " ".join(out) + r"\end{array}"


# --------------------------------------------------------------------------- permutations / functions / vectors
def canonical_cycles(arr: Sequence[int], start: int = 1) -> list[list[int]]:
    """Canonical cycles INCLUDING fixed points (script Def. 4.13); each cycle starts with its smallest
    element, cycles ordered by that element. arr[i] is the image of i + start."""
    n = len(arr)
    seen, out = set(), []
    for x0 in range(start, start + n):
        if x0 in seen:
            continue
        cyc, x = [], x0
        while x not in seen:
            seen.add(x)
            cyc.append(x)
            x = arr[x - start]
        out.append(cyc)
    return out


def cycles_tex(cycles: Sequence[Sequence[int]]) -> str:
    return "".join("(" + r"\;".join(str(x) for x in c) + ")" for c in cycles)


# row separator that cannot swallow a following '[a]' cell as the optional argument of \\
ROW = r" \\[0pt] "


def two_line(dom: Sequence, img: Sequence) -> str:
    return (r"\begin{pmatrix} " + " & ".join(str(x) for x in dom) + ROW + " & ".join(str(x) for x in img)
            + r" \end{pmatrix}")


def value_table(dom: Sequence, img: Sequence, name: str = "f") -> str:
    head = r"x & " + " & ".join(str(x) for x in dom)
    row = f"{name}(x) & " + " & ".join(str(y) for y in img)
    return r"\begin{array}{c|" + "c" * len(dom) + "}" + head + r" \\ \hline " + row + r"\end{array}"


def value_rows(dom: Sequence, rows: Sequence[tuple[str, Sequence]], head: str = "x") -> str:
    """One value table with several function rows (x | f(x) | g(x) ...)."""
    out = head + " & " + " & ".join(str(x) for x in dom) + r" \\ \hline "
    out += ROW.join(name + " & " + " & ".join(str(y) for y in vals) for name, vals in rows)
    return r"\begin{array}{c|" + "c" * len(dom) + "}" + out + r"\end{array}"


def lin_mod(a: int, b: int, c: int, n: int, var: str = "x") -> str:
    """'(a * (x - b) + c) mod n' without zero/one clutter."""
    inner = var if b == 0 else f"({var} - {b})"
    s = inner if a == 1 else rf"{a} \cdot {inner}"
    if c:
        s += f" + {c}"
    return rf"({s}) \bmod {n}"


def arrows(dom: Sequence, img: Sequence) -> str:
    return r",\ ".join(rf"{x} \mapsto {y}" for x, y in zip(dom, img))


def cycle_chain(cyc: Sequence[int]) -> str:
    return r" \mapsto ".join(str(x) for x in list(cyc) + [cyc[0]])


def vec(v: Sequence) -> str:
    return r"\begin{pmatrix} " + r" \\ ".join(frac(x) for x in v) + r" \end{pmatrix}"


def op_table(elems: Sequence, table: dict, op: str) -> str:
    head = op + " & " + " & ".join(str(e) for e in elems)
    rows = [str(a) + " & " + " & ".join(str(table[(a, b)]) for b in elems) for a in elems]
    return r"\begin{array}{c|" + "c" * len(elems) + "}" + head + r" \\ \hline " + ROW.join(rows) + r"\end{array}"
