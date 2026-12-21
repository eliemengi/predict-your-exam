"""Landau notation on sums of standard growth terms (asymptotics.landau).

A term is c * n^d * (log n)^l * b^n with c > 0, rational d >= 0, integer l >= 0 and integer b >= 1 (b = 1:
no exponential factor). Generator side: dominant term by the lexicographic growth key (b, d, l). Checker
side: SymPy limits of quotients (no use of the growth key)."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Term:
    coef: Fraction
    d: Fraction = Fraction(0)
    l: int = 0
    b: int = 1
    log_base: int = 2

    def key(self) -> tuple:
        return (self.b, self.d, self.l)

    def to_dict(self) -> dict:
        return {"coef": str(self.coef), "d": str(self.d), "l": self.l, "b": self.b, "log_base": self.log_base}


def dominant(terms: list[Term]) -> Term:
    return max(terms, key=lambda t: t.key())


def class_key(terms: list[Term]) -> tuple:
    return dominant(terms).key()


def _coef_tex(c: Fraction) -> str:
    if c == 1:
        return ""
    if c.denominator == 1:
        return str(c.numerator)
    if c.denominator in (2, 4, 5, 10, 20, 100):
        return str(float(c)).rstrip("0").rstrip(".")
    return rf"\tfrac{{{c.numerator}}}{{{c.denominator}}}"


def _pow_tex(d: Fraction) -> str:
    if d == 0:
        return ""
    if d == 1:
        return "n"
    if d.denominator == 1:
        return f"n^{{{d.numerator}}}"
    if d.numerator == 1 and d.denominator == 2:
        return r"\sqrt{n}"
    if d.numerator == 1:
        return rf"\sqrt[{d.denominator}]{{n}}"
    return f"n^{{{d.numerator}/{d.denominator}}}"


def _log_tex(l: int, base: int) -> str:
    if l == 0:
        return ""
    lg = rf"\log_{{{base}}} n" if base != 2 else r"\log n"
    return lg if l == 1 else rf"(\log n)^{{{l}}}" if base == 2 else rf"(\log_{{{base}}} n)^{{{l}}}"


def term_tex(t: Term, with_coef: bool = True) -> str:
    parts = []
    if t.b > 1:
        parts.append(f"{t.b}^{{n}}")
    p = _pow_tex(t.d)
    if p:
        parts.append(p)
    lg = _log_tex(t.l, t.log_base)
    if lg:
        parts.append(lg)
    body = r" \cdot ".join(parts) if len(parts) > 1 and t.b > 1 else r"\,".join(parts)
    c = _coef_tex(t.coef) if with_coef else ""
    if not body:
        return str(t.coef) if with_coef else "1"
    if c and c[0].isdigit() and body[0].isdigit():
        return c + r" \cdot " + body
    return (c + r"\," if c and not c.startswith(r"\tfrac") else c) + body


def expr_tex(terms: list[Term]) -> str:
    return " + ".join(term_tex(t) for t in terms)


def class_tex(terms: list[Term]) -> str:
    t = dominant(terms)
    return term_tex(Term(Fraction(1), t.d, t.l, t.b, 2), with_coef=False)


# --------------------------------------------------------------------------- independent checker (SymPy)
def _sym(terms: list[Term]):
    import sympy as sp

    n = sp.Symbol("n", positive=True)
    e = 0
    for t in terms:
        e += sp.Rational(t.coef.numerator, t.coef.denominator) * n ** sp.Rational(t.d.numerator, t.d.denominator) \
            * (sp.log(n, t.log_base) ** t.l) * (sp.Integer(t.b) ** n)
    return n, e


def limit_ratio(f: list[Term], g: list[Term]):
    import sympy as sp

    n, ef = _sym(f)
    _, eg = _sym(g)
    eg = eg.subs(_, n)
    return sp.limit(ef / eg, n, sp.oo)


def check_order(chain: list[list[Term]]) -> list[str]:
    """Claim: f1 ∈ o(f2), f2 ∈ o(f3), ... (strictly increasing growth). Verified by lim f_i/f_{i+1} = 0."""
    probs = []
    for i in range(len(chain) - 1):
        lim = limit_ratio(chain[i], chain[i + 1])
        if lim != 0:
            probs.append(f"position {i + 1}/{i + 2}: limit {lim}, not 0")
    return probs


def check_theta(f: list[Term], g: list[Term]) -> list[str]:
    """Claim: f ∈ Θ(g): the limit of f/g exists, is finite and positive."""
    import sympy as sp

    lim = limit_ratio(f, g)
    if not (lim.is_finite and lim.is_positive) or lim == sp.oo:
        return [f"limit {lim} is not a positive constant"]
    return []
