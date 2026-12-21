"""Propositional logic: formulas as structured data, truth tables (generator) and an independent SymPy
oracle (checker). Truth values are rendered with a course-chosen pair of letters (e.g. W/F)."""
from __future__ import annotations

from itertools import product
from typing import Any

# formula nodes: ("var", "A"), ("not", f), ("and", f, g), ("or", f, g), ("imp", f, g), ("iff", f, g)
Formula = tuple


def var(n: str) -> Formula:
    return ("var", n)


def neg(f: Formula) -> Formula:
    return ("not", f)


def conj(f: Formula, g: Formula) -> Formula:
    return ("and", f, g)


def disj(f: Formula, g: Formula) -> Formula:
    return ("or", f, g)


def imp(f: Formula, g: Formula) -> Formula:
    return ("imp", f, g)


def iff(f: Formula, g: Formula) -> Formula:
    return ("iff", f, g)


def variables(f: Formula) -> list[str]:
    if f[0] == "var":
        return [f[1]]
    out: list[str] = []
    for x in f[1:]:
        for v in variables(x):
            if v not in out:
                out.append(v)
    return sorted(out)


def evaluate(f: Formula, env: dict[str, bool]) -> bool:
    k = f[0]
    if k == "var":
        return env[f[1]]
    if k == "not":
        return not evaluate(f[1], env)
    a, b = evaluate(f[1], env), evaluate(f[2], env)
    return {"and": a and b, "or": a or b, "imp": (not a) or b, "iff": a == b}[k]


def subformulas(f: Formula) -> list[Formula]:
    """Post-order list of distinct non-variable subformulas (columns of a detailed truth table)."""
    out: list[Formula] = []

    def go(g: Formula) -> None:
        if g[0] == "var":
            return
        for x in g[1:]:
            go(x)
        if g not in out:
            out.append(g)
    go(f)
    return out


def truth_table(formulas: list[Formula], vars_: list[str]) -> list[dict[str, Any]]:
    """Rows in the order W..W first (course convention: start with all variables true)."""
    rows = []
    for vals in product((True, False), repeat=len(vars_)):
        env = dict(zip(vars_, vals))
        rows.append({"env": env, "values": [evaluate(f, env) for f in formulas]})
    return rows


_OPS = {"and": r"\wedge", "or": r"\vee", "imp": r"\Rightarrow", "iff": r"\Leftrightarrow"}


def to_latex(f: Formula, top: bool = True) -> str:
    k = f[0]
    if k == "var":
        return f[1]
    if k == "not":
        inner = to_latex(f[1], False)
        return r"\neg " + inner
    s = f"{to_latex(f[1], False)} {_OPS[k]} {to_latex(f[2], False)}"
    return s if top else f"({s})"


def to_dict(f: Formula) -> Any:
    return [f[0], *([f[1]] if f[0] == "var" else [to_dict(x) for x in f[1:]])]


# --------------------------------------------------------------------------- independent checker (SymPy)
def _sympy(f: Formula, syms: dict[str, Any]) -> Any:
    import sympy.logic.boolalg as bl

    k = f[0]
    if k == "var":
        return syms[f[1]]
    if k == "not":
        return bl.Not(_sympy(f[1], syms))
    a, b = _sympy(f[1], syms), _sympy(f[2], syms)
    return {"and": bl.And, "or": bl.Or, "imp": bl.Implies, "iff": bl.Equivalent}[k](a, b)


def check_equivalence(f: Formula, g: Formula) -> tuple[bool, dict[str, bool] | None]:
    """SymPy satisfiability of ¬(f ⇔ g): (True, None) if equivalent, else (False, counterexample)."""
    import sympy
    from sympy.logic.inference import satisfiable

    names = sorted(set(variables(f)) | set(variables(g)))
    syms = {n: sympy.Symbol(n) for n in names}
    model = satisfiable(sympy.Not(sympy.Equivalent(_sympy(f, syms), _sympy(g, syms))))
    if model is False:
        return True, None
    return False, {n: bool(model.get(syms[n], False)) for n in names}


def check_row(f: Formula, env: dict[str, bool]) -> bool:
    import sympy

    syms = {n: sympy.Symbol(n) for n in env}
    return bool(_sympy(f, syms).subs({syms[n]: sympy.true if v else sympy.false for n, v in env.items()}))
