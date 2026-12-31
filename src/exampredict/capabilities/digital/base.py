"""Small helpers of the constructing modules: parts, tables and decimal texts."""
from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from typing import Any

from exampredict.capabilities.fam_automata import _scale, _split_rubric
from exampredict.capabilities.tasks import GenerationError, Part, TaskInstance

VERSION = "1"
scale = _scale


def part(label: str, pts: int, prompt: str, solution: str, rubric: list[tuple[str, float]], cm: float, method: str, *dep: str) -> Part:
    return Part(label, pts, prompt, solution, _split_rubric(pts, rubric), cm, method, depends_on=list(dep))


def task(family: str, title: str, intro: str, parts: list[Part], sem: dict[str, Any], figure: str = "") -> TaskInstance:
    if len(parts) == 1:
        parts[0].label = "a"
    return TaskInstance(family, VERSION, title, intro, parts, sem, figure=figure)


def tab(head: list[str], rows: list[list[Any]], cols: str = "") -> str:
    """Table with one line per row; formulas carry their own dollar signs."""
    spec = cols or "c" * len(head)
    line = " \\\\\n".join(" & ".join(str(c) for c in r) for r in rows)
    return (rf"\begin{{tabular}}{{{spec}}}\toprule" + "\n" + " & ".join(head) + r" \\ \midrule" + "\n" + line + r" \\ \bottomrule\end{tabular}")


def block(tex: str) -> str:
    return r"\par\smallskip{\centering " + tex + r"\par}\smallskip "


def dec(x: Fraction | int) -> str:
    """Finite decimal text with a comma."""
    f = Fraction(x)
    k = 0
    while (f * 10 ** k).denominator != 1:
        k += 1
        if k > 40:
            raise GenerationError("no finite decimal")
    n = abs(f * 10 ** k).numerator
    s = str(n).rjust(k + 1, "0")
    return ("-" if f < 0 else "") + (s if k == 0 else f"{s[:-k]}{{,}}{s[-k:]}")


def attempt(n: int, make: Callable[[], Any], what: str) -> Any:
    for _ in range(n):
        x = make()
        if x is not None:
            return x
    raise GenerationError(f"no {what}")
