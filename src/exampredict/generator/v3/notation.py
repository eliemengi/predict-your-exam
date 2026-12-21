"""Course-notation enforcement of generator v3 (config/generator/v3/notation_v1.yaml).

Every registry rule has exactly one implementation here (``RULES``; a test asserts equality of the id sets).
'lint' rules scan the generated LaTeX of exam and solutions, 'generator' rules check structural properties the
builders must produce, 'validator' rules delegate to the independent checks. Each returns a list of problems."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

import yaml

from exampredict.config import PROJECT_ROOT
from exampredict.generator.v3.model import MainTask

REGISTRY = PROJECT_ROOT / "config" / "generator" / "v3" / "notation_v1.yaml"
HEADING_RE = re.compile(r"^Aufgabe: (?P<topic>[^()]{1,40}) \((?P<parts>\d+(?:\+\d+)*)=(?P<total>\d+)\)$")


def load_registry(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or REGISTRY).read_text(encoding="utf-8"))


def _texts(t: MainTask, answers: bool = True) -> list[str]:
    out = [t.intro, t.sol_intro] + [i.text for i in t.items]
    if answers:
        out += [i.answer for i in t.items]
    return out


def _of(tasks: list[MainTask], *grammars: str) -> list[MainTask]:
    return [t for t in tasks if t.grammar in grammars]


# ------------------------------------------------------------------------------------------------- rules
def poly_names(tasks: list[MainTask]) -> list[str]:
    out = []
    for t in _of(tasks, "poly_division_zp"):
        if "p(X) :=" not in t.intro or "m(X) :=" not in t.intro:
            out.append("polynomials not introduced as p(X) := / m(X) :=")
        body = " ".join(i.text for i in t.items)
        if "q(X)" not in body or "r(X)" not in body:
            out.append("quotient/remainder not named q(X), r(X)")
    return out


RESIDUE_OPS = (r"\oplus", r"\odot", r"\ominus")


def poly_ops(tasks: list[MainTask]) -> list[str]:
    """Ordinary + and \\cdot between polynomials; only the table of Z_p (part 'table') uses residue operators."""
    out = []
    for t in _of(tasks, "poly_division_zp"):
        srcs = [t.intro] + [s for i in t.items if i.data.get("part") != "table" for s in (i.text, i.answer)]
        if any(op in s for s in srcs for op in RESIDUE_OPS):
            out.append(f"task {t.number}: residue operators between polynomials")
    return out


_TUPLE = re.compile(r"\((-?\d+(?:(?:,\s*|\\;\\;)-?\d+)+)\)")


def poly_coeff(tasks: list[MainTask]) -> list[str]:
    out = []
    for t in _of(tasks, "poly_division_zp"):
        p = t.data["p"]
        for it in t.items:
            for s in (it.text, it.answer):
                if it.data.get("part") in ("division", "written_out", "check") and re.search(r"\[\d+\]", s):
                    out.append(f"task {t.number}{it.label}: residue-class brackets in polynomial coefficients")
                for m in _TUPLE.finditer(s):
                    nums = [int(x) for x in re.split(r",\s*|\\;\\;", m.group(1))]
                    if any(x < 0 or x >= p for x in nums):
                        out.append(f"task {t.number}{it.label}: coefficient outside 0..{p - 1} in {m.group(0)}")
    return out


def poly_tuple(tasks: list[MainTask]) -> list[str]:
    out = []
    for t in _of(tasks, "poly_division_zp"):
        d = t.data
        first = r"\begin{array}"
        div = next((i.answer for i in t.items if i.data.get("part") == "division"), "")
        if first in div and not div.split(r"\\")[0].split("&")[0].strip().endswith("(" + str(d["pc"][0])):
            out.append("dividend tuple does not start with the leading coefficient (descending order)")
        if d["pc"][0] == 0 or d["m"][0] == 0:
            out.append("leading coefficient 0 in a tuple")
    return out


def poly_degree(tasks: list[MainTask]) -> list[str]:
    return [f"task {t.number}: degree not written as \\deg" for t in tasks
            if any(re.search(r"\b[Gg]rad\s*\(", s) for s in _texts(t))]


def euclid_table(tasks: list[MainTask]) -> list[str]:
    out = []
    for t in _of(tasks, "euclid_congruence"):
        a = next(i.answer for i in t.items if i.data.get("part") == "euclid")
        for need in (r"M & = & q & \cdot & m & + & r & \alpha & \beta", "Also", "Probe", r"\checkmark"):
            if need not in a:
                out.append(f"Euclid table lacks {need!r}")
        if a.count(" & 1 & 0 ") + a.count(" & 0 & 1 ") < 2:
            out.append("Euclid table lacks the two start rows")
    return out


def bezout_spelling(tasks: list[MainTask]) -> list[str]:
    return [f"task {t.number}: accented 'Bezout'" for t in tasks
            if any(x in s for s in _texts(t) for x in ("Bézout", r"B\'ezout", r"B\'{e}zout"))]


def residue_class(tasks: list[MainTask]) -> list[str]:
    out = []
    for t in _of(tasks, "euclid_congruence"):
        for it in t.items:
            if "Gleichung" in it.text and (r"\odot" not in it.text or "[" not in it.text):
                out.append(f"task {t.number}{it.label}: equation in Z_m not in residue-class notation")
        for s in _texts(t):                     # per formula: a \pmod elsewhere in the text must not hide a \bmod
            for seg in re.findall(r"\$[^$]*\$|\\\[.*?\\\]", s, flags=re.S):
                if re.search(r"\\equiv.*\\bmod\b(?!\})", seg, flags=re.S) and r"\pmod" not in seg:
                    out.append(f"task {t.number}: congruence without \\pmod in {seg[:40]!r}")
    return out


def mod_operator(tasks: list[MainTask]) -> list[str]:
    return [f"task {t.number}: definition without \\bmod" for t in _of(tasks, "function_mod_formula", "structure_operation")
            if r"\bmod" not in t.intro]


_JUXTA = re.compile(r"\d\)\s*\(\d")


def cycles_circ(tasks: list[MainTask]) -> list[str]:
    out = []
    for t in tasks:
        for s in _texts(t):
            for seg in re.findall(r"\$[^$]*\$", s):
                if r"\;" in seg and _JUXTA.search(seg):
                    out.append(f"task {t.number}: cycles juxtaposed without \\circ in {seg[:40]!r}")
    return out


def composition_order(tasks: list[MainTask]) -> list[str]:
    from exampredict.generator.v3 import checks

    out = []
    for t in tasks:
        if t.role == "true_false":
            for it in t.items:
                if it.data["family"] in ("perm_commute", "func_comp_surjective", "func_comp_injective") and \
                        checks.statement_truth(it.data["family"], it.data["params"]) != it.data["truth"]:
                    out.append(f"task {t.number}{it.label}: composition evaluated in the wrong order")
        if t.grammar in ("function_finite_map", "function_mod_formula"):
            out += [p for p in checks.validate_task(t) if "cycle" in p or "inverse" in p]
    return out


def func_signature(tasks: list[MainTask]) -> list[str]:
    return [f"task {t.number}: map without signature f: M -> M" for t in _of(tasks, "function_finite_map",
                                                                                "function_mod_formula")
            if r"\colon M \to M" not in t.intro or "M :=" not in t.intro]


def group_terms(tasks: list[MainTask]) -> list[str]:
    out = []
    for t in _of(tasks, "structure_operation"):
        h = next(i.text for i in t.items if i.data.get("part") == "hierarchy")
        for term in ("Magma", "Halbgruppe", "Monoid", "Gruppe"):
            if term not in h:
                out.append(f"hierarchy instruction lacks {term!r}")
    for t in tasks:
        if any(x in s for s in _texts(t) for x in ("Semigruppe", "Semigroup", "Halbgruppoid")):
            out.append(f"task {t.number}: non-course structure term")
    return out


def vector_column(tasks: list[MainTask]) -> list[str]:
    out = []
    for t in _of(tasks, "vector_space_intro"):
        for s in _texts(t):
            if re.search(r"\\vec\s*[uvw]\s*:?=\s*\(\s*-?\d+\s*,", s):
                out.append(f"task {t.number}: vector written as a row tuple")
        if r"\begin{pmatrix}" not in t.intro or r"\vec u" not in t.intro:
            out.append(f"task {t.number}: vectors not given as arrow-named columns")
    return out


def subspace(tasks: list[MainTask]) -> list[str]:
    out = []
    for t in tasks:
        if any(x in s for s in _texts(t) for x in ("Teilraum", "subspace", "Untervektorraum")):
            out.append(f"task {t.number}: subspace not called 'Unterraum'")
    return out


def heading(tasks: list[MainTask], headings: dict[int, str] | None = None) -> list[str]:
    out = []
    for t in tasks:
        h = (headings or {}).get(t.number) or f"Aufgabe: {t.title} ({t.breakdown()}={t.points})"
        m = HEADING_RE.match(h)
        if not m:
            out.append(f"task {t.number}: heading {h!r} does not follow 'Aufgabe: Thema (a+b=T)'")
        elif sum(int(x) for x in m.group("parts").split("+")) != int(m.group("total")):
            out.append(f"task {t.number}: heading breakdown does not add up")
    return out


def define(tasks: list[MainTask]) -> list[str]:
    defining = ("poly_division_zp", "function_finite_map", "function_mod_formula", "structure_operation",
                "vector_space_intro")
    return [f"task {t.number}: object defined without ':='" for t in _of(tasks, *defining) if ":=" not in t.intro]


RULES: dict[str, Callable[[list[MainTask]], list[str]]] = {
    "N-POLY-NAMES": poly_names, "N-POLY-OPS": poly_ops, "N-POLY-COEFF": poly_coeff, "N-POLY-TUPLE": poly_tuple,
    "N-POLY-DEGREE": poly_degree, "N-EUCLID-TABLE": euclid_table, "N-BEZOUT-SPELLING": bezout_spelling,
    "N-RESIDUE-CLASS": residue_class, "N-MOD-OPERATOR": mod_operator, "N-CYCLES-CIRC": cycles_circ,
    "N-COMPOSITION-ORDER": composition_order, "N-FUNC-SIGNATURE": func_signature, "N-GROUP-TERMS": group_terms,
    "N-VECTOR-COLUMN": vector_column, "N-SUBSPACE": subspace, "N-HEADING": heading, "N-DEFINE": define,
}


def lint(tasks: list[MainTask]) -> dict[str, list[str]]:
    return {rid: fn(tasks) for rid, fn in RULES.items()}
