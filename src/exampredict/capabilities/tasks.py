"""Generic task-instance contract shared by all capability task families (PYE P2).

A family turns structured parameters and a deterministic seed into a ``TaskInstance``: typed semantic
objects, student-facing text, parts with points, a German (or other locale) solution with steps and a
rubric. Families never mark their own output as validated: ``validation`` is filled by the family's
*independent* ``check`` function, which consumes only the semantic objects and the claimed solution data.

Validation levels:
* ``exact`` – the claim is decided completely by an independent algorithm;
* ``bounded`` – exhaustively checked up to an explicit bound (the bound is part of the record);
* ``template_certified`` – the reasoning follows a fixed proof template; every instantiated arithmetic or
  membership condition the template relies on is independently certified (not a formal proof check);
* ``human`` – needs a human reviewer (never admitted to a validated practice exam).
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass, field
from typing import Any

LEVELS = ("exact", "bounded", "template_certified", "human")
ADMISSIBLE = ("exact", "template_certified")


@dataclass(frozen=True)
class Notation:
    """Course notation profile (from private course data; defaults are neutral)."""
    locale: str = "de"
    state_prefix: str = "z"
    dfa_tuple: str = r"(Z, \Sigma, \delta, z_0, E)"
    nfa_tuple: str = r"(Z, \Sigma, \delta, S, E)"
    grammar_tuple: str = r"(V, \Sigma, P, S)"
    true_false: tuple[str, str] = ("W", "F")
    regex_union: str = r"\mid"
    regex_star: str = r"^{\star}"
    regex_lang: str = r"\varphi"
    regex_set: str = r"\mathrm{Reg}"
    new_final_name: str = "X"
    alphabet_binary: tuple[str, str] = ("0", "1")
    alphabet_letters: tuple[str, str] = ("a", "b")
    partial_dfa_allowed: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Part:
    label: str
    points: int
    prompt: str                      # LaTeX, student-facing
    solution: str                    # LaTeX, solution text with steps
    rubric: list[tuple[str, int]]    # (criterion, points); sums to ``points``
    space_cm: float                  # suggested writing space
    method: str                      # method id (for coverage and reports)
    validation: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rubric"] = [list(r) for r in self.rubric]
        return d


@dataclass
class TaskInstance:
    family: str
    family_version: str
    title: str
    intro: str                       # LaTeX shared statement (student-facing)
    parts: list[Part]
    semantic: dict[str, Any]         # structured objects the checker consumes
    solution_intro: str = ""
    fingerprints: dict[str, Any] = field(default_factory=dict)
    figure: str = ""                 # optional TikZ picture (student-facing), generated from ``semantic``
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def points(self) -> int:
        return sum(p.points for p in self.parts)

    def to_dict(self) -> dict:
        return {"family": self.family, "family_version": self.family_version, "title": self.title,
                "intro": self.intro, "figure": self.figure, "parts": [p.to_dict() for p in self.parts],
                "semantic": self.semantic, "solution_intro": self.solution_intro,
                "fingerprints": self.fingerprints, "params": self.params, "points": self.points}


class GenerationError(RuntimeError):
    pass


def rng_for(seed: int, *labels: str) -> random.Random:
    h = hashlib.sha256(("|".join([str(seed), *labels])).encode("utf-8")).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def validation_record(level: str, checks: list[dict[str, Any]]) -> dict[str, Any]:
    if level not in LEVELS:
        raise ValueError(level)
    ok = bool(checks) and all(c.get("ok") for c in checks)
    return {"level": level, "ok": ok, "checks": checks}


def check_rubric(part: Part) -> list[str]:
    probs = []
    if sum(p for _, p in part.rubric) != part.points:
        probs.append(f"rubric of part {part.label} sums to {sum(p for _, p in part.rubric)}, not {part.points}")
    if part.points <= 0:
        probs.append(f"part {part.label} has no points")
    return probs
