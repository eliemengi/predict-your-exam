"""Data model and registry of the final-exam task families."""
from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


class GenerationError(RuntimeError):
    pass


@dataclass
class Part:
    points: int
    text: str                                    # LaTeX, the question
    solution: list[str]                          # LaTeX paragraphs
    marks: list[tuple[int, str]]                 # marking scheme; sums to ``points``
    answer: dict[str, Any]                       # machine-readable result, recomputed by the validator
    show: list[str] = field(default_factory=list)   # result strings that must appear in the solution text
    unit: str = ""                               # planning unit of the points
    level: str = "exact"                         # exact | exhaustive | template (reasoning text, not machine-checked)


@dataclass
class FinalTask:
    family: str
    form: str
    title: str
    intro: str
    parts: list[Part]
    facts: dict[str, Any]                        # the given data, input of the validator
    objects: list[list[int]] = field(default_factory=list)   # number sequences for the originality check
    number: int = 0

    @property
    def points(self) -> int:
        return sum(p.points for p in self.parts)

    def unit_points(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for p in self.parts:
            out[p.unit] = out.get(p.unit, 0) + p.points
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"number": self.number, "family": self.family, "form": self.form, "title": self.title,
                "points": self.points, "units": self.unit_points(), "facts": self.facts, "objects": self.objects,
                "parts": [{"points": p.points, "unit": p.unit, "level": p.level, "answer": p.answer}
                          for p in self.parts]}


@dataclass(frozen=True)
class Form:
    family: str
    name: str
    units: dict[str, int]                        # planning unit -> points
    requires: frozenset[str]                     # concepts of the study-scope catalogue
    minutes: int                                 # planned working time

    @property
    def points(self) -> int:
        return sum(self.units.values())

    @property
    def id(self) -> str:
        return f"{self.family}/{self.name}"


Template = Callable[[random.Random, str], FinalTask]
FAMILIES: dict[str, Template] = {}
FORMS: dict[str, Form] = {}


def family(name: str, forms: dict[str, tuple[dict[str, int], set[str], int]]) -> Callable[[Template], Template]:
    def deco(fn: Template) -> Template:
        if name in FAMILIES:
            raise GenerationError(f"family {name!r} registered twice")
        FAMILIES[name] = fn
        for f, (units, req, minutes) in forms.items():
            form = Form(name, f, units, frozenset(req), minutes)
            FORMS[form.id] = form
        return fn
    return deco


def make(form: Form, rng: random.Random) -> FinalTask:
    t = FAMILIES[form.family](rng, form.name)
    if t.unit_points() != form.units:
        raise GenerationError(f"{form.id}: points {t.unit_points()} differ from the declared {form.units}")
    for i, p in enumerate(t.parts):
        if sum(m for m, _ in p.marks) != p.points:
            raise GenerationError(f"{form.id} part {i + 1}: marking scheme does not sum to {p.points}")
        sol = " ".join(p.solution)
        missing = [s for s in p.show if s not in sol]
        if missing:
            raise GenerationError(f"{form.id} part {i + 1}: result not shown in the solution: {missing}")
    return t
