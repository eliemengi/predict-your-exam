"""Structured examination representation of generator v3 (Phase 7.5).

An exam is a list of six ``MainTask`` objects with explicit page roles. Every graded unit is an ``Item`` with
exactly one primary topic, its points, the concrete methods it assesses and a verification level. The
student-facing text and the solution text are LaTeX built in code (numbers drawn per seed, never document
text). ``data`` carries the structured instance (parameters and claimed results) that the independent
validators in ``exampredict.generator.v3.checks`` recompute."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from exampredict.generator.model import rng_for, sub_seed

__all__ = ["Item", "MainTask", "ROLES", "LEVELS", "rng_for", "sub_seed", "GenerationError"]

ROLES = ("cover", "compact_tasks", "true_false", "proof_critique")
# verification levels (Phase 7.5 §21.2): computed = result recomputed independently; structural = shape and
# preconditions checked; template = reviewed template text (reasoning), never 'verified'
LEVELS = ("computed", "structural", "template")


# one exception type for all generators: the shared helpers (exam id / output path, page sizes, manifests) raise
# the blueprint's GenerationError, and the CLI must report every generation failure as "nothing published"
from exampredict.generator.blueprint import GenerationError  # noqa: E402


@dataclass
class Item:
    label: str                      # 'a', 'b', ... (rendered '(a).')
    text: str                       # student-facing LaTeX
    answer: str                     # solution LaTeX
    points: int
    topic: str                      # primary topic (the only one that receives points)
    methods: list[str]
    marking: list[tuple[str, int]] = field(default_factory=list)   # practice marking guide (criterion, points)
    secondary: list[str] = field(default_factory=list)
    verification: str = "computed"
    checks: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["marking"] = [list(x) for x in self.marking]
        return d


@dataclass
class MainTask:
    number: int
    role: str
    grammar: str
    title: str                      # short topic name for the heading
    intro: str                      # shared object / instruction (LaTeX)
    items: list[Item]
    data: dict[str, Any] = field(default_factory=dict)
    sol_intro: str = ""             # optional preamble of the solution (e.g. shared intermediate results)
    validation: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    attempts: int = 1

    @property
    def points(self) -> int:
        return sum(i.points for i in self.items)

    def breakdown(self) -> str:
        return "+".join(str(i.points) for i in self.items)

    def topic_points(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for i in self.items:
            out[i.topic] = out.get(i.topic, 0) + i.points
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"number": self.number, "role": self.role, "grammar": self.grammar, "title": self.title,
                "points": self.points, "breakdown": self.breakdown(), "topic_points": self.topic_points(),
                "intro": self.intro, "items": [i.to_dict() for i in self.items], "data": self.data,
                "validation": self.validation, "evidence": self.evidence, "attempts": self.attempts}
