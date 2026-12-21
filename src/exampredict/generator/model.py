"""Data model of a generated practice exam (all fields JSON-serialisable)."""
from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass, field
from typing import Any

# Verification levels (strongest first). A sub-task is only used if its level is one of these and all
# checks passed; free-form proofs without a machine check are never generated.
LEVELS = {
    "exhaustive": "alle Fälle eines endlichen Bereichs vollständig geprüft",
    "exact": "unabhängig mit exakter Arithmetik nachgerechnet",
    "symbolic": "symbolisch mit SymPy nachgeprüft (Identitäten / Gegenbeispiele exakt)",
}


@dataclass
class Subtask:
    kind: str                      # generator id, e.g. "gcd_bezout"
    fine_topic: str                # taxonomy fine code
    concepts: list[str]            # concept tags (LA whitelist check)
    text: str                      # LaTeX (German), inline math in $...$
    answer: str                    # LaTeX
    steps: list[str]               # LaTeX lines of the worked solution
    params: dict[str, Any]         # generation parameters (input of the validator)
    solution: dict[str, Any]       # machine-readable solution (checked by the validator)
    base_points: int
    points: int = 0
    validation: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    attempts: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Task:
    number: int
    family: str
    title: str
    topics: list[str]
    intro: str
    subtasks: list[Subtask]
    share: float                   # blueprint share of the family

    @property
    def points(self) -> int:
        return sum(s.points for s in self.subtasks)

    def to_dict(self) -> dict[str, Any]:
        return {"number": self.number, "family": self.family, "title": self.title, "topics": self.topics,
                "intro": self.intro, "share": self.share, "points": self.points,
                "subtasks": [s.to_dict() for s in self.subtasks]}


def sub_seed(master: int, *parts: Any) -> int:
    """Deterministic, platform-independent seed derivation (never Python's salted hash())."""
    h = hashlib.sha256(repr((master, *parts)).encode("utf-8")).hexdigest()
    return int(h[:15], 16)


def rng_for(master: int, *parts: Any) -> random.Random:
    return random.Random(sub_seed(master, *parts))


def tx(template: str, **kw: Any) -> str:
    """LaTeX-friendly templating: «name» placeholders (no brace escaping needed)."""
    out = template
    for k, v in kw.items():
        out = out.replace(f"«{k}»", str(v))
    if "«" in out:
        raise ValueError(f"unfilled placeholder in {template!r}")
    return out
