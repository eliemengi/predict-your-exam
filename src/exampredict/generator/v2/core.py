"""Connected (compound) tasks: one shared mathematical setting, several labelled parts with explicit
dependencies, per-part verification level, practice marking guide and workload weight.

Validation of a compound = the template's INDEPENDENT checker (brute force / exact / SymPy on a path that
does not reuse the generator code) + structural checks (dependency graph, references, completeness,
scope). A compound with any problem is rejected and regenerated; it is never emitted."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from exampredict.generator.model import rng_for, sub_seed

TASK_TYPES = ("COMPUTE", "TABLE", "SOLVE_EQUATION", "CLASSIFY", "EXPLAIN", "PROOF", "PROOF_CRITIQUE", "TRUE_FALSE",
              "CONSTRUCT", "COUNTEREXAMPLE", "GRAPH_SKETCH", "FORMALIZE")
REASONING_TYPES = ("EXPLAIN", "PROOF", "PROOF_CRITIQUE", "TRUE_FALSE", "COUNTEREXAMPLE")
PROOF_TYPES = ("PROOF", "PROOF_CRITIQUE")
# verification levels (strongest first); 'template' = established proof/argument pattern whose
# assumptions, computations and counterexamples are machine-checked; its prose is NOT formally verified
LEVELS = {
    "exhaustive": "alle Fälle eines endlichen Bereichs vollständig geprüft",
    "exact": "unabhängig mit exakter Arithmetik nachgerechnet",
    "symbolic": "symbolisch mit SymPy nachgeprüft",
    "template": "etabliertes Argumentationsmuster: Voraussetzungen, Rechenschritte und Gegenbeispiele maschinell "
                "geprüft; der Begründungstext selbst ist nicht formal verifiziert",
}
REF = re.compile(r"@@ref:([a-z0-9_]+)@@")


class TemplateError(RuntimeError):
    pass


@dataclass
class Part:
    key: str                              # stable id inside the template ('euclid1', 'eq_unique', ...)
    text: str                             # LaTeX question (German); '@@ref:key@@' -> label of that part
    answer: str                           # LaTeX final result
    steps: list[str]                      # LaTeX worked solution (may contain displays, arrays)
    weight: float                         # workload units for the point allocation
    task_type: str
    fine_topic: str
    concepts: list[str]
    verification: str                     # exhaustive | exact | symbolic | template
    depends_on: list[str] = field(default_factory=list)
    marking: list[list[Any]] = field(default_factory=list)   # [[criterion, share], ...] (practice guide)
    min_points: int = 1
    opt: int = 0                          # 0 = required; optional parts with the highest value are trimmed first
    label: str = ""
    points: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Compound:
    template: str
    family: str
    intro: str                            # LaTeX shared setting (shown once before the parts)
    params: dict[str, Any]                # shared mathematical parameters (validator input)
    solution: dict[str, Any]              # machine-readable results of all parts (checked)
    parts: list[Part]
    pattern: str | None                   # connected-pattern id of the style profile (P1..P12) or None
    methods: list[str]                    # course methods exercised (lecture-note 'op' vocabulary)
    topics: list[str]                     # coarse topics touched
    proxies: dict[str, Any] = field(default_factory=dict)    # descriptive workload/difficulty proxies
    difficulty: str = "medium"            # transparent rule per template: easy | medium | advanced
    validation: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    attempts: int = 1
    selection: dict[str, Any] = field(default_factory=dict)  # why the blueprint chose it (filled later)

    @property
    def points(self) -> int:
        return sum(p.points for p in self.parts)

    @property
    def connected(self) -> bool:
        return any(p.depends_on for p in self.parts) or (self.pattern is not None and len(self.parts) > 1)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["points"], d["connected"] = self.points, self.connected
        return d


Checker = Callable[[dict, dict], tuple[str, list[str], list[str]]]


@dataclass
class TemplateSpec:
    id: str
    family: str                           # blueprint family (A, BC, D, E, F, G, X)
    topics: list[str]                     # coarse topics (scenario filter, allocation)
    fine_topics: list[str]                # taxonomy fine codes covered
    pattern: str | None
    methods: list[str]
    gen: Callable[..., Compound]          # gen(rng, budget) -> Compound
    check: Checker
    points: tuple[int, int]               # plausible point range of the template
    title_de: str
    proof_oriented: bool = False
    supplemental: bool = False            # REL / COMB / TRANSFORM / PROOF: only in balanced/supplemental mode


REGISTRY: dict[str, TemplateSpec] = {}


def register(spec: TemplateSpec) -> TemplateSpec:
    if spec.id in REGISTRY:
        raise TemplateError(f"duplicate template {spec.id}")
    REGISTRY[spec.id] = spec
    return spec


def resolve_refs(text: str, labels: dict[str, str]) -> str:
    def sub(m: re.Match) -> str:
        if m.group(1) not in labels:
            raise TemplateError(f"reference to unknown part {m.group(1)}")
        return labels[m.group(1)]
    return REF.sub(sub, text)


def refs_of(p: Part) -> set[str]:
    """Part keys referenced in the question, the answer or the worked solution."""
    return set(REF.findall(p.text + " " + p.answer + " " + " ".join(p.steps)))


def structural_problems(c: Compound) -> list[str]:
    probs: list[str] = []
    keys = [p.key for p in c.parts]
    if not c.parts:
        probs.append("no parts")
    if len(set(keys)) != len(keys):
        probs.append("duplicate part keys")
    seen: set[str] = set()
    for p in c.parts:
        for d in p.depends_on:
            if d not in keys:
                probs.append(f"{p.key}: depends on unknown part {d}")
            elif d not in seen:
                probs.append(f"{p.key}: depends on a later part {d}")
        for ref in refs_of(p):
            if ref not in p.depends_on:
                probs.append(f"{p.key}: references {ref} without declaring the dependency")
            if ref not in seen:
                probs.append(f"{p.key}: references a later or unknown part {ref}")
        seen.add(p.key)
        if not (p.text and p.answer and p.steps):
            probs.append(f"{p.key}: text/answer/steps incomplete")
        if p.task_type not in TASK_TYPES:
            probs.append(f"{p.key}: unknown task type {p.task_type}")
        if p.verification not in LEVELS:
            probs.append(f"{p.key}: unknown verification level {p.verification}")
        if p.weight <= 0 or p.min_points < 1:
            probs.append(f"{p.key}: weight/min points invalid")
        if p.marking and abs(sum(float(s) for _, s in p.marking) - 1.0) > 1e-6:
            probs.append(f"{p.key}: marking shares do not sum to 1")
        if p.opt == 0 and any(q.opt > 0 for q in c.parts if q.key in p.depends_on):
            probs.append(f"{p.key}: required part depends on an optional part")
    if any(p.verification == "template" for p in c.parts) and not c.solution.get("template_checks"):
        probs.append("template-level part without recorded template checks")
    return probs


def validate_compound(c: Compound) -> dict[str, Any]:
    spec = REGISTRY[c.template]
    try:
        level, checks, probs = spec.check(c.params, c.solution)
    except Exception as e:  # a crashing checker rejects the compound
        level, checks, probs = None, [], [f"checker error {type(e).__name__}: {e}"]
    probs = list(probs) + structural_problems(c)
    levels = sorted({p.verification for p in c.parts}, key=list(LEVELS).index)
    return {"level": level, "part_levels": levels, "checks": checks, "problems": probs, "ok": not probs}


def generate(template: str, master_seed: int, scenario: str, task_no: int, slot: int, budget: int,
             max_attempts: int = 25, extra_check: Callable[[Compound], list[str]] | None = None) -> Compound:
    """Deterministic generation with regeneration on any validation problem (never emits a failure)."""
    spec = REGISTRY[template]
    errors: list[list[str]] = []
    for attempt in range(max_attempts):
        seed = sub_seed(master_seed, "v2", scenario, task_no, slot, template, attempt)
        c = spec.gen(rng_for(seed), budget)
        c.methods = list(spec.methods)          # the registered spec is the single source
        res = validate_compound(c)
        extra = extra_check(c) if extra_check else []
        if res["ok"] and not extra:
            c.validation, c.seed, c.attempts = res, seed, attempt + 1
            return c
        errors.append(res["problems"] + extra)
    raise TemplateError(f"{template}: no valid compound after {max_attempts} attempts: {errors[-1]}")


def mk(text: str, answer: str, steps: list[str], *, key: str, weight: float, ttype: str, fine: str,
       concepts: list[str], ver: str, deps: list[str] | None = None, marking: list[list[Any]] | None = None,
       min_points: int = 1, opt: int = 0) -> Part:
    return Part(key=key, text=text, answer=answer, steps=steps, weight=weight, task_type=ttype, fine_topic=fine,
                concepts=concepts, verification=ver, depends_on=list(deps or []),
                marking=marking or [["vollständig korrekt", 1.0]], min_points=min_points, opt=opt)


def trim(parts: list[Part], budget: float) -> list[Part]:
    """Drop optional parts (highest ``opt`` first, later parts first) while the summed workload weight exceeds the
    point budget; parts that depend on or reference a dropped part are dropped with it. Required parts stay."""
    keep = list(parts)
    while sum(p.weight for p in keep) > budget:
        cands = [p for p in keep if p.opt > 0]
        if not cands:
            break
        removed = {max(cands, key=lambda p: (p.opt, keep.index(p))).key}
        grew = True
        while grew:
            grew = False
            for p in keep:
                if p.key not in removed and (set(p.depends_on) | refs_of(p)) & removed:
                    removed.add(p.key)
                    grew = True
        keep = [p for p in keep if p.key not in removed]
    return keep
