"""Capability specifications. Discipline-level, course-agnostic; no course data, no topic ids.

``validation`` states what an independent checker could establish for a generated instance:
exact (decidable, full check), structural (form/shape only), bounded (exhaustive up to a bound),
template (reasoning follows a fixed template; not verified), human (needs a human reviewer).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

VALIDATION = ("exact", "structural", "bounded", "template", "human")
STATUS = ("planned", "available")


@dataclass(frozen=True)
class CapabilitySpec:
    capability_id: str
    title: str
    discipline: str
    operations: tuple[str, ...]
    validation: str
    status: str = "planned"
    note: str = ""

    def __post_init__(self) -> None:
        if self.validation not in VALIDATION or self.status not in STATUS:
            raise ValueError(f"invalid capability spec {self.capability_id}")


SPECS: tuple[CapabilitySpec, ...] = (
    CapabilitySpec("logic.propositional", "Propositional formulas and truth tables", "logic",
                   ("evaluate", "truth_table", "equivalence_check"), "exact"),
    CapabilitySpec("sets.finite_structures", "Finite sets, products, relations and functions", "discrete_math",
                   ("relation_properties", "function_properties", "set_operations"), "exact"),
    CapabilitySpec("languages.word_operations", "Words and languages: concatenation, powers, Kleene closure",
                   "formal_languages", ("enumerate_words", "membership_bounded"), "bounded"),
    CapabilitySpec("automata.finite", "Deterministic / nondeterministic finite automata", "formal_languages",
                   ("simulate", "subset_construction", "equivalence_check", "completeness_check"), "exact"),
    CapabilitySpec("automata.minimization", "Minimal DFA (table filling / equivalence classes)",
                   "formal_languages", ("minimize", "isomorphism_check"), "exact"),
    CapabilitySpec("regex.regular_expressions", "Regular expressions and conversion to/from automata",
                   "formal_languages", ("regex_to_nfa", "language_equivalence", "simplification_check"), "exact"),
    CapabilitySpec("grammar.regular", "Regular grammars and their automata", "formal_languages",
                   ("grammar_to_nfa", "derivation_check"), "exact"),
    CapabilitySpec("grammar.context_free", "Context-free grammars, CNF and the CYK test", "formal_languages",
                   ("cyk_table", "cnf_check", "derivation_check"), "exact"),
    CapabilitySpec("grammar.context_free_design", "Context-free grammar for a described language",
                   "formal_languages", ("bounded_language_check",), "bounded",
                   note="equivalence of context-free grammars is undecidable; words up to a length bound are checked"),
    CapabilitySpec("automata.pushdown", "Pushdown automata", "formal_languages",
                   ("simulate_bounded",), "bounded"),
    CapabilitySpec("languages.myhill_nerode", "Right-congruence classes and distinguishing suffixes",
                   "formal_languages", ("distinguishing_suffix_search", "class_count_via_min_dfa"), "exact"),
    CapabilitySpec("proof.non_regularity", "Non-regularity arguments (pumping lemma, Myhill-Nerode)",
                   "formal_languages", ("argument_template",), "template",
                   note="the chosen witness words can be checked; the argument text cannot"),
    CapabilitySpec("proof.induction", "Proofs by induction", "discrete_math", ("argument_template",), "template"),
    CapabilitySpec("proof.general", "Free-form proofs and explanations", "general", ("review",), "human"),
    CapabilitySpec("asymptotics.landau", "Landau notation (O-calculus) comparisons", "analysis",
                   ("limit_check",), "bounded"),
    CapabilitySpec("algebra.symbolic", "Symbolic calculus and algebra (CAS-checkable results)", "mathematics",
                   ("cas_check",), "exact"),
    CapabilitySpec("linear_algebra.matrices", "Matrices and linear systems", "mathematics",
                   ("cas_check",), "exact"),
)
_BY_ID = {s.capability_id: s for s in SPECS}


def all_ids() -> set[str]:
    return set(_BY_ID)


def get(capability_id: str) -> CapabilitySpec:
    return _BY_ID[capability_id]


def map_task_types(task_types: list[dict[str, Any]]) -> dict[str, Any]:
    """Task types (``code``, ``capabilities``) -> mapping, gaps and the weakest validation per task type."""
    order = {v: i for i, v in enumerate(VALIDATION)}
    mapped, gaps, unknown = {}, [], []
    for t in task_types:
        caps = [c for c in t.get("capabilities") or [] if c in _BY_ID]
        unknown += [c for c in t.get("capabilities") or [] if c not in _BY_ID]
        if not caps:
            gaps.append(t["code"])
            continue
        weakest = max((_BY_ID[c].validation for c in caps), key=lambda v: order[v])
        mapped[t["code"]] = {"capabilities": caps, "validation_feasibility": weakest,
                             "status": "planned" if any(_BY_ID[c].status == "planned" for c in caps) else "available"}
    return {"mapped": mapped, "gaps": sorted(gaps), "unknown_capabilities": sorted(set(unknown))}
