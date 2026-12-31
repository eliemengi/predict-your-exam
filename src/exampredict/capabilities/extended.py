"""All task families of theoretical computer science for the course pipeline.

``families.FAMILIES`` stays the closed set of the practice engine (its frozen blueprints name those versions). This module
adds the later families and gives every family the discipline concepts a student needs, so that a study scope can admit
or refuse it without naming a course, a chapter or a sheet. The level ``bounded`` is admissible here: it is used where the
exact question is undecidable, and the documents state it."""
from __future__ import annotations

from typing import Any

from exampredict.capabilities import fam_contextfree as CF
from exampredict.capabilities import fam_theory as TH
from exampredict.capabilities.families import FAMILIES, Family
from exampredict.capabilities.tasks import Notation, TaskInstance

ADMISSIBLE = ("exact", "bounded", "template_certified")
VARIABLE_PARTS = ("closure_regular", "closure_contextfree", "language_classify")      # families whose number of parts follows the points


def _f(name: str, mod: Any, build: Any, check: Any, caps: tuple[str, ...], level: str, points: tuple[tuple[str, int], ...]) -> Family:
    return Family(name, mod.VERSION, build, check, caps, level, tuple(m for m, _ in points), sum(p for _, p in points), points)


EXTENDED: dict[str, Family] = {f.name: f for f in (
    _f("cyk_table", CF, CF.build_cyk, CF.check_cyk, ("grammar.context_free",), "exact", (("cyk_table", 10),)),
    _f("cyk_pda", CF, CF.build_cyk_pda, CF.check_cyk_pda, ("grammar.context_free", "automata.pushdown"), "exact",
       (("cyk_table", 5), ("leftmost_derivation", 2), ("pda_construct", 5), ("pda_configurations", 4))),
    _f("cfg_to_cnf", CF, CF.build_cnf, CF.check_cnf, ("grammar.context_free",), "exact", (("cnf_convert", 8),)),
    _f("cfg_design_pda", CF, CF.build_design, CF.check_design, ("grammar.context_free_design", "automata.pushdown"), "bounded",
       (("cfg_design", 5), ("leftmost_derivation", 2), ("pda_construct", 4), ("pda_configurations", 4))),
    _f("dpda_design", CF, CF.build_dpda, CF.check_dpda, ("automata.pushdown",), "bounded", (("dpda_construct", 8), ("pda_configurations", 3))),
    _f("cfg_ambiguity", CF, CF.build_ambiguity, CF.check_ambiguity, ("grammar.context_free",), "exact", (("cfg_ambiguity", 5),)),
    _f("pumping_cf", CF, CF.build_pumping_cf, CF.check_pumping_cf, ("proof.non_regularity",), "template_certified", (("pumping_lemma_cf", 10),)),
    _f("closure_regular", TH, TH.build_closure_reg, TH._check_statements, ("proof.general",), "template_certified", (("closure_reasoning", 8),)),
    _f("closure_contextfree", TH, TH.build_closure_cf, TH._check_statements, ("proof.general",), "template_certified", (("closure_reasoning_cf", 8),)),
    _f("closure_nonregular", TH, TH.build_closure_nonreg, TH.check_closure_nonreg, ("proof.non_regularity",), "template_certified",
       (("closure_nonregularity", 6),)),
    _f("product_automaton", TH, TH.build_product, TH.check_product, ("automata.finite",), "exact", (("product_construct", 6),)),
    _f("decision_problems", TH, TH.build_decision, TH.check_decision, ("automata.finite",), "exact",
       (("decision_finiteness", 3), ("decision_equivalence", 4))),
    _f("dfa_analysis", TH, TH.build_analysis, TH.check_analysis, ("automata.finite", "automata.minimization"), "exact",
       (("language_words", 2), ("describe_language", 3), ("minimality_check", 4))),
    _f("pumping_satisfy", TH, TH.build_decompose, TH.check_decompose, ("automata.finite",), "exact", (("pumping_constant", 2), ("pumping_decompose", 4))),
    _f("language_classify", TH, TH.build_classify, TH.check_classify, ("proof.general",), "template_certified", (("language_classify", 6),)),
    _f("relation_classes", TH, TH.build_classes, TH.check_classes, ("sets.finite_structures",), "exact",
       (("equivalence_proof", 3), ("equivalence_classes", 3))),
    _f("function_properties", TH, TH.build_functions, TH.check_functions, ("sets.finite_structures",), "template_certified", (("function_properties", 6),)),
    _f("quantified_statements", TH, TH.build_quantified, TH.check_quantified, ("logic.propositional",), "exact",
       (("quantifier_truth", 3), ("quantifier_negation", 2))),
)}
ALL: dict[str, Family] = {**FAMILIES, **EXTENDED}

# Every concept that the statement or the expected solution uses.
CONCEPTS: dict[str, tuple[str, ...]] = {
    "logic_equivalence": ("propositional_logic",), "quantified_statements": ("quantifiers",),
    "set_operations": ("sets",), "relation_closure": ("relations", "equivalence_relations"),
    "relation_classes": ("equivalence_relations",), "function_properties": ("functions",),
    "language_concat": ("formal_languages",), "landau_order": ("asymptotics",),
    "nfa_chain": ("formal_languages", "nfa", "subset_construction", "regular_grammars", "regular_expressions"),
    "grammar_to_dfa": ("formal_languages", "grammars", "regular_grammars", "nfa", "subset_construction"),
    "dfa_design": ("formal_languages", "dfa", "regular_expressions"),
    "language_chain": ("formal_languages", "dfa", "regular_expressions", "regular_grammars", "myhill_nerode"),
    "regex_simplify": ("regular_expressions",), "dfa_minimize": ("dfa", "minimization", "myhill_nerode"),
    "dfa_analysis": ("formal_languages", "dfa", "minimization"), "product_automaton": ("dfa", "regular_closure"),
    "decision_problems": ("dfa", "regular_decision_problems"), "pumping_proof": ("formal_languages", "pumping_regular"),
    "pumping_satisfy": ("dfa", "pumping_regular"), "myhill_nerode_proof": ("formal_languages", "myhill_nerode"),
    "closure_regular": ("formal_languages", "regular_closure"), "closure_nonregular": ("formal_languages", "regular_closure"),
    "language_classify": ("formal_languages", "grammars", "pumping_regular", "context_free_grammars", "pumping_context_free"),
    "cyk_table": ("context_free_grammars", "normal_form", "cyk"), "cfg_to_cnf": ("context_free_grammars", "normal_form"),
    "cyk_pda": ("context_free_grammars", "derivation_trees", "normal_form", "cyk", "pushdown_automata"),
    "cfg_design_pda": ("context_free_grammars", "derivation_trees", "pushdown_automata"),
    "dpda_design": ("context_free_grammars", "pushdown_automata", "deterministic_pushdown"),
    "cfg_ambiguity": ("context_free_grammars", "derivation_trees"), "pumping_cf": ("context_free_grammars", "pumping_context_free"),
    "closure_contextfree": ("context_free_grammars", "context_free_closure", "pumping_context_free"),
}
if set(CONCEPTS) != set(ALL):
    raise RuntimeError(f"families without concepts: {set(ALL) ^ set(CONCEPTS)}")


def all_concepts() -> set[str]:
    return {c for cs in CONCEPTS.values() for c in cs}


def fingerprints(family: str, sem: dict[str, Any]) -> set:
    """Originality fingerprints, recomputed from the semantic objects."""
    if family in FAMILIES:
        from exampredict.course.practice.originality import instance_fingerprints
        return instance_fingerprints(family, sem)
    return (CF if EXTENDED[family].build.__module__ == CF.__name__ else TH).fingerprints(family, sem)


def language_words(entry: dict[str, Any]) -> set:
    """Fingerprints of a context-free corpus entry: a grammar or one of the template languages."""
    if entry["kind"] == "grammar":
        from exampredict.capabilities import cfg
        return CF.grammar_fingerprint(cfg.from_dict(entry["grammar"]))
    s = CF.language_spec(entry["language"], int(entry["k"]), int(entry["m"]), tuple(entry.get("letters") or "abc"))
    return CF.words_fingerprint(s["member"], s["ab"])


def corpus_entries(raw: dict[str, Any], alphabets: list[tuple[str, ...]]) -> dict[Any, str]:
    """Known tasks of a private corpus file -> entry id."""
    from exampredict.course.practice import originality

    new = [e for e in raw["entries"] if e["kind"] in ("grammar", "language", "triple")]
    old = [e for e in raw["entries"] if e not in new]
    out: dict[Any, str] = originality.corpus_fingerprints({**raw, "entries": old}, alphabets) if old else {}
    for e in new:
        fps = fingerprints("pumping_cf", {"triple": {"letters": ["a", "b", "c"], "coeff": e["coeff"]}}) if e["kind"] == "triple" else language_words(e)
        for f in fps:
            out.setdefault(f, e["id"])
    return out


__all__ = ["ADMISSIBLE", "ALL", "CONCEPTS", "EXTENDED", "Notation", "TaskInstance", "VARIABLE_PARTS", "all_concepts", "corpus_entries", "fingerprints", "language_words"]
