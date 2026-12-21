"""Registry of implemented task families (PYE P2): name -> builder, independent checker, capability ids,
the validation level the checker establishes and the methods (part ids) a family can produce.

A course maps its topics to methods in private course data; this registry is discipline-level only."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from exampredict.capabilities import fam_automata as FA
from exampredict.capabilities import fam_foundations as FF
from exampredict.capabilities import fam_language as FL
from exampredict.capabilities import fam_proofs as FP
from exampredict.capabilities import fam_regular as FR


@dataclass(frozen=True)
class Family:
    name: str
    version: str
    build: Callable
    check: Callable
    capabilities: tuple[str, ...]
    level: str
    methods: tuple[str, ...]
    default_points: int
    method_points: tuple[tuple[str, int], ...] = ()     # default points per method (planning)

    def __post_init__(self) -> None:
        if self.method_points and sum(v for _, v in self.method_points) != self.default_points:
            raise ValueError(f"{self.name}: method points do not sum to the default points")
        if self.method_points and {m for m, _ in self.method_points} != set(self.methods):
            raise ValueError(f"{self.name}: method points must cover exactly the methods")


FAMILIES: dict[str, Family] = {f.name: f for f in (
    Family("nfa_chain", FA.VERSION, FA.build_nfa_chain, FA.check_nfa_chain,
           ("automata.finite", "grammar.regular", "regex.regular_expressions"), "exact",
           ("nfa_nondeterminism", "nfa_membership", "subset_construction", "dfa_to_regular_grammar",
            "grammar_derivation", "regex_construct"), 24,
           (("nfa_nondeterminism", 2), ("nfa_membership", 3), ("subset_construction", 8), ("dfa_to_regular_grammar", 4), ("grammar_derivation", 2), ("regex_construct", 5))),
    Family("dfa_minimize", FA.VERSION, FA.build_min, FA.check_min,
           ("automata.minimization", "languages.myhill_nerode"), "exact",
           ("dfa_minimize_table", "dfa_minimize_quotient", "myhill_nerode_classes"), 14,
           (("dfa_minimize_table", 6), ("dfa_minimize_quotient", 4), ("myhill_nerode_classes", 4))),
    Family("pumping_proof", FP.VERSION, FP.build_pumping, FP.check_pumping, ("proof.non_regularity",),
           "template_certified", ("pumping_lemma_proof",), 10,
           (("pumping_lemma_proof", 10),)),
    Family("myhill_nerode_proof", FP.VERSION, FP.build_mn, FP.check_mn,
           ("languages.myhill_nerode", "proof.non_regularity"), "template_certified", ("myhill_nerode_proof",), 10,
           (("myhill_nerode_proof", 10),)),
    Family("logic_equivalence", FF.VERSION, FF.build_logic, FF.check_logic, ("logic.propositional",), "exact",
           ("truth_table_equivalence",), 6,
           (("truth_table_equivalence", 6),)),
    Family("relation_closure", FF.VERSION, FF.build_relation, FF.check_relation, ("sets.finite_structures",),
           "exact", ("relation_properties", "equivalence_closure"), 6,
           (("relation_properties", 3), ("equivalence_closure", 3))),
    Family("set_operations", FF.VERSION, FF.build_sets, FF.check_sets, ("sets.finite_structures",), "exact",
           ("set_operations", "cartesian_product", "power_set"), 6,
           (("set_operations", 3), ("cartesian_product", 2), ("power_set", 1))),
    Family("language_concat", FF.VERSION, FF.build_concat, FF.check_concat, ("languages.word_operations",),
           "exact", ("language_concatenation", "kleene_plus"), 4,
           (("language_concatenation", 3), ("kleene_plus", 1))),
    Family("landau_order", FF.VERSION, FF.build_landau, FF.check_landau, ("asymptotics.landau",), "exact",
           ("landau_simplify", "landau_order"), 5,
           (("landau_simplify", 3), ("landau_order", 2))),
    Family("grammar_to_dfa", FR.VERSION, FR.build_grammar_to_dfa, FR.check_grammar_to_dfa,
           ("grammar.regular", "automata.finite"), "exact",
           ("chomsky_type", "grammar_derivation", "regular_grammar_to_nfa", "subset_construction"), 15,
           (("chomsky_type", 2), ("grammar_derivation", 2), ("regular_grammar_to_nfa", 4), ("subset_construction", 7))),
    Family("dfa_design", FR.VERSION, FR.build_dfa_design, FR.check_dfa_design,
           ("automata.finite", "regex.regular_expressions"), "exact",
           ("language_words", "dfa_construct", "regex_construct"), 11,
           (("language_words", 2), ("dfa_construct", 5), ("regex_construct", 4))),
    Family("regex_simplify", FR.VERSION, FR.build_regex_simplify, FR.check_regex_simplify,
           ("regex.regular_expressions",), "exact", ("regex_simplify",), 4,
           (("regex_simplify", 4),)),
    Family("language_chain", FL.VERSION, FL.build_language_chain, FL.check_language_chain,
           ("regex.regular_expressions", "automata.finite", "grammar.regular", "languages.myhill_nerode"), "exact",
           ("regex_construct", "dfa_construct", "dfa_to_regular_grammar", "rl_inequivalent_words",
            "rl_equivalent_words"), 20,
           (("regex_construct", 4), ("dfa_construct", 5), ("dfa_to_regular_grammar", 4), ("rl_inequivalent_words", 4),
            ("rl_equivalent_words", 3))),
)}


def get(name: str) -> Family:
    return FAMILIES[name]
