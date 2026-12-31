"""Task families for digital logic and simple processors: a second closed registry next to :mod:`..extended`.

Three layers keep construction and checking apart: ``fam_*`` builds a task from structured objects, ``draw`` turns circuits,
maps and signals into a fixed drawing language, and ``reader`` with ``check_*`` recovers everything from the printed LaTeX and
decides it with other algorithms. Every family of this registry has the level ``exact``: the claims are finite and are decided
completely for the printed instance. Wording, readability for a person and marking stay outside of that level."""
from __future__ import annotations

import itertools
import struct
from fractions import Fraction
from typing import Any

from exampredict.capabilities.digital import (check_boolean, check_networks, check_numbers, check_processor, check_sequential, fam_boolean, fam_networks,
                                              fam_numbers, fam_processor, fam_sequential)
from exampredict.capabilities.digital.base import VERSION
from exampredict.capabilities.digital.expr import func_key, table, tex
from exampredict.capabilities.families import Family

ADMISSIBLE = ("exact",)
VARIABLE_PARTS: tuple[str, ...] = ()
_BUILD = {**fam_numbers.BUILD, **fam_boolean.BUILD, **fam_networks.BUILD, **fam_sequential.BUILD, **fam_processor.BUILD}
_CHECK = {**check_numbers.CHECK, **check_boolean.CHECK, **check_networks.CHECK, **check_sequential.CHECK, **check_processor.CHECK}

# family -> (default points per method, concepts that the statement or the expected solution uses)
_TABLE: dict[str, tuple[dict[str, int], tuple[str, ...]]] = {
    "number_table": ({"number_table": 6}, ("number_systems",)),
    "number_base": ({"number_base": 4, "number_grouping": 2}, ("number_systems",)),
    "signed_table": ({"value_range": 2, "signed_table": 4}, ("signed_formats",)),
    "complement_addition": ({"complement_addition": 6}, ("signed_formats", "complement_arithmetic")),
    "ieee_decode": ({"ieee_decode": 6}, ("number_systems", "floating_point", "ieee754")),
    "ieee_encode": ({"ieee_encode": 6, "number_grouping": 2}, ("number_systems", "floating_point", "ieee754")),
    "float_format": ({"float_decode": 2, "float_range": 3, "float_encode": 3}, ("floating_point",)),
    "float_add": ({"float_add": 6}, ("floating_point",)),
    "truth_table": ({"truth_table": 4, "tautology": 2}, ("boolean_functions", "derived_operators")),
    "bitmask": ({"bitmask": 3, "bitwise_evaluate": 2}, ("number_systems", "bitwise_operations")),
    "operator_properties": ({"op_commutative": 2, "op_associative": 4}, ("boolean_functions", "boolean_laws", "derived_operators")),
    "simplify_term": ({"simplify": 5}, ("boolean_laws", "derived_operators")),
    "prove_identity": ({"identity_proof": 4, "identity_refute": 4}, ("boolean_functions", "boolean_laws", "derived_operators")),
    "rewrite_operators": ({"rewrite_nand_nor": 4, "rewrite_implication": 3}, ("boolean_laws", "derived_operators")),
    "operator_system": ({"operator_complete": 4, "operator_incomplete": 2}, ("boolean_laws", "derived_operators", "operator_systems")),
    "canonical_forms": ({"canonical_dnf": 3, "canonical_knf": 3}, ("boolean_functions", "normal_forms")),
    "kv_minimize": ({"kv_dnf": 4, "kv_knf": 4}, ("normal_forms", "kv_diagrams")),
    "kv_dontcare": ({"kv_dontcare": 4, "kv_savings": 2}, ("normal_forms", "kv_diagrams", "dont_cares")),
    "kv_formula": ({"kv_fill": 3, "kv_dnf": 3}, ("normal_forms", "kv_diagrams", "derived_operators")),
    "kv_implicants": ({"kv_primes": 4, "kv_unique": 2}, ("normal_forms", "kv_diagrams")),
    "circuit_analysis": ({"circuit_formula": 3, "circuit_table": 3, "circuit_simplify": 2}, ("logic_gates", "boolean_functions", "normal_forms", "derived_operators")),
    "circuit_design": ({"design_table": 3, "kv_dnf": 4, "design_circuit": 3}, ("logic_gates", "network_design", "kv_diagrams", "normal_forms")),
    "circuit_equivalence": ({"circuit_equivalence": 6}, ("logic_gates", "boolean_functions", "derived_operators")),
    "network_rewrite": ({"circuit_formula": 2, "network_rewrite": 4}, ("logic_gates", "network_design", "boolean_laws", "derived_operators")),
    "mux_function": ({"mux_realise": 6, "mux_formula": 2}, ("multiplexers", "derived_operators")),
    "decoder_pla": ({"decoder_realise": 3, "pla_table": 4}, ("demultiplexers", "programmable_logic", "normal_forms")),
    "adder_cell": ({"adder_table": 3, "adder_equations": 3, "ripple_delay": 3}, ("adders", "normal_forms", "kv_diagrams", "derived_operators")),
    "alu_control": ({"alu_function": 4, "alu_control": 4}, ("arithmetic_unit", "adders", "complement_arithmetic", "derived_operators")),
    "comparator": ({"comparator_function": 4, "comparator_cascade": 4}, ("comparators", "normal_forms", "kv_diagrams")),
    "flipflop_timing": ({"flipflop_identify": 2, "flipflop_timing": 6}, ("latches", "flip_flops", "timing_diagrams")),
    "flipflop_analysis": ({"excitation_read": 2, "characteristic_table": 4, "cell_function": 2}, ("flip_flops", "logic_gates")),
    "flipflop_conversion": ({"excitation_table": 4, "excitation_equation": 4}, ("flip_flops", "logic_gates", "kv_diagrams", "normal_forms", "dont_cares")),
    "sequential_analysis": ({"state_functions": 2, "transition_table": 3, "state_graph": 3, "moore_mealy": 2}, ("flip_flops", "logic_gates", "state_machines", "moore_mealy")),
    "state_synthesis": ({"transition_table": 4, "state_equations": 5}, ("flip_flops", "state_machines", "kv_diagrams", "normal_forms")),
    "automaton_io": ({"automaton_output": 4, "automaton_reach": 2}, ("state_machines", "moore_mealy")),
    "counter_design": ({"counter_table": 4, "counter_equations": 6}, ("counters", "flip_flops", "kv_diagrams", "normal_forms", "dont_cares")),
    "counter_analysis": ({"state_functions": 2, "counter_table": 4, "counter_sequence": 2}, ("counters", "flip_flops", "logic_gates")),
    "shift_register": ({"shift_sequence": 6, "shift_fixed_point": 2}, ("shift_registers", "flip_flops", "derived_operators")),
    "cpu_trace": ({"cpu_trace": 6, "cpu_function": 2, "cpu_substitute": 1}, ("processor_programs", "complement_arithmetic")),
    "cpu_flags": ({"cpu_flags": 4, "cpu_jumps": 3}, ("processor_programs", "processor_control")),
    "cpu_control": ({"cpu_control": 5, "cpu_control_logic": 2}, ("processor_programs", "processor_control")),
}
if not set(_TABLE) == set(_BUILD) == set(_CHECK):
    raise RuntimeError(f"incomplete registry: {set(_TABLE) ^ set(_BUILD) ^ set(_CHECK)}")
ALL: dict[str, Family] = {n: Family(n, VERSION, _BUILD[n], _CHECK[n], ("digital",), "exact", tuple(m), sum(m.values()), tuple(m.items())) for n, (m, _) in _TABLE.items()}
CONCEPTS: dict[str, tuple[str, ...]] = {n: c for n, (_, c) in _TABLE.items()}


def all_concepts() -> set[str]:
    return {c for cs in CONCEPTS.values() for c in cs}


def _t(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _t(v) for k, v in x.items()}
    return tuple(_t(y) for y in x) if isinstance(x, (list, tuple)) else x


def fingerprints(family: str, sem: dict[str, Any]) -> set:
    """Originality keys, recomputed from the structured objects. Standard blocks with few variants (adder, operator, register of
    control signals) carry their parameters; the same block may return in another paper with other numbers."""
    s = {k: _t(v) for k, v in sem.items()}
    if family in ("simplify_term", "prove_identity"):
        return {("formula", tex(s["term"]))} | ({("formula", tex(s["x"]))} if "x" in s else set())
    if family == "number_table":
        return {("numbers", tuple(sorted(r["value"] for r in s["rows"])))}
    if family == "truth_table":
        return {("formula", tex(s["f"]))}
    if family in ("ieee_decode", "ieee_encode"):
        w = s["word"] if "word" in s else int.from_bytes(struct.pack(">f", float(Fraction(s["num"], s["den"]))), "big")
        return {("ieee", w)}
    if family in ("canonical_forms", "kv_minimize", "kv_dontcare", "kv_implicants", "circuit_design", "mux_function"):
        return {func_key(s["table"], len(s["names"]))}
    if family in ("kv_formula", "circuit_analysis", "network_rewrite"):
        return {func_key(table(s["term"], s["names"]), len(s["names"]))}
    if family == "circuit_equivalence":
        return {func_key(table(s["u"], s["names"]), 3)}
    if family == "rewrite_operators":
        return {func_key(table(s["f"], s["names"]), 3)}
    if family == "decoder_pla":
        return {func_key(s["f"], 3), func_key(s["g"], 3)}
    if family in ("flipflop_analysis", "flipflop_conversion"):
        t = s["table"]
        return {("char", min(t, tuple(t[i] for i in (0, 1, 4, 5, 2, 3, 6, 7))))}
    if family == "sequential_analysis":
        return {("machine", s["q1"], s["q0"])}
    if family in ("state_synthesis", "automaton_io"):
        return {("machine", s["machine"])}
    if family == "counter_design":
        return {("cycle", s["sequence"])}
    if family == "counter_analysis":
        return {("map", s["next"], s["kind"])}
    if family == "shift_register":
        return {("lfsr", s["n"], s["taps"], s["op"], s["start"])}
    if family == "flipflop_timing":
        return {("signals", tuple((k, v) for k, v in sorted(s["signals"].items()) if k != "clk"))}
    if family == "cpu_trace":
        return {fam_processor.program_key(list(s["program"]), {int(k): v for k, v in s["memory"].items()})}
    return {(family, _t(sorted(s.items())))}


def corpus_entries(raw: dict[str, Any], alphabets: list[tuple[str, ...]]) -> dict[Any, str]:
    """Known tasks of a private corpus file -> entry id."""
    out: dict[Any, str] = {}
    for e in raw["entries"]:
        k = e["kind"]
        if k == "function":
            f: Any = func_key(e["table"], int(e["variables"]))
        elif k == "ieee":
            f = ("ieee", int(e["word"], 16) if isinstance(e["word"], str) else int(e["word"]))
        elif k == "formula":
            f = ("formula", e["tex"])
        elif k in ("cycle", "machine"):
            f = (k, _t(e["value"]))
        elif k == "program":                                        # a known listing stays known with every start value
            prog = [(str(a), str(b), int(n)) for a, b, n in e["program"]]
            cells = sorted({n for _, m, n in prog if m == "()"})
            for r in range(3):
                for cs in itertools.combinations(cells, r):
                    for vs in itertools.product(range(16), repeat=r):
                        out.setdefault(fam_processor.program_key(prog, dict(zip(cs, vs))), e["id"])
            continue
        else:
            raise ValueError(f"{e.get('id')}: unknown kind {k}")
        out.setdefault(f, e["id"])
    return out


__all__ = ["ADMISSIBLE", "ALL", "CONCEPTS", "VARIABLE_PARTS", "all_concepts", "corpus_entries", "fingerprints"]
