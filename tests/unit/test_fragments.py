"""Module-agnostic fragments (synthetic texts only; no document content)."""
from __future__ import annotations

import dataclasses

import pytest

from exampredict.fragments import (
    DocumentSection,
    FragmentError,
    exam_events,
    groups,
    make_fragment,
    mask_numbers,
    near_duplicates,
)

EX1 = DocumentSection("doc_exam_1", "MOD-A", "exam", (2,), exam_id="mod_a_2025_ss")
EX2 = DocumentSection("doc_exam_2", "MOD-A", "exam", (3,), exam_id="mod_a_2026_ss")
SHEET = DocumentSection("doc_sheet_4", "MOD-A", "exercise", (1,))
NOTES = DocumentSection("doc_notes", "MOD-A", "lecture_note", (17,))
OTHER = DocumentSection("doc_ti_1", "MOD-TI", "exam", (1,), exam_id="ti_2025_ws")

T1 = "Compute the greatest common divisor of 90 and 42 and a linear combination of both arguments."
T1B = "Compute the greatest common divisor of 77 and 35 and a linear combination of both arguments."
T2 = "Convert 0x3F and 0b101101 to decimal and add them in two's complement with 8 bits."
T2B = "Convert 0x7A and 0b110011 to decimal and add them in two's complement with 8 bits."
T3 = "Decide whether the given relation on the set is reflexive symmetric and transitive."


def test_number_masking_covers_decimal_hex_binary_and_suffixes():
    assert mask_numbers("x = 12, y = 3.5, z = 0x1F, w = 0b1010, v = 1011b, u = 3Fh") == \
        "x = #, y = #, z = #, w = #, v = #, u = #"
    assert mask_numbers(T2) == mask_numbers(T2B)


def test_fragments_store_hashes_only():
    f = make_fragment("f1", EX1, T1, label="Aufgabe 2 (a)")
    stored = " ".join(str(v) for v in dataclasses.asdict(f).values())
    assert "greatest" not in stored and "divisor" not in stored and len(f.text_sha256) == 64


def test_near_duplicates_with_changed_numbers_and_module_separation():
    fs = [make_fragment("a", EX1, T1), make_fragment("b", SHEET, T1B), make_fragment("c", EX2, T3),
          make_fragment("d", OTHER, T1)]
    pairs = near_duplicates(fs)
    assert [(p["a"], p["b"], p["kind"]) for p in pairs] == [("a", "b", "numbers_changed")]   # TI not mixed in
    assert any(p["b"] == "d" for p in near_duplicates(fs, same_module_only=False))


def test_fragments_never_create_exam_events():
    fs = [make_fragment("a", EX1, T1), make_fragment("a_copy", EX1, T1),           # copy inside one exam
          make_fragment("b", SHEET, T1B), make_fragment("n", NOTES, T1B),           # exercise / notes evidence
          make_fragment("s", SHEET, T2), make_fragment("s2", NOTES, T2B)]           # no exam at all
    ev = exam_events(fs)
    assert list(ev.values()) == [{"mod_a_2025_ss"}]                                 # one event, copies count once
    g = next(g for g in groups(fs) if "a" in g["members"])
    assert g["linked_evidence"] == ["b", "n"] and g["exam_events"] == ["mod_a_2025_ss"]
    assert all(not x["exam_events"] for x in groups(fs) if "s" in x["members"])


def test_invalid_sections_and_ids_are_rejected():
    with pytest.raises(FragmentError):
        DocumentSection("d", "M", "exercise", exam_id="x")                          # exam id on a non-exam
    with pytest.raises(FragmentError):
        DocumentSection("d", "M", "exam")                                           # exam without id
    with pytest.raises(FragmentError):
        DocumentSection("d/../x", "M", "slide")
    with pytest.raises(FragmentError):
        make_fragment("f", SHEET, "   ")
    with pytest.raises(FragmentError):
        groups([make_fragment("f", SHEET, T1), make_fragment("f", SHEET, T3)])
