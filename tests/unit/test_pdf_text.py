# Synthetic example documents and exam records.
import pymupdf

from exampredict.extract import pdf_text, security
from exampredict.ingest.classify import classify


def test_tex_umlauts_are_composed():
    text, n = pdf_text.fix_tex_umlauts("f¨ur Klausurb¨ogen ¨Anderung")
    assert text == "für Klausurbögen Änderung" and n == 3


def test_control_chars_masked_not_dropped():
    text, n = pdf_text.mask_control_chars("a\x00b\x01c\n")
    assert text == "a�b�c\n" and n == 2


def _pdf_with_scripts() -> pymupdf.Document:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "3X", fontsize=11)
    page.insert_text((86, 95), "5", fontsize=7)      # raised, smaller -> exponent
    page.insert_text((100, 100), "+ 1 in Z", fontsize=11)
    page.insert_text((140, 102), "5", fontsize=7)    # lowered, smaller -> index
    return doc


def test_super_and_subscripts_marked():
    p = pdf_text.extract_page(_pdf_with_scripts()[0])
    assert "^{5}" in p.text_math and "_{5}" in p.text_math
    assert p.flags["superscripts"] == 1 and p.flags["subscripts"] == 1


def test_security_scan_flags_javascript():
    doc = pymupdf.open()
    doc.new_page()
    xref = doc.get_new_xref()
    doc.update_object(xref, "<< /Type /Action /S /JavaScript /JS (app.alert(1)) >>")
    scan = security.scan(doc)
    assert scan["risky"] and scan["findings"]["javascript"] >= 1


def test_clean_pdf_not_risky():
    assert not security.scan(_pdf_with_scripts())["risky"]


def test_classification_rules():
    assert classify("Midterm (Zweittermin)\nSS 2026", "demo-midterm.pdf").doc_type == "exam_midterm"
    assert classify("Übungen zu Woche 3: Lösung Stand: x", "demo-Übungen-Lösungen.pdf").doc_type == "exercise_solution"
    assert classify("Übungen zu Woche 3 (Zusatz) Stand: x", "demo-Zusatzübungen.pdf").doc_type == "exercise_supplementary"
    assert classify("Übungen zu Kapitel 2 Stand: x", "Mathe/Übung Lösung/ml_kap2.pdf").doc_type == "legacy_chapter_solution"
    assert classify("Übungen zu Kapitel 2 Stand: x", "Mathe/Übung/kap2.pdf").doc_type == "legacy_chapter_exercise"
    assert classify("random text", "x.pdf").doc_type == "unknown"
