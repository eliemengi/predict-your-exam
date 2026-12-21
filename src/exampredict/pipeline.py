"""End-to-end ingestion pipeline: inventory -> page extraction -> segmentation -> validation.

All outputs go to data/ (git-ignored). Originals are read-only inputs.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from exampredict import dedup
from exampredict.annotation import check_coverage, load_annotation, load_taxonomy, subtask_ref
from exampredict.config import Settings
from exampredict.extract import pdf_text
from exampredict.ingest import inventory
from exampredict.segment import exam as exam_seg
from exampredict.segment import exercises as ex_seg

EXERCISE_SERIES = {
    "exercise_sheet": "regular",
    "exercise_supplementary": "supplementary",
    "exercise_solution": "solution",
    "legacy_chapter_exercise": "legacy_chapter",
    "legacy_chapter_solution": "legacy_chapter_solution",
}


def pages_path(settings: Settings, sha256: str) -> Path:
    return settings.interim_dir / "pages" / f"{sha256}.json"


def extract_pages(settings: Settings, entry: inventory.ManifestEntry, force: bool = False) -> list[dict[str, Any]]:
    out = pages_path(settings, entry.sha256)
    if out.exists() and not force:
        return json.loads(out.read_text(encoding="utf-8"))
    doc = pdf_text.open_pdf(Path(entry.local_path))
    try:
        pages = [asdict(p) for p in pdf_text.extract_document(doc)]
    finally:
        doc.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    return pages


def run(settings: Settings, force_extract: bool = False) -> dict[str, Any]:
    entries = inventory.build_manifest(settings.source_dir, settings.raw_dir)
    inventory.write_manifest(entries, settings.manifest_path)
    from exampredict.annotation_store import archive_interim

    archive_interim(settings, settings.manifest_path)

    page_cache: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        if e.doc_type != "unsupported" and e.duplicate_of is None:
            page_cache[e.sha256] = extract_pages(settings, e, force_extract)

    def plain(e: inventory.ManifestEntry) -> list[tuple[int, str]]:
        return [(p["page_no"], p["text_plain"]) for p in page_cache[e.sha256]]

    exams, exercises, lectures, flags = [], [], [], []
    for e in entries:
        if e.duplicate_of:
            flags.append({"doc_key": e.doc_key, "kind": "exact_duplicate", "severity": "info",
                          "message": f"identical bytes to {e.duplicate_of}"})
            continue
        if e.doc_type in ("exam_midterm", "exam_final"):
            rec = exam_seg.parse_exam(e.doc_key, e.doc_type, plain(e))
            exams.append(rec.to_dict())
        elif e.doc_type in EXERCISE_SERIES:
            recs, warns = ex_seg.segment_exercises(e.doc_key, EXERCISE_SERIES[e.doc_type], plain(e))
            exercises += [r.to_dict() for r in recs]
            flags += [{"doc_key": e.doc_key, "kind": "exercise_segmentation", "severity": "warning", "message": w}
                      for w in warns]
        elif e.doc_type == "lecture_slides":
            lectures += [u.to_dict() for u in ex_seg.segment_lecture_units(e.doc_key, plain(e))]
        for p in page_cache.get(e.sha256, []):
            if p["flags"].get("empty"):
                flags.append({"doc_key": e.doc_key, "page_no": p["page_no"], "kind": "empty_page",
                              "severity": "info", "message": "page has no extractable text"})
            elif p["flags"].get("needs_review"):
                flags.append({"doc_key": e.doc_key, "page_no": p["page_no"], "kind": "extraction_ambiguity",
                              "severity": "warning",
                              "message": ", ".join(f"{k}={v}" for k, v in p["flags"].items()
                                                   if k in ("large_delimiter_glyphs", "unmapped_private_glyphs",
                                                            "control_glyphs",
                                                            "replacement_chars", "orphan_script_lines") and v)})

    # near duplicates: legacy chapter exercises vs current weekly exercises
    current = [x for x in exercises if x["series"] in ("regular", "supplementary")]
    legacy = [x for x in exercises if x["series"] == "legacy_chapter"]
    near = [{"left": _ex_id(current[m.left]), "right": _ex_id(legacy[m.right]), "score": round(m.score, 4),
             "method": "char5_tfidf_cosine"}
            for m in dedup.best_matches([c["text"] for c in current], [lg["text"] for lg in legacy])]

    annotations = validate_annotations(settings, exams)

    result = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "exams": exams,
        "exercises": exercises,
        "lecture_units": lectures,
        "near_duplicates": near,
        "annotations": annotations,
        "flags": flags,
    }
    out = settings.interim_dir / "segments.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    from exampredict.annotation_store import archive_interim

    archive_interim(settings, out)            # snapshots pin segments by sha256 (reproducibility)
    return result


def _ex_id(x: dict[str, Any]) -> str:
    return f"{x['doc_key']}#{x['unit_kind']}{x['unit_no']}.{x['number']}"


def validate_annotations(settings: Settings, exams: list[dict[str, Any]]) -> dict[str, Any]:
    tax = load_taxonomy()
    ann_dir = settings.annotations_dir / tax.taxonomy_id
    by_key = {x["exam_key"]: x for x in exams}
    report: dict[str, Any] = {}
    for path in sorted(ann_dir.glob("*.yaml")) if ann_dir.exists() else []:
        ann = load_annotation(path, tax)
        errs = list(ann.errors)
        exam = by_key.get(ann.exam_key)
        if exam is None:
            errs.append("no segmented exam with this key")
        else:
            if exam["doc_key"] != ann.source_doc_key:
                errs.append(f"source mismatch: {ann.source_doc_key} vs {exam['doc_key']}")
            refs = [subtask_ref(t["number"], s["label"]) for t in exam["tasks"] for s in t["subtasks"]
                    if not s["is_bonus"]]
            errs += check_coverage(ann, refs)
        report[ann.exam_key] = {
            "file": path.name, "status": ann.status, "n_items": len(ann.items),
            "n_verified": sum(i.status == "verified" for i in ann.items.values()),
            "errors": errs, "valid": not errs,
        }
    return report
