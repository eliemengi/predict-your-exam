"""Personal lecture notes as current-semester evidence (Phase 6.2).

Three capabilities are kept strictly apart:

1. **Autonomous structure scan** (``scan_pdf``): what the application itself can do with a
   handwritten-notes PDF, without external services: page sizes, text layer, raster vs. vector pages,
   ink coverage, blank pages, block proposals from blank-page runs and export-style changes. It does
   NOT read handwriting or mathematics.
2. **Structured extraction** (``data/lecture_notes/extraction/*.yaml``, git-ignored): topics,
   worked examples, proofs, slide photos, duplicates - produced by an AI-assisted *visual* review
   during development (``extraction.method: ai_assisted_visual_review``), never human-verified.
   The application validates and consumes this file; it cannot regenerate it.
3. **Evidence computation** (``topic_evidence``): deterministic per-topic counts for the CURRENT
   semester only (target-row context; never assigned to historical exams), with duplicates
   (slide photos of official slides, exercise solutions, blackboard photos, recaps) grouped so
   repeated copies are not counted as independent evidence. Page counts are never used as
   emphasis.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from exampredict.annotation import Taxonomy
from exampredict.config import Settings

SCHEMA_VERSION = 1
EVIDENCE_VERSION = 1   # bump when topic_evidence changes its definitions
KINDS = {"definition", "theorem", "proof", "worked_example", "counterexample", "slide_photo", "blackboard_photo",
         "exercise_solution", "in_class_task", "summary", "recap", "scratch", "remark"}
DUP_RELS = {"photo_of_official_slide", "repeats_exercise", "same_as_notes", "recap_of"}
METHODS = {"ai_assisted_visual_review", "human_transcription"}
UNCERTAINTY = {"low", "medium", "high"}
# kinds that are copies of other material by construction (never independent evidence)
COPY_KINDS = {"slide_photo", "blackboard_photo", "summary", "recap"}
_EX_REF = re.compile(r"^(regular|supplementary):(\d+)\.(\d+)$")
_EID = re.compile(r"^E\d{3,4}$")


class NotesError(ValueError):
    pass


# --------------------------------------------------------------------------- 1. autonomous scan
def scan_pdf(path: Path, dpi: int = 40, ink_threshold: int = 160, blank_ink: float = 1e-4) -> dict[str, Any]:
    """Deterministic page-level scan (no handwriting recognition)."""
    import numpy as np
    import pymupdf

    doc = pymupdf.open(path)
    try:
        pages = []
        for i, p in enumerate(doc):
            pix = p.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
            a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[:, : pix.width]
            ink = float((a < ink_threshold).mean())
            text = p.get_text().strip()
            n_draw = len(p.get_drawings())
            n_img = len(p.get_images(full=True))
            pages.append({"page": i + 1, "width": round(p.rect.width, 1), "height": round(p.rect.height, 1),
                          "text_chars": len(text), "images": n_img, "drawings": n_draw,
                          "style": "vector" if n_draw > 0 else "raster" if n_img == 1 and not text else "mixed",
                          "ink": round(ink, 5), "blank": ink < blank_ink})
        n = doc.page_count
    finally:
        doc.close()
    return {"page_count": n, "pages": pages, "blank_pages": [p["page"] for p in pages if p["blank"]],
            "text_layer_chars": sum(p["text_chars"] for p in pages),
            "proposed_blocks": propose_blocks(pages),
            "params": {"dpi": dpi, "ink_threshold": ink_threshold, "blank_ink": blank_ink},
            "capability": "structure only: no handwriting or formula recognition"}


def propose_blocks(pages: list[dict[str, Any]]) -> list[list[int]]:
    """Split at the end of every run of blank pages and at changes of export style."""
    blocks, cur = [], []
    for i, p in enumerate(pages):
        if cur and not p["blank"]:
            prev = pages[i - 1]
            if prev["blank"] or (prev["style"] != p["style"] and not prev["blank"]):
                blocks.append([cur[0], cur[-1]])
                cur = []
        cur.append(p["page"])
    if cur:
        blocks.append([cur[0], cur[-1]])
    return blocks


# --------------------------------------------------------------------------- 2. extraction
def load_extraction(path: Path) -> tuple[dict[str, Any], str]:
    blob = path.read_bytes()
    raw = yaml.safe_load(blob.decode("utf-8"))
    if not isinstance(raw, dict) or raw.get("kind") != "lecture_note_extraction":
        raise NotesError(f"{path.name}: not a lecture_note_extraction")
    return raw, hashlib.sha256(blob).hexdigest()


def block_of(raw: dict[str, Any], page: int) -> str | None:
    return next((b["id"] for b in raw["blocks"] if b["pages"][0] <= page <= b["pages"][1]), None)


def validate_extraction(raw: dict[str, Any], taxonomy: Taxonomy, scan: dict[str, Any] | None = None,
                        source_sha256: str | None = None) -> list[str]:
    errs: list[str] = []
    if raw.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"schema_version must be {SCHEMA_VERSION}")
    ex = raw.get("extraction") or {}
    if ex.get("human_verification") is not False:
        errs.append("extraction.human_verification must be false (an extraction is never a verification)")
    if ex.get("method") not in METHODS:
        errs.append(f"extraction.method must be one of {sorted(METHODS)}")
    if ex.get("taxonomy") != f"{taxonomy.taxonomy_id}@{taxonomy.version}":
        errs.append(f"taxonomy mismatch {ex.get('taxonomy')!r}")
    doc = raw.get("document") or {}
    n = int(doc.get("page_count") or 0)
    if source_sha256 is not None and doc.get("sha256") != source_sha256:
        errs.append("document.sha256 does not match the registered source file")
    # every page in exactly one block; blocks ordered and contiguous
    seen: dict[int, str] = {}
    ids = set()
    for b in raw.get("blocks") or []:
        lo, hi = b["pages"]
        if b["id"] in ids:
            errs.append(f"duplicate block id {b['id']}")
        ids.add(b["id"])
        for pg in range(lo, hi + 1):
            if pg in seen:
                errs.append(f"page {pg} in blocks {seen[pg]} and {b['id']}")
            seen[pg] = b["id"]
        if not set(b.get("blank_pages") or []) <= set(range(lo, hi + 1)):
            errs.append(f"{b['id']}: blank pages outside the block")
        for code in b.get("topics") or []:
            if code not in taxonomy.topics:
                errs.append(f"{b['id']}: unknown topic {code}")
        if b.get("lecture_date") and b.get("date_provenance") not in ("owner_confirmed", "document", "inferred"):
            errs.append(f"{b['id']}: lecture_date needs date_provenance owner_confirmed|document|inferred")
    missing = sorted(set(range(1, n + 1)) - set(seen))
    if missing:
        errs.append(f"pages not covered by any block: {missing}")
    blanks = sorted(p for b in raw.get("blocks") or [] for p in b.get("blank_pages") or [])
    if scan is not None:
        if scan["page_count"] != n:
            errs.append(f"page_count {n} != scanned {scan['page_count']}")
        if blanks != scan["blank_pages"]:
            errs.append(f"blank pages differ from the pixel scan: extraction {blanks} vs scan {scan['blank_pages']}")
    eids = set()
    for e in raw.get("evidence") or []:
        eid = str(e.get("id"))
        if not _EID.match(eid) or eid in eids:
            errs.append(f"invalid or duplicate evidence id {eid!r}")
        eids.add(eid)
        if e.get("kind") not in KINDS:
            errs.append(f"{eid}: unknown kind {e.get('kind')!r}")
        if e.get("topic") not in taxonomy.topics:
            errs.append(f"{eid}: unknown topic {e.get('topic')!r}")
        pages = e.get("pages") or []
        if not pages or any(not 1 <= p <= n for p in pages):
            errs.append(f"{eid}: pages {pages} out of range")
        elif any(p in blanks for p in pages):
            errs.append(f"{eid}: evidence on a blank page")
        elif len({block_of(raw, p) for p in pages}) != 1:
            errs.append(f"{eid}: pages span several blocks")
        if e.get("uncertainty", "low") not in UNCERTAINTY:
            errs.append(f"{eid}: invalid uncertainty")
        if e.get("kind") == "slide_photo" and not e.get("slide_title"):
            errs.append(f"{eid}: slide_photo needs slide_title")
    for e in raw.get("evidence") or []:
        d = e.get("dup")
        if not d:
            continue
        if d.get("rel") not in DUP_RELS:
            errs.append(f"{e['id']}: unknown dup relation {d.get('rel')!r}")
        elif d["rel"] == "repeats_exercise" and not _EX_REF.match(str(d.get("ref"))):
            errs.append(f"{e['id']}: exercise ref must look like regular:<week>.<number>")
        elif d["rel"] in ("same_as_notes", "recap_of") and d.get("ref") not in eids:
            errs.append(f"{e['id']}: dup ref {d.get('ref')!r} is not an evidence id")
    return errs


# --------------------------------------------------------------------------- duplicates
def match_slide_photos(raw: dict[str, Any], slide_pages: list[dict[str, Any]],
                       lecture_units: list[dict[str, Any]]) -> dict[str, list[int]]:
    """Evidence id -> official slide pages whose text contains the photographed slide title,
    searched within the official lecture units of the item's block (whole deck as fallback)."""
    units = {u["number"]: (u["page_start"], u["page_end"]) for u in lecture_units}
    blocks = {b["id"]: b for b in raw["blocks"]}
    text = {p["page_no"]: (p.get("text_plain") or "").lower() for p in slide_pages}
    head = {pg: next((ln.strip() for ln in t.splitlines() if ln.strip()), "") for pg, t in text.items()}
    out: dict[str, list[int]] = {}
    for e in raw.get("evidence") or []:
        title = (e.get("slide_title") or "").strip().lower()
        if not title:
            continue
        b = blocks[block_of(raw, e["pages"][0])]
        ranges = [units[u] for u in b.get("official_units") or [] if u in units]
        hits = [pg for pg, t in text.items() if title in t and any(lo <= pg <= hi for lo, hi in ranges)]
        if not hits:
            hits = [pg for pg, t in text.items() if title in t]
        titled = [pg for pg in hits if title in head[pg]]   # prefer the slide's title line
        out[e["id"]] = sorted(titled or hits)
    return out


def evidence_groups(raw: dict[str, Any], slide_matches: dict[str, list[int]]) -> dict[str, str]:
    """Union-find over duplicate relations: evidence id -> shared evidence group id."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for e in raw.get("evidence") or []:
        find(e["id"])
        d = e.get("dup") or {}
        if d.get("rel") in ("same_as_notes", "recap_of"):
            union(e["id"], d["ref"])
        elif d.get("rel") == "repeats_exercise":
            union(e["id"], f"exercise:{d['ref']}")
        for pg in slide_matches.get(e["id"], []):
            union(e["id"], f"slide:{pg}")
    return {e["id"]: find(e["id"]) for e in raw.get("evidence") or []}


def duplicate_relations(raw: dict[str, Any], slide_matches: dict[str, list[int]]) -> list[dict[str, Any]]:
    rels = [{"evidence": e["id"], "rel": e["dup"]["rel"], "ref": e["dup"]["ref"], "source": "extraction"}
            for e in raw.get("evidence") or [] if e.get("dup")]
    rels += [{"evidence": eid, "rel": "photo_of_official_slide", "ref": f"slides:{pages}", "source": "title_match"}
             for eid, pages in slide_matches.items() if pages]
    return rels


def is_independent(e: dict[str, Any], slide_matches: dict[str, list[int]]) -> bool:
    """Original classroom evidence: not a copy of slides/exercises/other notes and not a recap."""
    if e.get("dup") or e["kind"] in COPY_KINDS or e["kind"] == "exercise_solution":
        return False
    return not slide_matches.get(e["id"])


# --------------------------------------------------------------------------- 3. topic evidence
FEATURES = ["note_observed", "note_blocks_n", "note_worked_examples_n", "note_proofs_n", "note_counterexamples_n",
            "note_task_structures_n", "note_independent_items_n", "note_copies_n", "note_exam_hints_n",
            "note_latest_unit", "note_relative_chronology", "note_agrees_slides", "note_agrees_regular_exercises",
            "note_agrees_supplementary_exercises", "note_uncertain_share"]


def topic_evidence(raw: dict[str, Any], taxonomy: Taxonomy, slide_matches: dict[str, list[int]],
                   unit_topics: dict[int, list[str]], exercise_topics: dict[str, set[str]]) -> dict[str, Any]:
    """Per coarse topic counts of DISTINCT evidence (duplicates grouped; copies never counted).

    ``exercise_topics``: series (regular | supplementary) -> coarse topics of the current exercises
    available at the cutoff. Counts describe what the notes show; they are not emphasis weights."""
    codes = [c for c in taxonomy.topics if taxonomy.level(c) == 1]
    groups = evidence_groups(raw, slide_matches)
    max_unit = max((u for b in raw["blocks"] for u in b.get("official_units") or []), default=0) or 1
    ev = raw.get("evidence") or []
    out: dict[str, dict[str, Any]] = {}
    for c in codes:
        items = [e for e in ev if taxonomy.coarse(e["topic"]) == c]
        indep = [e for e in items if is_independent(e, slide_matches)]

        def n_groups(kind: str) -> int:
            return len({groups[e["id"]] for e in indep if e["kind"] == kind})

        blocks = sorted({block_of(raw, e["pages"][0]) for e in items})
        units = [u for b in raw["blocks"] if b["id"] in blocks for u in b.get("official_units") or []]
        latest = max(units) if units else None
        slides_units = [u for u, ts in unit_topics.items() if c in ts]
        out[c] = {
            "note_observed": int(bool(items)),
            "note_blocks_n": len(blocks),
            "note_worked_examples_n": n_groups("worked_example"),
            "note_proofs_n": n_groups("proof"),
            "note_counterexamples_n": n_groups("counterexample"),
            "note_task_structures_n": len({e.get("op") for e in indep if e.get("op")}),
            "note_independent_items_n": len({groups[e["id"]] for e in indep}),
            "note_copies_n": len(items) - len(indep),
            "note_exam_hints_n": sum(bool(e.get("exam_hint")) for e in items),
            "note_latest_unit": latest,
            "note_relative_chronology": round(latest / max_unit, 4) if latest else None,
            "note_agrees_slides": int(bool(items) and bool(slides_units)) if items else None,
            "note_agrees_regular_exercises": (int(c in exercise_topics.get("regular", set())) if items else None),
            "note_agrees_supplementary_exercises": (int(c in exercise_topics.get("supplementary", set()))
                                                    if items else None),
            "note_uncertain_share": (round(sum(e.get("uncertainty", "low") != "low" for e in items) / len(items), 4)
                                     if items else None),
            "fine_topics": sorted({e["topic"] for e in items}),
        }
    return out


def topic_trace(raw: dict[str, Any], taxonomy: Taxonomy, slide_matches: dict[str, list[int]]) -> dict[str, Any]:
    """Per coarse topic: which evidence groups / items / pages stand behind the counts of
    ``topic_evidence`` (Phase 7 traceability). Copies and exam hints are listed separately, with the
    reason why they do not count as independent evidence. Pages refer to the private notes PDF."""
    groups = evidence_groups(raw, slide_matches)
    codes = [c for c in taxonomy.topics if taxonomy.level(c) == 1]
    ev = raw.get("evidence") or []
    out: dict[str, Any] = {}
    for c in codes:
        items = [e for e in ev if taxonomy.coarse(e["topic"]) == c]
        if not items:
            continue
        indep: dict[str, list[dict[str, Any]]] = defaultdict(list)
        copies, hints = [], []
        for e in items:
            if is_independent(e, slide_matches):
                indep[groups[e["id"]]].append(e)
            else:
                why = (f"dup:{e['dup']['rel']}" if e.get("dup") else
                       "official slide photo (title match)" if slide_matches.get(e["id"]) else
                       f"copy kind {e['kind']}")
                copies.append({"evidence": e["id"], "kind": e["kind"], "pages": e["pages"], "reason": why,
                               "group": groups[e["id"]]})
            if e.get("exam_hint"):
                hints.append({"evidence": e["id"], "kind": e["kind"], "topic": e["topic"], "pages": e["pages"],
                              "op": e.get("op"), "speaker": e.get("speaker"),
                              "speaker_recorded": bool(e.get("speaker")), "uncertainty": e.get("uncertainty", "low"),
                              "treatment": "reported only; weight 0 (student note, speaker not recorded: not an "
                                           "official announcement)" if not e.get("speaker") else
                                           "reported only; weight 0 (student note, not documentary evidence)"})
        out[c] = {
            "independent_groups": [
                {"group": g, "evidence": [e["id"] for e in es], "kinds": sorted({e["kind"] for e in es}),
                 "fine_topics": sorted({e["topic"] for e in es}), "ops": sorted({e["op"] for e in es if e.get("op")}),
                 "pages": sorted({p for e in es for p in e["pages"]}),
                 "blocks": sorted({block_of(raw, e["pages"][0]) for e in es}),
                 "uncertainty": sorted({e.get("uncertainty", "low") for e in es})}
                for g, es in sorted(indep.items())],
            "copies": copies, "exam_hints": hints,
            "ops_independent": sorted({e["op"] for es in indep.values() for e in es if e.get("op")}),
        }
    return out


def summary_counts(raw: dict[str, Any], slide_matches: dict[str, list[int]]) -> dict[str, Any]:
    ev = raw.get("evidence") or []
    groups = evidence_groups(raw, slide_matches)
    blanks = sorted(p for b in raw["blocks"] for p in b.get("blank_pages") or [])
    leg = raw.get("page_legibility") or {}
    by_kind = defaultdict(int)
    for e in ev:
        by_kind[e["kind"]] += 1
    rels = duplicate_relations(raw, slide_matches)
    return {"pages": raw["document"]["page_count"], "blank_pages": len(blanks),
            "content_pages": raw["document"]["page_count"] - len(blanks),
            "partially_legible_pages": len(leg.get("partial") or []), "unreadable_pages": len(leg.get("unreadable") or []),
            "blocks": len(raw["blocks"]), "evidence_items": len(ev), "by_kind": dict(sorted(by_kind.items())),
            "independent_groups": len({groups[e["id"]] for e in ev if is_independent(e, slide_matches)}),
            "duplicate_relations": len(rels),
            "duplicate_relations_by_type": {r: sum(x["rel"] == r for x in rels) for r in sorted(DUP_RELS)},
            "slide_photos_matched": sum(1 for v in slide_matches.values() if v),
            "slide_photos_unmatched": [k for k, v in slide_matches.items() if not v],
            "exam_hints": [e["id"] for e in ev if e.get("exam_hint")]}


# --------------------------------------------------------------------------- orchestration
def extraction_path(settings: Settings) -> Path | None:
    d = settings.data_dir / "lecture_notes" / "extraction"
    files = sorted(d.glob("*.extraction_v*.yaml")) if d.exists() else []
    return files[-1] if files else None


def compute_evidence(settings: Settings, taxonomy: Taxonomy, cutoff: dt.datetime | None = None,
                     extraction: Path | None = None, write: bool = True) -> dict[str, Any]:
    """Validate the extraction against the registered source and the pixel scan, then compute the
    per-topic evidence. ``cutoff``: materials registered after it are excluded (empty evidence)."""
    from exampredict.features.config import load_feature_config, load_target
    from exampredict.features.curriculum import exercise_topics as ex_topics
    from exampredict.features.structure import DescriptorSet
    from exampredict.materials import available_at, find_by_sha

    path = extraction or extraction_path(settings)
    if path is None:
        raise NotesError("no lecture-note extraction in data/lecture_notes/extraction/")
    raw, ext_sha = load_extraction(path)
    mat = find_by_sha(settings, raw["document"]["sha256"])
    if mat is None:
        raise NotesError("the extracted document is not registered (`exampredict materials register`)")
    src = Path(mat["stored_path"])
    scan = scan_pdf(src)
    errs = validate_extraction(raw, taxonomy, scan, hashlib.sha256(src.read_bytes()).hexdigest())
    if errs:
        raise NotesError("extraction invalid: " + "; ".join(errs[:10]))
    cutoff = cutoff or dt.datetime.now(dt.timezone.utc)
    if cutoff.tzinfo is None:
        raise NotesError("cutoff must be timezone-aware")
    available = available_at(mat, cutoff)
    seg = json.loads((settings.interim_dir / "segments.json").read_text(encoding="utf-8"))
    manifest = {e["doc_key"]: e for e in json.loads(settings.manifest_path.read_text(encoding="utf-8"))["entries"]}
    target = load_target()
    slides_key = target["current_material"]["slides_document"]
    slide_pages = json.loads((settings.interim_dir / "pages" / f"{manifest[slides_key]['sha256']}.json")
                             .read_text(encoding="utf-8"))
    units = [u for u in seg["lecture_units"] if u["doc_key"] == slides_key]
    matches = match_slide_photos(raw, slide_pages, units)
    fcfg = load_feature_config()
    unit_topics = {int(k): v for k, v in fcfg.raw["lecture_unit_topics"].items()}
    ets = ex_topics(seg["exercises"], fcfg.raw, DescriptorSet(fcfg.raw["descriptors"]))
    cur_sem = target["current_material"]["semester"]
    by_series: dict[str, set[str]] = defaultdict(set)
    for x in ets:
        if x.semester == cur_sem and (x.available_on is None or x.available_on <= cutoff.date()):
            by_series[x.series] |= set(x.topics)
    table = topic_evidence(raw, taxonomy, matches, unit_topics, by_series) if available else {}
    payload = {"kind": "lecture_note_evidence", "evidence_version": EVIDENCE_VERSION,
               "target_id": target["target_id"], "semester": cur_sem,
               "scope": "current semester only (target-row context); never assigned to historical exams",
               "cutoff": cutoff.isoformat(), "material_id": mat["material_id"],
               "material_registered_at": mat["registered_at"], "available_at_cutoff": available,
               "source_sha256": raw["document"]["sha256"], "extraction_file": path.name,
               "extraction_sha256": ext_sha, "extraction_version": raw.get("extraction_version"),
               "extraction_method": raw["extraction"]["method"], "human_verification": False,
               "autonomous_scan": {k: scan[k] for k in ("page_count", "blank_pages", "text_layer_chars",
                                                        "proposed_blocks", "params", "capability")},
               "summary": summary_counts(raw, matches), "slide_matches": matches,
               "duplicate_relations": duplicate_relations(raw, matches),
               "topics": table, "coverage_notes": raw.get("coverage_notes") or {},
               "caveats": ["counts are distinct evidence groups, not page counts and not emphasis weights",
                           "student-recorded material; note-taking habits affect coverage",
                           "no comparable notes exist for earlier semesters: the predictive value cannot be "
                           "estimated historically (unvalidated contextual evidence)"]}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    payload["content_sha256"] = hashlib.sha256(blob).hexdigest()
    if write:
        out = settings.data_dir / "lecture_notes" / "evidence" / f"{payload['content_sha256'][:16]}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            with out.open("x", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, indent=1, ensure_ascii=False, default=str))
        payload["path"] = str(out)
    return payload
