"""Handwritten / photographed lecture notes: versioned generic extraction contract, page coverage,
checkpoints and rendering for assisted visual reading.

The application itself only scans structure (``lecture_notes.scan_pdf`` via the extraction cache).
Reading handwriting, formulas and board photos is an *assisted* step behind a replaceable interface
(``extraction.method``): in P1b it was assisted visual review during development, never
autonomous handwriting recognition and never human verification. The schema is generic (no
``regular:`` exercise references, no slide-title assumption); the Mathematics 1 schema in
``exampredict.lecture_notes`` is untouched.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from exampredict.course.contracts import SCHEMA, ContractError
from exampredict.course.registry import CourseContext
from exampredict.course.store import Workspace, utcnow

METHODS = ("ai_assisted_visual_review", "human_transcription")
PAGE_STATUS = ("pending", "scanned", "visually_inspected", "content_extracted", "partly_unreadable",
               "confirmed_blank")
DONE_STATUS = ("content_extracted", "partly_unreadable", "confirmed_blank", "visually_inspected")
ITEM_KINDS = ("definition", "theorem", "proof", "worked_example", "counterexample", "method", "algorithm",
              "diagram", "notation", "correction", "exercise_reference", "exam_statement", "board_photo",
              "slide_photo", "remark", "summary", "organisational")
TRANSCRIPTION = ("observed", "uncertain", "script_assisted")
UNCERTAINTY = ("low", "medium", "high")
PHOTO_REL = ("primary", "copy", "uncertain")
DOC_RELS = ("same_lecture_as", "continues", "overlaps", "copy_of")
LINKED_DOC_RELS = ("same_lecture_as", "overlaps", "copy_of")   # relations whose shared statements are merged
SPEAKERS = ("lecturer", "tutor", "student", "unknown")
_ITEM_ID = re.compile(r"^N\d{3,4}$")
_EX_REF = re.compile(r"^sheet:(\d+)\.(\d+)(?:\.([a-z]|[ivx]+))?$")
_SCRIPT_REF = re.compile(r"^(?:\d+|[A-Z])(?:\.\d+)*$")
_PHOTO_OF = re.compile(r"^(N\d{3,4}|script:(?:\d+|[A-Z])(?:\.\d+)*|src_[0-9a-f]{12}#p\d+(?::N\d{3,4})?)$")


def extraction_file(ctx: CourseContext, source_id: str) -> Path:
    return ctx.sub("notes", "extractions", f"{source_id}.yaml")


def new_extraction(source: dict[str, Any], page_count: int, taxonomy_ref: str | None,
                   method: str = "ai_assisted_visual_review") -> dict[str, Any]:
    name, ver = SCHEMA["note_extraction"]
    return {"schema": name, "version": ver,
            "source": {"source_id": source["source_id"], "sha256": source["sha256"], "page_count": page_count,
                       "file_name": source["file_name"]},
            "extraction": {"method": method, "human_verification": False, "taxonomy": taxonomy_ref,
                           "interface": "assisted_reading_v1", "started": utcnow()[:10],
                           "note": "assisted reading; not autonomous handwriting recognition"},
            "document": {"lecture_date": None, "date_provenance": None, "authorship": "unknown",
                         "relations": []},
            "pages": [{"page": i, "status": "pending"} for i in range(1, page_count + 1)],
            "items": []}


def load(ctx: CourseContext, source_id: str) -> dict[str, Any] | None:
    p = extraction_file(ctx, source_id)
    return Workspace.read_yaml(p) if p.exists() else None


def save_checkpoint(ctx: CourseContext, raw: dict[str, Any], batch: str) -> None:
    """Atomically replace the working extraction and append a progress record."""
    sid = raw["source"]["source_id"]
    ctx.ws.write_yaml(extraction_file(ctx, sid), raw)
    log = ctx.sub("notes", "progress.jsonl")
    done = [p["page"] for p in raw["pages"] if p["status"] in DONE_STATUS]
    rec = {"at": utcnow(), "source_id": sid, "sha256": raw["source"]["sha256"], "batch": batch,
           "pages_done": done, "items": len(raw["items"]), "schema": raw["schema"], "version": raw["version"]}
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def validate(raw: dict[str, Any], *, source_sha256: str | None, scan_pages: list[dict[str, Any]] | None,
             topics: set[str] | None, exercise_refs: set[str] | None, script_sections: set[str] | None,
             source_ids: set[str] | None = None, script_statements: set[str] | None = None) -> list[str]:
    """Integrity checks. ``exercise_refs`` are 'sheet:<n>.<task>' keys that exist in the segmented sheets;
    ``script_sections`` are section numbers of the course script(s)."""
    errs: list[str] = []
    name, ver = SCHEMA["note_extraction"]
    if raw.get("schema") != name or raw.get("version") != ver:
        return [f"expected {name} v{ver}"]
    ex = raw.get("extraction") or {}
    if ex.get("human_verification") is not False:
        errs.append("extraction.human_verification must be false")
    if ex.get("method") not in METHODS:
        errs.append(f"extraction.method must be one of {METHODS}")
    src = raw.get("source") or {}
    n = int(src.get("page_count") or 0)
    if source_sha256 is not None and src.get("sha256") != source_sha256:
        errs.append("source.sha256 does not match the current source revision (stale extraction)")
    pages = raw.get("pages") or []
    if [p.get("page") for p in pages] != list(range(1, n + 1)):
        errs.append("pages must list every page 1..page_count exactly once, in order")
    status = {p.get("page"): p.get("status") for p in pages}
    for p in pages:
        if p.get("status") not in PAGE_STATUS:
            errs.append(f"page {p.get('page')}: invalid status {p.get('status')!r}")
    if scan_pages is not None:
        for sp in scan_pages:
            st = status.get(sp["page"])
            pg = next((p for p in pages if p.get("page") == sp["page"]), {})
            if st == "confirmed_blank" and not sp.get("blank_candidate") and not pg.get("background_only"):
                errs.append(f"page {sp['page']}: confirmed_blank but the scan found ink "
                            f"(set background_only only for ruled/grid paper without writing)")
    doc = raw.get("document") or {}
    if doc.get("lecture_date") and doc.get("date_provenance") not in ("document", "owner_confirmed"):
        errs.append("document.lecture_date needs date_provenance document|owner_confirmed (file names are not dates)")
    for r in doc.get("relations") or []:
        if r.get("rel") not in DOC_RELS:
            errs.append(f"document relation {r.get('rel')!r} unknown")
        if source_ids is not None and r.get("other") not in source_ids:
            errs.append(f"document relation to unknown source {r.get('other')!r}")
    ids: set[str] = set()
    items = raw.get("items") or []
    for it in items:
        iid = str(it.get("id"))
        if not _ITEM_ID.match(iid) or iid in ids:
            errs.append(f"invalid or duplicate item id {iid!r}")
        ids.add(iid)
        if it.get("kind") not in ITEM_KINDS:
            errs.append(f"{iid}: unknown kind {it.get('kind')!r}")
        pg = it.get("pages") or []
        if not pg or any(not isinstance(x, int) or not 1 <= x <= n for x in pg):
            errs.append(f"{iid}: pages {pg} out of range")
        elif any(status.get(x) in ("pending", "confirmed_blank") for x in pg):
            errs.append(f"{iid}: item on a page that is pending or blank")
        if it.get("transcription") not in TRANSCRIPTION:
            errs.append(f"{iid}: transcription must be one of {TRANSCRIPTION}")
        if it.get("uncertainty") not in UNCERTAINTY:
            errs.append(f"{iid}: uncertainty must be one of {UNCERTAINTY}")
        if not (it.get("content") or "").strip():
            errs.append(f"{iid}: empty content")
        t = it.get("topic")
        if t is not None and topics is not None and t not in topics:
            errs.append(f"{iid}: unknown topic {t!r}")
        for ref in it.get("exercise_refs") or []:
            m = _EX_REF.match(str(ref))
            if not m:
                errs.append(f"{iid}: exercise ref {ref!r} must look like sheet:<n>.<task>[.<sub>]")
            elif exercise_refs is not None and f"sheet:{m.group(1)}.{m.group(2)}" not in exercise_refs:
                errs.append(f"{iid}: exercise ref {ref!r} does not exist in the segmented sheets")
        for ref in it.get("script_refs") or []:
            if not _SCRIPT_REF.match(str(ref)):
                errs.append(f"{iid}: script ref {ref!r} is not a section number")
            elif script_sections is not None and str(ref) not in script_sections:
                errs.append(f"{iid}: script section {ref!r} does not exist")
        for ref in it.get("statement_refs") or []:
            if not _SCRIPT_REF.match(str(ref)):
                errs.append(f"{iid}: statement ref {ref!r} is not a numbered label")
            elif script_statements is not None and str(ref) not in script_statements:
                errs.append(f"{iid}: numbered statement {ref!r} not found in the script")
        if it.get("kind") == "exam_statement" and it.get("speaker") not in SPEAKERS:
            errs.append(f"{iid}: exam_statement needs speaker in {SPEAKERS} (unknown allowed)")
        ph = it.get("photo")
        if it.get("kind") in ("board_photo", "slide_photo"):
            if not isinstance(ph, dict) or ph.get("relation") not in PHOTO_REL:
                errs.append(f"{iid}: photo needs relation in {PHOTO_REL}")
            elif ph.get("relation") == "copy" and not _PHOTO_OF.match(str(ph.get("of"))):
                errs.append(f"{iid}: photo copy needs 'of' = item id, script:<section> or src_..#p<n>")
    for it in items:
        ph = it.get("photo") or {}
        of = str(ph.get("of") or "")
        if of.startswith("N") and of not in ids:
            errs.append(f"{it.get('id')}: photo of unknown item {of}")
    return errs


def coverage(raw: dict[str, Any] | None, scan_pages: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(scan_pages)
    if raw is None:
        return {"pages": n, "status": {"scanned": n}, "done": 0, "items": 0, "complete": False}
    counts: dict[str, int] = {}
    for p in raw["pages"]:
        counts[p["status"]] = counts.get(p["status"], 0) + 1
    done = sum(counts.get(s, 0) for s in DONE_STATUS)
    return {"pages": n, "status": counts, "done": done, "items": len(raw.get("items") or []),
            "complete": done == n and counts.get("visually_inspected", 0) == 0}


def render_pages(pdf: Path, pages: list[int], out_dir: Path, max_dim: int = 1100, split: int = 1,
                 ink_threshold: int = 200, margin: int = 12) -> list[Path]:
    """Render pages (optionally split vertically into ``split`` parts), cropped to the ink bounding box, for
    assisted reading. Output stays in the private workspace."""
    import numpy as np
    import pymupdf

    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf)
    outs = []
    try:
        for pg in pages:
            page = doc[pg - 1]
            pix = page.get_pixmap(dpi=72, colorspace=pymupdf.csGRAY)
            a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[:, : pix.width]
            ys, xs = np.where(a < ink_threshold)
            r = page.rect
            if len(xs):
                x0, x1 = max(0, xs.min() - margin), min(pix.width, xs.max() + margin)
                y0, y1 = max(0, ys.min() - margin), min(pix.height, ys.max() + margin)
                sx, sy = r.width / pix.width, r.height / pix.height
                clip = pymupdf.Rect(r.x0 + x0 * sx, r.y0 + y0 * sy, r.x0 + x1 * sx, r.y0 + y1 * sy)
            else:
                clip = r
            h = clip.height / split
            for k in range(split):
                c = pymupdf.Rect(clip.x0, clip.y0 + k * h, clip.x1, clip.y0 + (k + 1) * h)
                zoom = max_dim / max(c.width, c.height)
                pm = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=c)
                name = f"p{pg:02d}" + (f"_{k + 1}of{split}" if split > 1 else "") + ".png"
                pm.save(out_dir / name)
                outs.append(out_dir / name)
    finally:
        doc.close()
    return outs


def _photo_node(sid: str, of: str) -> str:
    """Graph node of a copy target: own item, other document's item or page, or a script section."""
    if of.startswith("N"):
        return f"{sid}:{of}"
    if of.startswith("src_"):
        doc, _, rest = of.partition("#")
        page, _, item = rest.partition(":")
        return f"{doc}:{item}" if item else f"{doc}#{page}"
    return of


def evidence_groups(extractions: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Union-find over copies: photo copies, script-assisted reconstructions (grouped with their script
    section), items that work an exercise (grouped with the exercise) and, across documents linked as
    same_lecture_as / overlaps / copy_of, items of the same kind citing the same numbered statement.
    Key: '<src>:<item>'."""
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

    stated: dict[tuple[str, str, str], list[str]] = {}
    for sid, raw in extractions.items():
        for it in raw.get("items") or []:
            key = f"{sid}:{it['id']}"
            find(key)
            for ref in it.get("statement_refs") or []:
                stated.setdefault((sid, str(ref), str(it.get("kind"))), []).append(key)
            ph = it.get("photo") or {}
            if ph.get("relation") == "copy" and ph.get("of"):
                union(key, _photo_node(sid, str(ph["of"])))
            for ref in it.get("exercise_refs") or []:
                if it.get("kind") in ("worked_example", "exercise_reference"):
                    m = _EX_REF.match(str(ref))
                    if m:
                        union(key, f"sheet:{m.group(1)}.{m.group(2)}")
            if it.get("transcription") == "script_assisted":
                for ref in it.get("script_refs") or []:
                    union(key, f"script:{ref}")
    # The same numbered statement written up in two documents that the reader linked as the same or an
    # overlapping lecture (or a copy) is one piece of classroom evidence, not two.
    for sid, raw in extractions.items():
        for r in (raw.get("document") or {}).get("relations") or []:
            other = r.get("other")
            if r.get("rel") not in LINKED_DOC_RELS or other not in extractions or other == sid:
                continue
            for (s, ref, kind), keys in stated.items():
                if s == sid:
                    for k2 in stated.get((other, ref, kind), []):
                        for k1 in keys:
                            union(k1, k2)
    return {k: find(k) for k in list(parent) if ":" in k and k.split(":", 1)[0].startswith("src_")}


DISCREPANCY_MARKERS = ("not corrected", "review flag", "flagged", " meant")


def photo_counts(raw: dict[str, Any] | None) -> dict[str, int]:
    out = {r: 0 for r in PHOTO_REL}
    for it in (raw or {}).get("items") or []:
        rel = (it.get("photo") or {}).get("relation")
        if it.get("kind") in ("board_photo", "slide_photo") and rel in out:
            out[rel] += 1
    return out


def review_items(raw: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Items the owner should look at: uncertain readings, high uncertainty, or a reading note that records a
    written slip/discrepancy (kept as written, never corrected)."""
    out = []
    for it in (raw or {}).get("items") or []:
        reasons = []
        if it.get("transcription") == "uncertain":
            reasons.append("uncertain_transcription")
        if it.get("uncertainty") == "high":
            reasons.append("high_uncertainty")
        if any(m in (it.get("content") or "") for m in DISCREPANCY_MARKERS):
            reasons.append("written_discrepancy")
        if reasons:
            out.append({"id": it.get("id"), "pages": it.get("pages"), "kind": it.get("kind"),
                        "topic": it.get("topic"), "reasons": reasons})
    return out


def is_independent(it: dict[str, Any]) -> bool:
    """Original classroom evidence: not a photo copy, not a recap/summary, not a script-assisted
    reconstruction and not an exercise worked in class."""
    if it.get("kind") in ("summary", "organisational"):
        return False
    if (it.get("photo") or {}).get("relation") == "copy":
        return False
    if it.get("transcription") == "script_assisted":
        return False
    if it.get("kind") in ("worked_example", "exercise_reference") and it.get("exercise_refs"):
        return False
    return True


def check_page_count(raw: dict[str, Any], page_count: int) -> None:
    if raw["source"]["page_count"] != page_count:
        raise ContractError("page count changed; the extraction belongs to another revision")
