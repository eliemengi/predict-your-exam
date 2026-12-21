"""Personal lecture-note integration for generator v2 (Phase 7.3).

Source of truth is the FROZEN prediction payload (``payload['lecture_notes']``): the deduplicated evidence groups
per topic (``trace[unit]['independent_groups']`` with evidence ids, pages, blocks, kinds and course-method
'ops'). Nothing is re-extracted and no note content is read or copied; local files are only opened to confirm
that the extraction / evidence the payload was frozen with are still the same bytes (integrity check).

Rules (spec §16-§19): duplicates/copies never count as extra confirmation (only ``independent_groups``);
groups are deduplicated evidence, not statistically independent observations; exam hints without a recorded
speaker (E168) keep weight 0 and are never used for selection; the notes are student-recorded and are no scope
confirmation; weights are a separately versioned heuristic (no learned weights) and never change B3 or the
payload."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def trace(payload: dict[str, Any]) -> dict[str, Any]:
    return ((payload.get("lecture_notes") or {}).get("trace")) or {}


def groups_for(payload: dict[str, Any], topics: list[str], methods: list[str]) -> list[dict[str, Any]]:
    """Independent evidence groups of the given topics whose course-method ops intersect ``methods``."""
    tr, out, seen = trace(payload), [], set()
    for u in topics:
        for g in (tr.get(u) or {}).get("independent_groups", []):
            ops = sorted(set(g.get("ops") or []) & set(methods))
            if ops and g["group"] not in seen:
                seen.add(g["group"])
                out.append({"group": g["group"], "topic": u, "ops": ops, "pages": list(g.get("pages") or []),
                            "kinds": list(g.get("kinds") or []), "evidence": list(g.get("evidence") or [])})
    return out


def method_coverage(payload: dict[str, Any], topics: list[str], methods: list[str]) -> tuple[float, list[str]]:
    """Share of a template's course methods that occur in the deduplicated note evidence of its topics."""
    tr = trace(payload)
    ops = set()
    for u in topics:
        ops |= set((tr.get(u) or {}).get("ops_independent") or [])
    hit = sorted(set(methods) & ops)
    return (len(hit) / len(methods) if methods else 0.0), hit


def copies_ignored(payload: dict[str, Any], topics: list[str]) -> int:
    return sum(len((trace(payload).get(u) or {}).get("copies") or []) for u in topics)


def exam_hints(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Reported only, weight 0 (never used by the selection)."""
    return [{"evidence": h.get("evidence"), "topic": h.get("topic"), "pages": h.get("pages"),
             "speaker_recorded": h.get("speaker_recorded"), "weight": 0}
            for h in (payload.get("lecture_notes") or {}).get("exam_hints") or []]


def integrity(payload: dict[str, Any], data_dir: Path) -> dict[str, Any]:
    """Compare the payload's extraction / evidence hashes with the local files (if present)."""
    ln = payload.get("lecture_notes") or {}
    res: dict[str, Any] = {"extraction_sha256": ln.get("extraction_sha256"), "evidence_sha256": ln.get("evidence_sha256"),
                           "extraction_match": None, "evidence_match": None}
    ext_dir, ev_dir = data_dir / "lecture_notes" / "extraction", data_dir / "lecture_notes" / "evidence"
    if ln.get("extraction_sha256") and ext_dir.is_dir():
        shas = {hashlib.sha256(p.read_bytes()).hexdigest() for p in ext_dir.glob("*.extraction_v*.yaml")}
        res["extraction_match"] = ln["extraction_sha256"] in shas
    ev = ln.get("evidence_sha256")
    if ev and ev_dir.is_dir():
        f = ev_dir / f"{ev[:16]}.json"
        if f.is_file():
            d = json.loads(f.read_text(encoding="utf-8"))
            stored = d.pop("content_sha256", None)
            d.pop("path", None)
            blob = json.dumps(d, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
            res["evidence_match"] = stored == ev == hashlib.sha256(blob).hexdigest()
        else:
            res["evidence_match"] = False
    return res
