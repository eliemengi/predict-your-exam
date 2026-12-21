"""Typed relations between course materials, built on ``exampredict.fragments``.

Relation types are kept distinct: ``identical_content`` (same bytes), ``solution_of`` (derived
material), ``near_duplicate`` (textual reuse, Jaccard of number-masked shingles), ``related_text``
(weaker textual overlap, reported only) and, from note extractions, ``copy_of`` / ``same_lecture_as``.
``shared_topic`` is computed in the evidence step and never implies a copy. Only confirmed authentic
exam sections create exam events (``fragments.exam_events``).
"""
from __future__ import annotations

from typing import Any

from exampredict.fragments import DocumentSection, FragmentError, exam_events, make_fragment, similarity

KIND_MAP = {"exercise_sheet": "exercise", "exercise_solution": "solution", "exam_solution": "solution",
            "practice_exam": "unknown",          # practice material never creates an exam event
            "script": "script", "lecture_notes": "lecture_note", "lecture_slides": "slide"}
NEAR = 0.8
RELATED = 0.35


def fragment_kind(effective_kind: str, confirmed_authentic: bool) -> str:
    if effective_kind == "authentic_exam":
        return "exam" if confirmed_authentic else "unknown"
    return KIND_MAP.get(effective_kind, "unknown")


def build(course_key: str, resolved: dict[str, dict[str, Any]], segs: dict[str, dict[str, Any]],
          links: dict[str, Any], identical_groups: list[list[str]]) -> dict[str, Any]:
    frags = []
    for sid in sorted(segs):
        r = resolved[sid]
        confirmed = r["effective_kind"] == "authentic_exam" and r["review_status"] == "confirmed"
        kind = fragment_kind(r["effective_kind"], confirmed)
        sec = DocumentSection(doc_id=sid, module_id=course_key, kind=kind, exam_id=sid if kind == "exam" else None)
        for t in segs[sid]["tasks"]:
            if not t["text"].strip():
                continue
            try:
                frags.append(make_fragment(f"{sid}.t{t['number']}", sec, t["text"], label=t["heading"][:40]))
            except FragmentError:
                continue
    near, related = [], []
    for i, a in enumerate(frags):
        for b in frags[i + 1:]:
            if a.section.doc_id == b.section.doc_id:
                continue
            s = similarity(a, b)
            # content-based orientation of the pair: independent of the random source ids
            x, y = (b, a) if (b.text_sha256, b.fragment_id) < (a.text_sha256, a.fragment_id) else (a, b)
            if s >= NEAR:
                near.append({"a": x.fragment_id, "b": y.fragment_id, "similarity": round(s, 3),
                             "kinds": sorted({x.section.kind, y.section.kind})})
            elif s >= RELATED:
                related.append({"a": x.fragment_id, "b": y.fragment_id, "similarity": round(s, 3),
                                "kinds": sorted({x.section.kind, y.section.kind})})
    events = exam_events(frags)
    sol = [{"rel": "solution_of", "from": lk["solution"], "to": lk["sheet"], "confidence": lk["confidence"]}
           for lk in links.get("links", []) if lk.get("sheet")]
    ident = [{"rel": "identical_content", "members": g} for g in identical_groups]
    return {"fragments": len(frags), "near_duplicate": near, "related_text": related, "solution_of": sol,
            "identical_content": ident,
            "exam_events": {k: sorted(v) for k, v in events.items()},
            "n_exam_events": len({e for v in events.values() for e in v}),
            "thresholds": {"near_duplicate": NEAR, "related_text": RELATED}}
