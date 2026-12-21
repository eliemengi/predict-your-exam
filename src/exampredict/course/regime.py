"""Automatic evidence-regime assessment (contract pye_evidence_regime v1).

n_eff counts independent, usable, confirmed authentic exam events only. Practice exams, exercises,
solutions, notes, scripts and copies never count; exam-shaped material with unresolved provenance is
held out pending review. No universal thresholds are applied: a nonzero history is reported as
provisional and its sparse/rich characterisation is deferred to a later phase. Zero-history
outputs use only the terms source coverage, relative emphasis and evidence-supported relevance.
"""
from __future__ import annotations

from typing import Any

from exampredict.course.contracts import SCHEMA

ZERO_HISTORY_TERMS = ("source coverage", "relative emphasis", "evidence-supported relevance")
FORBIDDEN_TERMS = ("probability", "likelihood of appearing", "will appear", "expected exam questions")


def assess(resolved: dict[str, dict[str, Any]], exam_events: dict[str, list[str]],
           declared_absent: list[str]) -> dict[str, Any]:
    name, ver = SCHEMA["regime"]
    confirmed = sorted({e for v in exam_events.values() for e in v})
    pending = sorted(sid for sid, r in resolved.items()
                     if any(f["flag"] in ("authentic_exam_unconfirmed", "exam_provenance_unresolved")
                            for f in r["flags"]))
    excluded: dict[str, int] = {}
    for r in resolved.values():
        k = r["effective_kind"]
        if k != "authentic_exam":
            excluded[k] = excluded.get(k, 0) + 1
    n_eff = len(confirmed)
    basis: list[str] = []
    if n_eff:
        regime, status = "history_present", "provisional"
        basis.append(f"{n_eff} confirmed authentic exam event(s); sparse/rich characterisation deferred "
                     f"(no universal threshold)")
    elif pending:
        regime, status = "history_unresolved", "insufficient_evidence"
        basis.append(f"{len(pending)} exam-shaped source(s) with unresolved provenance are held out pending review")
    elif "authentic_exam" in declared_absent:
        regime, status = "zero_history", "declared_by_owner_pending_confirmation"
        basis.append("owner declared that no authentic exams are available; none were detected")
    else:
        regime, status = "no_history_found", "insufficient_evidence"
        basis.append("no authentic exam among the uploads; absence of uploads is not evidence that no exam exists")
    if excluded.get("practice_exam"):
        basis.append(f"{excluded['practice_exam']} practice exam(s) excluded: practice material is never an exam event")
    return {"schema": name, "version": ver, "regime": regime, "status": status, "n_eff": n_eff,
            "confirmed_exam_events": confirmed, "pending_review": pending, "excluded_by_kind": excluded,
            "basis": basis, "thresholds": None,
            "allowed_terms": list(ZERO_HISTORY_TERMS) if n_eff == 0 else None,
            "forbidden_terms": list(FORBIDDEN_TERMS),
            "training_or_calibration": "not performed (P1)"}
