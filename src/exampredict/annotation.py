"""Taxonomy loading and structured topic annotation (YAML) with strict validation.

Annotation files live in data/annotations/<taxonomy_id>/<exam_key>.yaml (git-ignored).
Item keys are "<task><label>" (e.g. "2c") or "<task>" for tasks without sub-parts.
An annotation is usable for training only if status == verified (globally or per item).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from exampredict.config import CONFIG_DIR

VALID_STATUS = {"proposed", "verified", "rejected", "needs_review"}
AI_VERDICTS = {"agree", "revised", "uncertain"}
# AI-flagged items need an explicit, item-level human decision; a file-level `status: verified`
# never covers them (Phase 6: no silent verification of uncertain or revised labels).
AI_FLAGGED = {"revised", "uncertain"}
HUMAN_DECISIONS = {"accept", "alternative", "custom", "reject", "defer"}
# Phase 6.1: append-only revision trail written by `exampredict annotate revise`. A revision is a
# provenance record of an automated or AI-assisted pass; it can change labels (with prev/new kept)
# but never verifies anything.
REVISION_METHODS = {"ai_assisted_review", "convention", "engine"}
UNCERTAINTY_LEVELS = {"low", "medium", "high"}
# Markers that identify an automated reviewer. A human verification must never be
# attributed to an AI system (never fabricate reviewer identities).
_AI_MARKERS = re.compile(r"(claude|gpt|llm|\bai\b|ai-assisted|\bmodel\b)", re.IGNORECASE)
_PLACEHOLDER = re.compile(r"\s*(<[^>]*>|your name|name|todo|tbd|n/?a|none|null|unknown|-+|\?+)\s*", re.IGNORECASE)


def reviewer_problems(reviewer: object, annotator: object = None) -> list[str]:
    """Problems with a claimed human reviewer identity (empty list = acceptable)."""
    if not isinstance(reviewer, str) or not reviewer.strip():
        return ["reviewer must be a non-empty name"]
    if _AI_MARKERS.search(reviewer):
        return [f"reviewer {reviewer!r} looks like an automated system; verification must be human"]
    if _PLACEHOLDER.fullmatch(reviewer):
        return [f"reviewer {reviewer!r} looks like a placeholder, not a name"]
    if annotator is not None and reviewer == annotator:
        return ["reviewer must differ from annotator"]
    return []


@dataclass(frozen=True)
class Taxonomy:
    taxonomy_id: str
    version: int
    topics: dict[str, dict[str, Any]]
    task_types: dict[str, str]

    def coarse(self, code: str) -> str:
        """Level-1 ancestor code (e.g. MOD.LINEQ -> MOD)."""
        while self.topics[code].get("parent"):
            code = self.topics[code]["parent"]
        return code

    def level(self, code: str) -> int:
        return 1 + (self.level(self.topics[code]["parent"]) if self.topics[code].get("parent") else 0)

    def is_conditional(self, code: str) -> bool:
        return bool(self.topics[code].get("conditional") or self.topics[self.coarse(code)].get("conditional"))


def load_taxonomy(path: Path | None = None) -> Taxonomy:
    path = path or CONFIG_DIR / "taxonomy" / "math1_hka_v1.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    topics = {t["code"]: t for t in raw["topics"]}
    for t in topics.values():
        if t.get("parent") and t["parent"] not in topics:
            raise ValueError(f"unknown parent {t['parent']} for {t['code']}")
    return Taxonomy(raw["taxonomy_id"], int(raw["version"]), topics,
                    {t["code"]: t["name"] for t in raw["task_types"]})


@dataclass
class AnnotationItem:
    ref: str
    topics: dict[str, float]
    vehicles: list[str]
    types: list[str]
    confidence: float
    status: str
    note: str | None = None
    ai_verdict: str | None = None
    ai_note: str | None = None
    previous: dict[str, Any] | None = None
    human_decision: str | None = None          # from the human_review block (accept/alternative/...)
    proposed: dict[str, Any] | None = None     # labels before a human alternative/custom decision
    revisions: list[dict[str, Any]] = field(default_factory=list)  # per-item entries of `revisions`

    @property
    def review_verdicts(self) -> list[str]:
        """All AI/automated review verdicts in order (first pass `ai`, then each revision)."""
        return [v for v in [self.ai_verdict, *(r.get("verdict") for r in self.revisions)] if v]

    @property
    def ai_flagged(self) -> bool:
        """Flagged by ANY review pass. Research-grade review must decide such items explicitly; a
        later pass never clears an earlier flag (passes may share errors)."""
        return any(v in AI_FLAGGED for v in self.review_verdicts)

    @property
    def latest_verdict(self) -> str | None:
        v = self.review_verdicts
        return v[-1] if v else None

    @property
    def unresolved(self) -> bool:
        """Still open after the latest automated/AI pass (latest verdict 'uncertain')."""
        return self.status != "verified" and self.latest_verdict == "uncertain"


@dataclass(frozen=True)
class AiReview:
    """AI-assisted re-examination. Recorded separately; never counts as verification."""
    reviewer: str
    date: str
    method: str
    pages: tuple[int, ...]


@dataclass(frozen=True)
class HumanReview:
    """Owner decisions applied by `exampredict review apply` (provenance for every changed label)."""
    reviewer: str
    reviewed_on: str | None
    applied_at: str
    decisions_sha256: str
    conventions: dict[str, str]
    decisions: dict[str, str]


@dataclass
class ExamAnnotation:
    exam_key: str
    source_doc_key: str
    annotator: str
    reviewer: str | None
    status: str
    items: dict[str, AnnotationItem]
    errors: list[str] = field(default_factory=list)
    ai_review: AiReview | None = None
    human_review: HumanReview | None = None
    revisions: tuple[dict[str, Any], ...] = ()   # file-level revision headers (without items)

    @property
    def fully_verified(self) -> bool:
        return bool(self.items) and all(i.status == "verified" for i in self.items.values())

    @property
    def human_verified(self) -> bool:
        """Usable in validated mode: every item verified by a named human reviewer, no errors."""
        return self.fully_verified and bool(self.reviewer) and not self.errors

    @property
    def verification_status(self) -> str:
        if self.human_verified:
            return "verified"
        if any(i.status == "verified" for i in self.items.values()):
            return "partially_verified"
        return "proposed"


def _check_codes(ref: str, topics, vehicles, types, taxonomy: Taxonomy, errors: list[str]) -> None:
    for code in list(topics) + list(vehicles):
        if code not in taxonomy.topics:
            errors.append(f"{ref}: unknown topic {code}")
    for t in types:
        if t not in taxonomy.task_types:
            errors.append(f"{ref}: unknown task type {t}")


def _load_ai_review(raw: dict, errors: list[str]) -> AiReview | None:
    block = raw.get("ai_review")
    if not block:
        return None
    if block.get("human_verification") is not False:
        errors.append("ai_review must declare human_verification: false")
    if not block.get("reviewer"):
        errors.append("ai_review requires a reviewer label")
    return AiReview(str(block.get("reviewer", "")), str(block.get("date", "")),
                    str(block.get("method", "")), tuple(int(p) for p in block.get("pages") or []))


def _labels(ref: str, d: dict, taxonomy: Taxonomy, errors: list[str]) -> tuple[dict[str, float], list[str], list[str]]:
    topics = {str(k): float(v) for k, v in (d.get("topics") or {}).items()}
    vehicles = [str(v) for v in d.get("vehicles") or []]
    types = [str(t) for t in d.get("types") or []]
    _check_codes(ref, topics, vehicles, types, taxonomy, errors)
    if not topics:
        errors.append(f"{ref}: no primary topic")
    elif abs(sum(topics.values()) - 1.0) > 1e-6:
        errors.append(f"{ref}: primary topic weights sum to {sum(topics.values())}, expected 1")
    if not types:
        errors.append(f"{ref}: no task type")
    if set(topics) & set(vehicles):
        errors.append(f"{ref}: topic listed as both primary and vehicle")
    return topics, vehicles, types


def _label_dict(d: Any) -> dict[str, Any]:
    d = d or {}
    return {"topics": {str(k): float(v) for k, v in (d.get("topics") or {}).items()},
            "vehicles": sorted(str(v) for v in d.get("vehicles") or []),
            "types": sorted(str(x) for x in d.get("types") or [])}


def _load_revisions(raw: dict, taxonomy: Taxonomy, errors: list[str]
                    ) -> tuple[tuple[dict[str, Any], ...], dict[str, list[dict[str, Any]]]]:
    """Validate the append-only ``revisions`` list; returns headers and per-item entries."""
    block = raw.get("revisions")
    if block is None:
        return (), {}
    if not isinstance(block, list):
        errors.append("revisions must be a list")
        return (), {}
    headers, per_item = [], {}
    item_refs = {str(r) for r in (raw.get("items") or {})}
    seen_ids = set()
    for i, rev in enumerate(block):
        if not isinstance(rev, dict):
            errors.append(f"revisions[{i}] must be a mapping")
            continue
        rid = str(rev.get("id") or "")
        if not rid or rid in seen_ids:
            errors.append(f"revisions[{i}]: missing or duplicate id {rid!r}")
        seen_ids.add(rid)
        if rev.get("human_verification") is not False:
            errors.append(f"revision {rid}: must declare human_verification: false")
        if rev.get("method") not in REVISION_METHODS:
            errors.append(f"revision {rid}: method must be one of {sorted(REVISION_METHODS)}")
        if not rev.get("by") or not rev.get("date"):
            errors.append(f"revision {rid}: 'by' and 'date' are required")
        headers.append({k: v for k, v in rev.items() if k != "items"})
        for ref, e in (rev.get("items") or {}).items():
            ref = str(ref)
            if ref not in item_refs:
                errors.append(f"revision {rid}: unknown item {ref}")
                continue
            if not isinstance(e, dict) or e.get("verdict") not in AI_VERDICTS:
                errors.append(f"revision {rid}: {ref}: verdict must be one of {sorted(AI_VERDICTS)}")
                continue
            if e.get("uncertainty") is not None and e["uncertainty"] not in UNCERTAINTY_LEVELS:
                errors.append(f"revision {rid}: {ref}: uncertainty must be one of {sorted(UNCERTAINTY_LEVELS)}")
            if e["verdict"] == "revised":
                if not isinstance(e.get("prev"), dict) or not isinstance(e.get("new"), dict) or not e.get("reason"):
                    errors.append(f"revision {rid}: {ref}: 'revised' requires prev, new and reason")
                    continue
                _labels(f"revision {rid}.{ref}.prev", e["prev"], taxonomy, errors)
                _labels(f"revision {rid}.{ref}.new", e["new"], taxonomy, errors)
                if _label_dict(e["prev"]) == _label_dict(e["new"]):
                    errors.append(f"revision {rid}: {ref}: 'revised' but prev == new")
            per_item.setdefault(ref, []).append({"id": rid, "date": str(rev.get("date", "")),
                                                 "method": rev.get("method"), **e})
    return tuple(headers), per_item


def _apply_human_review(raw: dict, items: dict[str, AnnotationItem], taxonomy: Taxonomy, annotator: str,
                        errors: list[str]) -> HumanReview | None:
    block = raw.get("human_review")
    if block is None:
        return None
    if not isinstance(block, dict):
        errors.append("human_review must be a mapping")
        return None
    who = block.get("reviewer")
    errors += [f"human_review: {e}" for e in reviewer_problems(who, annotator)]
    for key in ("applied_at", "decisions_sha256"):
        if not block.get(key):
            errors.append(f"human_review: {key} missing (write the block with `exampredict review apply`)")
    decisions: dict[str, str] = {}
    for ref, d in (block.get("items") or {}).items():
        ref = str(ref)
        if ref not in items:
            errors.append(f"human_review: unknown item {ref}")
            continue
        if not isinstance(d, dict) or d.get("decision") not in HUMAN_DECISIONS:
            errors.append(f"human_review: {ref}: decision must be one of {sorted(HUMAN_DECISIONS)}")
            continue
        it, dec = items[ref], d["decision"]
        decisions[ref] = dec
        it.human_decision = dec
        if dec in ("alternative", "custom"):
            topics, vehicles, types = _labels(f"human_review.{ref}", d, taxonomy, errors)
            it.proposed = {"topics": dict(it.topics), "vehicles": list(it.vehicles), "types": list(it.types)}
            it.topics, it.vehicles, it.types = topics, vehicles, types
        it.status = {"accept": "verified", "alternative": "verified", "custom": "verified",
                     "reject": "rejected", "defer": it.status}[dec]
    return HumanReview(str(who or ""), str(block["reviewed_on"]) if block.get("reviewed_on") else None,
                       str(block.get("applied_at", "")), str(block.get("decisions_sha256", "")),
                       {str(k): str(v) for k, v in (block.get("conventions") or {}).items()}, decisions)


def load_annotation(path: Path, taxonomy: Taxonomy) -> ExamAnnotation:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    ai_review = _load_ai_review(raw, errors)
    gstatus = raw.get("status", "proposed")
    if gstatus not in VALID_STATUS:
        errors.append(f"invalid status {gstatus!r}")
    tax = raw.get("taxonomy", "")
    if tax != f"{taxonomy.taxonomy_id}@{taxonomy.version}":
        errors.append(f"taxonomy mismatch {tax!r}")
    rev_headers, rev_items = _load_revisions(raw, taxonomy, errors)
    items: dict[str, AnnotationItem] = {}
    for ref, d in (raw.get("items") or {}).items():
        ref = str(ref)
        topics, vehicles, types = _labels(ref, d, taxonomy, errors)
        status = d.get("status", gstatus)
        if status not in VALID_STATUS:
            errors.append(f"{ref}: invalid status {status!r}")
        verdicts = [d.get("ai"), *(e.get("verdict") for e in rev_items.get(ref, []))]
        flag = next((v for v in verdicts if v in AI_FLAGGED), None)
        if "status" not in d and gstatus == "verified" and flag:
            errors.append(f"{ref}: AI review marked this item {flag!r}; a file-level 'status: verified' does "
                          f"not cover it — decide it explicitly (item status or `exampredict review apply`)")
            status = "proposed"
        changes = [e for e in rev_items.get(ref, []) if e.get("verdict") == "revised" and isinstance(e.get("new"), dict)]
        if changes and _label_dict(changes[-1]["new"]) != _label_dict(d):
            errors.append(f"{ref}: labels differ from the latest revision {changes[-1]['id']!r} without a recorded "
                          f"revision (silent edit?)")
        conf = float(d.get("conf", 0.5))
        if not 0 <= conf <= 1:
            errors.append(f"{ref}: confidence out of range")
        verdict = d.get("ai")
        if verdict is not None and verdict not in AI_VERDICTS:
            errors.append(f"{ref}: invalid ai verdict {verdict!r}")
        if verdict is not None and ai_review is None:
            errors.append(f"{ref}: ai verdict without file-level ai_review block")
        prev = d.get("prev")
        if verdict == "revised" and not prev:
            errors.append(f"{ref}: ai verdict 'revised' requires the previous labels in 'prev'")
        if prev:
            _check_codes(f"{ref}.prev", prev.get("topics") or {}, prev.get("vehicles") or [],
                         prev.get("types") or [], taxonomy, errors)
        items[ref] = AnnotationItem(ref, topics, vehicles, types, conf, status, d.get("note"),
                                    verdict, d.get("ai_note"), prev, revisions=rev_items.get(ref, []))
    reviewer = raw.get("reviewer")
    if reviewer:
        errors += reviewer_problems(str(reviewer), raw.get("annotator"))
    human = _apply_human_review(raw, items, taxonomy, raw.get("annotator"), errors)
    if human is not None:
        if reviewer and reviewer != human.reviewer:
            errors.append(f"reviewer {reviewer!r} differs from human_review.reviewer {human.reviewer!r}")
        reviewer = reviewer or human.reviewer or None
    any_verified = gstatus == "verified" or any(i.status == "verified" for i in items.values())
    if any_verified and not reviewer:
        errors.append("status verified requires a reviewer")
    return ExamAnnotation(raw["exam_key"], raw["source_doc_key"], raw.get("annotator", "unknown"),
                          reviewer, gstatus, items, errors, ai_review, human, rev_headers)


def check_coverage(annotation: ExamAnnotation, subtask_refs: list[str]) -> list[str]:
    """Every scored sub-part must be annotated exactly once; no extra refs."""
    errs = []
    missing = [r for r in subtask_refs if r not in annotation.items]
    extra = [r for r in annotation.items if r not in subtask_refs]
    if missing:
        errs.append(f"unannotated sub-parts: {missing}")
    if extra:
        errs.append(f"annotation refs without matching sub-part: {extra}")
    return errs


def subtask_ref(task_number: int, label: str) -> str:
    return f"{task_number}{label}"
