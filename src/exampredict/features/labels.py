"""Exam records for feature engineering and target labels (occurrence, point share).

Label rules (documented in docs/features.md):
- Occurrence of coarse topic T in exam E: 1 if any *regular* (non-bonus) item has a primary
  topic below T with weight > 0; 0 only if E is completely and validly annotated; else missing.
- Point share: sum(regular item points * primary weight for T) / sum(regular item points).
  Bonus parts are excluded from numerator and denominator. Primary weights sum to 1 per item,
  so shares over all topics sum to 1 (no double counting). Vehicle topics never contribute.
- Vehicle presence is reported separately and never mixed into the targets.
- Task-type groups: an item's points are split equally across its task types.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from exampredict.annotation import ExamAnnotation, Taxonomy, check_coverage, load_annotation, subtask_ref
from exampredict.features import MODES

NAN = float("nan")


@dataclass(frozen=True)
class Item:
    ref: str
    points: float | None
    is_bonus: bool
    page_no: int | None
    topics: dict[str, float]
    vehicles: tuple[str, ...]
    types: tuple[str, ...]
    status: str | None
    confidence: float | None


@dataclass(frozen=True)
class Exam:
    exam_key: str
    doc_key: str
    exam_date: dt.date
    semester: str
    kind: str
    attempt: str
    author_stated: bool
    total_points: float | None
    items: tuple[Item, ...]
    annotation_status: str            # verified | partially_verified | proposed | missing | invalid
    annotation_sha256: str | None
    problems: tuple[str, ...] = ()

    @property
    def term(self) -> str:
        return self.semester[:2]

    def usable(self, mode: str) -> bool:
        """Whether this exam's labels may be used in the given dataset mode."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        if self.annotation_status in ("missing", "invalid") or self.problems:
            return False
        if any(i.status == "rejected" for i in self.items):
            return False
        return self.annotation_status == "verified" if mode == "validated" else True

    @property
    def regular_items(self) -> list[Item]:
        return [i for i in self.items if not i.is_bonus]


def sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_exam(seg_exam: dict[str, Any], annotation: ExamAnnotation | None,
               annotation_sha256: str | None = None) -> Exam:
    refs, raw_items = [], []
    for t in seg_exam["tasks"]:
        for s in t["subtasks"]:
            ref = subtask_ref(t["number"], s["label"])
            refs.append(ref)
            raw_items.append((ref, s))
    problems: list[str] = []
    if annotation is None:
        status = "missing"
    elif annotation.errors:
        status, problems = "invalid", list(annotation.errors)
    else:
        status = annotation.verification_status
        problems = check_coverage(annotation, refs)
    items = []
    for ref, s in raw_items:
        a = annotation.items.get(ref) if annotation else None
        items.append(Item(ref, s.get("points"), bool(s.get("is_bonus")), s.get("page_no"),
                          dict(a.topics) if a else {}, tuple(a.vehicles) if a else (),
                          tuple(a.types) if a else (), a.status if a else None,
                          a.confidence if a else None))
    return Exam(seg_exam["exam_key"], seg_exam["doc_key"], dt.date.fromisoformat(seg_exam["exam_date"]),
                seg_exam["semester"], seg_exam["kind"], seg_exam["attempt"], bool(seg_exam.get("author_stated")),
                seg_exam.get("total_points"), tuple(items), status, annotation_sha256, tuple(problems))


def load_exams(segments: dict[str, Any], annotations_dir: Path, taxonomy: Taxonomy,
               kinds: tuple[str, ...] = ("midterm",), pins: dict[str, str] | None = None,
               resolver: Any = None) -> list[Exam]:
    """``pins`` maps exam keys to the annotation sha256 to load (reproduction of an older snapshot);
    ``resolver(path, sha)`` returns the file holding that version (see ``annotation_store.resolve``)."""
    out = []
    for x in segments["exams"]:
        if x["kind"] not in kinds:
            continue
        path = annotations_dir / taxonomy.taxonomy_id / f"{x['exam_key']}.yaml"
        pin = (pins or {}).get(x["exam_key"])
        if pin and resolver is not None:
            path = resolver(path, pin)
        ann = load_annotation(path, taxonomy) if path.exists() else None
        out.append(build_exam(x, ann, sha256_path(path) if path.exists() else None))
    return sorted(out, key=lambda e: e.exam_date)


@dataclass(frozen=True)
class Label:
    present: float        # 1.0 / 0.0 / nan
    share: float          # in [0, 1] or nan
    vehicle_present: float


def _regular_points(exam: Exam) -> float | None:
    pts = [i.points for i in exam.regular_items]
    if not pts or any(p is None for p in pts):
        return None
    total = float(sum(pts))
    return total if total > 0 else None


def topic_labels(exam: Exam, codes: list[str], taxonomy: Taxonomy, mode: str) -> dict[str, Label]:
    """Coarse-topic labels; all-missing if the exam is not usable in `mode`.

    Unclassified items (no primary topic; only possible for engine labels, Phase 6.2) are unknown
    point mass: a topic not observed elsewhere in such an exam is *missing*, never 0, and shares
    stay fractions of the whole exam (unknown mass is not redistributed)."""
    if not exam.usable(mode):
        return {c: Label(NAN, NAN, NAN) for c in codes}
    total = _regular_points(exam)
    unknown = any(not it.topics for it in exam.regular_items)
    out = {}
    for c in codes:
        present = vehicle = 0.0
        num = 0.0
        for it in exam.regular_items:
            w = sum(v for k, v in it.topics.items() if taxonomy.coarse(k) == c)
            if w > 0:
                present = 1.0
                num += (it.points or 0.0) * w
            if any(taxonomy.coarse(v) == c for v in it.vehicles):
                vehicle = 1.0
        if unknown and present == 0.0:
            out[c] = Label(NAN, NAN, vehicle if vehicle else NAN)
        else:
            out[c] = Label(present, num / total if total else NAN, vehicle if not unknown or vehicle else NAN)
    return out


def task_group_labels(exam: Exam, groups: dict[str, list[str]], mode: str) -> dict[str, Label]:
    if not exam.usable(mode):
        return {g: Label(NAN, NAN, NAN) for g in groups}
    group_of = {t: g for g, ts in groups.items() for t in ts}
    total = _regular_points(exam)
    unknown = any(not it.types for it in exam.regular_items)
    pts = dict.fromkeys(groups, 0.0)
    present = dict.fromkeys(groups, 0.0)
    for it in exam.regular_items:
        for t in it.types:
            g = group_of[t]
            present[g] = 1.0
            pts[g] += (it.points or 0.0) / len(it.types)
    return {g: (Label(NAN, NAN, NAN) if unknown and not present[g] else
                Label(present[g], pts[g] / total if total else NAN, NAN)) for g in groups}


def is_missing(x: float) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))
