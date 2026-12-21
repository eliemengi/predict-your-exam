"""Load manifest + segments + annotations into PostgreSQL.

Strategy: derived content tables are fully rebuilt from data/ on every load (the files are the
source of truth and are themselves reproducible from the originals). The load refuses to run if
evaluation results exist, so frozen predictions/evaluations can never be silently orphaned.
"""
from __future__ import annotations

import datetime as dt
import json
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from exampredict.annotation import load_annotation, load_taxonomy, subtask_ref
from exampredict.config import Settings
from exampredict.db import models as m
from exampredict.ingest.inventory import read_manifest

OWNER_REPORTED_ASSIGNMENTS = []  # Public profile has no personal assignments.


def _semester(session: Session, code: str) -> m.Semester:
    sem = session.scalar(select(m.Semester).where(m.Semester.code == code))
    if sem is None:
        sem = m.Semester(code=code, term=code[:2], start_year=int(code[2:6]))
        session.add(sem)
        session.flush()
    return sem


def _lecturer(session: Session, name: str) -> m.Lecturer:
    lec = session.scalar(select(m.Lecturer).where(m.Lecturer.name == name))
    if lec is None:
        lec = m.Lecturer(name=name)
        session.add(lec)
        session.flush()
    return lec


def _clean_person(raw: str) -> str:
    for title in ("Prof. Dr. ", "Dr. ", "M.Sc. ", "Prof. "):
        raw = raw.replace(title, "")
    return raw.strip()


def load_all(session: Session, settings: Settings) -> dict[str, Any]:
    if session.scalar(select(func.count()).select_from(m.EvaluationResult)):
        raise RuntimeError("evaluation results exist; refusing to rebuild content tables")
    manifest = read_manifest(settings.manifest_path)
    seg = json.loads((settings.interim_dir / "segments.json").read_text(encoding="utf-8"))
    tax = load_taxonomy()

    for model in (m.SubtaskTopic, m.SubtaskTaskType, m.ExerciseTopic, m.SimilarityLink, m.ReviewFlag,
                  m.ExamSubtask, m.ExamTask, m.Exam, m.Exercise, m.LectureUnit, m.DocumentPage,
                  m.LecturerAssignment):
        session.execute(delete(model))
    session.execute(m.Document.__table__.update().values(supersedes_id=None))
    session.execute(delete(m.Document))
    session.flush()

    uni = session.scalar(select(m.University).where(m.University.code == "HKA")) or m.University(
        code="HKA", name="Demo University")
    session.add(uni)
    session.flush()
    module = session.scalar(select(m.Module).where(m.Module.code == "HKA-IWI-MATH1")) or m.Module(
        code="HKA-IWI-MATH1", name="Mathematik 1", degree_programme="Informatik", university_id=uni.id)
    session.add(module)
    session.flush()

    # taxonomy (idempotent upsert by code)
    topic_ids: dict[str, int] = {}
    for code, t in tax.topics.items():
        row = session.scalar(select(m.Topic).where(m.Topic.taxonomy_id == tax.taxonomy_id,
                                                   m.Topic.taxonomy_version == tax.version, m.Topic.code == code))
        if row is None:
            row = m.Topic(taxonomy_id=tax.taxonomy_id, taxonomy_version=tax.version, code=code)
            session.add(row)
        row.name, row.block, row.level = t["name"], tax.topics[tax.coarse(code)].get("block"), tax.level(code)
        row.conditional = tax.is_conditional(code)
        session.flush()
        topic_ids[code] = row.id
    for code, t in tax.topics.items():
        if t.get("parent"):
            session.get(m.Topic, topic_ids[code]).parent_id = topic_ids[t["parent"]]
    tt_ids: dict[str, int] = {}
    for code, name in tax.task_types.items():
        row = session.scalar(select(m.TaskType).where(m.TaskType.code == code)) or m.TaskType(code=code, name=name)
        row.name = name
        session.add(row)
        session.flush()
        tt_ids[code] = row.id

    # documents + pages
    doc_ids: dict[str, int] = {}
    for e in manifest:
        if e.doc_type == "unsupported" or e.duplicate_of:
            continue
        doc = m.Document(
            sha256=e.sha256, doc_key=e.doc_key, doc_type=e.doc_type, title=(e.title or "")[:512],
            module_id=module.id if e.doc_type != "external_textbook" else None, page_count=e.page_count,
            size_bytes=e.size_bytes, source_path=e.source_path, source_container=e.source_container,
            container_sha256=e.container_sha256, pdf_metadata=e.pdf_metadata, security_scan=e.security_scan,
            classification_confidence=e.classification_confidence,
            classification_evidence=e.classification_evidence, version_label=e.version_label)
        session.add(doc)
        session.flush()
        doc_ids[e.doc_key] = doc.id
        pages = json.loads((settings.interim_dir / "pages" / f"{e.sha256}.json").read_text(encoding="utf-8"))
        session.add_all(m.DocumentPage(document_id=doc.id, page_no=p["page_no"], text_plain=p["text_plain"],
                                       text_math=p["text_math"], extraction_flags=p["flags"],
                                       extraction_confidence=p["confidence"]) for p in pages)
    # script versions: newer lecture_script supersedes older (by PDF creation date)
    scripts = sorted((e for e in manifest if e.doc_type == "lecture_script"),
                     key=lambda e: e.pdf_metadata.get("creationDate", ""))
    for older, newer in zip(scripts, scripts[1:]):
        session.get(m.Document, doc_ids[newer.doc_key]).supersedes_id = doc_ids[older.doc_key]

    # exams
    for x in seg["exams"]:
        sem = _semester(session, x["semester"])
        exam = m.Exam(exam_key=x["exam_key"], document_id=doc_ids[x["doc_key"]], module_id=module.id,
                      semester_id=sem.id, kind=m.ExamKind(x["kind"]), attempt=m.ExamAttempt(x["attempt"]),
                      attempt_label=x["attempt_label"], exam_date=dt.date.fromisoformat(x["exam_date"]),
                      duration_minutes=x["duration_minutes"], total_points=x["total_points"],
                      cover_points=x["cover_points"], author_stated=x["author_stated"])
        session.add(exam)
        session.flush()
        session.get(m.Document, doc_ids[x["doc_key"]]).semester_id = sem.id
        for t in x["tasks"]:
            task = m.ExamTask(exam_id=exam.id, number=t["number"], heading=t["heading"][:255], points=t["points"],
                              points_expression=t["points_expression"], page_no=t["page_no"])
            session.add(task)
            session.flush()
            for s in t["subtasks"]:
                session.add(m.ExamSubtask(task_id=task.id, label=s["label"], position=s["position"],
                                          points=s["points"], is_bonus=s["is_bonus"], page_no=s["page_no"]))
        for f in x["flags"]:
            session.add(m.ReviewFlag(document_id=doc_ids[x["doc_key"]], page_no=f["page_no"],
                                     entity=f"{x['exam_key']}:{f['entity']}" if f["entity"] else x["exam_key"],
                                     kind=f["kind"], severity=f["severity"], message=f["message"]))
        if x["author_stated"]:
            session.add(m.LecturerAssignment(
                lecturer_id=_lecturer(session, _clean_person(x["author_stated"])).id, module_id=module.id,
                semester_id=sem.id, role="final_author" if x["kind"] == "final" else "midterm_author",
                source="document_stated", confidence=1.0, evidence=f"'Dozent:' on cover of {x['doc_key']}"))
    for name, role, sem_code, conf, evidence in OWNER_REPORTED_ASSIGNMENTS:
        session.add(m.LecturerAssignment(lecturer_id=_lecturer(session, name).id, module_id=module.id,
                                         semester_id=_semester(session, sem_code).id, role=role,
                                         source="owner_reported", confidence=conf, evidence=evidence))
    session.flush()

    # annotations
    ann_dir = settings.annotations_dir / tax.taxonomy_id
    n_ann = 0
    subtask_ids: dict[str, int] = {}
    for path in sorted(ann_dir.glob("*.yaml")) if ann_dir.exists() else []:
        report = seg["annotations"].get(path.stem, {})
        if not report.get("valid"):
            continue  # invalid annotations are never loaded
        ann = load_annotation(path, tax)
        exam = session.scalar(select(m.Exam).where(m.Exam.exam_key == ann.exam_key))
        for task in exam.tasks:
            for sub in task.subtasks:
                item = ann.items.get(subtask_ref(task.number, sub.label))
                if item is None:
                    continue
                st = m.ReviewStatus(item.status)
                subtask_ids[f"{ann.exam_key}:{subtask_ref(task.number, sub.label)}"] = sub.id
                ai = ({"verdict": item.ai_verdict, "note": item.ai_note, "previous": item.previous,
                       "reviewer": ann.ai_review.reviewer, "date": ann.ai_review.date, "human_verification": False,
                       # Phase 6.1 provenance (no migration needed: JSON column): later passes and the
                       # append-only revision trail; a flag from any pass persists.
                       "flagged_any_pass": item.ai_flagged, "latest_verdict": item.latest_verdict,
                       "revisions": item.revisions or None}
                      if item.ai_verdict and ann.ai_review else None)
                for code, w in item.topics.items():
                    session.add(m.SubtaskTopic(subtask_id=sub.id, topic_id=topic_ids[code], role="primary",
                                               weight=w, confidence=item.confidence, annotator=ann.annotator,
                                               status=st, note=item.note, ai_review=ai))
                for code in item.vehicles:
                    session.add(m.SubtaskTopic(subtask_id=sub.id, topic_id=topic_ids[code], role="vehicle",
                                               weight=1.0, confidence=item.confidence, annotator=ann.annotator,
                                               status=st))
                for code in item.types:
                    session.add(m.SubtaskTaskType(subtask_id=sub.id, task_type_id=tt_ids[code], role="primary",
                                                  confidence=item.confidence, annotator=ann.annotator, status=st))
                n_ann += 1

    # exercises, lecture units, similarity, flags
    ex_ids: dict[str, int] = {}
    for x in seg["exercises"]:
        row = m.Exercise(document_id=doc_ids[x["doc_key"]], series=x["series"], unit_kind=x["unit_kind"],
                         unit_no=x["unit_no"], number=x["number"], title=x["title"][:255], page_no=x["page_no"],
                         version_label=x["version_label"])
        session.add(row)
        session.flush()
        ex_ids[f"{x['doc_key']}#{x['unit_kind']}{x['unit_no']}.{x['number']}"] = row.id
    for u in seg["lecture_units"]:
        session.add(m.LectureUnit(document_id=doc_ids[u["doc_key"]], number=u["number"], title=u["title"],
                                  block=u["block"], page_start=u["page_start"], page_end=u["page_end"]))
    for n in seg["near_duplicates"]:
        session.add(m.SimilarityLink(left_kind="exercise", left_id=ex_ids[n["left"]], right_kind="exercise",
                                     right_id=ex_ids[n["right"]], method=n["method"], score=n["score"]))
    n_struct = _load_phase3_links(session, settings, ex_ids, subtask_ids, topic_ids)
    for f in seg["flags"]:
        session.add(m.ReviewFlag(document_id=doc_ids.get(f["doc_key"]), page_no=f.get("page_no"),
                                 kind=f["kind"], severity=f["severity"], message=f["message"]))
    session.flush()
    counts = {t.__tablename__: session.scalar(select(func.count()).select_from(t))
              for t in (m.Document, m.DocumentPage, m.Exam, m.ExamTask, m.ExamSubtask, m.SubtaskTopic,
                        m.SubtaskTaskType, m.Exercise, m.LectureUnit, m.SimilarityLink, m.ReviewFlag,
                        m.Topic, m.TaskType, m.LecturerAssignment)}
    counts["annotated_subtasks"] = n_ann
    counts["exercise_topic"] = session.scalar(select(func.count()).select_from(m.ExerciseTopic))
    counts["structural_links"] = n_struct
    return counts


def _load_phase3_links(session: Session, settings: Settings, ex_ids: dict[str, int],
                       subtask_ids: dict[str, int], topic_ids: dict[str, int]) -> int:
    """Rule-based exercise topics and structural exam-item -> exercise links (all `proposed`)."""
    from exampredict.features.curriculum import RULES_ANNOTATOR, exercise_topics
    from exampredict.features.dataset import load_context, resolve_cutoff, structural_links

    ctx = load_context(settings)
    for e in exercise_topics(ctx.segments["exercises"], ctx.fcfg.raw, ctx.descriptors):
        for code in e.topics:
            session.add(m.ExerciseTopic(exercise_id=ex_ids[e.ex_id], topic_id=topic_ids[code], role="primary",
                                        weight=1.0, confidence=0.6 if e.method == "title_rule" else 0.4,
                                        annotator=RULES_ANNOTATOR, status=m.ReviewStatus.proposed,
                                        note=f"mapping={e.method}"))
    cutoff, _ = resolve_cutoff(ctx.target, None)
    history = [x for x in ctx.exams if x.exam_date < cutoff]
    n = 0
    for lk in structural_links(ctx, history, cutoff):
        if lk.left not in subtask_ids:
            continue
        session.add(m.SimilarityLink(left_kind="exam_subtask", left_id=subtask_ids[lk.left],
                                     right_kind="exercise", right_id=ex_ids[lk.right],
                                     method="descriptor_jaccard_v1", score=lk.score, level=lk.level,
                                     evidence=lk.evidence | {"left_ref": lk.left, "right_ref": lk.right}))
        n += 1
    return n
