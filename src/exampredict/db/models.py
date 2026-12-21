"""SQLAlchemy ORM models — minimal normalized schema (see docs/architecture.md).

Design rules:
- Every content-derived row points back to a document (and page where applicable).
- Classifications carry `confidence` and `status` (proposed -> verified / rejected).
- Topic assignments are multi-label with a role (primary / vehicle) and a weight.
- Predictions are append-only; a frozen prediction stores the hash of its payload.
"""
from __future__ import annotations

import datetime as dt
import enum
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

JsonType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    pass


class ReviewStatus(str, enum.Enum):
    proposed = "proposed"        # machine- or agent-generated, not yet checked by a human
    verified = "verified"        # checked against the original PDF by a human
    rejected = "rejected"
    needs_review = "needs_review"


class ExamKind(str, enum.Enum):
    midterm = "midterm"
    final = "final"


class ExamAttempt(str, enum.Enum):
    main = "main"                # Haupttermin / first sitting
    resit = "resit"              # Nachtermin / Zweittermin
    unknown = "unknown"


def _enum(e: type[enum.Enum], name: str) -> Enum:
    return Enum(e, name=name, values_callable=lambda x: [m.value for m in x])


# --------------------------------------------------------------------------- organisation
class University(Base):
    __tablename__ = "university"
    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(32), unique=True)
    name: Mapped[str] = mapped_column(String(255))


class Module(Base):
    __tablename__ = "module"
    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(64), unique=True)
    name: Mapped[str] = mapped_column(String(255))
    degree_programme: Mapped[str | None] = mapped_column(String(255))
    university_id: Mapped[int] = mapped_column(ForeignKey("university.id"))
    university: Mapped[University] = relationship()


class Semester(Base):
    __tablename__ = "semester"
    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(16), unique=True)  # e.g. WS2023/24, SS2024
    term: Mapped[str] = mapped_column(String(2))                # WS | SS
    start_year: Mapped[int] = mapped_column(Integer)
    __table_args__ = (CheckConstraint("term in ('WS','SS')", name="ck_semester_term"),)


class Lecturer(Base):
    __tablename__ = "lecturer"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(255), unique=True)


class LecturerAssignment(Base):
    """Who was responsible for what — with explicit source and confidence."""

    __tablename__ = "lecturer_assignment"
    id: Mapped[int] = mapped_column(primary_key=True)
    lecturer_id: Mapped[int] = mapped_column(ForeignKey("lecturer.id"))
    module_id: Mapped[int] = mapped_column(ForeignKey("module.id"))
    semester_id: Mapped[int | None] = mapped_column(ForeignKey("semester.id"))
    role: Mapped[str] = mapped_column(String(32))  # lecture | exercise | final_author | midterm_author
    source: Mapped[str] = mapped_column(String(32))  # document_stated | owner_reported | inferred
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    evidence: Mapped[str | None] = mapped_column(Text)


# --------------------------------------------------------------------------- documents
class Document(Base):
    """One distinct file (identified by SHA-256). Originals are never modified."""

    __tablename__ = "document"
    id: Mapped[int] = mapped_column(primary_key=True)
    sha256: Mapped[str] = mapped_column(String(64), unique=True)
    doc_key: Mapped[str] = mapped_column(String(128), unique=True)  # stable human-readable id
    doc_type: Mapped[str] = mapped_column(String(32))
    title: Mapped[str | None] = mapped_column(String(512))
    module_id: Mapped[int | None] = mapped_column(ForeignKey("module.id"))
    semester_id: Mapped[int | None] = mapped_column(ForeignKey("semester.id"))
    page_count: Mapped[int] = mapped_column(Integer)
    size_bytes: Mapped[int] = mapped_column(Integer)
    source_path: Mapped[str] = mapped_column(Text)        # path relative to source dir / inside archive
    source_container: Mapped[str | None] = mapped_column(Text)  # e.g. archive file name
    container_sha256: Mapped[str | None] = mapped_column(String(64))
    pdf_metadata: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
    security_scan: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
    classification_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    classification_evidence: Mapped[str | None] = mapped_column(Text)
    version_label: Mapped[str | None] = mapped_column(String(64))  # e.g. "Stand: 7. Oktober 2026"
    supersedes_id: Mapped[int | None] = mapped_column(ForeignKey("document.id"))
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[ReviewStatus] = mapped_column(_enum(ReviewStatus, "review_status"), default=ReviewStatus.proposed)
    imported_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    pages: Mapped[list[DocumentPage]] = relationship(back_populates="document", cascade="all, delete-orphan")


class DocumentPage(Base):
    __tablename__ = "document_page"
    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("document.id", ondelete="CASCADE"))
    page_no: Mapped[int] = mapped_column(Integer)  # 1-based
    text_plain: Mapped[str] = mapped_column(Text)
    text_math: Mapped[str] = mapped_column(Text)   # with ^{..}/_{..} script markup
    extraction_flags: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
    extraction_confidence: Mapped[float] = mapped_column(Float)
    document: Mapped[Document] = relationship(back_populates="pages")
    __table_args__ = (UniqueConstraint("document_id", "page_no"),)


# --------------------------------------------------------------------------- examinations
class Exam(Base):
    __tablename__ = "exam"
    id: Mapped[int] = mapped_column(primary_key=True)
    exam_key: Mapped[str] = mapped_column(String(64), unique=True)  # e.g. MT-WS2023/24-main
    document_id: Mapped[int] = mapped_column(ForeignKey("document.id"))
    module_id: Mapped[int] = mapped_column(ForeignKey("module.id"))
    semester_id: Mapped[int] = mapped_column(ForeignKey("semester.id"))
    kind: Mapped[ExamKind] = mapped_column(_enum(ExamKind, "exam_kind"))
    attempt: Mapped[ExamAttempt] = mapped_column(_enum(ExamAttempt, "exam_attempt"))
    attempt_label: Mapped[str | None] = mapped_column(String(64))  # literal wording, e.g. "Zweittermin"
    exam_date: Mapped[dt.date] = mapped_column(Date)
    duration_minutes: Mapped[int | None] = mapped_column(Integer)
    total_points: Mapped[float] = mapped_column(Float)
    cover_points: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
    author_stated: Mapped[str | None] = mapped_column(String(255))  # only if printed on the document
    status: Mapped[ReviewStatus] = mapped_column(_enum(ReviewStatus, "review_status"), default=ReviewStatus.proposed)
    tasks: Mapped[list[ExamTask]] = relationship(back_populates="exam", cascade="all, delete-orphan",
                                                 order_by="ExamTask.number")


class ExamTask(Base):
    __tablename__ = "exam_task"
    id: Mapped[int] = mapped_column(primary_key=True)
    exam_id: Mapped[int] = mapped_column(ForeignKey("exam.id", ondelete="CASCADE"))
    number: Mapped[int] = mapped_column(Integer)
    heading: Mapped[str | None] = mapped_column(String(255))  # heading label printed on the sheet
    points: Mapped[float] = mapped_column(Float)
    points_expression: Mapped[str | None] = mapped_column(String(128))
    page_no: Mapped[int] = mapped_column(Integer)
    status: Mapped[ReviewStatus] = mapped_column(_enum(ReviewStatus, "review_status"), default=ReviewStatus.proposed)
    exam: Mapped[Exam] = relationship(back_populates="tasks")
    subtasks: Mapped[list[ExamSubtask]] = relationship(back_populates="task", cascade="all, delete-orphan",
                                                       order_by="ExamSubtask.position")
    __table_args__ = (UniqueConstraint("exam_id", "number"),)


class ExamSubtask(Base):
    """Smallest scored unit. A task without sub-parts gets one subtask with label ''."""

    __tablename__ = "exam_subtask"
    id: Mapped[int] = mapped_column(primary_key=True)
    task_id: Mapped[int] = mapped_column(ForeignKey("exam_task.id", ondelete="CASCADE"))
    label: Mapped[str] = mapped_column(String(8))
    position: Mapped[int] = mapped_column(Integer)
    points: Mapped[float | None] = mapped_column(Float)  # None = not itemised on the sheet
    is_bonus: Mapped[bool] = mapped_column(Boolean, default=False)
    page_no: Mapped[int] = mapped_column(Integer)
    task: Mapped[ExamTask] = relationship(back_populates="subtasks")
    topics: Mapped[list[SubtaskTopic]] = relationship(cascade="all, delete-orphan")
    task_types: Mapped[list[SubtaskTaskType]] = relationship(cascade="all, delete-orphan")
    __table_args__ = (UniqueConstraint("task_id", "label"),)


# --------------------------------------------------------------------------- exercises / lectures
class Exercise(Base):
    __tablename__ = "exercise"
    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("document.id", ondelete="CASCADE"))
    series: Mapped[str] = mapped_column(String(32))   # regular | supplementary | solution | legacy_chapter
    unit_kind: Mapped[str] = mapped_column(String(16))  # week | chapter
    unit_no: Mapped[int] = mapped_column(Integer)
    number: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(255))
    page_no: Mapped[int] = mapped_column(Integer)
    version_label: Mapped[str | None] = mapped_column(String(64))
    topics: Mapped[list[ExerciseTopic]] = relationship(cascade="all, delete-orphan")
    __table_args__ = (UniqueConstraint("document_id", "unit_no", "number"),)


class LectureUnit(Base):
    __tablename__ = "lecture_unit"
    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("document.id", ondelete="CASCADE"))
    number: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(255))
    block: Mapped[str | None] = mapped_column(String(128))
    page_start: Mapped[int] = mapped_column(Integer)
    page_end: Mapped[int] = mapped_column(Integer)
    __table_args__ = (UniqueConstraint("document_id", "number"),)


# --------------------------------------------------------------------------- taxonomy & annotation
class Topic(Base):
    __tablename__ = "topic"
    id: Mapped[int] = mapped_column(primary_key=True)
    taxonomy_id: Mapped[str] = mapped_column(String(64))
    taxonomy_version: Mapped[int] = mapped_column(Integer)
    code: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(255))
    parent_id: Mapped[int | None] = mapped_column(ForeignKey("topic.id"))
    block: Mapped[str | None] = mapped_column(String(8))
    level: Mapped[int] = mapped_column(Integer)
    conditional: Mapped[bool] = mapped_column(Boolean, default=False)
    __table_args__ = (UniqueConstraint("taxonomy_id", "taxonomy_version", "code"),)


class TaskType(Base):
    __tablename__ = "task_type"
    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(32), unique=True)
    name: Mapped[str] = mapped_column(String(255))


class _AnnotationMixin:
    role: Mapped[str] = mapped_column(String(16), default="primary")  # primary | vehicle
    weight: Mapped[float] = mapped_column(Float, default=1.0)
    confidence: Mapped[float] = mapped_column(Float, default=0.5)
    annotator: Mapped[str] = mapped_column(String(64))
    status: Mapped[ReviewStatus] = mapped_column(_enum(ReviewStatus, "review_status"), default=ReviewStatus.proposed)
    note: Mapped[str | None] = mapped_column(Text)


class SubtaskTopic(_AnnotationMixin, Base):
    __tablename__ = "subtask_topic"
    id: Mapped[int] = mapped_column(primary_key=True)
    subtask_id: Mapped[int] = mapped_column(ForeignKey("exam_subtask.id", ondelete="CASCADE"))
    topic_id: Mapped[int] = mapped_column(ForeignKey("topic.id"))
    topic: Mapped[Topic] = relationship()
    # AI-assisted re-examination (verdict/note/reviewer label). Never a human verification.
    ai_review: Mapped[dict[str, Any] | None] = mapped_column(JsonType)
    __table_args__ = (UniqueConstraint("subtask_id", "topic_id", "role"),
                      CheckConstraint("weight > 0 and weight <= 1", name="ck_subtask_topic_weight"))


class SubtaskTaskType(_AnnotationMixin, Base):
    __tablename__ = "subtask_task_type"
    id: Mapped[int] = mapped_column(primary_key=True)
    subtask_id: Mapped[int] = mapped_column(ForeignKey("exam_subtask.id", ondelete="CASCADE"))
    task_type_id: Mapped[int] = mapped_column(ForeignKey("task_type.id"))
    task_type: Mapped[TaskType] = relationship()
    __table_args__ = (UniqueConstraint("subtask_id", "task_type_id"),)


class ExerciseTopic(_AnnotationMixin, Base):
    __tablename__ = "exercise_topic"
    id: Mapped[int] = mapped_column(primary_key=True)
    exercise_id: Mapped[int] = mapped_column(ForeignKey("exercise.id", ondelete="CASCADE"))
    topic_id: Mapped[int] = mapped_column(ForeignKey("topic.id"))
    topic: Mapped[Topic] = relationship()
    __table_args__ = (UniqueConstraint("exercise_id", "topic_id", "role"),)


class SimilarityLink(Base):
    __tablename__ = "similarity_link"
    id: Mapped[int] = mapped_column(primary_key=True)
    left_kind: Mapped[str] = mapped_column(String(16))   # exercise | exam_task
    left_id: Mapped[int] = mapped_column(Integer)
    right_kind: Mapped[str] = mapped_column(String(16))
    right_id: Mapped[int] = mapped_column(Integer)
    method: Mapped[str] = mapped_column(String(64))
    score: Mapped[float] = mapped_column(Float)
    status: Mapped[ReviewStatus] = mapped_column(_enum(ReviewStatus, "review_status"), default=ReviewStatus.proposed)
    level: Mapped[str | None] = mapped_column(String(32))   # exact | near_identical | same_structure | ...
    evidence: Mapped[dict[str, Any] | None] = mapped_column(JsonType)


class ReviewFlag(Base):
    """Something a human must check against the original PDF. Never auto-resolved."""

    __tablename__ = "review_flag"
    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int | None] = mapped_column(ForeignKey("document.id", ondelete="CASCADE"))
    page_no: Mapped[int | None] = mapped_column(Integer)
    entity: Mapped[str | None] = mapped_column(String(128))
    kind: Mapped[str] = mapped_column(String(64))
    severity: Mapped[str] = mapped_column(String(16))  # info | warning | error
    message: Mapped[str] = mapped_column(Text)
    resolved: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# --------------------------------------------------------------------------- experiments & predictions
class DatasetSnapshot(Base):
    """Registry of feature-dataset snapshots. Rows live in data/datasets/ (git-ignored);
    snapshots are never overwritten — a changed dataset gets a new version."""

    __tablename__ = "dataset_snapshot"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    content_sha256: Mapped[str] = mapped_column(String(64), unique=True)
    description: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    dataset_id: Mapped[str | None] = mapped_column(String(128))
    version: Mapped[str | None] = mapped_column(String(64))
    mode: Mapped[str | None] = mapped_column(String(16))            # exploratory | validated
    target_id: Mapped[str | None] = mapped_column(String(128))
    cutoff: Mapped[dt.date | None] = mapped_column(Date)
    feature_schema_version: Mapped[int | None] = mapped_column(Integer)
    taxonomy_version: Mapped[str | None] = mapped_column(String(32))
    code_commit: Mapped[str | None] = mapped_column(String(40))
    code_dirty: Mapped[bool | None] = mapped_column(Boolean)
    verification_status: Mapped[str | None] = mapped_column(String(32))
    n_rows: Mapped[int | None] = mapped_column(Integer)
    n_features: Mapped[int | None] = mapped_column(Integer)
    path: Mapped[str | None] = mapped_column(Text)
    details: Mapped[dict[str, Any] | None] = mapped_column(JsonType)
    __table_args__ = (UniqueConstraint("dataset_id", "version", name="uq_dataset_snapshot_dataset_version"),
                      CheckConstraint("mode in ('exploratory','validated')", name="ck_dataset_snapshot_mode"))


class Experiment(Base):
    __tablename__ = "experiment"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    method: Mapped[str] = mapped_column(String(64))
    method_kind: Mapped[str] = mapped_column(String(16))  # baseline | heuristic | ml | statistical | expert
    params: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
    code_version: Mapped[str | None] = mapped_column(String(64))
    dataset_snapshot_id: Mapped[int | None] = mapped_column(ForeignKey("dataset_snapshot.id"))
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    # Phase 4 (migration 0003): evaluation-run provenance
    run_id: Mapped[str | None] = mapped_column(String(64))
    version: Mapped[int | None] = mapped_column(Integer)
    mode: Mapped[str | None] = mapped_column(String(16))                 # exploratory | validated
    status: Mapped[str | None] = mapped_column(String(16))               # provisional | validated
    verification_status: Mapped[str | None] = mapped_column(String(32))
    taxonomy_version: Mapped[str | None] = mapped_column(String(32))
    annotation_version: Mapped[str | None] = mapped_column(String(64))   # snapshot source_snapshot_id
    code_dirty: Mapped[bool | None] = mapped_column(Boolean)
    result_sha256: Mapped[str | None] = mapped_column(String(64))
    details: Mapped[dict[str, Any] | None] = mapped_column(JsonType)
    # Phase 5 (migration 0004): model registry
    model_family: Mapped[str | None] = mapped_column(String(64))
    random_seed: Mapped[int | None] = mapped_column(Integer)
    feature_set: Mapped[list[str] | None] = mapped_column(JsonType)
    environment: Mapped[dict[str, Any] | None] = mapped_column(JsonType)     # dependency versions
    __table_args__ = (CheckConstraint("method_kind in ('baseline','heuristic','ml','statistical','expert',"
                                      "'combined')",
                                      name="ck_experiment_method_kind"),
                      UniqueConstraint("run_id", "method", name="uq_experiment_run_method"))


class FoldResult(Base):
    """One held-out exam of one evaluation scheme for one experiment (append-only).

    Exams are referenced by their stable key, not by FK, so `db-load` can rebuild derived tables
    without invalidating evaluation history."""

    __tablename__ = "fold_result"
    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiment.id"))
    scheme: Mapped[str] = mapped_column(String(128))
    test_exam_key: Mapped[str] = mapped_column(String(32))
    prediction_cutoff: Mapped[dt.date] = mapped_column(Date)
    train_exam_keys: Mapped[list[str]] = mapped_column(JsonType)
    n_train: Mapped[int] = mapped_column(Integer)
    metrics: Mapped[dict[str, Any]] = mapped_column(JsonType)
    predictions: Mapped[dict[str, Any]] = mapped_column(JsonType)
    # Phase 5 (migration 0004): fitted-model diagnostics and the local artifact (git-ignored)
    fit: Mapped[dict[str, Any] | None] = mapped_column(JsonType)
    artifact_path: Mapped[str | None] = mapped_column(String(512))
    artifact_sha256: Mapped[str | None] = mapped_column(String(64))
    __table_args__ = (UniqueConstraint("experiment_id", "scheme", "test_exam_key", name="uq_fold_result"),)


class Prediction(Base):
    __tablename__ = "prediction"
    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiment.id"))
    target_id: Mapped[str] = mapped_column(String(128))
    information_cutoff: Mapped[dt.date] = mapped_column(Date)
    frozen_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict[str, Any]] = mapped_column(JsonType)
    payload_sha256: Mapped[str] = mapped_column(String(64))
    is_backtest: Mapped[bool] = mapped_column(Boolean, default=False)


class EvaluationResult(Base):
    __tablename__ = "evaluation_result"
    id: Mapped[int] = mapped_column(primary_key=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("prediction.id"))
    exam_id: Mapped[int] = mapped_column(ForeignKey("exam.id"))
    metric: Mapped[str] = mapped_column(String(64))
    value: Mapped[float] = mapped_column(Float)
    details: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
