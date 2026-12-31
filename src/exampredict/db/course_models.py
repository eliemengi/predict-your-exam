"""Tables of the shared backend (migration 0005): any course, any number of workspaces.

All tables are new; the tables of the first module stay as they are. The files of the course stores remain the source of
truth, and ``course_import`` copies them. Content-derived rows are append-only: they carry the hash or the version of the
record they came from, and a changed record becomes a new row. Task texts, document bytes and local paths are not stored."""
from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import Boolean, CheckConstraint, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from exampredict.db.models import Base, JsonType

METHOD_KINDS = ("baseline", "heuristic", "ml", "statistical", "expert")


def _id() -> str:
    return uuid.uuid4().hex


class _Created:
    imported_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Workspace(_Created, Base):
    """Owner of private courses. Accounts and authentication do not exist yet; ``owner_ref`` stays an opaque reference."""
    __tablename__ = "workspace"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    slug: Mapped[str] = mapped_column(String(64), unique=True)
    owner_ref: Mapped[str | None] = mapped_column(String(128))


class BackendCourse(_Created, Base):
    __tablename__ = "backend_course"
    __table_args__ = (UniqueConstraint("workspace_id", "key"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspace.id"), index=True)
    key: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(200))
    module_code: Mapped[str] = mapped_column(String(64))
    language: Mapped[str] = mapped_column(String(8), default="de")


class _OfCourse(_Created):
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    course_id: Mapped[str] = mapped_column(ForeignKey("backend_course.id"), index=True)


class CourseTarget(_OfCourse, Base):
    """One version of the description of an examination (date, duration, scope status, authorisation)."""
    __tablename__ = "course_target"
    __table_args__ = (UniqueConstraint("course_id", "target_id", "sha256"), CheckConstraint("state in ('active','concluded','planned')"))
    target_id: Mapped[str] = mapped_column(String(128))
    state: Mapped[str] = mapped_column(String(16))
    sha256: Mapped[str] = mapped_column(String(64))
    data: Mapped[dict[str, Any]] = mapped_column(JsonType)


class CourseCatalogue(_OfCourse, Base):
    """One version of the units, topics and concepts from which a study scope is selected."""
    __tablename__ = "course_catalogue"
    __table_args__ = (UniqueConstraint("course_id", "catalogue_id", "version", "sha256"),)
    catalogue_id: Mapped[str] = mapped_column(String(128))
    version: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64))
    data: Mapped[dict[str, Any]] = mapped_column(JsonType)


class CourseTopic(_OfCourse, Base):
    __tablename__ = "course_topic"
    __table_args__ = (UniqueConstraint("course_id", "key"),)
    key: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(200))


class CourseTaskFamily(_OfCourse, Base):
    """A validated task family that the course can generate, with the strength of its check."""
    __tablename__ = "course_task_family"
    __table_args__ = (UniqueConstraint("course_id", "name", "version"),
                      CheckConstraint("level in ('exact','bounded','template_certified','human_review','unspecified')"))
    name: Mapped[str] = mapped_column(String(64))
    version: Mapped[str] = mapped_column(String(32))
    level: Mapped[str] = mapped_column(String(32))
    data: Mapped[dict[str, Any]] = mapped_column(JsonType)


class CourseDocument(_OfCourse, Base):
    """A document as described in one inventory version. ``locations`` is only a number: paths stay private."""
    __tablename__ = "course_document"
    __table_args__ = (UniqueConstraint("course_id", "sha256", "inventory_version"),)
    inventory_version: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(300))
    role: Mapped[str] = mapped_column(String(32))
    pages: Mapped[int | None] = mapped_column(Integer)
    semester: Mapped[str | None] = mapped_column(String(32))
    author: Mapped[str | None] = mapped_column(String(200))
    unit: Mapped[str | None] = mapped_column(String(64))
    note: Mapped[str | None] = mapped_column(Text)
    locations: Mapped[int] = mapped_column(Integer, default=0)


class CourseExamEvent(_OfCourse, Base):
    """A paper of one frozen corpus. ``provenance`` separates documented finals from practice papers and unproven claims."""
    __tablename__ = "course_exam_event"
    __table_args__ = (UniqueConstraint("course_id", "corpus_id", "key"),)
    corpus_id: Mapped[str] = mapped_column(String(64))
    key: Mapped[str] = mapped_column(String(64))
    position: Mapped[int] = mapped_column(Integer)
    semester: Mapped[str | None] = mapped_column(String(32))
    era: Mapped[str | None] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(64))
    provenance: Mapped[str | None] = mapped_column(String(64))
    total_points: Mapped[float | None] = mapped_column(Float)


class CourseExamItem(_Created, Base):
    __tablename__ = "course_exam_item"
    __table_args__ = (UniqueConstraint("event_id", "task", "part"), CheckConstraint("status in ('proposed','verified','rejected','needs_review')"))
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("course_exam_event.id"), index=True)
    task: Mapped[str] = mapped_column(String(16))
    part: Mapped[str] = mapped_column(String(16))
    points: Mapped[float | None] = mapped_column(Float)
    topics: Mapped[dict[str, Any]] = mapped_column(JsonType)
    method: Mapped[str | None] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(16), default="proposed")
    human_verified: Mapped[bool] = mapped_column(Boolean, default=False)


class CourseRun(_OfCourse, Base):
    """An evaluation or training run with its complete result."""
    __tablename__ = "course_run"
    __table_args__ = (UniqueConstraint("course_id", "run_id"), CheckConstraint("kind in ('evaluation','training')"))
    run_id: Mapped[str] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(16))
    corpus_id: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(128))
    sha256: Mapped[str] = mapped_column(String(64))
    result: Mapped[dict[str, Any]] = mapped_column(JsonType)


class CourseModelVersion(_OfCourse, Base):
    __tablename__ = "course_model_version"
    __table_args__ = (UniqueConstraint("course_id", "model_id"),
                      CheckConstraint("method_kind is null or method_kind in (" + ",".join(f"'{k}'" for k in METHOD_KINDS) + ")"))
    model_id: Mapped[str] = mapped_column(String(32))
    evaluation_run: Mapped[str | None] = mapped_column(String(64))
    method: Mapped[str | None] = mapped_column(String(128))
    method_kind: Mapped[str | None] = mapped_column(String(16))
    created_at: Mapped[str] = mapped_column(String(40))
    sha256: Mapped[str] = mapped_column(String(64))
    environment: Mapped[dict[str, Any]] = mapped_column(JsonType)
    body: Mapped[dict[str, Any]] = mapped_column(JsonType)


class CourseScope(_OfCourse, Base):
    """A saved selection. The request is stored, not its result: it is resolved against the present catalogue."""
    __tablename__ = "course_scope"
    __table_args__ = (UniqueConstraint("course_id", "name", "version"), CheckConstraint("purpose in ('prediction','generation')"))
    name: Mapped[str] = mapped_column(String(64))
    version: Mapped[int] = mapped_column(Integer)
    purpose: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[str] = mapped_column(String(40))
    sha256: Mapped[str] = mapped_column(String(64))
    request: Mapped[dict[str, Any]] = mapped_column(JsonType)
    catalogue: Mapped[dict[str, Any]] = mapped_column(JsonType)


class CoursePrediction(_OfCourse, Base):
    """A frozen forecast. Rows are written once and never updated."""
    __tablename__ = "course_prediction"
    __table_args__ = (UniqueConstraint("course_id", "key"),)
    key: Mapped[str] = mapped_column(String(128))
    target_id: Mapped[str] = mapped_column(String(128))
    model_id: Mapped[str | None] = mapped_column(String(32))
    frozen_at: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(64))
    sha256: Mapped[str] = mapped_column(String(64))
    payload: Mapped[dict[str, Any]] = mapped_column(JsonType)


class CourseGenerationRun(_OfCourse, Base):
    """The manifest of a generated practice paper (seed, scope, model, checks); its tasks stay in the file store."""
    __tablename__ = "course_generation_run"
    __table_args__ = (UniqueConstraint("course_id", "label"),)
    label: Mapped[str] = mapped_column(String(64))
    seed: Mapped[int] = mapped_column(Integer)
    model_id: Mapped[str | None] = mapped_column(String(32))
    commit: Mapped[str | None] = mapped_column(String(40))
    sha256: Mapped[str] = mapped_column(String(64))
    manifest: Mapped[dict[str, Any]] = mapped_column(JsonType)


TABLES = [c.__table__ for c in (Workspace, BackendCourse, CourseTarget, CourseCatalogue, CourseTopic, CourseTaskFamily, CourseDocument,
                                CourseExamEvent, CourseExamItem, CourseRun, CourseModelVersion, CourseScope, CoursePrediction,
                                CourseGenerationRun)]
