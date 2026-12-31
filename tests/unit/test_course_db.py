"""Tables of the shared backend and the import of a course store. SQLite in memory plus the PostgreSQL statements of the
migration; the run against a server is part of ``tests/integration/test_db.py``."""
from __future__ import annotations

import importlib.util
import io
import re

import pytest
import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from exampredict.backend import courses as K
from exampredict.backend.contracts import BackendError
from exampredict.backend.service import Backend
from exampredict.config import PROJECT_ROOT
from exampredict.coursemodel import backtest as B
from exampredict.db import course_import as D
from exampredict.db import course_models as T
from exampredict.db.models import Base
from tests.unit.coursemodel_synth import make_course


def migration():
    spec = importlib.util.spec_from_file_location("m0005", PROJECT_ROOT / "migrations/versions/0005_shared_backend.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    B.run(make_course(root))
    b = Backend(courses=K.load_courses(root / "config", root / "data/courses", root))
    b.train("synth")
    b.save_scope("synth", "now", "generation", {"mode": "taught"})
    b.register("synth", [{"sha256": "a" * 64, "name": "a.pdf", "role": "exercise", "locations": ["C:/secret/place/a.pdf"]}])
    return b


@pytest.fixture
def session():
    engine = sa.create_engine("sqlite://")
    Base.metadata.create_all(engine, tables=T.TABLES)
    with Session(engine) as s:
        yield s
    engine.dispose()


def test_migration_equals_the_models_and_can_be_undone_while_empty():
    engine, m = sa.create_engine("sqlite://"), migration()
    with engine.connect() as c:
        ctx = MigrationContext.configure(c, opts={"compare_type": True, "include_object": lambda o, n, t, r, x: t != "table" or n in m.TABLES})
        with Operations.context(ctx):
            m.upgrade()
            assert set(sa.inspect(c).get_table_names()) == {t.name for t in T.TABLES} == set(m.TABLES)
            assert compare_metadata(ctx, Base.metadata) == []
            c.execute(sa.text("insert into workspace (id, slug) values ('1', 'x')"))
            with pytest.raises(RuntimeError, match="refusing to downgrade"):
                m.downgrade()
            c.execute(sa.text("delete from workspace"))
            m.downgrade()
            assert sa.inspect(c).get_table_names() == []


def test_postgres_statements_only_create():
    buf, m = io.StringIO(), migration()
    ctx = MigrationContext.configure(dialect_name="postgresql", opts={"as_sql": True, "output_buffer": buf})
    with Operations.context(ctx):
        m.upgrade()
    sql = buf.getvalue()
    verbs = {re.match(r"\s*(\w+ (?:UNIQUE )?\w+)", x)[1] for x in sql.split(";") if x.strip()}
    assert verbs == {"CREATE TABLE", "CREATE INDEX"} and "JSONB" in sql
    old = {t for t in Base.metadata.tables if t not in m.TABLES}
    assert old and not any(re.search(rf"\b(TABLE|ON|REFERENCES) {t}\b", sql) for t in old)


def test_import_is_complete_repeatable_and_free_of_paths(backend, session):
    n = D.import_course(session, backend, "synth")
    assert n["course_exam_event"] == 13 and n["course_exam_item"] == 104 and n["course_run"] == n["course_model_version"] == n["course_scope"] == 1
    assert n["course_task_family"] == 31 and D.import_course(session, backend, "synth") == {}
    text = " ".join(str(dict(r)) for t in T.TABLES for r in session.execute(sa.select(t)).mappings())
    assert "secret" not in text and session.scalar(sa.select(T.CourseDocument.locations)) == 1
    assert set(session.scalars(sa.select(T.CourseExamItem.status))) == {"proposed"}
    assert not any(session.scalars(sa.select(T.CourseExamItem.human_verified)))


def test_changed_material_is_a_new_row_and_a_changed_record_an_error(backend, session):
    D.import_course(session, backend, "synth")
    backend.register("synth", [{"sha256": "a" * 64, "name": "a.pdf", "role": "exercise", "semester": "WS2030/31"}])
    assert D.import_course(session, backend, "synth") == {"course_document": 1}
    run = session.scalar(sa.select(T.CourseRun))
    run.sha256 = "0" * 64
    session.flush()
    with pytest.raises(D.ImportConflict, match="never changed"):
        D.import_course(session, backend, "synth")


def test_two_workspaces_hold_the_same_course_separately(backend, session):
    a = D.import_course(session, backend, "synth", "one")
    assert D.import_course(session, backend, "synth", "two") == a
    assert session.scalar(sa.select(sa.func.count()).select_from(T.BackendCourse)) == 2


@pytest.mark.parametrize("row", [lambda c: T.CourseRun(course_id=c, run_id="r", kind="guess", status="s", sha256="0", result={}),
                                 lambda c: T.CourseModelVersion(course_id=c, model_id="m", method_kind="magic", created_at="", sha256="0", environment={}, body={}),
                                 lambda c: T.CourseScope(course_id=c, name="n", version=1, purpose="other", created_at="", sha256="0", request={}, catalogue={})])
def test_constraints(session, row):
    ws = T.Workspace(slug="w")
    session.add(ws)
    session.flush()
    c = T.BackendCourse(workspace_id=ws.id, key="k", name="n", module_code="m")
    session.add(c)
    session.flush()
    session.add(row(c.id))
    with pytest.raises(IntegrityError):
        session.flush()
    session.rollback()


def test_missing_tables_and_missing_server_are_explained(backend, monkeypatch):
    with Session(sa.create_engine("sqlite://")) as s, pytest.raises(BackendError, match="alembic upgrade head"):
        D.import_course(s, backend, "synth")
    from exampredict.db import session as S
    monkeypatch.setattr(S, "get_engine", lambda: sa.create_engine(sa.URL.create("postgresql+psycopg", "u", host="127.0.0.1", port=1, database="x"), connect_args={"connect_timeout": 2}))
    with pytest.raises(BackendError, match="nothing was stored"):
        D.command("synth", False, b=backend)
    assert D.command("synth", True, b=backend)["backend_course"] == 1
    assert D.jsonable({"a": float("nan"), "b": {3, 1}}) == {"a": None, "b": [1, 3]}


def test_dry_run_finds_what_only_postgres_would_refuse(backend, monkeypatch):
    real = D._records
    for name, message in (("x" * 65, "longer than 64"), ("a\0b", "NUL")):
        monkeypatch.setattr(D, "_records", lambda s, n, of, b, c, name=name: (real(s, n, of, b, c), D._add(s, n, T.CourseTopic, {**of, "key": name}, {"name": "t"})))
        with pytest.raises(D.ImportConflict, match=message):
            D.dry_run(backend, "synth")
