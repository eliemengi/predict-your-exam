"""PostgreSQL integration. Skipped when the container is not reachable."""
import pytest
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from exampredict.config import PROJECT_ROOT
from exampredict.db import models as m

pytestmark = pytest.mark.db


def test_server_is_local_postgres(db_engine):
    with db_engine.connect() as c:
        assert "PostgreSQL" in c.execute(text("select version()")).scalar_one()
    assert db_engine.url.host in ("127.0.0.1", "localhost")


def test_migrations_at_head(db_engine):
    script = ScriptDirectory.from_config(Config(str(PROJECT_ROOT / "alembic.ini")))
    with db_engine.connect() as c:
        assert MigrationContext.configure(c).get_current_revision() == script.get_current_head()


def test_loaded_counts(db_engine):
    with Session(db_engine) as s:
        if not s.scalar(select(func.count()).select_from(m.Document)):
            pytest.skip("database not loaded (run `exampredict db-load`)")
        assert s.scalar(select(func.count()).select_from(m.Document)) == 37
        assert s.scalar(select(func.count()).select_from(m.Exam).where(m.Exam.kind == m.ExamKind.midterm)) == 6
        # every scored midterm sub-part has exactly primary topic weights summing to 1
        rows = s.execute(select(m.SubtaskTopic.subtask_id, func.sum(m.SubtaskTopic.weight))
                         .where(m.SubtaskTopic.role == "primary").group_by(m.SubtaskTopic.subtask_id)).all()
        assert rows and all(abs(w - 1) < 1e-9 for _, w in rows)
        # no annotation is falsely marked as verified
        assert not s.scalar(select(func.count()).select_from(m.SubtaskTopic)
                            .where(m.SubtaskTopic.status == m.ReviewStatus.verified))


def test_weight_constraint_enforced(db_engine):
    with Session(db_engine) as s:
        sub_id = s.scalar(select(m.ExamSubtask.id).limit(1))
        topic_id = s.scalar(select(m.Topic.id).limit(1))
        if sub_id is None or topic_id is None:
            pytest.skip("database not loaded")
        s.add(m.SubtaskTopic(subtask_id=sub_id, topic_id=topic_id, role="test", weight=1.5, annotator="t"))
        with pytest.raises(IntegrityError):
            s.flush()
        s.rollback()


def test_dataset_snapshot_registry_is_idempotent(db_engine):
    from exampredict.features.registry import register

    meta = {"dataset_id": "pytest_tmp", "version": "v-test", "mode": "exploratory", "provisional": True,
            "target_id": "t", "cutoff": "2026-12-07", "feature_schema_version": 1, "taxonomy_version": "x@1",
            "code": {"commit": None, "dirty": True}, "verification_status": "proposed", "n_rows": 1,
            "n_features": 1, "content_sha256": "0" * 63 + "f"}
    with Session(db_engine) as s:
        sid, created = register(s, meta, "/tmp/x")
        sid2, created2 = register(s, meta, "/tmp/x")
        assert created and not created2 and sid == sid2
        row = s.get(m.DatasetSnapshot, sid)
        assert row.mode == "exploratory" and row.verification_status == "proposed"
        s.add(m.DatasetSnapshot(name="bad", content_sha256="1" * 64, dataset_id="pytest_tmp2", version="v",
                                mode="trained"))
        with pytest.raises(IntegrityError):
            s.flush()
        s.rollback()   # nothing from this test is persisted


def test_phase3_rows_loaded(db_engine):
    with Session(db_engine) as s:
        if not s.scalar(select(func.count()).select_from(m.Document)):
            pytest.skip("database not loaded")
        links = s.scalars(select(m.SimilarityLink).where(m.SimilarityLink.method == "descriptor_jaccard_v1")).all()
        assert links and all(lk.evidence and "shared_tags" in lk.evidence and lk.level for lk in links)
        assert all(lk.status == m.ReviewStatus.proposed for lk in links)
        ai = s.scalars(select(m.SubtaskTopic.ai_review).where(m.SubtaskTopic.ai_review.is_not(None))).all()
        assert ai and all(a["human_verification"] is False for a in ai)
        assert not s.scalar(select(func.count()).select_from(m.ExerciseTopic)
                            .where(m.ExerciseTopic.status == m.ReviewStatus.verified))


def test_fold_result_table_append_only_shape(db_engine):
    import datetime as dt

    with Session(db_engine) as s:
        exp = m.Experiment(name="pytest", method="pytest", method_kind="baseline", params={}, run_id="pytest-run",
                           mode="exploratory", status="provisional")
        s.add(exp)
        s.flush()
        s.add(m.FoldResult(experiment_id=exp.id, scheme="rolling_origin", test_exam_key="MT-X",
                           prediction_cutoff=dt.date(2025, 1, 1), train_exam_keys=["A"], n_train=1,
                           metrics={"brier": 0.1}, predictions={}))
        s.flush()
        s.add(m.FoldResult(experiment_id=exp.id, scheme="rolling_origin", test_exam_key="MT-X",
                           prediction_cutoff=dt.date(2025, 1, 1), train_exam_keys=[], n_train=0,
                           metrics={}, predictions={}))
        with pytest.raises(IntegrityError):
            s.flush()
        s.rollback()
        s.add(m.Experiment(name="bad", method="x", method_kind="ml-ish", params={}))
        with pytest.raises(IntegrityError):
            s.flush()
        s.rollback()


def test_model_registry_columns(db_engine):
    """Migration 0004: statistical method kind, model metadata, fit diagnostics and artifact hash."""
    import datetime as dt

    with Session(db_engine) as s:
        exp = m.Experiment(name="pytest-ml", method="ML3-eb", method_kind="statistical", params={"bounds": [0.05, 100]},
                           run_id="pytest-ml-run", mode="exploratory", status="provisional",
                           model_family="empirical_bayes_beta_binomial", random_seed=0, feature_set=[],
                           environment={"scikit-learn": "x"})
        s.add(exp)
        s.flush()
        s.add(m.FoldResult(experiment_id=exp.id, scheme="rolling_origin", test_exam_key="MT-X",
                           prediction_cutoff=dt.date(2025, 1, 1), train_exam_keys=["A", "B"], n_train=2,
                           metrics={"brier": 0.2}, predictions={}, fit={"status": "fitted", "alpha": 0.7},
                           artifact_path="r/ML3-eb/x.json", artifact_sha256="0" * 64))
        s.flush()
        got = s.get(m.Experiment, exp.id)
        assert got.method_kind == "statistical" and got.environment == {"scikit-learn": "x"}
        s.rollback()


def test_course_import_on_the_server(db_engine, tmp_path):
    """Migration 0005: the import of a synthetic course works on PostgreSQL and is repeatable. Nothing is kept."""
    from exampredict.backend import courses as K
    from exampredict.backend.service import Backend
    from exampredict.coursemodel import backtest as B
    from exampredict.db import course_import as D
    from exampredict.db import course_models as T
    from tests.unit.coursemodel_synth import make_course

    B.run(make_course(tmp_path))
    b = Backend(courses=K.load_courses(tmp_path / "config", tmp_path / "data/courses", tmp_path))
    b.train("synth")
    with Session(db_engine) as s:
        n = D.import_course(s, b, "synth", "pytest")
        assert n == D.dry_run(b, "synth") and D.import_course(s, b, "synth", "pytest") == {}
        s.add(T.CourseScope(course_id=s.scalar(select(T.BackendCourse.id).where(T.BackendCourse.key == "synth")), name="n", version=1,
                            purpose="other", created_at="", sha256="0", request={}, catalogue={}))
        with pytest.raises(IntegrityError):
            s.flush()
        s.rollback()
