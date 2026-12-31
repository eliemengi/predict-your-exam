"""shared backend: courses, workspaces, evidence, runs, models, scopes, forecasts, generated papers

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-31

Hand-checked: creates new tables and indexes only. No existing table, column, enum or row is touched. The downgrade
refuses while one of the new tables holds a row, so no record can be lost.
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0005'
down_revision: str | None = '0004'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql')
TABLES = ('workspace', 'backend_course', 'course_target', 'course_catalogue', 'course_topic', 'course_task_family', 'course_document', 'course_exam_event', 'course_exam_item', 'course_run', 'course_model_version', 'course_scope', 'course_prediction', 'course_generation_run')


def upgrade() -> None:
    op.create_table('workspace',
        sa.Column('id', sa.String(length=32), nullable=False),
        sa.Column('slug', sa.String(length=64), nullable=False),
        sa.Column('owner_ref', sa.String(length=128), nullable=True),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('slug')
    )
    op.create_table('backend_course',
        sa.Column('id', sa.String(length=32), nullable=False),
        sa.Column('workspace_id', sa.String(length=32), nullable=False),
        sa.Column('key', sa.String(length=64), nullable=False),
        sa.Column('name', sa.String(length=200), nullable=False),
        sa.Column('module_code', sa.String(length=64), nullable=False),
        sa.Column('language', sa.String(length=8), nullable=False),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['workspace_id'], ['workspace.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('workspace_id', 'key')
    )
    op.create_index(op.f('ix_backend_course_workspace_id'), 'backend_course', ['workspace_id'], unique=False)
    op.create_table('course_target',
        sa.Column('target_id', sa.String(length=128), nullable=False),
        sa.Column('state', sa.String(length=16), nullable=False),
        sa.Column('sha256', sa.String(length=64), nullable=False),
        sa.Column('data', _JSON, nullable=False),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('course_id', sa.String(length=32), nullable=False),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("state in ('active','concluded','planned')"),
        sa.ForeignKeyConstraint(['course_id'], ['backend_course.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('course_id', 'target_id', 'sha256')
    )
    op.create_index(op.f('ix_course_target_course_id'), 'course_target', ['course_id'], unique=False)
    op.create_table('course_catalogue',
        sa.Column('catalogue_id', sa.String(length=128), nullable=False),
        sa.Column('version', sa.Integer(), nullable=False),
        sa.Column('sha256', sa.String(length=64), nullable=False),
        sa.Column('data', _JSON, nullable=False),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('course_id', sa.String(length=32), nullable=False),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['course_id'], ['backend_course.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('course_id', 'catalogue_id', 'version', 'sha256')
    )
    op.create_index(op.f('ix_course_catalogue_course_id'), 'course_catalogue', ['course_id'], unique=False)
    op.create_table('course_topic',
        sa.Column('key', sa.String(length=64), nullable=False),
        sa.Column('name', sa.String(length=200), nullable=False),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('course_id', sa.String(length=32), nullable=False),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['course_id'], ['backend_course.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('course_id', 'key')
    )
    op.create_index(op.f('ix_course_topic_course_id'), 'course_topic', ['course_id'], unique=False)
    op.create_table('course_task_family',
        sa.Column('name', sa.String(length=64), nullable=False),
        sa.Column('version', sa.String(length=32), nullable=False),
        sa.Column('level', sa.String(length=32), nullable=False),
        sa.Column('data', _JSON, nullable=False),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('course_id', sa.String(length=32), nullable=False),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("level in ('exact','bounded','template_certified','human_review','unspecified')"),
        sa.ForeignKeyConstraint(['course_id'], ['backend_course.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('course_id', 'name', 'version')
    )
    op.create_index(op.f('ix_course_task_family_course_id'), 'course_task_family', ['course_id'], unique=False)
    op.create_table('course_document',
        sa.Column('inventory_version', sa.Integer(), nullable=False),
        sa.Column('sha256', sa.String(length=64), nullable=False),
        sa.Column('name', sa.String(length=300), nullable=False),
        sa.Column('role', sa.String(length=32), nullable=False),
        sa.Column('pages', sa.Integer(), nullable=True),
        sa.Column('semester', sa.String(length=32), nullable=True),
        sa.Column('author', sa.String(length=200), nullable=True),
        sa.Column('unit', sa.String(length=64), nullable=True),
        sa.Column('note', sa.Text(), nullable=True),
        sa.Column('locations', sa.Integer(), nullable=False),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('course_id', sa.String(length=32), nullable=False),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['course_id'], ['backend_course.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('course_id', 'sha256', 'inventory_version')
    )
    op.create_index(op.f('ix_course_document_course_id'), 'course_document', ['course_id'], unique=False)
    op.create_index(op.f('ix_course_document_sha256'), 'course_document', ['sha256'], unique=False)
    op.create_table('course_exam_event',
        sa.Column('corpus_id', sa.String(length=64), nullable=False),
        sa.Column('key', sa.String(length=64), nullable=False),
        sa.Column('position', sa.Integer(), nullable=False),
        sa.Column('semester', sa.String(length=32), nullable=True),
        sa.Column('era', sa.String(length=64), nullable=True),
        sa.Column('kind', sa.String(length=64), nullable=False),
        sa.Column('provenance', sa.String(length=64), nullable=True),
        sa.Column('total_points', sa.Float(), nullable=True),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('course_id', sa.String(length=32), nullable=False),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['course_id'], ['backend_course.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('course_id', 'corpus_id', 'key')
    )
    op.create_index(op.f('ix_course_exam_event_course_id'), 'course_exam_event', ['course_id'], unique=False)
    op.create_table('course_exam_item',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('event_id', sa.Integer(), nullable=False),
        sa.Column('task', sa.String(length=16), nullable=False),
        sa.Column('part', sa.String(length=16), nullable=False),
        sa.Column('points', sa.Float(), nullable=True),
        sa.Column('topics', _JSON, nullable=False),
        sa.Column('method', sa.String(length=128), nullable=True),
        sa.Column('status', sa.String(length=16), nullable=False),
        sa.Column('human_verified', sa.Boolean(), nullable=False),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("status in ('proposed','verified','rejected','needs_review')"),
        sa.ForeignKeyConstraint(['event_id'], ['course_exam_event.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('event_id', 'task', 'part')
    )
    op.create_index(op.f('ix_course_exam_item_event_id'), 'course_exam_item', ['event_id'], unique=False)
    op.create_table('course_run',
        sa.Column('run_id', sa.String(length=64), nullable=False),
        sa.Column('kind', sa.String(length=16), nullable=False),
        sa.Column('corpus_id', sa.String(length=64), nullable=True),
        sa.Column('status', sa.String(length=128), nullable=False),
        sa.Column('sha256', sa.String(length=64), nullable=False),
        sa.Column('result', _JSON, nullable=False),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('course_id', sa.String(length=32), nullable=False),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("kind in ('evaluation','training')"),
        sa.ForeignKeyConstraint(['course_id'], ['backend_course.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('course_id', 'run_id')
    )
    op.create_index(op.f('ix_course_run_course_id'), 'course_run', ['course_id'], unique=False)
    op.create_table('course_model_version',
        sa.Column('model_id', sa.String(length=32), nullable=False),
        sa.Column('evaluation_run', sa.String(length=64), nullable=True),
        sa.Column('method', sa.String(length=128), nullable=True),
        sa.Column('method_kind', sa.String(length=16), nullable=True),
        sa.Column('created_at', sa.String(length=40), nullable=False),
        sa.Column('sha256', sa.String(length=64), nullable=False),
        sa.Column('environment', _JSON, nullable=False),
        sa.Column('body', _JSON, nullable=False),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('course_id', sa.String(length=32), nullable=False),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("method_kind is null or method_kind in ('baseline','heuristic','ml','statistical','expert')"),
        sa.ForeignKeyConstraint(['course_id'], ['backend_course.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('course_id', 'model_id')
    )
    op.create_index(op.f('ix_course_model_version_course_id'), 'course_model_version', ['course_id'], unique=False)
    op.create_table('course_scope',
        sa.Column('name', sa.String(length=64), nullable=False),
        sa.Column('version', sa.Integer(), nullable=False),
        sa.Column('purpose', sa.String(length=16), nullable=False),
        sa.Column('created_at', sa.String(length=40), nullable=False),
        sa.Column('sha256', sa.String(length=64), nullable=False),
        sa.Column('request', _JSON, nullable=False),
        sa.Column('catalogue', _JSON, nullable=False),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('course_id', sa.String(length=32), nullable=False),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("purpose in ('prediction','generation')"),
        sa.ForeignKeyConstraint(['course_id'], ['backend_course.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('course_id', 'name', 'version')
    )
    op.create_index(op.f('ix_course_scope_course_id'), 'course_scope', ['course_id'], unique=False)
    op.create_table('course_prediction',
        sa.Column('key', sa.String(length=128), nullable=False),
        sa.Column('target_id', sa.String(length=128), nullable=False),
        sa.Column('model_id', sa.String(length=32), nullable=True),
        sa.Column('frozen_at', sa.String(length=40), nullable=False),
        sa.Column('status', sa.String(length=64), nullable=False),
        sa.Column('sha256', sa.String(length=64), nullable=False),
        sa.Column('payload', _JSON, nullable=False),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('course_id', sa.String(length=32), nullable=False),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['course_id'], ['backend_course.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('course_id', 'key')
    )
    op.create_index(op.f('ix_course_prediction_course_id'), 'course_prediction', ['course_id'], unique=False)
    op.create_table('course_generation_run',
        sa.Column('label', sa.String(length=64), nullable=False),
        sa.Column('seed', sa.Integer(), nullable=False),
        sa.Column('model_id', sa.String(length=32), nullable=True),
        sa.Column('commit', sa.String(length=40), nullable=True),
        sa.Column('sha256', sa.String(length=64), nullable=False),
        sa.Column('manifest', _JSON, nullable=False),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('course_id', sa.String(length=32), nullable=False),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['course_id'], ['backend_course.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('course_id', 'label')
    )
    op.create_index(op.f('ix_course_generation_run_course_id'), 'course_generation_run', ['course_id'], unique=False)


def downgrade() -> None:
    for t in TABLES:
        if op.get_bind().execute(sa.select(sa.func.count()).select_from(sa.table(t))).scalar():
            raise RuntimeError(f"table {t} holds records; refusing to downgrade")
    for t in reversed(TABLES):
        op.drop_table(t)
