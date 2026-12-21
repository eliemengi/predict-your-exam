"""phase4 evaluation runs

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-06 23:12:09.455302

Hand-checked: no enum changes. New table fold_result references exams by key (no FK to
derived tables) so `db-load` can still rebuild content tables.
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0003'
down_revision: str | None = '0002'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table('fold_result',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('experiment_id', sa.Integer(), nullable=False),
    sa.Column('scheme', sa.String(length=128), nullable=False),
    sa.Column('test_exam_key', sa.String(length=32), nullable=False),
    sa.Column('prediction_cutoff', sa.Date(), nullable=False),
    sa.Column('train_exam_keys', sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql'), nullable=False),
    sa.Column('n_train', sa.Integer(), nullable=False),
    sa.Column('metrics', sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql'), nullable=False),
    sa.Column('predictions', sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql'), nullable=False),
    sa.ForeignKeyConstraint(['experiment_id'], ['experiment.id'], ),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('experiment_id', 'scheme', 'test_exam_key', name='uq_fold_result')
    )
    op.add_column('experiment', sa.Column('run_id', sa.String(length=64), nullable=True))
    op.add_column('experiment', sa.Column('version', sa.Integer(), nullable=True))
    op.add_column('experiment', sa.Column('mode', sa.String(length=16), nullable=True))
    op.add_column('experiment', sa.Column('status', sa.String(length=16), nullable=True))
    op.add_column('experiment', sa.Column('verification_status', sa.String(length=32), nullable=True))
    op.add_column('experiment', sa.Column('taxonomy_version', sa.String(length=32), nullable=True))
    op.add_column('experiment', sa.Column('annotation_version', sa.String(length=64), nullable=True))
    op.add_column('experiment', sa.Column('code_dirty', sa.Boolean(), nullable=True))
    op.add_column('experiment', sa.Column('result_sha256', sa.String(length=64), nullable=True))
    op.add_column('experiment', sa.Column('details', sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql'), nullable=True))
    op.create_unique_constraint('uq_experiment_run_method', 'experiment', ['run_id', 'method'])


def downgrade() -> None:
    op.drop_constraint('uq_experiment_run_method', 'experiment', type_='unique')
    op.drop_column('experiment', 'details')
    op.drop_column('experiment', 'result_sha256')
    op.drop_column('experiment', 'code_dirty')
    op.drop_column('experiment', 'annotation_version')
    op.drop_column('experiment', 'taxonomy_version')
    op.drop_column('experiment', 'verification_status')
    op.drop_column('experiment', 'status')
    op.drop_column('experiment', 'mode')
    op.drop_column('experiment', 'version')
    op.drop_column('experiment', 'run_id')
    op.drop_table('fold_result')
