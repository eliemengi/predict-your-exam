"""phase3 dataset snapshots and similarity evidence

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-06 22:40:41.429542

Hand-checked: no enum changes. The CHECK constraint on `mode` is not detected by
autogenerate and is created/dropped explicitly; constraint names are explicit.
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0002'
down_revision: str | None = '0001'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column('dataset_snapshot', sa.Column('dataset_id', sa.String(length=128), nullable=True))
    op.add_column('dataset_snapshot', sa.Column('version', sa.String(length=64), nullable=True))
    op.add_column('dataset_snapshot', sa.Column('mode', sa.String(length=16), nullable=True))
    op.add_column('dataset_snapshot', sa.Column('target_id', sa.String(length=128), nullable=True))
    op.add_column('dataset_snapshot', sa.Column('cutoff', sa.Date(), nullable=True))
    op.add_column('dataset_snapshot', sa.Column('feature_schema_version', sa.Integer(), nullable=True))
    op.add_column('dataset_snapshot', sa.Column('taxonomy_version', sa.String(length=32), nullable=True))
    op.add_column('dataset_snapshot', sa.Column('code_commit', sa.String(length=40), nullable=True))
    op.add_column('dataset_snapshot', sa.Column('code_dirty', sa.Boolean(), nullable=True))
    op.add_column('dataset_snapshot', sa.Column('verification_status', sa.String(length=32), nullable=True))
    op.add_column('dataset_snapshot', sa.Column('n_rows', sa.Integer(), nullable=True))
    op.add_column('dataset_snapshot', sa.Column('n_features', sa.Integer(), nullable=True))
    op.add_column('dataset_snapshot', sa.Column('path', sa.Text(), nullable=True))
    op.add_column('dataset_snapshot', sa.Column('details', sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql'), nullable=True))
    op.create_unique_constraint('uq_dataset_snapshot_dataset_version', 'dataset_snapshot', ['dataset_id', 'version'])
    op.create_check_constraint('ck_dataset_snapshot_mode', 'dataset_snapshot', "mode in ('exploratory','validated')")
    op.add_column('similarity_link', sa.Column('level', sa.String(length=32), nullable=True))
    op.add_column('similarity_link', sa.Column('evidence', sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql'), nullable=True))
    op.add_column('subtask_topic', sa.Column('ai_review', sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql'), nullable=True))


def downgrade() -> None:
    op.drop_column('subtask_topic', 'ai_review')
    op.drop_column('similarity_link', 'evidence')
    op.drop_column('similarity_link', 'level')
    op.drop_constraint('ck_dataset_snapshot_mode', 'dataset_snapshot', type_='check')
    op.drop_constraint('uq_dataset_snapshot_dataset_version', 'dataset_snapshot', type_='unique')
    op.drop_column('dataset_snapshot', 'details')
    op.drop_column('dataset_snapshot', 'path')
    op.drop_column('dataset_snapshot', 'n_features')
    op.drop_column('dataset_snapshot', 'n_rows')
    op.drop_column('dataset_snapshot', 'verification_status')
    op.drop_column('dataset_snapshot', 'code_dirty')
    op.drop_column('dataset_snapshot', 'code_commit')
    op.drop_column('dataset_snapshot', 'taxonomy_version')
    op.drop_column('dataset_snapshot', 'feature_schema_version')
    op.drop_column('dataset_snapshot', 'cutoff')
    op.drop_column('dataset_snapshot', 'target_id')
    op.drop_column('dataset_snapshot', 'mode')
    op.drop_column('dataset_snapshot', 'version')
    op.drop_column('dataset_snapshot', 'dataset_id')
