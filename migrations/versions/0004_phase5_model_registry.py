"""phase5 model registry

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-06 23:37:22.411987

Hand-checked: no enum changes. Adds model-registry columns to `experiment` (family, seed,
feature set, dependency versions) and fitted-model diagnostics + local artifact path/sha256 to
`fold_result`. The `method_kind` CHECK constraint gains `statistical` (hierarchical/empirical-Bayes
models, kept separate from discriminative `ml`); autogenerate does not detect CHECK changes, so
they are written by hand. Downgrade refuses if `statistical` rows exist (no silent data loss).
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0004'
down_revision: str | None = '0003'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql')
_KINDS_OLD = "method_kind in ('baseline','heuristic','ml','expert','combined')"
_KINDS_NEW = "method_kind in ('baseline','heuristic','ml','statistical','expert','combined')"


def upgrade() -> None:
    op.add_column('experiment', sa.Column('model_family', sa.String(length=64), nullable=True))
    op.add_column('experiment', sa.Column('random_seed', sa.Integer(), nullable=True))
    op.add_column('experiment', sa.Column('feature_set', _JSON, nullable=True))
    op.add_column('experiment', sa.Column('environment', _JSON, nullable=True))
    op.add_column('fold_result', sa.Column('fit', _JSON, nullable=True))
    op.add_column('fold_result', sa.Column('artifact_path', sa.String(length=512), nullable=True))
    op.add_column('fold_result', sa.Column('artifact_sha256', sa.String(length=64), nullable=True))
    op.drop_constraint('ck_experiment_method_kind', 'experiment', type_='check')
    op.create_check_constraint('ck_experiment_method_kind', 'experiment', _KINDS_NEW)


def downgrade() -> None:
    n = op.get_bind().execute(sa.text("select count(*) from experiment where method_kind = 'statistical'")).scalar()
    if n:
        raise RuntimeError(f"{n} experiment rows use method_kind 'statistical'; refusing to downgrade")
    op.drop_constraint('ck_experiment_method_kind', 'experiment', type_='check')
    op.create_check_constraint('ck_experiment_method_kind', 'experiment', _KINDS_OLD)
    op.drop_column('fold_result', 'artifact_sha256')
    op.drop_column('fold_result', 'artifact_path')
    op.drop_column('fold_result', 'fit')
    op.drop_column('experiment', 'environment')
    op.drop_column('experiment', 'feature_set')
    op.drop_column('experiment', 'random_seed')
    op.drop_column('experiment', 'model_family')
