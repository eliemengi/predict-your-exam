"""Register dataset snapshots in PostgreSQL (append-only registry; rows stay on disk)."""
from __future__ import annotations

import datetime as dt
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from exampredict.db import models as m


def register(session: Session, meta: dict[str, Any], path: str) -> tuple[int, bool]:
    """Insert a snapshot row unless one with the same content hash exists. Returns (id, created)."""
    existing = session.scalar(select(m.DatasetSnapshot).where(
        m.DatasetSnapshot.content_sha256 == meta["content_sha256"]))
    if existing:
        return existing.id, False
    row = m.DatasetSnapshot(
        name=meta["dataset_id"], content_sha256=meta["content_sha256"],
        description=(("PROVISIONAL exploratory dataset (engine annotations, auto_classified)"
                      if meta.get("annotation_source") == "engine" else
                      "PROVISIONAL exploratory dataset (proposed annotations)") if meta["provisional"]
                     else "validated dataset (human-verified annotations only)"),
        dataset_id=meta["dataset_id"], version=meta["version"], mode=meta["mode"], target_id=meta["target_id"],
        cutoff=dt.date.fromisoformat(meta["cutoff"]), feature_schema_version=meta["feature_schema_version"],
        taxonomy_version=meta["taxonomy_version"], code_commit=meta["code"]["commit"],
        code_dirty=meta["code"]["dirty"], verification_status=meta["verification_status"],
        n_rows=meta["n_rows"], n_features=meta["n_features"], path=path,
        details={k: meta[k] for k in ("scenario", "history_policy", "cutoff_source", "source_snapshot_id",
                                      "segments_sha256", "feature_config_sha256", "excluded_exams",
                                      "leakage_checks", "folds", "annotation_source", "engine_run",
                                      "annotation_source_label", "target_config_sha256") if k in meta})
    session.add(row)
    session.flush()
    return row.id, True
