"""Local, append-only storage of fitted model artifacts (git-ignored: experiments/models/).

Serialized scikit-learn objects (joblib/pickle) are executable data. ``load`` therefore only
opens files that (1) resolve inside the models directory and (2) match the sha256 recorded by the
trusted local pipeline at creation time (run.json manifest / DB ``fold_result.artifact_sha256``).
Anything else is refused before deserialisation. Parameter-only artifacts (ML3, ML4) are stored
as JSON, which is not executable.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

import joblib

from exampredict.config import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "experiments" / "models"


class ArtifactRefused(RuntimeError):
    pass


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def _is_json(obj: Any) -> bool:
    try:
        json.dumps(obj)
        return True
    except TypeError:
        return False


def save(obj: Any, run_id: str, predictor_id: str, scheme: str, test_key: str,
         models_dir: Path | None = None) -> dict[str, str]:
    """Write one artifact (never overwrites). Returns relative path and sha256."""
    root = models_dir or MODELS_DIR
    if _is_json(obj):
        blob, ext = json.dumps(obj, sort_keys=True, indent=1).encode(), ".json"
    else:
        buf = io.BytesIO()
        joblib.dump(obj, buf)
        blob, ext = buf.getvalue(), ".joblib"
    rel = Path(_safe(run_id)) / _safe(predictor_id) / f"{_safe(scheme)}__{_safe(test_key)}{ext}"
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as fh:          # append-only: never overwrite an artifact
        fh.write(blob)
    return {"path": rel.as_posix(), "sha256": hashlib.sha256(blob).hexdigest()}


# Exactly the shape ``save`` produces: <run_id>/<predictor>/<scheme>__<test_key>.<joblib|json>
_REL_PATH = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+\.(joblib|json)")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def load(rel_path: str, expected_sha256: str, models_dir: Path | None = None) -> Any:
    """Load an artifact produced by this pipeline; refuse unknown paths or hash mismatches."""
    if (not isinstance(rel_path, str) or not _REL_PATH.fullmatch(rel_path)
            or any(part in (".", "..") for part in rel_path.split("/"))):
        raise ArtifactRefused(f"artifact path does not have the registered form: {rel_path!r}")
    if not isinstance(expected_sha256, str) or not _SHA256.fullmatch(expected_sha256):
        raise ArtifactRefused(f"no valid recorded sha256 for {rel_path}; refusing to deserialise")
    root = (models_dir or MODELS_DIR).resolve()
    path = (root / rel_path).resolve()
    if root not in path.parents:
        raise ArtifactRefused(f"artifact path outside the models directory: {rel_path}")
    if not path.is_file():
        raise ArtifactRefused(f"artifact not found: {rel_path}")
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected_sha256:
        raise ArtifactRefused(f"sha256 mismatch for {rel_path}; refusing to deserialise")
    if path.suffix == ".json":
        return json.loads(blob)
    if path.suffix != ".joblib":
        raise ArtifactRefused(f"unsupported artifact type {path.suffix}")
    return joblib.load(io.BytesIO(blob))


def registered_sha256(run_id: str, predictor: str, scheme: str, test_exam: str) -> str | None:
    """The artifact sha256 recorded in the PostgreSQL registry (``fold_result``) for one fold, or
    None if the fold is not registered. Raises if the registry is unreachable. A second record that
    is independent of the git-ignored run.json manifest."""
    from sqlalchemy import select

    from exampredict.db import models as m
    from exampredict.db.session import session_scope

    with session_scope() as s:
        return s.scalar(select(m.FoldResult.artifact_sha256).join(m.Experiment).where(
            m.Experiment.run_id == run_id, m.Experiment.method == predictor, m.FoldResult.scheme == scheme,
            m.FoldResult.test_exam_key == test_exam))
