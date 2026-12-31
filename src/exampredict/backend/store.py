"""Append-only, file-based records of one course: named scope selections and model versions.

Each record is one JSON file with the hash of its content. The layout maps one to one to database tables (see
docs/backend_integration.md); nothing is ever changed or removed by this module."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from exampredict.backend.contracts import PURPOSES, BackendError

_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,48}")


def digest(body: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _create(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(record, indent=1, ensure_ascii=False))


def _read(path: Path) -> dict[str, Any]:
    rec = json.loads(path.read_text(encoding="utf-8"))
    if digest(rec["body"]) != rec["sha256"]:
        raise BackendError(f"{path.name} was changed after it had been saved")
    return rec


class ScopeStore:
    """``scopes/<name>/vNNNN.json``: a request (not its result), its purpose and the catalogue it was made for."""

    def __init__(self, root: Path) -> None:
        self.dir = root / "scopes"

    def _versions(self, name: str) -> list[Path]:
        if not _NAME.fullmatch(name):
            raise BackendError("a scope name consists of lower-case letters, digits, '-' and '_'")
        return sorted((self.dir / name).glob("v*.json"))

    def save(self, name: str, purpose: str, request: dict[str, Any], catalogue: dict[str, Any]) -> dict[str, Any]:
        if purpose not in PURPOSES:
            raise BackendError(f"unknown purpose {purpose!r}; options: {', '.join(PURPOSES)}")
        old = self._versions(name)
        body = {"name": name, "purpose": purpose, "request": request, "catalogue": catalogue}
        if old:
            last = _read(old[-1])
            if last["body"] == body:
                return last
            if last["body"]["purpose"] != purpose:
                raise BackendError(f"scope {name!r} is a {last['body']['purpose']} scope; use another name")
        rec = {"version": len(old) + 1, "created_at": _now(), "sha256": digest(body), "body": body}
        _create(self.dir / name / f"v{len(old) + 1:04d}.json", rec)
        return rec

    def load(self, name: str, version: int | None = None) -> dict[str, Any]:
        vs = self._versions(name)
        if not vs or version is not None and not 1 <= version <= len(vs):
            raise BackendError(f"no saved scope {name!r}" + (f" in version {version}" if version else ""))
        return _read(vs[(version or len(vs)) - 1])

    def list(self) -> list[dict[str, Any]]:
        names = sorted(p.name for p in self.dir.iterdir() if p.is_dir()) if self.dir.is_dir() else []
        return [{"name": n, "version": r["version"], "purpose": r["body"]["purpose"], "created_at": r["created_at"]}
                for n in names for r in (self.load(n),)]


class ModelStore:
    """``models/<model_id>.json``; the id is the hash of the content, so equal training gives the equal id. Artifacts are
    parameters in JSON, never serialised code objects."""

    def __init__(self, root: Path) -> None:
        self.dir = root / "models"

    def save(self, body: dict[str, Any], environment: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        sha = digest(body)
        mid = f"model-{sha[:12]}"
        path = self.dir / f"{mid}.json"
        if path.exists():
            return _read(path), False
        rec = {"model_id": mid, "created_at": _now(), "environment": environment, "sha256": sha, "body": body}
        _create(path, rec)
        return rec, True

    def load(self, model_id: str) -> dict[str, Any]:
        if not re.fullmatch(r"model-[0-9a-f]{12}", model_id):
            raise BackendError(f"invalid model id {model_id!r}")
        path = self.dir / f"{model_id}.json"
        if not path.is_file():
            raise BackendError(f"no model {model_id}")
        rec = _read(path)
        if rec["model_id"] != model_id or rec["sha256"][:12] != model_id[6:]:
            raise BackendError(f"{model_id}: content does not match its id")
        return rec

    def list(self) -> list[dict[str, Any]]:
        recs = [self.load(p.stem) for p in sorted(self.dir.glob("model-*.json"))]
        return sorted(({"model_id": r["model_id"], "created_at": r["created_at"], "method": r["body"].get("method"),
                        "evaluation": r["body"].get("evaluation")} for r in recs), key=lambda r: r["created_at"])
