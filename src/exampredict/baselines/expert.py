"""Expert assessment recording and the anti-anchoring gate.

The owner records an independent assessment BEFORE any model/heuristic output for the real target
is shown. The record is frozen (sha256, append-only file in predictions/frozen/ and a DB
``prediction`` row with method_kind = expert). ``require_expert_assessment`` must pass before any
target prediction is computed.

Hardening (Phase 6):
- the target identifier is validated (path-safe alphabet) and must equal the configured target;
  an assessment for another target is never recorded or accepted;
- the assessment payload is validated strictly (mapping, known keys only, probabilities are finite
  numbers in [0, 1] and not booleans, rankings are unique known topics, size limit);
- a stored record is accepted only if its file name parses exactly, its bytes are canonical, the
  sha256 prefix in the name matches, the payload names the same target and still validates, and
  (when the registry is checked) a DB ``prediction`` row of kind ``expert`` carries the FULL sha256.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import yaml

from exampredict.annotation import _AI_MARKERS
from exampredict.config import PROJECT_ROOT
from exampredict.features.config import InvalidTargetId, validate_target_id

MAX_ASSESSMENT_BYTES = 64 * 1024
ALLOWED_KEYS = frozenset({"target_id", "recorded_by", "written_before_model_output", "prior_exposure",
                          "scope_assumption", "occurrence", "ranking", "notes"})
_PLACEHOLDER = re.compile(r"\s*(<[^>]*>|your name|name|todo|tbd|n/?a|none|null|unknown|-+|\?+)\s*", re.IGNORECASE)
_FROZEN_NAME = re.compile(r"expert_(?P<target>[a-z0-9_]+)_(?P<ts>\d{8}T\d{6}Z)_(?P<sha8>[0-9a-f]{8})\.json")


class ExpertGateError(RuntimeError):
    pass


def predictions_dir() -> Path:
    return PROJECT_ROOT / "predictions"


def frozen_dir() -> Path:
    return predictions_dir() / "frozen"


def template(target_id: str, units: list[str]) -> str:
    validate_target_id(target_id)
    lines = [f"# Independent expert assessment for {target_id}.",
             "# Fill in BEFORE looking at any ExamPredict output for this target. Do not edit after recording.",
             f"target_id: {target_id}",
             "recorded_by: null            # your name",
             "written_before_model_output: null   # set to true to confirm",
             "# This assessment is NOT blind: before writing it you have seen retrospective summaries",
             "# (Phase 4/5 reports: historical topic frequencies, constant topics, per-fold metrics of",
             "# baselines/ML on PAST exams), but no ExamPredict prediction for this target. Describe",
             "# honestly what you have seen (required):",
             "prior_exposure: null",
             "scope_assumption: null       # e.g. 'LA excluded' / 'LA included' / 'unsure'",
             "# Probability (0..1) that each topic appears in the midterm (non-exclusive):",
             "occurrence:"]
    lines += [f"  {u}: null" for u in units]
    lines += ["# Optional: your top topics in order (each topic at most once)", "ranking: []", "notes: null", ""]
    return "\n".join(lines)


def _is_probability(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 1


def validate(raw: Any, units: list[str], target_id: str | None = None) -> list[str]:
    """All problems of an assessment payload (empty list = valid). Never raises on malformed input."""
    if not isinstance(raw, dict):
        return ["assessment must be a YAML mapping"]
    errs: list[str] = []
    unknown = sorted(str(k) for k in raw if k not in ALLOWED_KEYS)
    if unknown:
        errs.append(f"unknown keys {unknown} (allowed: {sorted(ALLOWED_KEYS)})")
    tid = raw.get("target_id")
    try:
        validate_target_id(tid)
        if target_id is not None and tid != target_id:
            errs.append(f"target_id {tid!r} does not match the configured target {target_id!r}")
    except InvalidTargetId as e:
        errs.append(str(e))
    who = raw.get("recorded_by")
    if not isinstance(who, str) or not who.strip():
        errs.append("recorded_by is required")
    elif _AI_MARKERS.search(who):
        errs.append("recorded_by looks like an automated system; the assessment must be human")
    elif _PLACEHOLDER.fullmatch(who):
        errs.append(f"recorded_by {who!r} looks like a placeholder, not a name")
    if raw.get("written_before_model_output") is not True:
        errs.append("written_before_model_output must be true")
    exposure = raw.get("prior_exposure")
    if not isinstance(exposure, str) or not exposure.strip():
        errs.append("prior_exposure is required (describe which historical statistics you have already seen; "
                    "the assessment is not blind)")
    occ = raw.get("occurrence")
    if occ is None:
        occ = {}
    if not isinstance(occ, dict):
        errs.append("occurrence must be a mapping topic -> probability")
        occ = {}
    for u, v in occ.items():
        if u not in units:
            errs.append(f"unknown topic {u}")
        elif v is not None and not _is_probability(v):
            errs.append(f"{u}: probability must be a finite number in [0, 1] (got {v!r})")
    ranking = raw.get("ranking")
    if ranking is None:
        ranking = []
    if not isinstance(ranking, list):
        errs.append("ranking must be a list of topic codes")
        ranking = []
    else:
        bad = [r for r in ranking if not isinstance(r, str) or r not in units]
        if bad:
            errs.append(f"ranking contains unknown topics {bad}")
        dups = sorted({r for r in ranking if isinstance(r, str) and ranking.count(r) > 1})
        if dups:
            errs.append(f"ranking lists topics more than once: {dups}")
    missing = [u for u in units if occ.get(u) is None]
    if missing and not ranking:
        errs.append(f"occurrence values missing for {missing} and no ranking given")
    for key in ("scope_assumption", "notes"):
        if raw.get(key) is not None and not isinstance(raw.get(key), str):
            errs.append(f"{key} must be text")
    return errs


def _canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()


def record(path: Path, units: list[str], target_id: str, register_db: bool = True) -> dict[str, Any]:
    validate_target_id(target_id)
    data = Path(path).read_bytes()
    if len(data) > MAX_ASSESSMENT_BYTES:
        raise ExpertGateError(f"assessment file larger than {MAX_ASSESSMENT_BYTES} bytes")
    try:
        raw = yaml.safe_load(data.decode("utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        raise ExpertGateError(f"assessment is not valid UTF-8 YAML: {type(e).__name__}") from e
    errs = validate(raw, units, target_id)
    if errs:
        raise ExpertGateError("; ".join(errs))
    recorded_at = dt.datetime.now(dt.timezone.utc)
    payload = {"kind": "expert_assessment", "target_id": target_id, "units": list(units), "assessment": raw,
               "registered_at": recorded_at.isoformat(), "blind": False,
               "exposure_note": "assessor had seen retrospective historical statistics before recording; "
                                "independent of any prediction for this target, but not blind"}
    blob = _canonical(payload)
    sha = hashlib.sha256(blob).hexdigest()
    root = frozen_dir()
    out = root / f"expert_{target_id}_{recorded_at:%Y%m%dT%H%M%SZ}_{sha[:8]}.json"
    root.mkdir(parents=True, exist_ok=True)
    if out.resolve().parent != root.resolve():
        raise ExpertGateError("refusing to write outside predictions/frozen")
    with out.open("xb") as fh:          # never overwrite
        fh.write(blob)
    db = None
    if register_db:
        from exampredict.db import models as m
        from exampredict.db.session import session_scope

        with session_scope() as s:
            exp = m.Experiment(name=f"expert:{target_id}", method="expert_assessment", method_kind="expert",
                               params={"recorded_by": raw["recorded_by"]}, code_version=None)
            s.add(exp)
            s.flush()
            s.add(m.Prediction(experiment_id=exp.id, target_id=target_id, information_cutoff=recorded_at.date(),
                               frozen_at=recorded_at, payload=payload, payload_sha256=sha, is_backtest=False))
            db = exp.id
    return {"path": str(out), "sha256": sha, "experiment_id": db}


def _registered(target_id: str, sha256: str) -> bool:
    from sqlalchemy import select

    from exampredict.db import models as m
    from exampredict.db.session import session_scope

    try:
        with session_scope() as s:
            return s.scalar(select(m.Prediction.id).join(m.Experiment).where(
                m.Experiment.method_kind == "expert", m.Prediction.target_id == target_id,
                m.Prediction.payload_sha256 == sha256, m.Prediction.is_backtest.is_(False))) is not None
    except Exception as e:  # noqa: BLE001 - an unreachable registry must block, not crash
        raise ExpertGateError(f"registry not reachable ({type(e).__name__}); cannot verify the record") from e


def verify_record(path: Path, target_id: str, units: list[str] | None = None, check_db: bool = True
                  ) -> list[str]:
    """Problems of one frozen record for ``target_id`` (empty list = verified)."""
    m = _FROZEN_NAME.fullmatch(path.name)
    if not m:
        return ["file name does not match expert_<target>_<UTC>_<sha8>.json"]
    if m["target"] != target_id:
        return [f"record belongs to target {m['target']!r}, not {target_id!r}"]
    if path.is_symlink() or not path.is_file():
        return ["not a regular file"]
    blob = path.read_bytes()
    if len(blob) > 4 * MAX_ASSESSMENT_BYTES:
        return ["record too large"]
    sha = hashlib.sha256(blob).hexdigest()
    if not sha.startswith(m["sha8"]):
        return ["sha256 does not match the file name (record modified after freezing)"]
    try:
        payload = json.loads(blob)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return ["record is not valid JSON"]
    if not isinstance(payload, dict) or payload.get("kind") != "expert_assessment":
        return ["record is not an expert assessment"]
    problems = []
    if _canonical(payload) != blob:
        problems.append("record bytes are not canonical (re-serialised or edited)")
    if payload.get("target_id") != target_id or (payload.get("assessment") or {}).get("target_id") != target_id:
        problems.append("payload target_id does not match")
    if payload.get("blind") is not False:
        problems.append("record must state blind: false")
    if units is not None:
        problems += [f"assessment: {e}" for e in validate(payload.get("assessment"), units, target_id)]
    if not problems and check_db and not _registered(target_id, sha):
        problems.append("no matching registry row (prediction of kind expert with this full sha256)")
    return problems


def assessment_status(target_id: str, units: list[str] | None = None, check_db: bool = True
                      ) -> list[dict[str, Any]]:
    """Every candidate record for the target with its verification problems (oldest first)."""
    validate_target_id(target_id)
    root = frozen_dir()
    files = sorted(p for p in root.iterdir() if p.name.startswith("expert_")) if root.is_dir() else []
    out = []
    for f in files:
        m = _FROZEN_NAME.fullmatch(f.name)
        if m and m["target"] != target_id:
            continue                    # another target: never counts, never reported as this target's
        out.append({"path": str(f), "problems": verify_record(f, target_id, units, check_db)})
    return out


def require_expert_assessment(target_id: str, units: list[str] | None = None, check_db: bool = True) -> str:
    """Raise unless a verified frozen expert assessment for exactly this target exists (oldest wins)."""
    try:
        records = assessment_status(target_id, units, check_db)
    except InvalidTargetId as e:
        raise ExpertGateError(str(e)) from e
    for r in records:
        if not r["problems"]:
            return r["path"]
    detail = "; ".join(f"{Path(r['path']).name}: {', '.join(r['problems'])}" for r in records)
    raise ExpertGateError(
        f"no verified expert assessment for {target_id}: run `exampredict expert template` and "
        f"`exampredict expert record <file>` first (anti-anchoring rule)" + (f" [{detail}]" if detail else ""))
