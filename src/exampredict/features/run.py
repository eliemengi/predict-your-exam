"""Orchestration for the `exampredict features ...` commands."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pandas as pd

from exampredict.config import Settings
from exampredict.features.dataset import (BuildResult, Context, build_exam_tasktype, build_exam_topic,
                                          content_hash, leakage_checks, list_snapshots, load_context,
                                          resolve_cutoff, write_snapshot)


def _builders(mode: str, cutoff: dt.date, src: str, scenario: str) -> dict[str, Any]:
    return {
        "exam_topic": lambda c, cur=True: build_exam_topic(c, mode, cutoff, src, scenario, "all_prior", cur),
        "exam_topic_prior_semesters": lambda c, cur=True: build_exam_topic(c, mode, cutoff, src, scenario,
                                                                           "prior_semesters", cur),
        "exam_tasktype": lambda c, cur=True: build_exam_tasktype(c, mode, cutoff, src, "all_prior"),
    }


def build_all(settings: Settings, mode: str, scenario: str = "la_conditional", cutoff: dt.date | None = None,
              register_db: bool = True, ctx: Context | None = None, annotation_source: str | None = None,
              engine_run_id: str | None = None, engine_pool: str = "prior") -> list[dict[str, Any]]:
    from exampredict.annotation_sources import source_for_mode

    source = source_for_mode(mode, annotation_source)
    ctx = ctx or load_context(settings, annotation_source=source, engine_run_id=engine_run_id,
                              engine_pool=engine_pool)
    cut, src = resolve_cutoff(ctx.target, cutoff)
    out = []
    for name, fn in _builders(mode, cut, src, scenario).items():
        res: BuildResult = fn(ctx)
        checks = leakage_checks(ctx, res, lambda c, fn=fn: fn(c, False))
        path, meta, created = write_snapshot(ctx, res, checks)
        db = None
        if register_db:
            db = _register(meta, path)
        out.append({"name": name, "dataset_id": res.dataset_id, "version": meta["version"], "path": str(path),
                    "created": created, "rows": meta["n_rows"], "features": meta["n_features"],
                    "checks": checks, "db": db, "verification_status": meta["verification_status"]})
    return out


def _register(meta: dict[str, Any], path: Path) -> str:
    try:
        from exampredict.db.session import session_scope
        from exampredict.features.registry import register

        with session_scope() as s:
            sid, created = register(s, meta, str(path))
        return f"dataset_snapshot.id={sid} ({'new' if created else 'already registered'})"
    except Exception as e:  # DB is optional for building; report instead of failing silently
        return f"not registered: {type(e).__name__}: {e}"


def find_snapshot(settings: Settings, dataset_id: str, version: str | None = None) -> dict[str, Any]:
    snaps = list_snapshots(settings, dataset_id)
    if version:
        snaps = [s for s in snaps if s["version"] == version]
    if not snaps:
        raise FileNotFoundError(f"no snapshot for {dataset_id} {version or ''}".strip())
    return max(snaps, key=lambda s: s["created_at"])


def read_rows(meta: dict[str, Any]) -> pd.DataFrame:
    return pd.read_csv(Path(meta["path"]) / "rows.csv", keep_default_na=True,
                       dtype={"exam_date": str, "source_exam_keys": str}).fillna({"exam_date": "",
                                                                                   "source_exam_keys": ""})


# Keys of ``BuildResult.params`` (spread into metadata.json); together with the canonical rows.csv
# bytes they define the content hash (``features.dataset.content_hash``).
_PARAM_KEYS = ("mode", "scenario", "history_policy", "cutoff", "cutoff_source", "unit_kind", "with_curriculum",
               "feature_config_sha256", "annotation_source", "engine_run", "max_unknown_share")


def snapshot_integrity(meta: dict[str, Any]) -> list[str]:
    """Problems that make a stored snapshot untrustworthy (empty list = intact).

    Recomputes the content hash from rows.csv and the recorded build parameters, so an edited
    rows.csv or an edited mode in metadata.json is detected. For validated snapshots it also
    requires that every history row is flagged non-provisional and human-verified."""
    import hashlib

    path = Path(meta["path"]) / "rows.csv"
    if not path.is_file():
        return [f"rows.csv missing for {meta.get('dataset_id')}@{meta.get('version')}"]
    blob = path.read_bytes()

    def digest(keys: tuple[str, ...]) -> str:
        h = hashlib.sha256(blob)
        h.update(json.dumps({k: meta[k] for k in keys if k in meta}, sort_keys=True).encode())
        return h.hexdigest()

    problems = []
    if digest(_PARAM_KEYS) != meta.get("content_sha256"):
        # Snapshots written by pre-release Phase 3 code (feature config v1, before commit 8e8bb7c)
        # hashed the parameters without feature_config_sha256. Accepted for exploratory snapshots only.
        legacy = meta.get("mode") == "exploratory" and digest(_PARAM_KEYS[:7]) == meta.get("content_sha256")
        if not legacy:
            problems.append("content hash mismatch (rows.csv or build parameters changed after the snapshot "
                            "was written)")
    if meta.get("mode") == "validated":
        df = read_rows(meta)
        hist = df[df.row_role == "history"]
        if (df.provisional != 0).any():
            problems.append("validated snapshot contains provisional rows")
        if not hist.annotation_status.eq("verified").all():
            problems.append("validated snapshot contains history rows that are not human-verified")
        if meta.get("verification_status") != "verified":
            problems.append(f"validated snapshot has verification_status {meta.get('verification_status')!r}")
    return problems


def validate_snapshot(meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Static integrity checks on a stored snapshot (schema, label ranges, isolation, provenance)."""
    df = read_rows(meta)
    checks = []

    def add(name: str, ok: bool, detail: Any) -> None:
        checks.append({"check": name, "status": "pass" if ok else "fail", "detail": detail})

    feats = [c for k in ("historical", "context", "curriculum") for c in meta["feature_columns"][k]]
    add("schema_columns_present", set(feats + meta["target_columns"]) <= set(df.columns),
        sorted(set(feats + meta["target_columns"]) - set(df.columns)) or "ok")
    add("row_count_matches_metadata", len(df) == meta["n_rows"], f"{len(df)} vs {meta['n_rows']}")
    hist = df[df.row_role == "history"]
    tp = hist.target_present.dropna()
    add("occurrence_is_binary", tp.isin([0.0, 1.0]).all(), sorted(tp.unique().tolist()))
    sh = hist.target_point_share.dropna()
    add("point_share_in_unit_interval", bool(((sh >= 0) & (sh <= 1 + 1e-9)).all()), f"{len(sh)} values")
    sums = hist.dropna(subset=["target_point_share"]).groupby("exam_id").target_point_share.sum()
    add("point_shares_sum_to_one_per_exam", bool(((sums - 1).abs() < 1e-6).all()),
        {k: round(v, 6) for k, v in sums.items() if abs(v - 1) >= 1e-6} or f"{len(sums)} exams")
    add("absent_only_when_annotated", bool((hist[hist.target_present == 0].annotation_status
                                            .str.startswith("unusable") == False).all()),  # noqa: E712
        "zeros only for usable annotations")
    cur = [c for c in meta["feature_columns"]["curriculum"] if c != "cur_available"]
    add("curriculum_only_on_target_rows", bool(hist[cur].isna().all().all()), "historical curriculum missing")
    tgt = df[df.row_role == "target"]
    add("target_rows_unlabelled", bool(tgt[meta["target_columns"]].isna().all().all()), len(tgt))
    add("provisional_flag_matches_mode", bool((df.provisional == int(meta["mode"] == "exploratory")).all()),
        meta["mode"])
    if meta["mode"] == "validated":
        add("validated_uses_only_verified", meta["verification_status"] == "verified", meta["verification_status"])
    add("stored_leakage_checks_passed", all(c["status"] != "fail" for c in meta["leakage_checks"]),
        [c["check"] for c in meta["leakage_checks"] if c["status"] == "fail"] or "ok")
    return checks


def reproduce(settings: Settings, meta: dict[str, Any]) -> dict[str, Any]:
    """Rebuild with the recorded parameters and compare the content hash and source hashes. The
    annotation versions recorded in the snapshot are loaded (from the archive if they changed since)."""
    from exampredict.annotation_store import ArchiveError, interim_archive_dir, resolve

    pins = {k: v["sha256"] for k, v in (meta.get("annotations") or {}).items() if v.get("sha256")}
    live = settings.interim_dir / "segments.json"
    try:
        seg_file, seg_available = resolve(settings, live, meta.get("segments_sha256"),
                                          interim_archive_dir(settings)), True
    except ArchiveError:            # versions from before Phase 6.1 were not archived
        seg_file, seg_available = live, False
    from exampredict.features.config import LEGACY_TARGET_SHA256

    source = meta.get("annotation_source") or "curated"
    if source == "engine":
        pins = None            # engine runs are immutable and verified by their recorded file hashes
    ctx = load_context(settings, annotation_pins=pins, segments_path=seg_file, annotation_source=source,
                       engine_run_id=meta.get("engine_run"),
                       target_sha256=meta.get("target_config_sha256") or LEGACY_TARGET_SHA256)
    cutoff = dt.date.fromisoformat(meta["cutoff"])
    src = meta["cutoff_source"]
    builders = _builders(meta["mode"], cutoff, src, meta.get("scenario", "la_conditional"))
    name = {"all_prior": "exam_topic", "prior_semesters": "exam_topic_prior_semesters"}[meta["history_policy"]] \
        if meta["unit_kind"] == "topic" else "exam_tasktype"
    res = builders[name](ctx)
    new_hash = content_hash(res)
    source_diff = {k: "changed" for k, v in meta["source_documents"].items() if ctx.doc(k)["sha256"] != v}
    ann_diff = {e.exam_key: "changed" for e in ctx.exams
                if meta["annotations"].get(e.exam_key, {}).get("sha256") != e.annotation_sha256}
    values_same = None
    if new_hash != meta["content_sha256"]:
        values_same = _values_identical_except(Path(meta["path"]) / "rows.csv", res.rows, {"source_snapshot_id"})
    return {"identical": new_hash == meta["content_sha256"], "stored": meta["content_sha256"],
            # provenance-only difference (the id hashes the segments version, which older snapshots
            # did not archive): every feature and label value rebuilt identically
            "values_identical_except_source_snapshot_id": values_same,
            "rebuilt": new_hash, "source_documents_changed": source_diff or None,
            "annotations_changed": ann_diff or None,
            "segments_changed": ctx.segments_sha256 != meta["segments_sha256"],
            "segments_version_available": seg_available}


def _values_identical_except(stored_csv: Path, rows: pd.DataFrame, ignore: set[str]) -> bool:
    import io

    from exampredict.features.dataset import _canonical_csv

    old = pd.read_csv(stored_csv).drop(columns=list(ignore), errors="ignore")
    new = pd.read_csv(io.BytesIO(_canonical_csv(rows))).drop(columns=list(ignore), errors="ignore")
    try:
        pd.testing.assert_frame_equal(old, new, check_dtype=False, check_exact=True)
    except AssertionError:
        return False
    return True


def inspect(meta: dict[str, Any], n: int = 15) -> str:
    df = read_rows(meta)
    q = json.loads((Path(meta["path"]) / "quality.json").read_text(encoding="utf-8"))
    lines = [f"{meta['dataset_id']} @ {meta['version']}  mode={meta['mode']}"
             f"{'  ** PROVISIONAL **' if meta['provisional'] else ''}",
             f"path: {meta['path']}",
             f"rows={meta['n_rows']} features={meta['n_features']} cutoff={meta['cutoff']} ({meta['cutoff_source']})"
             f" verification={meta['verification_status']} code={str(meta['code']['commit'])[:10]}"
             f"{'+dirty' if meta['code']['dirty'] else ''}",
             f"feature groups: " + ", ".join(f"{k}={len(v)}" for k, v in meta["feature_columns"].items()),
             f"labelled exams={q['n_exams_labelled']} labelled rows={q['n_labelled_rows']} "
             f"cold-start rows={q['cold_start_rows']}",
             # per-unit rates over ALL labelled exams equal baseline B2 for the target: show only
             # which units are constant (a data-quality fact), not the rates themselves
             "units constant over labelled history: always=" + ",".join(
                 k for k, v in q["target_positive_rate_by_unit"].items() if v == 1) + " never=" + ",".join(
                 k for k, v in q["target_positive_rate_by_unit"].items() if v == 0),
             f"excluded exams: {meta['excluded_exams'] or 'none'}", ""]
    # Anti-anchoring: feature VALUES of target rows are never printed. hist_* on a target row are the
    # baseline predictions for the upcoming exam (hist_occ_rate_smoothed == B3); cur_* are H1's
    # inputs. Only identifiers and per-group availability are shown for the target.
    tgt = df[df.row_role == "target"]
    groups = {g: [c for c in cols if c in df.columns] for g, cols in meta["feature_columns"].items() if g != "core"}
    lines.append(f"target rows: {len(tgt)} ({', '.join(sorted(tgt.exam_id.astype(str).unique())) or 'none'}); "
                 "feature values withheld (anti-anchoring); non-missing per group: "
                 + ", ".join(f"{g}={int(tgt[cols].notna().any(axis=1).sum())}/{len(tgt)}"
                             for g, cols in groups.items() if cols))
    hist = df[(df.row_role != "target") & df.target_present.notna()]
    if len(hist):
        last = hist[hist.exam_date == hist.exam_date.max()]
        core = meta["feature_columns"]["core"]
        show = ["exam_id", "unit_id", "row_role", "prediction_cutoff"] + core[:6] + ["target_present",
                                                                                     "target_point_share"]
        show = [c for c in show if c in df.columns]
        lines += ["", "most recent labelled historical exam (retrospective):"]
        with pd.option_context("display.width", 220, "display.max_columns", 30):
            lines.append(last[show].head(n).to_string(index=False))
    return "\n".join(lines)
