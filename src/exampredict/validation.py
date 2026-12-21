"""Corpus validation against expected metadata + structural/provenance/leakage checks.

Produces a machine-readable report; every check has status pass | fail | warn.
"""
from __future__ import annotations

import datetime as dt
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from exampredict.config import CONFIG_DIR, Settings
from exampredict.evaluation.temporal import assert_no_leakage, rolling_origin_folds
from exampredict.ingest.inventory import read_manifest, sha256_file


@dataclass
class Check:
    name: str
    status: str
    detail: str


@dataclass(frozen=True)
class _ExamRef:
    exam_key: str
    exam_date: dt.date


def load_expected(path: Path | None = None) -> dict[str, Any]:
    path = path or CONFIG_DIR / "expected" / "math1_hka_inventory.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def run_checks(settings: Settings, expected: dict[str, Any] | None = None,
               verify_hashes: bool = True) -> list[Check]:
    exp = expected or load_expected()
    manifest = read_manifest(settings.manifest_path)
    seg = json.loads((settings.interim_dir / "segments.json").read_text(encoding="utf-8"))
    checks: list[Check] = []

    def add(name: str, ok: bool, detail: str, warn: bool = False) -> None:
        checks.append(Check(name, "pass" if ok else ("warn" if warn else "fail"), detail))

    pdfs = [e for e in manifest if e.doc_type != "unsupported"]
    add("pdf_count", len(pdfs) == exp["pdf_count"], f"{len(pdfs)} PDFs (expected {exp['pdf_count']})")
    n_root = sum(e.source_container is None for e in pdfs)
    add("root_vs_archive_counts", n_root == exp["root_pdf_count"] and len(pdfs) - n_root == exp["archive_pdf_count"],
        f"root={n_root}, archive={len(pdfs) - n_root}")
    types = Counter(e.doc_type for e in pdfs)
    add("doc_type_counts", dict(types) == exp["doc_types"], f"{dict(sorted(types.items()))}")
    add("no_unknown_documents", types.get("unknown", 0) == 0, f"unknown={types.get('unknown', 0)}")
    by_key = {e.doc_key: e for e in manifest}
    bad_pages = {k: (by_key[k].page_count if k in by_key else None, v) for k, v in exp["page_counts"].items()
                 if k not in by_key or by_key[k].page_count != v}
    add("page_counts", not bad_pages, f"mismatches: {bad_pages}" if bad_pages else "all expected page counts match")
    risky = [e.doc_key for e in pdfs if e.security_scan.get("risky")]
    add("pdf_security_scan", not risky, f"risky documents: {risky}" if risky else "no active content found")
    if verify_hashes:
        drift = [e.doc_key for e in pdfs if sha256_file(Path(e.local_path)) != e.sha256]
        add("source_hashes_unchanged", not drift, f"changed since manifest: {drift}" if drift else "all hashes match")

    ex_counts = Counter(x["series"] for x in seg["exercises"])
    for series, n in exp["exercise_counts"].items():
        add(f"exercise_count_{series}", ex_counts.get(series) == n, f"{ex_counts.get(series)} (expected {n})")
    weeks = lambda s: Counter(x["unit_no"] for x in seg["exercises"] if x["series"] == s)  # noqa: E731
    add("regular_vs_solution_per_week", weeks("regular") == weeks("solution"),
        f"regular={dict(sorted(weeks('regular').items()))}")
    add("lecture_units", sorted(u["number"] for u in seg["lecture_units"]) == exp["lecture_units"],
        f"{sorted(u['number'] for u in seg['lecture_units'])}")

    exams = {x["exam_key"]: x for x in seg["exams"]}
    add("exam_keys", set(exams) == set(exp["exams"]), f"{sorted(exams)}")
    known = {(k["exam"], k["kind"], k["entity"]) for k in exp.get("known_source_inconsistencies", [])}
    for key, e in exp["exams"].items():
        x = exams.get(key)
        if x is None:
            continue
        got = {"kind": x["kind"], "semester": x["semester"], "attempt": x["attempt"], "total": x["total_points"],
               "tasks": [t["points"] for t in x["tasks"]]}
        want = {**e, "total": float(e["total"]), "tasks": [float(p) for p in e["tasks"]]}
        add(f"exam_metadata[{key}]", got == want, f"got {got}" if got != want else "date/kind/semester/attempt/points ok")
        errors = {(key, f["kind"], f["entity"]) for f in x["flags"] if f["severity"] == "error"}
        unexpected = errors - known
        missing_known = {k for k in known if k[0] == key} - errors
        add(f"exam_point_consistency[{key}]", not unexpected and not missing_known,
            f"unexpected={sorted(unexpected)} missing_known={sorted(missing_known)}"
            if unexpected or missing_known else
            ("points consistent" if not errors else f"only known source inconsistencies: {sorted(errors)}"))
        n_pages = by_key[x["doc_key"]].page_count
        refs_ok = all(1 <= t["page_no"] <= n_pages and all(1 <= s["page_no"] <= n_pages for s in t["subtasks"])
                      for t in x["tasks"])
        add(f"source_references[{key}]", refs_ok, f"page refs within 1..{n_pages}")
        if x["kind"] == "midterm":
            unknown_pts = [f"{t['number']}{s['label']}" for t in x["tasks"] for s in t["subtasks"]
                           if s["points"] is None and not s["is_bonus"]]
            add(f"midterm_subtask_points[{key}]", not unknown_pts, f"unknown sub-part points: {unknown_pts}"
                if unknown_pts else "all sub-part points itemised and consistent")

    midterms = [k for k, x in exams.items() if x["kind"] == "midterm"]
    for k in midterms:
        a = seg["annotations"].get(k)
        if a is None:
            add(f"annotation[{k}]", False, "missing annotation file")
            continue
        add(f"annotation[{k}]", a["valid"], "; ".join(a["errors"]) if a["errors"] else
            f"{a['n_items']} items, structurally valid")
        add(f"annotation_verified[{k}]", a["n_verified"] == a["n_items"],
            f"{a['n_verified']}/{a['n_items']} items verified by a human", warn=True)

    refs = [_ExamRef(k, dt.date.fromisoformat(exams[k]["exam_date"])) for k in midterms]
    folds = rolling_origin_folds(refs)
    try:
        dates = {r.exam_key: r for r in refs}
        for f in folds:
            assert_no_leakage([dates[k] for k in f.train_keys], f.cutoff)
        add("temporal_folds_no_leakage", True, f"{len(folds)} chronological midterm folds; train always < test date")
    except Exception as ex:  # pragma: no cover - reported, not raised
        add("temporal_folds_no_leakage", False, str(ex))
    return checks


def write_report(checks: list[Check], settings: Settings) -> Path:
    out = settings.interim_dir / "validation_report.json"
    summary = Counter(c.status for c in checks)
    out.write_text(json.dumps({"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                               "summary": dict(summary),
                               "checks": [c.__dict__ for c in checks]}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    return out
