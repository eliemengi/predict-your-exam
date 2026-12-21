"""Phase 6 prediction-readiness and security hardening (synthetic fixtures only)."""
import datetime as dt
import json
import textwrap

import pandas as pd
import pytest

from exampredict.annotation import load_annotation, load_taxonomy
from exampredict.baselines import expert
from exampredict.evaluation.runs import EvaluationRejected, require_intact
from exampredict.features.config import InvalidTargetId, validate_target_id
from exampredict.features.run import snapshot_integrity
from exampredict.ml import artifacts
from exampredict.readiness import PredictionBlocked, assert_prediction_ready, target_conditions

UNITS = ["A", "B"]
TID = "test_target"


def _filled(tid=TID, **over):
    raw = {"target_id": tid, "recorded_by": "Erika Musterfrau", "written_before_model_output": True,
           "prior_exposure": "Phase 4/5 retrospective summaries", "scope_assumption": "LA excluded",
           "occurrence": {"A": 0.7, "B": 0.2}, "ranking": ["A", "B"], "notes": None}
    raw.update(over)
    return raw


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(expert, "predictions_dir", lambda: tmp_path)
    return tmp_path


def _record(tmp_path, raw, tid=TID):
    f = tmp_path / f"in_{tid}.yaml"
    f.write_text(json.dumps(raw), "utf-8")           # JSON is valid YAML
    return expert.record(f, UNITS, tid, register_db=False)


# --------------------------------------------------------------------------- target identifiers
@pytest.mark.parametrize("bad", ["../x", "a/b", "a\\b", "T", "x*y", "C:evil", "", None, "UPPER", "a.b", "_x" * 60])
def test_unsafe_target_ids_are_rejected(bad):
    with pytest.raises(InvalidTargetId):
        validate_target_id(bad)


def test_real_target_config_has_a_safe_id():
    from exampredict.features.config import load_target

    assert validate_target_id(load_target()["target_id"]) == "hka_math1_ws2627_midterm"


def test_template_and_record_refuse_unsafe_target(frozen):
    with pytest.raises(InvalidTargetId):
        expert.template("../../etc", UNITS)
    f = frozen / "a.yaml"
    f.write_text(json.dumps(_filled(tid="../../x")), "utf-8")
    with pytest.raises((expert.ExpertGateError, InvalidTargetId)):
        expert.record(f, UNITS, "../../x", register_db=False)
    assert not any(frozen.rglob("*.json"))


# --------------------------------------------------------------------------- payload validation
@pytest.mark.parametrize("raw,needle", [
    (["not", "a", "mapping"], "mapping"),
    (None, "mapping"),
    (_filled(occurrence=["A"]), "occurrence must be a mapping"),
    (_filled(occurrence={"A": True, "B": 0.2}), "finite number"),
    (_filled(occurrence={"A": float("nan"), "B": 0.2}), "finite number"),
    (_filled(occurrence={"A": 1.5, "B": 0.2}), "finite number"),
    (_filled(occurrence={"A": "high", "B": 0.2}), "finite number"),
    (_filled(occurrence={"A": 0.5, "Z": 0.2}), "unknown topic Z"),
    (_filled(ranking=["A", "A"]), "more than once"),
    (_filled(ranking=["A", "Q"]), "unknown topics"),
    (_filled(ranking="A,B"), "ranking must be a list"),
    (_filled(recorded_by="<your name>"), "placeholder"),
    (_filled(recorded_by="TODO"), "placeholder"),
    (_filled(recorded_by="GPT helper"), "automated"),
    (_filled(written_before_model_output="yes"), "must be true"),
    (_filled(occurence={"A": 0.1}), "unknown keys"),
    (_filled(target_id="other_target"), "does not match"),
    (_filled(notes=["x"]), "notes must be text"),
])
def test_malformed_assessments_are_rejected(raw, needle):
    errs = expert.validate(raw, UNITS, TID)
    assert errs and any(needle in e for e in errs), errs


def test_valid_assessment_passes():
    assert expert.validate(_filled(), UNITS, TID) == []
    assert expert.validate(_filled(occurrence={}, ranking=["B"]), UNITS, TID) == []      # ranking only


def test_record_refuses_oversized_and_non_utf8(frozen):
    f = frozen / "big.yaml"
    f.write_bytes(b"#" * (expert.MAX_ASSESSMENT_BYTES + 1))
    with pytest.raises(expert.ExpertGateError, match="larger"):
        expert.record(f, UNITS, TID, register_db=False)
    f.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(expert.ExpertGateError, match="UTF-8"):
        expert.record(f, UNITS, TID, register_db=False)


def test_record_refuses_assessment_for_another_target(frozen):
    with pytest.raises(expert.ExpertGateError, match="does not match"):
        _record(frozen, _filled(tid="other_target"), tid=TID)
    assert not (frozen / "frozen").exists()


# --------------------------------------------------------------------------- stored-record integrity
def test_record_is_bound_to_exactly_its_target(frozen):
    r = _record(frozen, _filled(tid="abc"), tid="abc")
    assert expert.require_expert_assessment("abc", UNITS, check_db=False) == r["path"]
    # prefix collisions: neither a longer nor a shorter target id may reuse the record
    for other in ("abc_def", "ab"):
        with pytest.raises(expert.ExpertGateError):
            expert.require_expert_assessment(other, UNITS, check_db=False)
    r2 = _record(frozen, _filled(tid="abc_def"), tid="abc_def")
    assert expert.require_expert_assessment("abc_def", UNITS, check_db=False) == r2["path"]
    assert expert.require_expert_assessment("abc", UNITS, check_db=False) == r["path"]


def test_tampered_or_copied_records_are_rejected(frozen):
    from pathlib import Path

    r = _record(frozen, _filled())
    p = Path(r["path"])
    original = p.read_bytes()
    p.write_bytes(original.replace(b"0.7", b"0.9"))                      # edited after freezing
    with pytest.raises(expert.ExpertGateError, match="sha256"):
        expert.require_expert_assessment(TID, UNITS, check_db=False)
    p.write_bytes(original)
    payload = json.loads(original)
    payload["assessment"]["occurrence"]["A"] = 0.95                        # re-hashed forgery, pretty-printed
    blob = json.dumps(payload, indent=2).encode()
    import hashlib

    forged = p.with_name(p.name[:-13] + hashlib.sha256(blob).hexdigest()[:8] + ".json")
    p.unlink()
    forged.write_bytes(blob)
    with pytest.raises(expert.ExpertGateError, match="canonical"):
        expert.require_expert_assessment(TID, UNITS, check_db=False)
    forged.unlink()
    other = frozen / "frozen" / p.name.replace(TID, "other_target")      # copied under another target
    other.write_bytes(original)
    with pytest.raises(expert.ExpertGateError):
        expert.require_expert_assessment("other_target", UNITS, check_db=False)


def test_registry_check_requires_full_hash_and_blocks_when_unreachable(frozen, monkeypatch):
    _record(frozen, _filled())
    monkeypatch.setattr(expert, "_registered", lambda t, s: False)
    with pytest.raises(expert.ExpertGateError, match="registry"):
        expert.require_expert_assessment(TID, UNITS, check_db=True)

    def boom(t, s):
        raise expert.ExpertGateError("registry not reachable (OperationalError); cannot verify the record")

    monkeypatch.setattr(expert, "_registered", boom)
    with pytest.raises(expert.ExpertGateError, match="not reachable"):
        expert.require_expert_assessment(TID, UNITS, check_db=True)
    seen = {}
    monkeypatch.setattr(expert, "_registered", lambda t, s: seen.setdefault("sha", s) is not None)
    expert.require_expert_assessment(TID, UNITS, check_db=True)
    assert len(seen["sha"]) == 64                                          # full sha256, not the 8-char prefix


# --------------------------------------------------------------------------- artifacts
@pytest.mark.parametrize("rel", ["/abs/run/m/x.joblib", "C:/run/m/x.joblib", "run\\m\\x.joblib", "run/../m/x.joblib",
                                 "run/m/x.pkl", "run/x.joblib", "run/m/sub/x.joblib", "run/m/..joblib"])
def test_artifact_paths_must_have_the_registered_form(tmp_path, rel):
    with pytest.raises(artifacts.ArtifactRefused):
        artifacts.load(rel, "0" * 64, tmp_path)


def test_artifact_requires_a_wellformed_sha(tmp_path):
    a = artifacts.save({"w": 1.0}, "run1", "ML4-share", "rolling_origin", "E7", tmp_path)
    for bad in ("", None, "abc", "Z" * 64, a["sha256"].upper()):
        with pytest.raises(artifacts.ArtifactRefused):
            artifacts.load(a["path"], bad, tmp_path)
    assert artifacts.load(a["path"], a["sha256"], tmp_path) == {"w": 1.0}


# --------------------------------------------------------------------------- snapshot integrity
def _snapshot(tmp_path, mode="exploratory", provisional=1, status="proposed"):
    import hashlib

    d = tmp_path / "snap"
    d.mkdir(exist_ok=True)
    df = pd.DataFrame({"exam_id": ["E1"], "unit_id": ["A"], "row_role": ["history"], "provisional": [provisional],
                       "annotation_status": [status], "exam_date": ["2024-01-01"], "source_exam_keys": [""]})
    blob = df.to_csv(index=False, lineterminator="\n").encode()
    (d / "rows.csv").write_bytes(blob)
    params = {"mode": mode, "history_policy": "all_prior", "cutoff": "2026-12-07", "cutoff_source": "cli",
              "unit_kind": "topic", "with_curriculum": False, "feature_config_sha256": "f"}
    h = hashlib.sha256(blob)
    h.update(json.dumps(params, sort_keys=True).encode())
    return {"path": str(d), "dataset_id": f"{mode}_exam_topic", "version": "v1", "content_sha256": h.hexdigest(),
            "verification_status": "verified" if status == "verified" else "proposed", **params}


def test_snapshot_integrity_detects_edits(tmp_path):
    meta = _snapshot(tmp_path)
    assert snapshot_integrity(meta) == [] and require_intact(meta) is meta
    rows = tmp_path / "snap" / "rows.csv"
    rows.write_bytes(rows.read_bytes().replace(b"history", b"historY"))
    assert any("content hash" in p for p in snapshot_integrity(meta))
    with pytest.raises(EvaluationRejected):
        require_intact(meta)


def test_validated_snapshot_must_not_contain_unverified_rows(tmp_path):
    ok = _snapshot(tmp_path, "validated", 0, "verified")
    assert snapshot_integrity(ok) == []
    forged = dict(ok, mode="validated")
    forged["content_sha256"] = _snapshot(tmp_path, "validated", 1, "proposed")["content_sha256"]
    forged["verification_status"] = "verified"                       # metadata claims verified, rows do not
    problems = snapshot_integrity(forged)
    assert any("provisional" in p for p in problems) and any("not human-verified" in p for p in problems)


def test_exploratory_metadata_relabelled_as_validated_fails_the_hash(tmp_path):
    meta = _snapshot(tmp_path)
    forged = dict(meta, mode="validated", verification_status="verified")
    assert any("content hash" in p for p in snapshot_integrity(forged))


# --------------------------------------------------------------------------- annotations
def _ann(tmp_path, body):
    p = tmp_path / "a.yaml"
    p.write_text(textwrap.dedent(body), encoding="utf-8")
    return load_annotation(p, load_taxonomy())


HEAD = """
    exam_key: X
    source_doc_key: d
    taxonomy: math1_hka@1
    annotator: annot-bot
    reviewer: {reviewer}
    status: {status}
    ai_review: {{reviewer: "assistant (AI-assisted, not human)", date: 2026-12-06, method: m, pages: [2],
                human_verification: false}}
    items:
      1a: {{topics: {{MOD.ARITH: 1}}, types: [TABLE], ai: agree}}
      1b: {{topics: {{FUNC.PROP: 1}}, vehicles: [PERM.NOTATION], types: [CLASSIFY], ai: uncertain}}
    """


def test_file_level_verified_never_covers_ai_flagged_items(tmp_path):
    ann = _ann(tmp_path, HEAD.format(reviewer="Kai Maier", status="verified"))
    assert any("AI review marked this item 'uncertain'" in e for e in ann.errors)
    assert not ann.human_verified and ann.items["1b"].status == "proposed"
    explicit = _ann(tmp_path, HEAD.format(reviewer="Kai Maier", status="verified").replace(
        "ai: uncertain}", "ai: uncertain, status: verified}"))
    assert not explicit.errors and explicit.human_verified


@pytest.mark.parametrize("who", ['"<your name>"', "TODO", "n/a", '"???"'])
def test_placeholder_reviewers_are_rejected(tmp_path, who):
    ann = _ann(tmp_path, HEAD.format(reviewer=who, status="proposed"))
    assert any("placeholder" in e for e in ann.errors)


def _block(items, reviewer="Kai Maier"):
    return ("human_review:\n"
            f"  reviewer: {json.dumps(reviewer)}\n  reviewed_on: null\n  applied_at: \"2026-12-08T10:00:00+00:00\"\n"
            "  decisions_sha256: \"abc\"\n  conventions: {}\n  items:\n"
            + "".join(f"    {json.dumps(k)}: {json.dumps(v)}\n" for k, v in items.items()))


def test_human_review_block_applies_decisions_with_provenance(tmp_path):
    body = textwrap.dedent(HEAD.format(reviewer="null", status="proposed")) + _block({
        "1a": {"decision": "accept", "source": "bulk"},
        "1b": {"decision": "alternative", "source": "convention", "option": "perm_primary",
               "topics": {"PERM.NOTATION": 1}, "vehicles": ["FUNC.PROP"], "types": ["CLASSIFY"]}})
    p = tmp_path / "b.yaml"
    p.write_text(body, "utf-8")
    ann = load_annotation(p, load_taxonomy())
    assert not ann.errors and ann.human_verified and ann.reviewer == "Kai Maier"
    b = ann.items["1b"]
    assert b.topics == {"PERM.NOTATION": 1.0} and b.proposed["topics"] == {"FUNC.PROP": 1.0}
    assert b.human_decision == "alternative" and ann.human_review.decisions == {"1a": "accept", "1b": "alternative"}


@pytest.mark.parametrize("items,needle", [
    ({"9z": {"decision": "accept"}}, "unknown item"),
    ({"1a": {"decision": "approve"}}, "decision must be one of"),
    ({"1a": {"decision": "custom", "topics": {"NOPE": 1}, "types": ["TABLE"]}}, "unknown topic NOPE"),
    ({"1a": {"decision": "custom", "topics": {"MOD.ARITH": 0.4}, "types": ["TABLE"]}}, "weights sum"),
])
def test_human_review_block_is_validated(tmp_path, items, needle):
    p = tmp_path / "c.yaml"
    p.write_text(textwrap.dedent(HEAD.format(reviewer="null", status="proposed")) + _block(items), "utf-8")
    ann = load_annotation(p, load_taxonomy())
    assert any(needle in e for e in ann.errors), ann.errors


def test_human_review_reviewer_must_be_human_and_consistent(tmp_path):
    p = tmp_path / "d.yaml"
    p.write_text(textwrap.dedent(HEAD.format(reviewer="null", status="proposed"))
                 + _block({"1a": {"decision": "accept"}}, reviewer="claude helper"), "utf-8")
    assert any("automated" in e for e in load_annotation(p, load_taxonomy()).errors)
    p.write_text(textwrap.dedent(HEAD.format(reviewer="Lena Roth", status="proposed"))
                 + _block({"1a": {"decision": "accept"}}), "utf-8")
    assert any("differs from human_review.reviewer" in e for e in load_annotation(p, load_taxonomy()).errors)


def test_reject_and_defer_never_verify(tmp_path):
    p = tmp_path / "e.yaml"
    p.write_text(textwrap.dedent(HEAD.format(reviewer="null", status="proposed"))
                 + _block({"1a": {"decision": "reject"}, "1b": {"decision": "defer"}}), "utf-8")
    ann = load_annotation(p, load_taxonomy())
    assert ann.items["1a"].status == "rejected" and ann.items["1b"].status == "proposed"
    assert not ann.human_verified


# --------------------------------------------------------------------------- readiness
TODAY = dt.date(2026, 12, 7)


@pytest.mark.parametrize("target,ok", [
    ({"exam_date": None, "information_cutoff": None}, False),
    ({"exam_date": "2026-12-10", "information_cutoff": None}, False),
    ({"exam_date": "2026-12-10", "information_cutoff": "2026-12-11"}, False),     # cutoff after exam
    ({"exam_date": "2026-12-10", "information_cutoff": "2026-12-08"}, False),     # cutoff not reached
    ({"exam_date": "2026-12-07", "information_cutoff": "2026-12-01"}, False),     # exam today: not prospective
    ({"exam_date": "2026-12-10", "information_cutoff": "2026-12-06"}, True),
])
def test_target_date_conditions(target, ok):
    c = target_conditions({**target, "scope": {"confirmed": True}}, TODAY)
    assert c[0]["ok"] is ok and c[1]["ok"] is True


def test_unconfirmed_scope_blocks():
    c = target_conditions({"exam_date": "2026-12-10", "information_cutoff": "2026-12-06",
                           "scope": {"confirmed": False, "conditional_topics": ["LA"]}}, TODAY)
    assert not c[1]["ok"] and "LA" in c[1]["detail"]


def test_assert_prediction_ready_blocks(monkeypatch):
    import exampredict.readiness as rd

    monkeypatch.setattr(rd, "prediction_readiness", lambda s, check_db=True: {
        "target_id": TID, "ready": False, "conditions": [{"condition": "x", "ok": False, "detail": "missing"}]})
    with pytest.raises(PredictionBlocked, match="x: missing"):
        assert_prediction_ready(None)


def test_malformed_target_dates_block():
    c = target_conditions({"exam_date": "not-a-date", "information_cutoff": "2026-12-01", "scope": {}}, TODAY)
    assert all(isinstance(x["ok"], bool) for x in c) and not any(x["ok"] for x in c)
    assert "exam_date is not set" in c[0]["detail"]


def test_features_inspect_never_prints_target_row_values(tmp_path):
    from exampredict.features.run import inspect

    rows = []
    for exam, date, role, occ in (("E1", "2025-01-01", "history", 1.0), ("E2", "2025-06-01", "history", 0.0),
                                  ("T", "", "target", None)):
        for unit, rate in (("A", 0.123456), ("B", 0.654321)):
            rows.append({"exam_id": exam, "exam_date": date, "unit_id": unit, "row_role": role,
                         "prediction_cutoff": "2026-01-01", "hist_occ_rate_smoothed": rate + (0.5 if role == "target" else 0),
                         "cur_regular_n": 7 if role == "target" else None, "target_present": occ,
                         "target_point_share": None if occ is None else occ / 2, "source_exam_keys": ""})
    pd.DataFrame(rows).to_csv(tmp_path / "rows.csv", index=False)
    (tmp_path / "quality.json").write_text(json.dumps({"n_exams_labelled": 2, "n_labelled_rows": 4,
                                                       "cold_start_rows": 0,
                                                       "target_positive_rate_by_unit": {"A": 0.5, "B": 0.5}}), "utf-8")
    meta = {"dataset_id": "d", "version": "v", "mode": "exploratory", "provisional": True, "path": str(tmp_path),
            "n_rows": 6, "n_features": 2, "cutoff": "2026-01-01", "cutoff_source": "x", "verification_status": "proposed",
            "code": {"commit": "c", "dirty": False}, "excluded_exams": [],
            "feature_columns": {"core": ["hist_occ_rate_smoothed"], "historical": ["hist_occ_rate_smoothed"],
                                "curriculum": ["cur_regular_n"]}}
    out = inspect(meta)
    assert "0.623456" not in out and "1.154321" not in out          # target-row history features (= B3 for T)
    assert "0.5" not in out.split("most recent")[0].replace("2/2", "")  # per-unit rates over all history (= B2)
    assert "withheld" in out and "historical=2/2" in out and "curriculum=2/2" in out
    assert "E2" in out.split("most recent")[1] and "T " not in out.split("most recent")[1]
