# Synthetic example documents and exam records.
"""End-to-end dataset tests on a tiny synthetic workspace (test fixtures, not training exams)."""
import datetime as dt
import json
import math

import pytest
import yaml

from exampredict.config import CONFIG_DIR, Settings
from exampredict.features.dataset import (DatasetRejected, build_exam_tasktype, build_exam_topic, content_hash,
                                          folds, leakage_checks, list_snapshots, load_context, write_snapshot)
from exampredict.features.run import validate_snapshot

CUTOFF = dt.date(2026, 12, 7)
EXAMS = [("MT-2024-12-16", "2024-12-16", "WS2024/25", "unknown"),
         ("MT-2025-05-12", "2025-05-12", "SS2025", "main"),
         ("MT-2025-06-23", "2025-06-23", "SS2025", "resit"),
         ("MT-2026-06-15", "2026-06-15", "SS2026", "resit")]
LABELS = {  # exam -> (item 1a, item 1b, item 2)
    "MT-2024-12-16": ("MOD.LINEQ", "POLY.DIV", "LA.VEC"),
    "MT-2025-05-12": ("MOD.ARITH", "FUNC.PROP", "PERM.OPS"),
    "MT-2025-06-23": ("MOD.POW", "POLY.DIV", "LA.SPACE"),
    "MT-2026-06-15": ("MOD.ARITH", "POLY.ARITH", "ALG.HIER"),
}


def _pages(texts):
    return [{"page_no": i + 1, "text_plain": t, "text_math": t, "flags": {}, "confidence": 1.0}
            for i, t in enumerate(texts)]


def _write_ann(dir_, key, labels, status="proposed", reviewer=None, drop=None):
    items = {"1a": labels[0], "1b": labels[1], "2": labels[2]}
    if drop:
        items.pop(drop)
    lines = [f"exam_key: {key}", "source_doc_key: d", "taxonomy: math1_hka@1", "annotator: tool",
             f"reviewer: {reviewer or 'null'}", f"status: {status}", "items:"]
    lines += [f'  "{r}": {{topics: {{{c}: 1}}, types: [COMPUTE], conf: 0.9}}' for r, c in items.items()]
    (dir_ / f"{key}.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def workspace(tmp_path):
    data = tmp_path / "data"
    (data / "interim" / "pages").mkdir(parents=True)
    ann_dir = data / "annotations" / "math1_hka"
    ann_dir.mkdir(parents=True)
    entries, exams = [], []
    for key, date, sem, attempt in EXAMS:
        doc = f"synthetic:{key}.pdf"
        sha = f"{abs(hash(key)) % 10**12:064d}"
        text = ("Aufgabe 1 (10+10 = 20 Punkte)\n(a) Lösen Sie [3] ⊙ x = [4] in Z_7.\n"
                "(b) Berechnen Sie die Polynomdivision in Tupelschreibweise.\nAufgabe 2 (20 Punkte)\n"
                "Prüfen Sie, ob die Vektoren linear unabhängig sind.")
        (data / "interim" / "pages" / f"{sha}.json").write_text(json.dumps(_pages(["cover", text])), "utf-8")
        entries.append({"doc_key": doc, "sha256": sha})
        exams.append({"exam_key": key, "doc_key": doc, "kind": "midterm", "attempt": attempt, "attempt_label": None,
                      "exam_date": date, "semester": sem, "total_points": 40.0, "author_stated": None,
                      "duration_minutes": 90, "flags": [],
                      "tasks": [{"number": 1, "heading": "Aufgabe 1", "points": 20.0, "page_no": 2,
                                 "subtasks": [{"label": "a", "position": 1, "points": 10.0, "page_no": 2,
                                               "is_bonus": False},
                                              {"label": "b", "position": 2, "points": 10.0, "page_no": 2,
                                               "is_bonus": False}]},
                                {"number": 2, "heading": "Aufgabe 2", "points": 20.0, "page_no": 2,
                                 "subtasks": [{"label": "", "position": 1, "points": 20.0, "page_no": 2,
                                               "is_bonus": False}]}]})
        _write_ann(ann_dir, key, LABELS[key])
    current = {"root:reg.pdf": ["Übungen zu Woche 5", "1. Lineare Gleichungen mit Restklassen\nLösen Sie [3] ⊙ x = [5]",
                                "2. Polynomdivision\nBerechnen Sie die Polynomdivision in Tupelschreibweise"],
               "root:sup.pdf": ["Zusatz", "1. Lineare Gleichungen mit Restklassen\nLösen Sie [3] ⊙ x = [5]"],
               "root:slides.pdf": ["Restklassen", "Restklassen Rechnen", "Restklassen Rechnen",
                                   "Polynome: klausurrelevant!"],
               "root:script.pdf": ["Skript"]}
    for i, (doc, texts) in enumerate(current.items()):
        sha = f"{i + 1:064d}"
        (data / "interim" / "pages" / f"{sha}.json").write_text(json.dumps(_pages(texts)), "utf-8")
        entries.append({"doc_key": doc, "sha256": sha})
    ex = [  # regular (week 5), identical supplementary copy, regular week 10 available only after the cutoff
        {"doc_key": "root:reg.pdf", "series": "regular", "unit_kind": "week", "unit_no": 5, "number": 1,
         "title": "Lineare Gleichungen mit Restklassen", "page_no": 2, "version_label": "10. November 2026",
         "text": "Lösen Sie [3] ⊙ x = [5] in Z_7."},
        {"doc_key": "root:reg.pdf", "series": "regular", "unit_kind": "week", "unit_no": 5, "number": 2,
         "title": "Polynomdivision", "page_no": 3, "version_label": "10. November 2026",
         "text": "Berechnen Sie die Polynomdivision in Tupelschreibweise."},
        {"doc_key": "root:sup.pdf", "series": "supplementary", "unit_kind": "week", "unit_no": 5, "number": 1,
         "title": "Lineare Gleichungen mit Restklassen", "page_no": 2, "version_label": "10. November 2026",
         "text": "Lösen Sie [3] ⊙ x = [5] in Z_7."},
        {"doc_key": "root:reg.pdf", "series": "regular", "unit_kind": "week", "unit_no": 10, "number": 1,
         "title": "Permutationen", "page_no": 3, "version_label": "11. Januar 2027", "text": "Zyklen"},
    ]
    seg = {"exams": exams, "exercises": ex, "near_duplicates": [],
           "lecture_units": [{"doc_key": "root:slides.pdf", "number": 10, "title": "Restklassen", "block": "B2",
                              "page_start": 1, "page_end": 3},
                             {"doc_key": "root:slides.pdf", "number": 17, "title": "Polynome", "block": "B3",
                              "page_start": 4, "page_end": 4}]}
    (data / "interim" / "segments.json").write_text(json.dumps(seg), "utf-8")
    (data / "manifest.json").write_text(json.dumps({"generated_at": "2026-12-01T10:00:00+00:00",
                                                    "entries": entries}), "utf-8")
    target = yaml.safe_load((CONFIG_DIR / "targets" / "hka_math1_ws2627_midterm.yaml").read_text("utf-8"))
    target["current_material"] = {"semester": "WS2026/27", "exercise_documents": ["root:reg.pdf", "root:sup.pdf"],
                                  "solution_documents": [], "slides_document": "root:slides.pdf",
                                  "script_document": "root:script.pdf"}
    tpath = tmp_path / "target.yaml"
    tpath.write_text(yaml.safe_dump(target, allow_unicode=True), "utf-8")
    settings = Settings(tmp_path, data, "127.0.0.1", 1, "x", "x", None)
    return settings, tpath, ann_dir


def _ctx(ws):
    settings, tpath, _ = ws
    return load_context(settings, target_path=tpath)


def test_rows_targets_and_missing_vs_zero(workspace):
    _, _, ann_dir = workspace
    _write_ann(ann_dir, "MT-2025-05-12", LABELS["MT-2025-05-12"], drop="2")   # incomplete annotation
    ctx = _ctx(workspace)
    res = build_exam_topic(ctx, "exploratory", CUTOFF, "cli")
    df = res.rows
    assert len(df) == 5 * 13                                     # 4 exams + target, 13 coarse topics
    inc = df[df.exam_id == "MT-2025-05-12"]
    assert inc.target_present.isna().all()                      # missing, never 0
    first = df[(df.exam_id == "MT-2024-12-16")].set_index("unit_id")
    assert first.loc["MOD", "target_present"] == 1 and first.loc["LOGIC", "target_present"] == 0
    assert first.loc["MOD", "target_point_share"] == pytest.approx(0.25)
    assert first.loc["LA", "target_point_share"] == pytest.approx(0.5)
    # the incomplete exam is skipped in later history (n_prev does not count it)
    later = df[(df.exam_id == "MT-2025-06-23") & (df.unit_id == "MOD")].iloc[0]
    assert later.hist_n_prev == 1 and later.source_exam_keys == "MT-2024-12-16"
    assert (df.provisional == 1).all()


def test_validated_mode_rejects_unverified(workspace):
    ctx = _ctx(workspace)
    with pytest.raises(DatasetRejected):
        build_exam_topic(ctx, "validated", CUTOFF, "cli")
    _, _, ann_dir = workspace
    _write_ann(ann_dir, "MT-2024-12-16", LABELS["MT-2024-12-16"], status="verified", reviewer="Erika Musterfrau")
    res = build_exam_topic(_ctx(workspace), "validated", CUTOFF, "cli")
    hist = res.rows[res.rows.row_role == "history"]
    assert set(hist.exam_id) == {"MT-2024-12-16"}
    assert {x["exam_key"] for x in res.excluded_exams} == {"MT-2025-05-12", "MT-2025-06-23", "MT-2026-06-15"}
    target = res.rows[res.rows.row_role == "target"]
    assert (target.hist_n_prev == 1).all()                       # proposed exams never enter validated history


def test_cutoff_future_exclusion_and_leakage_checks(workspace):
    ctx = _ctx(workspace)
    res = build_exam_topic(ctx, "exploratory", dt.date(2025, 6, 1), "cli")
    tgt = res.rows[res.rows.row_role == "target"]
    assert set(tgt.source_exam_keys.iloc[0].split(";")) == {"MT-2024-12-16", "MT-2025-05-12"}
    checks = {c["check"]: c["status"] for c in leakage_checks(
        ctx, res, lambda c: build_exam_topic(c, "exploratory", dt.date(2025, 6, 1), "cli", with_curriculum=False))}
    assert checks["future_exams_removed_features_identical"] == "pass"
    assert checks["own_and_future_labels_perturbed_features_identical"] == "pass"
    assert checks["curriculum_never_on_historical_rows"] == "pass"
    assert checks["source_exams_before_cutoff"] == "pass"


def test_leakage_check_detects_a_leaky_builder(workspace):
    ctx = _ctx(workspace)
    res = build_exam_topic(ctx, "exploratory", CUTOFF, "cli", with_curriculum=False)

    def leaky(c):  # pretends future exams are history: shifts every historical row's cutoff to the end
        r = build_exam_topic(c, "exploratory", CUTOFF, "cli", with_curriculum=False)
        tgt = r.rows[r.rows.row_role == "target"].set_index("unit_id")
        for col in r.feature_columns["historical"]:
            r.rows.loc[r.rows.row_role == "history", col] = r.rows.loc[r.rows.row_role == "history", "unit_id"].map(
                tgt[col])
        return r
    checks = {c["check"]: c["status"] for c in leakage_checks(ctx, res, leaky)}
    assert checks["own_and_future_labels_perturbed_features_identical"] == "fail"


def test_curriculum_only_target_semester_before_cutoff_and_deduplicated(workspace):
    res = build_exam_topic(_ctx(workspace), "exploratory", CUTOFF, "cli")
    df = res.rows
    hist = df[df.row_role == "history"]
    assert hist["cur_regular_n"].isna().all() and (hist.cur_available == 0).all()
    tgt = df[df.row_role == "target"].set_index("unit_id")
    assert tgt.loc["MOD", "cur_regular_n"] == 1
    assert tgt.loc["MOD", "cur_supplementary_n"] == 0            # identical supplementary copy counted once
    assert tgt.loc["PERM", "cur_regular_n"] == 0                 # week 10 sheet only available after the cutoff
    assert tgt.loc["MOD", "cur_lecture_pages"] == 2              # repeated slide counted once
    assert tgt.loc["POLY", "cur_exam_statements_n"] == 1
    reasons = [x["reason"] for x in res.artifacts["curriculum_excluded_sources"]]
    assert any("available" in r for r in reasons) and any("duplicate" in r for r in reasons)
    assert tgt.loc["MOD", "cur_struct_recurrence_n"] >= 1        # linked to earlier exam item with evidence
    assert all("shared_tags" in lk["evidence"] for lk in res.artifacts["similarity_links"])


def test_scope_scenarios(workspace):
    ctx = _ctx(workspace)
    for scen, expected in (("la_conditional", "conditional"), ("la_included", "covered")):
        tgt = build_exam_topic(ctx, "exploratory", CUTOFF, "cli", scen, with_curriculum=False).rows
        assert tgt[(tgt.row_role == "target") & (tgt.unit_id == "LA")].scope_status.item() == expected
    ex = build_exam_topic(ctx, "exploratory", CUTOFF, "cli", "la_excluded", with_curriculum=False).rows
    assert ex[(ex.row_role == "target") & (ex.unit_id == "LA")].empty
    assert not ex[(ex.row_role == "history") & (ex.unit_id == "LA")].empty
    with pytest.raises(ValueError):
        build_exam_topic(ctx, "exploratory", CUTOFF, "cli", "nonsense")


def test_semester_grouping_and_folds(workspace):
    ctx = _ctx(workspace)
    res = build_exam_topic(ctx, "exploratory", CUTOFF, "cli", history_policy="prior_semesters",
                           with_curriculum=False)
    resit = res.rows[(res.rows.exam_id == "MT-2025-06-23") & (res.rows.unit_id == "MOD")].iloc[0]
    assert resit.source_exam_keys == "MT-2024-12-16"             # same-semester main exam excluded
    f = folds(ctx, "exploratory")
    sg = {x["test"]: x["train"] for x in f["folds"]["semester_grouped"]}
    assert sg["MT-2025-06-23"] == ["MT-2024-12-16"]
    ro = {x["test"]: x["train"] for x in f["folds"]["rolling_origin"]}
    assert ro["MT-2025-06-23"] == ["MT-2024-12-16", "MT-2025-05-12"]
    assert all(x["test"] not in ("MT-2025-06-23", "MT-2026-06-15") for x in f["folds"]["main_only"])
    assert f["effective_observations"]["n_semesters"] == 3
    assert ["MT-2025-05-12", "MT-2025-06-23"] in f["effective_observations"]["same_semester_pairs"]


def test_tasktype_dataset(workspace):
    res = build_exam_tasktype(_ctx(workspace), "exploratory", CUTOFF, "cli")
    hist = res.rows[res.rows.row_role == "history"].set_index(["exam_id", "unit_id"])
    assert hist.loc[("MT-2024-12-16", "CALC"), "target_point_share"] == pytest.approx(1.0)
    assert "vehicle_present" not in res.rows.columns


def test_snapshot_reproducible_and_never_overwritten(workspace):
    settings, _, _ = workspace
    ctx = _ctx(workspace)
    a = build_exam_topic(ctx, "exploratory", CUTOFF, "cli")
    b = build_exam_topic(_ctx(workspace), "exploratory", CUTOFF, "cli")
    assert content_hash(a) == content_hash(b)
    checks = leakage_checks(ctx, a, lambda c: build_exam_topic(c, "exploratory", CUTOFF, "cli",
                                                               with_curriculum=False))
    p1, m1, new1 = write_snapshot(ctx, a, checks, dt.datetime(2026, 12, 6, tzinfo=dt.timezone.utc))
    p2, m2, new2 = write_snapshot(ctx, b, checks, dt.datetime(2026, 12, 7, tzinfo=dt.timezone.utc))
    assert new1 and not new2 and p1 == p2
    assert m1["provisional"] and m1["verification_status"] == "proposed"
    assert m1["taxonomy_informed_by_all_exams"] is True
    assert set(m1["source_documents"]) >= {"root:reg.pdf", "synthetic:MT-2024-12-16.pdf"}
    assert all(c["status"] == "pass" for c in validate_snapshot(m1 | {"path": str(p1)}))
    # a changed annotation gives a new version next to the old one
    _, _, ann_dir = workspace
    _write_ann(ann_dir, "MT-2026-06-15", ("MOD.ARITH", "LOGIC.PROP", "ALG.HIER"))
    c = build_exam_topic(_ctx(workspace), "exploratory", CUTOFF, "cli")
    p3, _, new3 = write_snapshot(ctx, c, checks, dt.datetime(2026, 12, 8, tzinfo=dt.timezone.utc))
    assert new3 and p3 != p1 and (p1 / "rows.csv").exists()
    assert len(list_snapshots(settings, a.dataset_id)) == 2


def test_point_shares_sum_to_one_per_exam(workspace):
    ctx = _ctx(workspace)
    res = build_exam_topic(ctx, "exploratory", CUTOFF, "cli", with_curriculum=False)
    sums = res.rows[res.rows.row_role == "history"].groupby("exam_id").target_point_share.sum()
    assert not any(math.isnan(v) for v in sums) and all(abs(v - 1) < 1e-9 for v in sums)
