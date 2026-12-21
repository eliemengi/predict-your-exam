# Synthetic example documents and exam records.
"""Guards against committing academic material, credentials or private predictions."""
import shutil
import subprocess

import pytest

from exampredict.config import PROJECT_ROOT

MUST_BE_IGNORED = [
    "demo-materials.zip", "demo-midterm.pdf", "anything/else/doc.pdf", "data/raw/x.pdf", "data/interim/segments.json",
    "data/annotations/math1_hka/MT-2023-12-11.yaml", "predictions/frozen/p.json", ".env", "reports/r.md",
    ".venv/x", "data/datasets/exploratory_exam_topic/v1/rows.csv", "data/annotations/review/review_table.csv",
    "data/annotations/review/pages/MT-2023-12-11_p2.png", "experiments/runs/r1/run.json",
    "experiments/runs/r1/predictions.csv", "reports/baselines/r1.md", "predictions/expert/t.yaml",
    "predictions/frozen/expert_t.json", "data/annotations/review/priority_report.md",
    "experiments/models/r1/ML1-core/rolling_origin__MT-2025-05-12.joblib",
    "experiments/models/r1/ML3-eb/rolling_origin__MT-2025-05-12.json", "reports/ml/r1.html",
    # Phase 6: human-validation workbook, owner decisions, AI alternatives, backups, final-backtest outputs
    "data/annotations/review/workbook.html", "data/annotations/review/workbook.md",
    "data/annotations/review/decisions.yaml", "data/annotations/review/decisions_template.yaml",
    "data/annotations/review/alternatives.yaml", "data/annotations/backups/20261208T100000Z/MT-2023-12-11.yaml",
    "experiments/runs/r2/decision.json", "experiments/runs/r2/semester_paired.csv",
    "reports/final_backtest/r2.md",
    # Phase 6.2: material registry, handwritten notes and their extraction/evidence, engine runs,
    # workflow state, rolling prediction versions, source-comparison runs
    "data/materials/registry.jsonl", "data/materials/files/0123abcd.pdf", "demo-notes.pdf",
    "data/lecture_notes/extraction/demo-notes.extraction_v1.yaml",
    "data/lecture_notes/evidence/0123456789abcdef.json", "data/lecture_notes/work/visual_review_log.md",
    "data/annotations/engine_runs/prior-0123456789ab/MT-2023-12-11.yaml",
    "data/annotations/engine_runs/prior-0123456789ab/run.json", "data/workflow/state.json",
    "predictions/frozen/versions/hka_math1_ws2627_midterm/v01/payload.json",
    "predictions/frozen/versions/hka_math1_ws2627_midterm/v01/manifest.json",
    "experiments/runs/r3/fold_results.csv",
    # PYE P1/P1b: private local learning areas (registry, manifests, declarations, extraction caches,
    # note extractions, rendered pages, review packages, baselines)
    "data/pye/registry.json", "data/pye/courses/crs_0123456789ab/course.json",
    "data/pye/courses/crs_0123456789ab/intake/declaration_v1.yaml",
    "data/pye/courses/crs_0123456789ab/notes/extractions/src_0123456789ab.yaml",
    "data/pye/courses/crs_0123456789ab/notes/work/src_0123456789ab/p01.png",
    "data/pye/courses/crs_0123456789ab/review/g1/run_0123456789ab/G1_review.md",
    "data/pye/courses/crs_0123456789ab/taxonomy/proposal_v1.yaml", "data/pye/_baseline/hashes_before.json",
]
MUST_BE_TRACKABLE = ["README.md", "src/exampredict/cli.py", "config/taxonomy/math1_hka_v1.yaml", ".env.example",
                     "data/README.md", "predictions/README.md",
                     "config/features/math1_hka_features_v1.yaml", "src/exampredict/features/dataset.py",
                     "migrations/versions/0002_phase3_snapshots.py", "config/baselines/baselines_v1.yaml",
                     "migrations/versions/0003_phase4_evaluation.py", "src/exampredict/baselines/models.py",
                     "docs/evaluation.md", "config/ml/ml_v1.yaml", "src/exampredict/ml/models.py",
                     "migrations/versions/0004_phase5_model_registry.py", "docs/ml.md",
                     "config/evaluation/final_backtest_v1.yaml", "src/exampredict/evaluation/final.py",
                     "src/exampredict/review_workflow.py", "src/exampredict/readiness.py",
                     "config/annotation/conventions_v1.yaml", "config/annotation/math1_hka_rules_v1.yaml",
                     "config/evaluation/final_backtest_v2.yaml", "src/exampredict/autoannotate/engine.py",
                     "src/exampredict/annotation_store.py", "src/exampredict/annotation_sources.py",
                     "src/exampredict/lecture_notes.py", "src/exampredict/materials.py",
                     "src/exampredict/prospective.py", "src/exampredict/workflow.py",
                     "src/exampredict/evaluation/source_compare.py",
                     "config/targets/history/hka_math1_ws2627_midterm@05555b36.yaml",
                     "tests/unit/test_phase62.py", "src/exampredict/course/pipeline.py",
                     "src/exampredict/course/notes.py", "src/exampredict/capabilities/registry.py",
                     "tests/unit/test_course_engine.py", "tests/unit/course_synth.py",
                     "tests/unit/test_course_boundaries.py"]


@pytest.fixture(scope="module")
def git():
    if shutil.which("git") is None or not (PROJECT_ROOT / ".git").exists():
        pytest.skip("git repository not available")
    return lambda *a: subprocess.run(["git", *a], cwd=PROJECT_ROOT, capture_output=True, text=True)


@pytest.mark.parametrize("path", MUST_BE_IGNORED)
def test_sensitive_paths_ignored(git, path):
    assert git("check-ignore", "-q", "--no-index", path).returncode == 0, path


@pytest.mark.parametrize("path", MUST_BE_TRACKABLE)
def test_code_paths_not_ignored(git, path):
    assert git("check-ignore", "-q", "--no-index", path).returncode == 1, path


def test_no_tracked_academic_files(git):
    tracked = git("ls-files").stdout.splitlines()
    bad = [f for f in tracked if f.lower().endswith((".pdf", ".zip")) or f.startswith(("data/raw", "data/interim",
                                                                                      "data/annotations", "data/datasets",
                                                                                      "predictions/frozen", "predictions/expert", "experiments/runs",
                                                                                      "data/materials", "data/lecture_notes", "data/workflow",
                                                                                      "experiments/models", "reports/baselines",
                                                                                      "reports/ml", "reports/final_backtest"))
           or f.endswith((".joblib", ".pkl", ".pickle"))
           or f == ".env"]
    assert not bad
