"""Run a synthetic intake twice without a database or persistent inputs."""
from exampredict.course import pipeline
from exampredict.course.intake import load_sources
from exampredict.course.registry import Registry
from exampredict.course.store import Workspace
from tests.unit import course_synth


def test_synthetic_intake(tmp_path):
    root = tmp_path / "input"
    course_synth.build_course(root)
    registry = Registry(Workspace(tmp_path / "workspace"))
    profile = registry.create_profile("Example")
    ctx = registry.create_course(profile, "Graph Theory A", ["Graph Theory A"])
    pipeline.declare(ctx, course_synth.declaration(root))
    snapshots = []
    for _ in range(2):
        run = pipeline.Runner(ctx).run()
        assert run["state"] == "complete"
        kinds = pipeline.step_data(ctx, run, "classify")
        snapshot = {s["file_name"]: (key, s["sha256"], kinds[key]["effective_kind"])
                    for key, s in load_sources(ctx).items()}
        assert snapshot["mock.pdf"][2] == "practice_exam"
        assert snapshot["lecture_text.pdf"][2] == "script"
        snapshots.append(snapshot)
    assert snapshots[0] == snapshots[1]
    print(f"{len(snapshot)} sources with stable IDs, checksums and classifications")

