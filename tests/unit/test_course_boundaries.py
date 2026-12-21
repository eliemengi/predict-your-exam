"""Import and data boundaries of the generic course engine (AST based, plus one runtime import check).

The engine may reuse generic infrastructure only. It must not import the Mathematics 1 pipeline
(predictions, features, baselines, ML, generator planners/families, readiness, workflow, database
loaders), must not read project configuration files, and must not depend on any course-specific data.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from exampredict.config import PROJECT_ROOT

SRC = PROJECT_ROOT / "src" / "exampredict"
PACKAGES = [SRC / "course", SRC / "capabilities"]
ALLOWED = {
    "exampredict.config",              # PROJECT_ROOT only (default workspace location)
    "exampredict.extract.pdf_text", "exampredict.extract.security",
    "exampredict.lecture_notes",       # scan_pdf (structure scan) only
    "exampredict.fragments", "exampredict.dedup", "exampredict.annotation",
}


def _imports(path: Path, module_level_only: bool = False) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    nodes = tree.body if module_level_only else ast.walk(tree)
    for node in nodes:
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
            out |= {f"{node.module}.{a.name}" for a in node.names}
    return {m for m in out if m.startswith("exampredict")}


def _module_file(mod: str) -> Path | None:
    parts = mod.split(".")[1:]
    if not parts:
        return SRC / "__init__.py"
    rel = Path(*parts)
    for cand in (SRC / rel.with_suffix(".py"), SRC / rel / "__init__.py"):
        if cand.exists():
            return cand
    return None


def test_engine_imports_only_allowed_modules():
    bad = {}
    for pkg in PACKAGES:
        for f in pkg.rglob("*.py"):
            for m in _imports(f):
                if m.startswith(("exampredict.course", "exampredict.capabilities")):
                    continue
                base = next((a for a in ALLOWED if m == a or m.startswith(a + ".")), None)
                if base is None:
                    bad.setdefault(f.name, []).append(m)
    assert bad == {}, bad


def test_allowed_modules_do_not_reach_math1_pipeline():
    """Transitive closure (module-level imports, i.e. what importing executes) of the allowed reuse modules
    stays inside generic infrastructure. Function-level imports of Math1 code inside a reused module are
    only reachable through functions the engine never calls (see the next test)."""
    forbidden = ("exampredict.predict", "exampredict.prospective", "exampredict.features", "exampredict.baselines",
                 "exampredict.ml", "exampredict.generator", "exampredict.readiness", "exampredict.workflow",
                 "exampredict.db", "exampredict.evaluation", "exampredict.autoannotate", "exampredict.pipeline",
                 "exampredict.materials", "exampredict.cli")
    seen, todo = set(), sorted(ALLOWED)
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        f = _module_file(m)
        if f is None:
            continue
        for dep in _imports(f, module_level_only=True):
            todo.append(dep)
    reached = sorted(m for m in seen if m.startswith(forbidden))
    assert reached == [], reached


def test_engine_uses_only_generic_functions_of_reused_modules():
    """From modules that also contain Math1 functions, only the named generic functions are used."""
    only = {"exampredict.lecture_notes": {"scan_pdf"}, "exampredict.annotation": {"load_taxonomy"},
            "exampredict.config": {"PROJECT_ROOT"}}
    for pkg in PACKAGES:
        for f in pkg.rglob("*.py"):
            for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom) and node.module in only:
                    names = {a.name for a in node.names}
                    assert names <= only[node.module], (f.name, node.module, names)
                if isinstance(node, ast.Import):
                    assert not {a.name for a in node.names} & set(only), f.name


def test_runtime_import_does_not_load_math1_modules():
    code = ("import sys, exampredict.course.pipeline, exampredict.course.__main__, exampredict.capabilities;"
            "print('\\n'.join(sorted(m for m in sys.modules if m.startswith('exampredict'))))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    for m in out:
        assert not m.startswith(("exampredict.generator", "exampredict.predict", "exampredict.features",
                                 "exampredict.ml", "exampredict.baselines", "exampredict.prospective",
                                 "exampredict.db", "exampredict.workflow", "exampredict.readiness")), m


def test_engine_reads_no_project_configuration():
    """No CONFIG_DIR, no config/*.yaml paths and no argless load_taxonomy() (which defaults to Math1)."""
    for pkg in PACKAGES:
        for f in pkg.rglob("*.py"):
            src = f.read_text(encoding="utf-8")
            tree = ast.parse(src)
            assert "CONFIG_DIR" not in src, f
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    assert not node.value.startswith("config/"), (f, node.value)
                if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == \
                        "load_taxonomy":
                    assert node.args or node.keywords, f"{f.name}: load_taxonomy() without a path"


def test_engine_contains_no_course_specific_identifiers():
    """Structural check: generic code must not embed a course id, a source id or a topic code of a course
    workspace. Ids are random, so any literal id in code would be a leak of private course data."""
    import re

    rx = re.compile(r"\b(?:crs|src|prf|run|rev)_[0-9a-f]{12}\b")
    for pkg in PACKAGES:
        for f in pkg.rglob("*.py"):
            assert not rx.search(f.read_text(encoding="utf-8")), f
