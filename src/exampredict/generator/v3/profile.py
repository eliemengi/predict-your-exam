"""Operational style profile of generator v3 (config/generator/styles/math1_hka_midterm_v2.yaml).

Every operational leaf must have a registered consumer (``CONSUMERS``); unknown leaves or consumers without a
leaf fail at load time. Reads go through ``Profile.get`` which records the access, so a build can prove that
every operational field was actually consumed (``Profile.unconsumed``; Phase 7.5 §27 'ignored profile fields').
The ``descriptive`` section is documentation and is never read by code."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

from exampredict.config import PROJECT_ROOT
from exampredict.generator.v3.model import GenerationError

STYLES = PROJECT_ROOT / "config" / "generator" / "styles"

CONSUMERS: dict[str, str] = {
    "page.paper": "render.preamble (documentclass / geometry paper)",
    "page.font_size_pt": "render.preamble (documentclass size)",
    "page.font": "render.preamble (fontspec main font)",
    "page.margins_mm.left": "render.preamble (geometry)",
    "page.margins_mm.right": "render.preamble (geometry)",
    "page.margins_mm.top": "render.preamble (geometry)",
    "page.margins_mm.bottom": "render.preamble (geometry)",
    "page.footskip_mm": "render.preamble (geometry)",
    "pages": "planner.page_roles + layout.gates (page roles and task placement)",
    "main_tasks": "planner.page_roles (number of main tasks)",
    "heading.numbered": "render.heading (\\section numbering)",
    "heading.template": "render.heading_text",
    "heading.breakdown_separator": "render.heading_text",
    "heading.single_line": "layout.gates (wrapped heading = failure)",
    "heading.size": "render.preamble (section font size)",
    "heading.max_topic_chars": "planner.check_titles",
    "subtask.label": "render.preamble (enumerate label)",
    "subtask.itemsep_pt": "render.preamble (enumerate itemsep)",
    "answer_medium.compact_tasks": "render.cover (instructions)",
    "answer_medium.true_false": "render.cover (instructions)",
    "answer_medium.proof_critique": "render.cover (instructions)",
    "true_false.statements": "planner.page_roles (number of statements)",
    "true_false.points_per_statement": "planner.page_roles (points)",
    "true_false.checkbox_labels": "render.true_false_page",
    "true_false.lines_per_statement": "render.true_false_page + layout.gates",
    "true_false.line_spacing_mm": "render.true_false_page",
    "true_false.gap_after_statement_mm": "render.true_false_page",
    "proof_critique.steps_min": "planner.proof_task (step count)",
    "proof_critique.steps_max": "planner.proof_task (step count)",
    "proof_critique.step_numbering": "render.proof_page",
    "proof_critique.copy_of_steps": "render.proof_page + layout.gates",
    "proof_critique.copy_gap_mm": "render.proof_page",
    "proof_critique.points.evaluate": "planner.page_roles (points)",
    "proof_critique.points.correct": "planner.page_roles (points)",
    "cover.title": "render.cover",
    "cover.identity_fields": "render.cover",
    "cover.identity_row_height_mm": "render.cover",
    "cover.points_table_rows": "render.cover",
    "cover.forbidden_content": "layout.gates (cover text)",
    "footer.page_number": "render.preamble (fancyhdr)",
    "footer.unofficial_mark": "render.preamble (fancyhdr)",
    "overflow_policy.action": "build (layout failure handling)",
    "overflow_policy.permitted_resolutions": "build (layout failure handling)",
}

ALLOWED = {"page.paper": {"a4"}, "page.font": {"latin_modern"}, "heading.size": {"Large", "large", "LARGE"},
           "footer.page_number": {"center"}, "proof_critique.step_numbering": {"roman"},
           "overflow_policy.action": {"fail"}}
RESOLUTIONS = {"compact_section_spacing", "inline_short_displays"}


def _leaves(d: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(d, dict):
        out: dict[str, Any] = {}
        for k, v in d.items():
            out.update(_leaves(v, f"{prefix}{k}."))
        return out
    return {prefix[:-1]: d}


class Profile:
    def __init__(self, raw: dict[str, Any], sha256: str):
        self.raw = raw
        self.sha256 = sha256
        self.style_id = raw["style_id"]
        self.version = int(raw["style_version"])
        self.values = _leaves(raw["operational"])
        self.accessed: set[str] = set()

    def get(self, path: str) -> Any:
        if path not in self.values:
            raise KeyError(f"style profile has no operational field {path!r}")
        self.accessed.add(path)
        return self.values[path]

    def unconsumed(self) -> list[str]:
        return sorted(set(self.values) - self.accessed)


def load(style_id: str = "math1_hka_midterm", version: int = 2, root: Path | None = None) -> Profile:
    path = (root or STYLES) / f"{style_id}_v{version}.yaml"
    data = path.read_bytes()
    raw = yaml.safe_load(data.decode("utf-8"))
    if raw.get("kind") != "exam_style_profile" or raw.get("status") != "operational_profile":
        raise GenerationError(f"{path.name}: not an operational exam-style profile")
    if raw.get("style_id") != style_id or int(raw.get("style_version", -1)) != version:
        raise GenerationError(f"{path.name}: id/version mismatch")
    if (raw.get("derived_from") or {}).get("human_verification") is not False:
        raise GenerationError(f"{path.name}: human_verification must be false (AI-derived profile)")
    leaves = _leaves(raw.get("operational") or {})
    unknown, missing = sorted(set(leaves) - set(CONSUMERS)), sorted(set(CONSUMERS) - set(leaves))
    if unknown or missing:
        raise GenerationError(f"{path.name}: operational fields without consumer {unknown}; consumers without "
                              f"field {missing}")
    for k, allowed in ALLOWED.items():
        if leaves[k] not in allowed:
            raise GenerationError(f"{path.name}: {k} = {leaves[k]!r} not supported (allowed {sorted(allowed)})")
    bad = set(leaves["overflow_policy.permitted_resolutions"]) - RESOLUTIONS
    if bad:
        raise GenerationError(f"{path.name}: unknown overflow resolutions {sorted(bad)}")
    roles = [p["role"] for p in leaves["pages"]]
    if roles != ["cover", "compact_tasks", "true_false", "proof_critique"]:
        raise GenerationError(f"{path.name}: page roles {roles} not supported by generator v3")
    if sum(p["tasks"] for p in leaves["pages"]) != leaves["main_tasks"]:
        raise GenerationError(f"{path.name}: page task counts do not add up to main_tasks")
    return Profile(raw, hashlib.sha256(data).hexdigest())
