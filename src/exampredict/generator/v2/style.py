"""Versioned examination-style profiles (``config/generator/styles/<style_id>_v<N>.yaml``).

A profile is DESCRIPTIVE (derived from historical exams, not a rule of the real exam). It is loaded read-only,
validated for the seven required aspects and identified by the sha256 of its bytes, which every practice-exam
manifest records. Profiles never contain exam text (enforced by a repository test). Reusable for other
modules: a new module gets a new ``style_id``; a change gets a new version file, never an in-place edit."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import yaml

from exampredict.config import CONFIG_DIR

STYLE_DIR = CONFIG_DIR / "generator" / "styles"
REQUIRED = ("visual", "notation", "language", "structure", "composition", "difficulty", "connected_patterns")
_ID = re.compile(r"^[a-z0-9_]+$")


class StyleError(ValueError):
    pass


def style_path(style_id: str, version: int, root: Path | None = None) -> Path:
    if not _ID.match(style_id) or not isinstance(version, int) or version < 1:
        raise StyleError(f"invalid style reference {style_id!r} v{version!r}")
    return (root or STYLE_DIR) / f"{style_id}_v{version}.yaml"


def validate(profile: dict[str, Any]) -> list[str]:
    probs = [f"missing section {k}" for k in REQUIRED if not isinstance(profile.get(k), dict)]
    if profile.get("kind") != "exam_style_profile":
        probs.append("kind must be exam_style_profile")
    if profile.get("status") != "descriptive_profile":
        probs.append("status must be descriptive_profile")
    if (profile.get("derived_from") or {}).get("human_verification") is not False:
        probs.append("derived_from.human_verification must be false for an AI-assisted profile")
    vis = profile.get("visual") or {}
    if vis.get("paper") != "a4" or not 8 <= float(vis.get("font_size_pt", 0)) <= 12:
        probs.append("visual.paper / font_size_pt invalid")
    for pid, pat in (profile.get("connected_patterns") or {}).items():
        if not re.fullmatch(r"P\d+", str(pid)) or not pat.get("exams"):
            probs.append(f"connected pattern {pid} malformed")
    return probs


def load(style_id: str = "math1_hka_midterm", version: int = 1, root: Path | None = None) -> tuple[dict, str]:
    """Return (profile, sha256 of the file bytes); raises StyleError on a missing or invalid profile."""
    path = style_path(style_id, version, root)
    if not path.is_file():
        raise StyleError(f"style profile not found: {path.name}")
    raw = path.read_bytes()
    prof = yaml.safe_load(raw.decode("utf-8"))
    if not isinstance(prof, dict):
        raise StyleError("style profile is not a mapping")
    if prof.get("style_id") != style_id or prof.get("style_version") != version:
        raise StyleError("style_id/style_version inside the file do not match its name")
    probs = validate(prof)
    if probs:
        raise StyleError("; ".join(probs))
    return prof, hashlib.sha256(raw).hexdigest()
