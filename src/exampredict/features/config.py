"""Load the feature-engineering and target configuration (version-controlled YAML)."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from exampredict.config import CONFIG_DIR

DEFAULT_FEATURE_CONFIG = CONFIG_DIR / "features" / "math1_hka_features_v1.yaml"
DEFAULT_TARGET_CONFIG = CONFIG_DIR / "targets" / "hka_math1_ws2627_midterm.yaml"


@dataclass(frozen=True)
class FeatureConfig:
    raw: dict[str, Any]
    path: Path

    @property
    def version(self) -> int:
        return int(self.raw["feature_config_version"])

    @property
    def schema_version(self) -> int:
        return int(self.raw["feature_schema_version"])

    @property
    def task_type_groups(self) -> dict[str, list[str]]:
        return self.raw["task_type_groups"]

    @property
    def historical(self) -> dict[str, Any]:
        return self.raw["historical"]

    @property
    def core(self) -> list[str]:
        return list(self.raw["feature_sets"]["core"])

    @property
    def experimental(self) -> list[str]:
        return list(self.raw["feature_sets"]["experimental"])

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.raw, sort_keys=True, default=str).encode()).hexdigest()

    def group_of(self) -> dict[str, str]:
        return {t: g for g, ts in self.task_type_groups.items() for t in ts}


def load_feature_config(path: Path | None = None) -> FeatureConfig:
    path = path or DEFAULT_FEATURE_CONFIG
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    core, exp = raw["feature_sets"]["core"], raw["feature_sets"]["experimental"]
    if set(core) & set(exp):
        raise ValueError(f"features in both core and experimental: {set(core) & set(exp)}")
    return FeatureConfig(raw, path)


# Target identifiers end up in file names (predictions/expert/<id>.yaml, frozen records) and in
# registry rows, so they are restricted to a strict, path-safe alphabet (no separators, no dots,
# no glob metacharacters, no drive letters).
_TARGET_ID = re.compile(r"[a-z0-9][a-z0-9_]{2,95}")


class InvalidTargetId(ValueError):
    pass


def validate_target_id(value: Any) -> str:
    """Return ``value`` if it is a safe target identifier, else raise ``InvalidTargetId``."""
    if not isinstance(value, str) or not _TARGET_ID.fullmatch(value):
        raise InvalidTargetId(f"invalid target_id {value!r}: expected [a-z0-9_], 3-96 characters, "
                              f"starting with a letter or digit")
    return value


def load_target(path: Path | None = None) -> dict[str, Any]:
    path = path or DEFAULT_TARGET_CONFIG
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"target config {path.name} is not a mapping")
    validate_target_id(raw.get("target_id"))
    return raw


# Earlier versions of target configs (tracked, byte-identical copies named <stem>@<sha8>.yaml) so that
# snapshots built before a target change still reproduce (Phase 6.2 set the exam date).
TARGET_HISTORY_DIR = CONFIG_DIR / "targets" / "history"
# Every snapshot written before Phase 6.2 was built from this target config (unchanged since Phase 3,
# commit 8e8bb7c); such snapshots do not record a target hash.
LEGACY_TARGET_SHA256 = "05555b36b9897e52d47b9350f4b828700fc383c0f101d2005426804fb79c07e9"


def target_sha256(blob: bytes) -> str:
    """Hash of a target config with line endings normalised (checkouts may convert LF/CRLF)."""
    import hashlib

    return hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest()


def load_target_versioned(path: Path | None = None, sha256: str | None = None) -> tuple[dict[str, Any], str]:
    """The current target config, or the archived version with ``sha256``. Returns (config, sha256)."""
    path = path or DEFAULT_TARGET_CONFIG
    blob = path.read_bytes()
    current = target_sha256(blob)
    if sha256 is None or sha256 == current:
        return load_target(path), current
    for p in sorted(TARGET_HISTORY_DIR.glob(f"{path.stem}@*.yaml")):
        if target_sha256(p.read_bytes()) == sha256:
            return load_target(p), sha256
    raise ValueError(f"target config version {sha256[:12]} is neither current nor in {TARGET_HISTORY_DIR}")
