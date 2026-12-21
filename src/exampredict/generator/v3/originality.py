"""Originality checks of generator v3 (config/generator/v3/originality_v1.yaml): hashes of normalised historical
parameters only. ``fingerprint`` must stay byte-identical to the canonical form documented in the registry."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from exampredict.config import PROJECT_ROOT

REGISTRY = PROJECT_ROOT / "config" / "generator" / "v3" / "originality_v1.yaml"


def fingerprint(kind: str, *values: Any) -> str:
    canon = kind + "|" + json.dumps(list(values), separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()


class Originality:
    def __init__(self, path: Path | None = None):
        raw = yaml.safe_load((path or REGISTRY).read_text(encoding="utf-8"))
        self.version = raw["registry_version"]
        self.hashes = {e["sha256"]: e for e in raw["fingerprints"]}
        self.excluded = {e["id"]: e for e in raw["excluded_families"]}
        self.hits: list[dict[str, Any]] = []

    def reused(self, kind: str, *values: Any) -> bool:
        h = fingerprint(kind, *values)
        if h in self.hashes:
            self.hits.append({"kind": kind, "item": self.hashes[h]["item"]})
            return True
        if kind == "operation" and values and values[0] == "a_plus_kb":
            self.hits.append({"kind": kind, "item": "excluded family op_a_plus_kb"})
            return True
        return False

    def problems(self, fingerprints: list[str]) -> list[str]:
        return [f"fingerprint of {self.hashes[h]['item']} reused" for h in fingerprints if h in self.hashes]
