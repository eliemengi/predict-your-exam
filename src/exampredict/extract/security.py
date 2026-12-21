"""Static PDF security scan. Inspects the object structure only — nothing is executed or fetched."""
from __future__ import annotations

import re
from typing import Any

import pymupdf

_KEYS = {
    "javascript": re.compile(r"/(JavaScript|JS)\b"),
    "launch": re.compile(r"/Launch\b"),
    "embedded_file": re.compile(r"/EmbeddedFiles?\b"),
    "submit_form": re.compile(r"/SubmitForm\b"),
    "rich_media": re.compile(r"/RichMedia\b"),
    "xfa": re.compile(r"/XFA\b"),
    "additional_actions": re.compile(r"/AA\b"),
}


def scan(doc: pymupdf.Document) -> dict[str, Any]:
    findings: dict[str, int] = {k: 0 for k in _KEYS}
    open_action: str | None = None
    for xref in range(1, doc.xref_length()):
        try:
            obj = doc.xref_object(xref, compressed=False)
        except Exception:  # damaged object: report, do not fail
            findings["unreadable_objects"] = findings.get("unreadable_objects", 0) + 1
            continue
        for k, rx in _KEYS.items():
            if rx.search(obj):
                findings[k] += 1
        if "/OpenAction" in obj and open_action is None:
            m = re.search(r"/OpenAction\s+(\d+)\s+0\s+R", obj)
            target = doc.xref_object(int(m.group(1))) if m else obj
            open_action = "goto" if "/GoTo" in target or "/Fit" in target else "other"
    uris: set[str] = set()
    for page in doc:
        for link in page.get_links():
            if link.get("uri"):
                uris.add(link["uri"])
    risky = any(findings[k] for k in ("javascript", "launch", "embedded_file", "submit_form", "rich_media", "xfa")) \
        or open_action == "other"
    return {
        "findings": {k: v for k, v in findings.items() if v},
        "open_action": open_action,
        "external_uris": sorted(uris),  # recorded only; never fetched
        "encrypted": bool(doc.is_encrypted),
        "risky": risky,
    }
