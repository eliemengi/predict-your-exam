"""Apply an AI-assisted review pass and the adopted conventions to the annotation files (Phase 6.1).

Input:
- a review-pass file (``data/annotations/review/ai_review_pass2.yaml``): a verdict for EVERY item,
  written during development with assistance; it is data, never verification;
- the versioned conventions (``config/annotation/conventions_v1.yaml``);
- the alternatives file (option labels per convention item).

Output (with ``write``): one appended entry in each annotation file's ``revisions`` block (prev/new
labels, reason, evidence, convention, uncertainty, coarse-label effect), changed item lines for
revised items, and a regenerated alternatives file. Previous file versions are archived by sha256
first; every written file is re-validated and restored on error. Item status and reviewer are
never touched.

Consistency is enforced both ways: a convention that changes an item requires the pass to mark it
``revised``, and a ``revised`` verdict must come from a convention or carry explicit new labels.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from exampredict.annotation import AI_VERDICTS, UNCERTAINTY_LEVELS, load_annotation
from exampredict.annotation_store import archive_bytes
from exampredict.autoannotate.conventions import Conventions
from exampredict.config import Settings
from exampredict.review_workflow import (HUMAN_BLOCK_MARKER, Corpus, Option, coarse_labels, describe_delta,
                                         label_delta, load_alternatives, with_overrides)

REVISIONS_MARKER = ("# ---- revisions: written by `exampredict annotate revise`; append-only provenance, "
                    "never a human verification; do not edit by hand ----")


class RevisionError(ValueError):
    pass


@dataclass
class ItemChange:
    exam_key: str
    ref: str
    entry: dict[str, Any]                     # what goes into the revision block for this item
    new_labels: dict[str, Any] | None = None  # set when labels change


@dataclass
class RevisionPlan:
    pass_sha256: str
    header: dict[str, Any]
    items: dict[str, list[ItemChange]] = field(default_factory=dict)
    alternatives: dict[str, Any] | None = None

    @property
    def changed(self) -> list[ItemChange]:
        return [c for v in self.items.values() for c in v if c.new_labels is not None]


def _labels_of(it: Any) -> dict[str, Any]:
    d: dict[str, Any] = {"topics": dict(it.topics)}
    if it.vehicles:
        d["vehicles"] = list(it.vehicles)
    d["types"] = list(it.types)
    return d


def _option_labels(opt: Option, current_types: list[str]) -> dict[str, Any]:
    d: dict[str, Any] = {"topics": dict(opt.topics)}
    if opt.vehicles:
        d["vehicles"] = list(opt.vehicles)
    d["types"] = list(opt.types) if opt.types is not None else list(current_types)
    return d


def load_pass(path: Path) -> tuple[dict[str, Any], str]:
    blob = path.read_bytes()
    raw = yaml.safe_load(blob.decode("utf-8")) or {}
    if raw.get("kind") != "ai_review_pass" or raw.get("human_verification") is not False:
        raise RevisionError("review pass must declare kind: ai_review_pass and human_verification: false")
    if not raw.get("by") or not raw.get("date") or raw.get("reviewed_items") != "all":
        raise RevisionError("review pass needs 'by', 'date' and reviewed_items: all")
    return raw, hashlib.sha256(blob).hexdigest()


def plan_revision(settings: Settings, corpus: Corpus, conv: Conventions, pass_path: Path) -> RevisionPlan:
    raw, sha = load_pass(pass_path)
    if raw.get("conventions") != conv.label:
        raise RevisionError(f"review pass refers to {raw.get('conventions')!r}, loaded conventions are {conv.label}")
    alts_path = settings.annotations_dir / "review" / "alternatives.yaml"
    alts = load_alternatives(alts_path, corpus.tax)
    raw_alts = yaml.safe_load(alts_path.read_text(encoding="utf-8")) if alts_path.exists() else None
    if raw_alts is None:
        raise RevisionError("alternatives file missing: convention options are needed")
    entries = {str(k): v for k, v in (raw.get("items") or {}).items()}
    known = {f"{k}/{r}" for k, a in corpus.annotations.items() for r in a.items}
    unknown = sorted(set(entries) - known)
    if unknown:
        raise RevisionError(f"review pass names unknown items: {unknown}")
    plan = RevisionPlan(sha, {"date": str(raw["date"]), "method": "ai_assisted_review", "by": str(raw["by"]),
                              "human_verification": False, "conventions": conv.label,
                              "conventions_sha256": conv.sha256, "pass_sha256": sha,
                              "basis": " ".join(str(raw.get("method", "")).split())})
    errors: list[str] = []
    new_alt_items = dict(raw_alts.get("items") or {})
    for exam_key in sorted(corpus.annotations, key=lambda k: corpus.exams[k]["exam_date"]):
        ann = corpus.annotations[exam_key]
        if any(r.get("pass_sha256") == sha for r in ann.revisions):
            continue                                            # already applied (idempotent)
        changes = []
        for ref, it in ann.items.items():
            key = f"{exam_key}/{ref}"
            e = dict(entries.get(key) or {"verdict": "agree"})
            verdict = e.get("verdict")
            if verdict not in AI_VERDICTS:
                errors.append(f"{key}: invalid verdict {verdict!r}")
                continue
            if e.get("uncertainty") is not None and e["uncertainty"] not in UNCERTAINTY_LEVELS:
                errors.append(f"{key}: invalid uncertainty {e['uncertainty']!r}")
            entry: dict[str, Any] = {"verdict": verdict}
            for k in ("uncertainty", "note", "reason", "evidence"):
                if e.get(k):
                    entry[k] = str(e[k])
            target = conv.target(exam_key, ref)
            alt = alts.items.get((exam_key, ref))
            new_labels = None
            if target is not None:
                cname, option = target
                entry["convention"], entry["option"] = cname, option
                if alt is None:                                   # new convention member from the pass
                    if not e.get("options") or e.get("convention") != cname:
                        errors.append(f"{key}: governed by {cname} but has no alternatives; give options in the pass")
                        continue
                    cur_name = conv.conventions[cname].adopted
                    new_alt_items[key] = {"convention": cname, "current": cur_name, "options": e["options"],
                                          "uncertainty": str(e.get("note") or "")}
                    current_option = cur_name
                else:
                    current_option = alt.current
                if option != current_option:
                    if alt is None or option not in alt.options:
                        errors.append(f"{key}: option {option!r} of {cname} has no labels in the alternatives file")
                        continue
                    if verdict != "revised" or not e.get("reason"):
                        errors.append(f"{key}: {cname}={option} changes the labels; the pass must mark it revised "
                                      f"with a reason")
                        continue
                    new_labels = _option_labels(alt.options[option], list(it.types))
                    raw_item = dict(new_alt_items[key])
                    opts = {k: v for k, v in (raw_item.get("options") or {}).items() if k != option}
                    opts[current_option] = _labels_of(it)
                    raw_item.update(current=option, options=opts)
                    new_alt_items[key] = raw_item
            if verdict == "revised" and new_labels is None:
                if isinstance(e.get("new"), dict) and e.get("reason"):
                    new_labels = {k: e["new"][k] for k in ("topics", "vehicles", "types") if e["new"].get(k)}
                else:
                    errors.append(f"{key}: verdict revised without a convention change or explicit new labels")
                    continue
            if new_labels is not None:
                entry["prev"], entry["new"] = _labels_of(it), new_labels
                opt = Option(dict(new_labels["topics"]), tuple(new_labels.get("vehicles") or ()),
                             tuple(new_labels["types"]))
                before = coarse_labels(corpus.exams[exam_key], ann, corpus.tax, corpus.codes)
                after = coarse_labels(corpus.exams[exam_key], with_overrides(ann, {ref: opt}), corpus.tax,
                                      corpus.codes)
                entry["coarse_effect"] = describe_delta(label_delta(before, after))
            changes.append(ItemChange(exam_key, ref, entry, new_labels))
        plan.items[exam_key] = changes
    if errors:
        raise RevisionError("; ".join(errors))
    alt_out = dict(raw_alts)
    for cname, c in conv.conventions.items():
        if cname in (alt_out.get("conventions") or {}):
            cc = dict(alt_out["conventions"][cname])
            cc["current"] = c.adopted if not c.exceptions else f"{c.adopted} (exceptions per item)"
            cc["adopted_by"] = conv.label
            alt_out["conventions"] = {**alt_out["conventions"], cname: cc}
    alt_out.update(items=new_alt_items, date=str(raw["date"]), revised_by=f"{conv.label} + review pass {sha[:12]}")
    plan.alternatives = alt_out
    return plan


# --------------------------------------------------------------------------- writing
def _flow(v: Any) -> str:
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_flow(x)}" for k, x in v.items()) + "}"
    if isinstance(v, list):
        return "[" + ", ".join(_flow(x) for x in v) + "]"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(int(v)) if float(v).is_integer() else repr(float(v))
    return json.dumps(v, ensure_ascii=False)


def _replace_item_line(text: str, ref: str, labels: dict[str, Any]) -> str:
    pat = re.compile(rf'(?m)^(?P<indent>[ \t]+)(?P<key>"{re.escape(ref)}"|{re.escape(ref)}):[ \t]*'
                     rf'(?P<body>\{{.*\}})[ \t]*(?=\r?$)')
    found = list(pat.finditer(text))
    if len(found) != 1:
        raise RevisionError(f"item {ref}: expected exactly one single-line flow entry, found {len(found)}")
    m = found[0]
    old = yaml.safe_load(m["body"])
    new = {"topics": labels["topics"]}
    if labels.get("vehicles"):
        new["vehicles"] = labels["vehicles"]
    new["types"] = labels["types"]
    new.update({k: v for k, v in old.items() if k not in ("topics", "vehicles", "types")})
    line = f"{m['indent']}{m['key']}: {_flow(new)}"
    return text[:m.start()] + line + text[m.end():]


def _render_revisions(revs: list[dict[str, Any]]) -> str:
    out = [REVISIONS_MARKER, "revisions:"]
    for r in revs:
        first = True
        for k, v in r.items():
            if k == "items":
                continue
            out.append(f"  {'- ' if first else '  '}{k}: {json.dumps(v, ensure_ascii=False)}")
            first = False
        out.append("    items:")
        for ref, e in (r.get("items") or {}).items():
            out.append(f"      {json.dumps(str(ref))}: {json.dumps(e, ensure_ascii=False)}")
    return "\n".join(out) + "\n"


def _with_revision(text: str, revision: dict[str, Any]) -> str:
    raw = yaml.safe_load(text)
    revs = list(raw.get("revisions") or [])
    tail = ""
    h = text.find(HUMAN_BLOCK_MARKER)
    if h >= 0:
        text, tail = text[:h], text[h:]
    r = text.find(REVISIONS_MARKER)
    if r >= 0:
        text = text[:r]
    elif re.search(r"(?m)^revisions\s*:", text):
        raise RevisionError("annotation file contains a hand-written revisions key")
    block = _render_revisions(revs + [revision])
    if (yaml.safe_load(block) or {}).get("revisions")[:len(revs)] != revs:
        raise RevisionError("re-rendering would alter existing revisions (append-only)")
    nl = "\r\n" if "\r\n" in text else "\n"          # keep the file's line-ending convention
    return text.rstrip("\r\n") + nl + block.replace("\n", nl) + tail


def apply_revision(settings: Settings, corpus: Corpus, plan: RevisionPlan, write: bool = False,
                   now: dt.datetime | None = None) -> dict[str, Any]:
    summary = {"exams": {k: {"items": len(v), "changed": sum(c.new_labels is not None for c in v)}
                         for k, v in plan.items.items()},
               "changed": [f"{c.exam_key}/{c.ref}" for c in plan.changed], "written": False}
    if not write or not plan.items:
        return summary
    now = now or dt.datetime.now(dt.timezone.utc)
    archived = {}
    for exam_key, changes in plan.items.items():
        path = corpus.paths[exam_key]
        original = path.read_bytes()
        archived[exam_key] = archive_bytes(settings, original)
        n = len(corpus.annotations[exam_key].revisions)
        text = original.decode("utf-8")
        for c in changes:
            if c.new_labels is not None:
                text = _replace_item_line(text, c.ref, c.new_labels)
        revision = {"id": f"r{n + 1}", **plan.header, "applied_at": now.isoformat(timespec="seconds"),
                    "previous_file_sha256": archived[exam_key],
                    "items": {c.ref: c.entry for c in changes}}
        text = _with_revision(text, revision)
        path.write_bytes(text.encode("utf-8"))
        ann = load_annotation(path, corpus.tax)
        if ann.errors:
            path.write_bytes(original)
            raise RevisionError(f"{exam_key}: revised file does not validate, restored: {ann.errors[:3]}")
    alts_path = settings.annotations_dir / "review" / "alternatives.yaml"
    archive_bytes(settings, alts_path.read_bytes())
    header = ("# AI-proposed ALTERNATIVE classifications (regenerated by `exampredict annotate revise`).\n"
              "# Review aids and sensitivity scenarios, NOT decisions and NOT a human verification.\n"
              "# `current` follows the adopted conventions; the previous file version is archived by sha256.\n")
    alts_path.write_text(header + yaml.safe_dump(plan.alternatives, sort_keys=False, allow_unicode=True, width=120),
                         encoding="utf-8", newline="\n")
    load_alternatives(alts_path, corpus.tax)            # must still validate
    summary.update(written=True, archived=archived)
    return summary
