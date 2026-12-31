"""Topic labels of the final examinations.

Three signals per exam item, never merged silently:
1. AI-assisted **proposals** (private, ``data/final_exam/labels/proposals_v*.yaml``), status ``proposed``;
2. the deterministic rule **engine** with the final-exam rule set (no similarity signal, so it is independent of the
   proposals of other exams);
3. a supervised **text classifier** (TF-IDF + logistic regression), trained only on items of strictly earlier exams.

No signal is a verification. Disagreements go to a review list for the owner, ordered by points."""
from __future__ import annotations

import datetime as dt
import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from exampredict.annotation import Taxonomy
from exampredict.autoannotate.engine import EngineItem, classify_rules, classify_types, load_rules, normalise, split_hint
from exampredict.baselines.table import ExamLabels, LabelTable
from exampredict.config import CONFIG_DIR
from exampredict.finalexam.corpus import ROOT

UNITS_PATH = CONFIG_DIR / "final_exam" / "planning_units_v1.yaml"
RULES_PATH = CONFIG_DIR / "annotation" / "math1_hka_final_rules_v1.yaml"
TAXONOMY_PATH = CONFIG_DIR / "taxonomy" / "math1_hka_v1.yaml"


class LabelError(ValueError):
    pass


@dataclass(frozen=True)
class Units:
    units_id: str
    version: int
    names: dict[str, str]
    of_code: dict[str, str]               # taxonomy code (coarse or fine) -> planning unit
    sha256: str

    def unit(self, code: str) -> str:
        """Fine code first, then its coarse parent."""
        for c in (code, code.split(".")[0]):
            if c in self.of_code:
                return self.of_code[c]
        raise LabelError(f"taxonomy code {code!r} belongs to no planning unit")

    def shares(self, topics: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for c, w in topics.items():
            out[self.unit(c)] = out.get(self.unit(c), 0.0) + float(w)
        return out


def load_units(path: Path | None = None, tax: Taxonomy | None = None) -> Units:
    blob = (path or UNITS_PATH).read_bytes()
    raw = yaml.safe_load(blob.decode("utf-8"))
    of: dict[str, str] = {}
    for u, d in raw["units"].items():
        for c in d["codes"]:
            if c in of:
                raise LabelError(f"{c} is assigned to {of[c]} and {u}")
            of[c] = u
    out = Units(raw["units_id"], raw["version"], {u: d["title_de"] for u, d in raw["units"].items()}, of,
                hashlib.sha256(blob).hexdigest())
    if tax is not None:
        for code in tax.topics:
            if code != "LA":
                out.unit(code)
    return out


def load_proposals(path: Path | None = None) -> dict[str, Any]:
    if path is None:
        files = sorted((ROOT / "labels").glob("proposals_v*.yaml"),
                       key=lambda p: int(re.search(r"_v(\d+)", p.stem).group(1)))
        if not files:
            raise LabelError("no label proposals found")
        path = files[-1]
    blob = path.read_bytes()
    raw = yaml.safe_load(blob.decode("utf-8"))
    if raw.get("status") not in ("proposed", "verified"):
        raise LabelError("label file has no status")
    if raw["status"] == "verified" and not raw.get("reviewer"):
        raise LabelError("a verified label file needs a human reviewer")
    return {**raw, "file": path.name, "sha256": hashlib.sha256(blob).hexdigest()}


def build_table(corpus: dict[str, Any], proposals: dict[str, Any], units: Units,
                eras: list[str]) -> tuple[LabelTable, dict[str, str]]:
    """Point shares per planning unit for the readable finals of the given eras. Bonus items carry no regular
    points. A final without complete labels or without printed points is left out (missing, not zero)."""
    exams, era_of = [], {}
    names = sorted(units.names)
    for e in corpus["events"]:
        if e["kind"] != "final" or e["era"] not in eras:
            continue
        labels = proposals["events"].get(e["event"])
        regular = [i for i in e["items"] if not i["bonus"]]
        if not labels or not regular or any(i["points"] is None for i in regular):
            continue
        unknown = {i["ref"] for i in e["items"]} ^ set(labels)
        if unknown:
            raise LabelError(f"{e['event']}: labels and items differ: {sorted(unknown)}")
        total = sum(i["points"] for i in regular)
        share = dict.fromkeys(names, 0.0)
        for i in regular:
            parts = units.shares(labels[i["ref"]])
            if abs(sum(parts.values()) - 1) > 1e-9:
                raise LabelError(f"{e['event']} {i['ref']}: weights do not sum to 1")
            for u, w in parts.items():
                share[u] += w * i["points"] / total
        exams.append(ExamLabels(e["event"], dt.date.fromisoformat(e["exam_date"]), e["semester"], "main",
                                {u: 1.0 if share[u] > 0 else 0.0 for u in names}, share))
        era_of[e["event"]] = e["era"]
    exams.sort(key=lambda x: x.exam_date)
    return LabelTable("planning_unit", names, exams), era_of


# --------------------------------------------------------------------------- independent signals
def engine_items(corpus: dict[str, Any], events: list[str]) -> list[EngineItem]:
    out = []
    for e in corpus["events"]:
        if e["event"] not in events:
            continue
        for i in e["items"]:
            main, hint = split_hint(i["text"])
            out.append(EngineItem(e["event"], e["kind"], i["ref"], i["points"], None, normalise(main),
                                  normalise(f"{i['title']} {i['stem']} {hint}")))
    return out


def rule_labels(items: list[EngineItem], units: Units, tax: Taxonomy,
                rules_path: Path | None = None) -> dict[tuple[str, str], str | None]:
    raw, _ = load_rules(rules_path or RULES_PATH, tax)
    out: dict[tuple[str, str], str | None] = {}
    for it in items:
        topics, _, _, _ = classify_rules(it, raw, tax)
        s = units.shares({c: w for c, w in topics.items() if c != "LA"}) if topics else {}
        out[(it.exam_key, it.ref)] = max(s, key=lambda u: s[u]) if s else None
    return out


def rule_types(items: list[EngineItem], tax: Taxonomy) -> dict[str, set[str]]:
    """Task types per exam after the rule engine (unverified)."""
    raw, _ = load_rules(RULES_PATH, tax)
    out: dict[str, set[str]] = {}
    for it in items:
        out.setdefault(it.exam_key, set()).update(classify_types(it, raw))
    return out


def classifier_labels(items: list[EngineItem], main_unit: dict[tuple[str, str], str], dates: dict[str, str],
                      min_train_exams: int = 4, seed: int = 0, extra: list[tuple[str, str, str]] | None = None
                      ) -> dict[tuple[str, str], tuple[str, float]]:
    """Forward-chained topic classifier: the items of an exam are predicted by a model that was fitted (including its
    vocabulary) on the items of strictly earlier exams. ``extra``: weakly labelled training texts (ISO date, text,
    unit), e.g. exercise tasks; only those dated before the exam are used."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    def doc(i: EngineItem) -> str:
        return f"{i.text} {i.stem[:300]}"

    out: dict[tuple[str, str], tuple[str, float]] = {}
    keys = sorted({i.exam_key for i in items}, key=lambda k: dates[k])
    for k in keys:
        train = [i for i in items if dates[i.exam_key] < dates[k] and (i.exam_key, i.ref) in main_unit]
        if len({i.exam_key for i in train}) < min_train_exams:
            continue
        model = Pipeline([("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                                    min_df=2)),
                          ("clf", LogisticRegression(C=10.0, class_weight="balanced", max_iter=2000,
                                                     random_state=seed))])
        weak = [(t, u) for d, t, u in extra or [] if d < dates[k]]
        model.fit([doc(i) for i in train] + [t for t, _ in weak],
                  [main_unit[(i.exam_key, i.ref)] for i in train] + [u for _, u in weak])
        test = [i for i in items if i.exam_key == k]
        for i, p in zip(test, model.predict_proba([doc(i) for i in test])):
            j = int(p.argmax())
            out[(k, i.ref)] = (str(model.classes_[j]), float(p[j]))
    return out


def macro_f1(keys: list[tuple[str, str]], ref: dict[tuple[str, str], str], sig: dict[tuple[str, str], str | None]) -> float:
    out = []
    for u in sorted({ref[k] for k in keys}):
        tp = sum(ref[k] == u == sig[k] for k in keys)
        n = sum(ref[k] == u for k in keys) + sum(sig[k] == u for k in keys)
        out.append(2 * tp / n)
    return sum(out) / len(out) if out else math.nan


def sheet_training_texts(corpus: dict[str, Any], mapping: str = "config/final_exam/sheet_headings_v1.yaml"
                         ) -> list[tuple[str, str, str]]:
    """Exercise tasks as weakly labelled texts; the label comes from the heading of the task."""
    from exampredict.finalexam.evidence import sheet_tasks

    unit = {(t.sheet, t.dated.isoformat(), t.title): t.unit for t in sheet_tasks(corpus, mapping)}
    out = []
    for d in corpus["documents"]:
        for t in (d.get("tasks") or []) if d["status"] == "used" and d.get("dated") else []:
            u = unit.get((d["name"], d["dated"], t["title"]))
            if u is not None and t["text"].strip():
                out.append((d["dated"], normalise(f"{t['title']} {t['text']}"), u))
    return out


def classifier_comparison(corpus: dict[str, Any], proposals: dict[str, Any], units: Units, current: tuple[str, ...]
                          ) -> dict[str, Any]:
    """Does the exercise material help to classify exam tasks? Same items for both variants: exams for which dated
    sheets existed. Agreement with unverified proposals, not an accuracy."""
    items = engine_items(corpus, list(proposals["events"]))
    dates = {e["event"]: e["exam_date"] for e in corpus["events"]}
    era = {e["event"]: e["era"] for e in corpus["events"]}
    main = {(k, r): max(s, key=lambda u: s[u]) for k, t in proposals["events"].items() for r, v in t.items()
            for s in [units.shares(v)]}
    extra = sheet_training_texts(corpus)
    first = min((d for d, _, _ in extra), default="9999")
    keys = [k for k in main if era[k[0]] in current and dates[k[0]] > first]
    out: dict[str, Any] = {"items": len(keys), "exams": len({k[0] for k in keys}), "sheet_texts": len(extra)}
    for name, ex in (("exams_only", None), ("exams_and_sheets", extra)):
        sig = {k: v[0] for k, v in classifier_labels(items, main, dates, extra=ex).items()}
        out[name] = {"agreement": round(sum(sig[k] == main[k] for k in keys) / len(keys), 3) if keys else math.nan,
                     "macro_f1": round(macro_f1(keys, main, sig), 3)}
    return out


def signal_report(corpus: dict[str, Any], proposals: dict[str, Any], units: Units, tax: Taxonomy) -> dict[str, Any]:
    events = [e for e in proposals["events"]]
    items = engine_items(corpus, events)
    dates = {e["event"]: e["exam_date"] for e in corpus["events"]}
    era = {e["event"]: e["era"] for e in corpus["events"]}
    main: dict[tuple[str, str], str] = {}
    for k in events:
        for ref, t in proposals["events"][k].items():
            s = units.shares(t)
            main[(k, ref)] = max(s, key=lambda u: s[u])
    rules, clf = rule_labels(items, units, tax), classifier_labels(items, main, dates)

    def agree(sel: list[tuple[str, str]], sig: dict[tuple[str, str], str | None]) -> dict[str, Any]:
        sel = [x for x in sel if x in sig]
        n = len(sel)
        return {"items": n, "agreement": round(sum(sig[x] == main[x] for x in sel) / n, 3) if n else math.nan,
                "unclassified": sum(sig[x] is None for x in sel)}

    clf_unit: dict[tuple[str, str], str | None] = {k: v[0] for k, v in clf.items()}
    groups = {"all": list(main), "current": [x for x in main if era[x[0]] in ("current_a", "current_b")],
              "linear_algebra": [x for x in main if main[x].startswith("LA.")],
              "current_linear_algebra": [x for x in main if era[x[0]] in ("current_a", "current_b")
                                         and main[x].startswith("LA.")]}
    review = []
    for it in items:
        key = (it.exam_key, it.ref)
        others = [s for s in (rules.get(key), clf_unit.get(key)) if s is not None]
        against = sum(s != main[key] for s in others)
        if against or not others:
            review.append({"event": it.exam_key, "ref": it.ref, "points": it.points, "proposal": main[key],
                           "rules": rules.get(key), "classifier": clf_unit.get(key), "against": against})
    review.sort(key=lambda r: (era[r["event"]] not in ("current_a", "current_b"), -r["against"], -(r["points"] or 0),
                               r["event"], r["ref"]))
    return {"note": "agreement with unverified AI-assisted proposals; not an accuracy",
            "rules": {g: agree(s, rules) for g, s in groups.items()},
            "classifier": {g: agree(s, clf_unit) for g, s in groups.items()}, "review": review,
            "n_items": len(items)}


def review_markdown(rep: dict[str, Any], units: Units, limit: int = 30) -> str:
    out = ["# Prüfliste: Themenzuordnung der Abschlussklausuren", "",
           "Alle Zuordnungen sind maschinelle Vorschläge (Status *proposed*). Hier stehen zuerst die Teilaufgaben der",
           "aktuellen Prüfungsphase, bei denen Regelwerk oder Textklassifikator dem Vorschlag widersprechen.", "",
           "| Klausur | Teil | Punkte | Vorschlag | Regelwerk | Klassifikator |", "|---|---|---|---|---|---|"]
    for r in rep["review"][:limit]:
        n = [units.names.get(x, "–") if x else "–" for x in (r["proposal"], r["rules"], r["classifier"])]
        out.append(f"| {r['event'][3:]} | {r['ref']} | {r['points'] or 'Bonus'} | {n[0]} | {n[1]} | {n[2]} |")
    out += ["", f"{len(rep['review'])} von {rep['n_items']} Teilaufgaben haben mindestens ein abweichendes Signal."]
    return "\n".join(out) + "\n"
