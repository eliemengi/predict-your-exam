"""Synthetic course store for tests of ``exampredict.coursemodel``. Invented numbers and labels; no course material."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import yaml

UNITS = {"UA": {"name": "Alpha", "topics": ["T.A"]}, "UB": {"name": "Beta", "topics": ["T.B", "T.C"]},
         "UC": {"name": "Gamma", "topics": ["T.D"], "methods": ["M.SPECIAL"]}, "UD": {"name": "Delta", "topics": ["T.E"]}}
METHODS = {"T.A": ["M.1", "M.2"], "T.B": ["M.3"], "T.C": ["M.3", "M.4"], "T.D": ["M.5"], "T.E": ["M.6"]}


def freeze(d: Path) -> str:
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir()) if p.name != "manifest.json"}
    cid = "crp-" + hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:12]
    (d / "manifest.json").write_text(json.dumps({"corpus_id": cid, "files": files}), encoding="utf-8")
    return cid


def make_store(root: Path, n_old: int = 7, n_new: int = 6, seed: int = 1, units: dict | None = None, methods: dict | None = None) -> Path:
    units, methods = units or UNITS, methods or METHODS
    rnd, d = random.Random(seed), root / "corpus" / "v1"
    d.mkdir(parents=True)
    papers, rows, sem = {}, [], []
    for i in range(n_old + n_new):
        y, s = 2010 + i // 2, "SS" if i % 2 == 0 else "WS"
        sem.append((f"SS{y}", f"{y}-06-30") if s == "SS" else (f"WS{y}/{(y + 1) % 100:02d}", f"{y + 1}-01-20"))
    for i, (name, date) in enumerate(sem):
        k, tasks = f"X{i:02d}", {}
        for t in range(1, 5):
            topic = rnd.choice(sorted(methods)) if t > 1 else "T.A"
            for sub in "ab":
                pts = rnd.randint(2, 8)
                tasks[str(t)] = tasks.get(str(t), 0) + pts
                rows.append(f"{k}\t{t}\t{sub}\t{pts}\t{topic}\t\t{rnd.choice(methods[topic])}\tin")
        papers[k] = {"order": i + 1, "semester": name, "sort_date": date, "era": "old" if i < n_old else "new", "kind": "official_practice_paper",
                     "former_exam": "claimed_by_archive" if i < n_old + n_new - 2 else "unresolved", "sha256": f"{i:064x}", "copies": [],
                     "task_points": tasks, "total_points": sum(tasks.values())}
    ev = [{"source": "exercises", "dated": "2014-01-01", "ref": f"s{i}", "unit": u, "weight": 1} for i, u in enumerate(["UA", "UA", "UB", "UC"])]
    (d / "papers.json").write_text(json.dumps({"papers": papers}), encoding="utf-8")
    (d / "segmentation.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (d / "duplicates.json").write_text(json.dumps({"pairs": [{"a": ["X02", "1"], "b": ["X09", "1"], "kind": "identical"},
                                                             {"a": ["X03", "2"], "b": ["X10", "2"], "kind": "near"}]}), encoding="utf-8")
    (d / "units.yaml").write_text(yaml.safe_dump({"units": units}), encoding="utf-8")
    (d / "teaching_evidence.json").write_text(json.dumps({"items": ev}), encoding="utf-8")
    freeze(d)
    return root


# A complete course around such a store ------------------------------------------------------------------------------
_SETS = ("truth_table_equivalence", "quantifier_truth", "quantifier_negation", "set_operations", "cartesian_product", "power_set",
         "function_properties", "relation_properties", "equivalence_closure", "equivalence_proof", "equivalence_classes")
_CF = ("cyk_table", "leftmost_derivation", "pda_construct", "pda_configurations", "cnf_convert", "cfg_design", "dpda_construct",
       "cfg_ambiguity", "closure_reasoning_cf", "pumping_lemma_cf")
_WORDS = ("language_concatenation", "kleene_plus", "language_words", "landau_simplify", "landau_order")
_CONCEPT_TOPIC = {"UA": ("sets", "relations", "equivalence_relations", "functions", "propositional_logic", "quantifiers"),
                  "UD": ("formal_languages", "asymptotics", "grammars"),
                  "UC": ("context_free_closure", "context_free_grammars", "cyk", "derivation_trees", "deterministic_pushdown", "normal_form",
                         "pumping_context_free", "pushdown_automata")}


def _digital(X) -> tuple[dict[str, str], dict[str, str]]:
    """Units of the methods and concepts of the digital registry: numbers UA, logic UB, memory UD, processors UC (not taught)."""
    group = {"UA": "number signed complement ieee float", "UD": "flipflop sequential state automaton counter shift", "UC": "cpu"}
    of = {n: next((u for u, w in group.items() if n.split("_")[0] in w.split()), "UB") for n in X.ALL}
    unit = {m: of[n] for n, f in X.ALL.items() for m in f.methods}
    first = {"UB": 0, "UA": 1, "UD": 2, "UC": 3}
    topic: dict[str, str] = {}
    for n in sorted(X.ALL, key=lambda n: first[of[n]]):
        for c in X.CONCEPTS[n]:
            topic.setdefault(c, of[n])
    topic.update({"number_systems": "UA", "complement_arithmetic": "UA"})
    return unit, topic


def make_course(project: Path, authorised: bool = False, library: str | None = None) -> Path:
    """``project`` becomes a project root with one private course ``synth``; the context-free unit has not been taught."""
    from exampredict.capabilities import libraries

    X = libraries.load(library)

    store = project / "data" / "courses" / "synth"
    make_store(store, units={"UA": {"name": "Alpha", "topics": ["T.A"]}, "UB": {"name": "Beta", "topics": ["T.B", "T.C"]},
                             "UC": {"name": "Gamma", "topics": ["T.D"]}, "UD": {"name": "Delta", "topics": ["T.E"]}})
    methods = {m for f in X.ALL.values() for m in f.methods}
    unit_of = {m: "UA" if m in _SETS else "UC" if m in _CF else "UD" if m in _WORDS else "UB" for m in sorted(methods)}
    topic = {c: next((u for u, cs in _CONCEPT_TOPIC.items() if c in cs), "UB") for c in sorted(X.all_concepts())}
    if library == "digital":
        unit_of, topic = _digital(X)
    cat = {"catalogue_id": "synth", "version": 1, "module": "SYNTH", "semester": "WS2030/31",
           "topics": [{"id": u, "name": f"Topic {u}"} for u in ("UA", "UB", "UC", "UD")],
           "units": [{"id": str(i), "title": f"Unit {i}", "topics": [u], "published": u != "UC", "taught": "notes" if u != "UC" else None}
                     for i, u in enumerate(("UA", "UD", "UB", "UC"), 1)],
           "concepts": [{"id": c, "name": c, "topic": u, "unit": str(("UA", "UD", "UB", "UC").index(u) + 1)} for c, u in topic.items()]}
    (store / "scope").mkdir()
    gen = {"version": 1, "course_title": "Synthetischer Kurs", "unit_of_method": unit_of, "exams": {},
           "structure": {"points": 60, "tasks": [3, 6], "parts": [8, 20], "largest_share": 0.6}, "alphabets": [["0", "1"], ["a", "b"]]}
    if library:
        gen |= {"families": library}
        gen["structure"]["max_combinations"] = 4000
    target = {"target_id": "synth_final", "exam_date": "2099-02-01",
              "scope": {"catalogue": str(store / "scope" / "synth_v1.yaml"), "confirmed": False}}
    if authorised:
        target["prediction_authorisation"] = {"by": "owner", "date": "2099-01-01"}
    course = {"course_id": "synth", "name": "Synth", "module": "SYNTH", "store": "data/courses/synth",
              "adapter": "exampredict.coursemodel.adapter:CourseModelAdapter",
              "targets": [{"path": "data/courses/synth/target.yaml", "state": "active"}]}
    for rel, x in (("scope/synth_v1.yaml", cat), ("generation.yaml", gen), ("target.yaml", target), ("course.yaml", course)):
        (store / rel).write_text(yaml.safe_dump(x, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return store
