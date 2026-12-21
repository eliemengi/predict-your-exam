"""Originality against a private course corpus (exercise sheets, practice exams) and across generated exams.

Corpus entries are structured objects (course data), never text. Fingerprints are invariant under cosmetic
renaming: regular languages modulo every bijection of the alphabet onto every target alphabet of the same
size (canonical minimal DFA), non-regular linear languages by normal form (both orientations), formula pairs
modulo variable renaming, relations modulo element renaming. A generated instance is rejected if one of its
fingerprints, recomputed here from its semantic objects, is in the corpus or in an earlier exam.
"""
from __future__ import annotations

import itertools
from fractions import Fraction
from typing import Any, Iterable

from exampredict.capabilities import fa_verify as V
from exampredict.capabilities import langprops as LP
from exampredict.capabilities import nonregular as NR
from exampredict.capabilities import regex as RX
from exampredict.capabilities.fa import DFA, NFA, dfa_from_dict, nfa_from_dict
from exampredict.capabilities.fam_foundations import _from_dict as logic_from_dict
from exampredict.capabilities.fam_foundations import logic_fingerprint, relation_fingerprint

CORPUS_SCHEMA = ("pye_originality_corpus", 1)
KINDS = ("regex", "dfa", "nfa", "langprop", "linear", "logic_pair", "relation", "sets", "concat", "landau")


class OriginalityError(ValueError):
    pass


def _acceptor(entry: dict[str, Any], ren: dict[str, str], target: tuple[str, ...]) -> V.Acceptor:
    k = entry["kind"]
    if k == "regex":
        al = tuple(entry["alphabet"])
        r = RX.parse(entry["regex"], al)
        return V.regex_acceptor(_rename_rx(r, ren), target)
    if k == "dfa":
        d = dfa_from_dict({**entry, "alphabet": entry["alphabet"]})
        return V.dfa_acceptor(DFA.make(d.states, target, {(q, ren[a]): t for (q, a), t in d.transitions().items()},
                                       d.start, d.finals))
    if k == "nfa":
        n = nfa_from_dict(entry)
        delta: dict[tuple[str, str], set[str]] = {}
        for q, a, t in n.delta:
            delta.setdefault((q, ren[a]), set()).add(t)
        return V.nfa_acceptor(NFA.make(n.states, target, delta, n.starts, n.finals))
    if k == "langprop":
        d = LP.from_dict(entry["langprop"]).dfa()
        return V.dfa_acceptor(DFA.make(d.states, target, {(q, ren[a]): t for (q, a), t in d.transitions().items()},
                                       d.start, d.finals))
    raise OriginalityError(f"not a regular-language entry: {k}")


def _rename_rx(r: tuple, ren: dict[str, str]) -> tuple:
    if r[0] == "sym":
        return RX.sym(ren[r[1]])
    if r[0] in ("cat", "alt"):
        return (r[0], tuple(_rename_rx(x, ren) for x in r[1]))
    if r[0] in ("star", "plus"):
        return (r[0], _rename_rx(r[1], ren))
    return r


def entry_fingerprints(entry: dict[str, Any], alphabets: Iterable[tuple[str, ...]]) -> set:
    k = entry["kind"]
    out: set = set()
    if k in ("regex", "dfa", "nfa", "langprop"):
        src = tuple(entry["alphabet"] if k != "langprop" else entry["langprop"]["alphabet"])
        for target in alphabets:
            if len(target) != len(src):
                continue
            for perm in itertools.permutations(target):
                ren = dict(zip(src, perm))
                out.add(("lang", V.canonical_fingerprint(_acceptor(entry, ren, tuple(target)))))
        return out
    if k == "linear":
        for fam in entry.get("families") or [entry["family"]]:
            for a, b in ((entry["alpha"], entry["beta"]), (entry["beta"], entry["alpha"])):
                out.add(NR.LinearLanguage(fam, a, b, entry["gamma"], entry["op"]).canonical())
        return out
    if k == "logic_pair":
        out.add(logic_fingerprint(logic_from_dict(entry["f"]), logic_from_dict(entry["g"])))
        return out
    if k == "relation":
        out.add(relation_fingerprint(list(entry["A"]), {tuple(p) for p in entry["R"]}))
        return out
    if k == "sets":
        a, b = tuple(sorted(entry["A"])), tuple(sorted(entry["B"]))
        out |= {("sets", a, b), ("sets", b, a)}
        return out
    if k == "concat":
        key = lambda w: (len(w), w)                                                   # noqa: E731
        al = sorted({c for w in entry["L1"] + entry["L2"] for c in w})
        for target in alphabets:
            if len(target) < len(al):
                continue
            for perm in itertools.permutations(target, len(al)):
                ren = dict(zip(al, perm))
                l1 = tuple(sorted(("".join(ren[c] for c in w) for w in entry["L1"]), key=key))
                l2 = tuple(sorted(("".join(ren[c] for c in w) for w in entry["L2"]), key=key))
                out.add(("concat", l1, l2))
        return out
    if k == "landau":
        cls = tuple(sorted((int(b), Fraction(str(d)), int(l)) for b, d, l in entry["classes"]))
        out.add(("landau", cls))
        return out
    raise OriginalityError(f"unknown corpus kind {k}")


def validate_corpus(corpus: dict[str, Any]) -> list[str]:
    errs = []
    if (corpus.get("schema"), corpus.get("version")) != CORPUS_SCHEMA:
        return [f"expected {CORPUS_SCHEMA[0]} v{CORPUS_SCHEMA[1]}"]
    ids = set()
    for e in corpus.get("entries") or []:
        if e.get("kind") not in KINDS:
            errs.append(f"{e.get('id')}: unknown kind")
        if not e.get("refs"):
            errs.append(f"{e.get('id')}: needs refs")
        if e.get("id") in ids:
            errs.append(f"duplicate id {e.get('id')}")
        ids.add(e.get("id"))
    return errs


def corpus_fingerprints(corpus: dict[str, Any], alphabets: Iterable[tuple[str, ...]]) -> dict[Any, str]:
    errs = validate_corpus(corpus)
    if errs:
        raise OriginalityError("; ".join(errs))
    alphabets = [tuple(a) for a in alphabets]
    out: dict[Any, str] = {}
    for e in corpus["entries"]:
        for fp in entry_fingerprints(e, alphabets):
            out.setdefault(fp, e["id"])
    return out


# --------------------------------------------------------------------------- instance fingerprints (recomputed)
def instance_fingerprints(family: str, sem: dict[str, Any]) -> set:
    """Recompute an instance's fingerprints from its semantic objects (does not trust the builder's list)."""
    out: set = set()

    def lang_of_dfa(d: DFA) -> None:
        for perm in itertools.permutations(d.alphabet):
            ren = dict(zip(d.alphabet, perm))
            out.add(("lang", V.canonical_fingerprint(V.dfa_acceptor(
                DFA.make(d.states, d.alphabet, {(q, ren[a]): t for (q, a), t in d.transitions().items()},
                         d.start, d.finals)))))

    if family in ("nfa_chain", "grammar_to_dfa"):
        lang_of_dfa(dfa_from_dict(sem["dfa"]))
    elif family == "dfa_minimize":
        lang_of_dfa(dfa_from_dict(sem["dfa"]))
    elif family == "dfa_design":
        lang_of_dfa(dfa_from_dict(sem["min_dfa"]))
        lang_of_dfa(LP.from_dict(sem["regex_lang"]).dfa())
    elif family == "language_chain":
        lang_of_dfa(dfa_from_dict(sem["min_dfa"]))
    elif family == "regex_simplify":
        al = tuple(sem["alphabet"])
        for text in (sem["original"], sem["result"]):
            e = {"kind": "regex", "alphabet": list(al), "regex": text}
            out |= entry_fingerprints(e, [al])
    elif family in ("pumping_proof", "myhill_nerode_proof"):
        L = sem["language"]
        out |= entry_fingerprints({"kind": "linear", "family": L["family"], "alpha": L["alpha"], "beta": L["beta"],
                                   "gamma": L["gamma"], "op": L["op"]}, [])
    elif family == "logic_equivalence":
        for p in sem["pairs"]:
            out.add(logic_fingerprint(logic_from_dict(p["f"]), logic_from_dict(p["g"])))
    elif family == "relation_closure":
        out.add(relation_fingerprint(list(sem["A"]), {tuple(p) for p in sem["R"]}))
    elif family == "set_operations":
        out |= entry_fingerprints({"kind": "sets", "A": sem["A"], "B": sem["B"]}, [])
    elif family == "language_concat":
        out.add(("concat", tuple(sem["L1"]), tuple(sem["L2"])))
    elif family == "landau_order":
        keys = []
        for terms in sem["functions"]:
            dom = max(terms, key=lambda t: (int(t["b"]), Fraction(str(t["d"])), int(t["l"])))
            keys.append((int(dom["b"]), Fraction(str(dom["d"])), int(dom["l"])))
        out.add(("landau", tuple(sorted(keys))))
    else:
        raise OriginalityError(f"no fingerprint rule for family {family}")
    return out


def check_instance(family: str, sem: dict[str, Any], corpus_fps: dict[Any, str],
                   earlier: dict[Any, str]) -> dict[str, Any]:
    fps = instance_fingerprints(family, sem)
    hits_corpus = sorted({corpus_fps[f] for f in fps if f in corpus_fps})
    hits_earlier = sorted({earlier[f] for f in fps if f in earlier})
    return {"fingerprints": len(fps), "corpus_hits": hits_corpus, "earlier_hits": hits_earlier,
            "ok": not hits_corpus and not hits_earlier}
