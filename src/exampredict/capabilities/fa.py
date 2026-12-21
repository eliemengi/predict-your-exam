"""Finite automata as validated, structured data (shared low-level representation).

Course conventions are parameters, not constants: a DFA may be partial (no transition = reject), an NFA has
a *set* of start states, alphabets are explicit tuples. Nothing here parses LaTeX; renderers and checkers
consume these objects. Generator-side algorithms live in ``fa_build``, independent checkers in ``fa_verify``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Iterable, Iterator


class AutomatonError(ValueError):
    pass


def _check_alphabet(alphabet: tuple[str, ...]) -> None:
    if not alphabet:
        raise AutomatonError("alphabet must not be empty")
    if len(set(alphabet)) != len(alphabet) or any(len(a) != 1 for a in alphabet):
        raise AutomatonError("alphabet symbols must be distinct single characters")


@dataclass(frozen=True)
class DFA:
    states: tuple[str, ...]
    alphabet: tuple[str, ...]
    delta: tuple[tuple[str, str, str], ...]          # (state, symbol, target); partial allowed
    start: str
    finals: frozenset[str]
    _map: dict[tuple[str, str], str] = field(default_factory=dict, compare=False, repr=False, hash=False)

    def __post_init__(self) -> None:
        _check_alphabet(self.alphabet)
        if len(set(self.states)) != len(self.states) or not self.states:
            raise AutomatonError("states must be distinct and non-empty")
        st = set(self.states)
        if self.start not in st or not set(self.finals) <= st:
            raise AutomatonError("start/final states must be states")
        m: dict[tuple[str, str], str] = {}
        for q, a, t in self.delta:
            if q not in st or t not in st or a not in self.alphabet:
                raise AutomatonError(f"invalid transition {(q, a, t)}")
            if (q, a) in m and m[(q, a)] != t:
                raise AutomatonError(f"DFA has two transitions for {(q, a)}")
            m[(q, a)] = t
        object.__setattr__(self, "_map", m)

    @staticmethod
    def make(states: Iterable[str], alphabet: Iterable[str], delta: dict[tuple[str, str], str], start: str,
             finals: Iterable[str]) -> "DFA":
        states = tuple(states)
        order = {s: i for i, s in enumerate(states)}
        alph = tuple(alphabet)
        items = sorted(((q, a, t) for (q, a), t in delta.items()), key=lambda x: (order[x[0]], alph.index(x[1])))
        return DFA(states, alph, tuple(items), start, frozenset(finals))

    def step(self, q: str | None, a: str) -> str | None:
        return None if q is None else self._map.get((q, a))

    def run(self, w: str) -> str | None:
        q: str | None = self.start
        for a in w:
            q = self.step(q, a)
        return q

    def accepts(self, w: str) -> bool:
        q = self.run(w)
        return q is not None and q in self.finals

    def is_total(self) -> bool:
        return all((q, a) in self._map for q in self.states for a in self.alphabet)

    def transitions(self) -> dict[tuple[str, str], str]:
        return dict(self._map)

    def to_dict(self) -> dict:
        return {"type": "dfa", "states": list(self.states), "alphabet": list(self.alphabet),
                "delta": [list(t) for t in self.delta], "start": self.start, "finals": sorted(self.finals)}


@dataclass(frozen=True)
class NFA:
    states: tuple[str, ...]
    alphabet: tuple[str, ...]
    delta: tuple[tuple[str, str, str], ...]          # (state, symbol, target): one entry per edge
    starts: frozenset[str]
    finals: frozenset[str]
    _map: dict[tuple[str, str], frozenset[str]] = field(default_factory=dict, compare=False, repr=False, hash=False)

    def __post_init__(self) -> None:
        _check_alphabet(self.alphabet)
        if len(set(self.states)) != len(self.states) or not self.states:
            raise AutomatonError("states must be distinct and non-empty")
        st = set(self.states)
        if not self.starts or not set(self.starts) <= st or not set(self.finals) <= st:
            raise AutomatonError("start set must be a non-empty subset of the states; finals a subset")
        m: dict[tuple[str, str], set[str]] = {}
        for q, a, t in self.delta:
            if q not in st or t not in st or a not in self.alphabet:
                raise AutomatonError(f"invalid transition {(q, a, t)}")
            m.setdefault((q, a), set()).add(t)
        if len(self.delta) != len(set(self.delta)):
            raise AutomatonError("duplicate NFA edge")
        object.__setattr__(self, "_map", {k: frozenset(v) for k, v in m.items()})

    @staticmethod
    def make(states: Iterable[str], alphabet: Iterable[str], delta: dict[tuple[str, str], Iterable[str]],
             starts: Iterable[str], finals: Iterable[str]) -> "NFA":
        states = tuple(states)
        order = {s: i for i, s in enumerate(states)}
        alph = tuple(alphabet)
        items = sorted(((q, a, t) for (q, a), ts in delta.items() for t in set(ts)),
                       key=lambda x: (order[x[0]], alph.index(x[1]), order[x[2]]))
        return NFA(states, alph, tuple(items), frozenset(starts), frozenset(finals))

    def succ(self, q: str, a: str) -> frozenset[str]:
        return self._map.get((q, a), frozenset())

    def accepts(self, w: str) -> bool:
        cur = set(self.starts)
        for a in w:
            cur = {t for q in cur for t in self.succ(q, a)}
            if not cur:
                return False
        return bool(cur & self.finals)

    def is_deterministic(self) -> bool:
        return len(self.starts) == 1 and all(len(v) <= 1 for v in self._map.values())

    def nondeterminism_witnesses(self) -> list[str]:
        out = []
        if len(self.starts) > 1:
            out.append("start_set")
        out += [f"{q}:{a}" for (q, a), v in sorted(self._map.items()) if len(v) > 1]
        return out

    def to_dict(self) -> dict:
        return {"type": "nfa", "states": list(self.states), "alphabet": list(self.alphabet),
                "delta": [list(t) for t in self.delta], "starts": sorted(self.starts), "finals": sorted(self.finals)}


def words(alphabet: tuple[str, ...], max_len: int, min_len: int = 0) -> Iterator[str]:
    """All words over the alphabet in length-lexicographic (shortlex) order."""
    for n in range(min_len, max_len + 1):
        for t in product(alphabet, repeat=n):
            yield "".join(t)


def dfa_from_dict(d: dict) -> DFA:
    return DFA.make(d["states"], d["alphabet"], {(q, a): t for q, a, t in d["delta"]}, d["start"], d["finals"])


def nfa_from_dict(d: dict) -> NFA:
    delta: dict[tuple[str, str], set[str]] = {}
    for q, a, t in d["delta"]:
        delta.setdefault((q, a), set()).add(t)
    return NFA.make(d["states"], d["alphabet"], delta, d["starts"], d["finals"])
