"""Structured regular-language descriptions ("languages.properties").

Every property has three independent formalisations that a checker compares:
* ``predicate`` – a direct string test (bounded comparisons),
* ``dfa`` – a hand-built automaton (KMP-style infix/suffix automata, counters, chains, product constructions),
* ``regex`` – a regular expression (exact comparison through the Thompson construction in ``fa_verify``),
plus ``nfa`` – the "natural" nondeterministic automaton a course would draw (guessing the position), and a
German description template. No course data; the course chooses the alphabet and parameters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from exampredict.capabilities import regex as rx
from exampredict.capabilities.fa import DFA, NFA


def _sigma(alphabet: tuple[str, ...]) -> tuple:
    return rx.alt(*(rx.sym(a) for a in alphabet))


def _w(u: str) -> str:
    return u if u else r"\varepsilon"


@dataclass(frozen=True)
class LangProp:
    kind: str
    params: tuple
    alphabet: tuple[str, ...]
    parts: tuple["LangProp", ...] = field(default=())

    # ------------------------------------------------------------------ description
    def describe_de(self) -> str:
        k, p = self.kind, self.params
        if k == "contains":
            return rf"$w$ enthält das Infix ${_w(p[0])}$"
        if k == "starts":
            return rf"$w$ beginnt mit ${_w(p[0])}$"
        if k == "ends":
            return rf"$w$ endet mit ${_w(p[0])}$"
        if k == "count_mod":
            c, m, r = p
            if r == 0:
                return rf"die Anzahl der Symbole ${c}$ in $w$ ist durch ${m}$ teilbar"
            return rf"die Anzahl der Symbole ${c}$ in $w$ lässt bei Division durch ${m}$ den Rest ${r}$"
        if k == "len_mod":
            m, r = p
            if (m, r) == (2, 0):
                return r"die Länge von $w$ ist gerade"
            if (m, r) == (2, 1):
                return r"die Länge von $w$ ist ungerade"
            return rf"die Länge von $w$ lässt bei Division durch ${m}$ den Rest ${r}$"
        if k == "nth":
            n, a = p
            return rf"$w$ hat mindestens ${n}$ Symbole, und das ${n}$.\ Symbol von $w$ ist ein ${a}$"
        if k == "nth_from_end":
            n, a = p
            word = {2: "vorletzte", 3: "drittletzte", 4: "viertletzte"}[n]
            return rf"das {word} Symbol von $w$ ist ein ${a}$"
        if k == "or":
            return " oder ".join(x.describe_de() for x in self.parts) + " (oder beides)"
        if k == "and":
            return " und ".join(x.describe_de() for x in self.parts)
        raise ValueError(k)

    # ------------------------------------------------------------------ predicate (direct string test)
    def predicate(self) -> Callable[[str], bool]:
        k, p = self.kind, self.params
        if k == "contains":
            return lambda w: p[0] in w
        if k == "starts":
            return lambda w: w.startswith(p[0])
        if k == "ends":
            return lambda w: w.endswith(p[0])
        if k == "count_mod":
            return lambda w: w.count(p[0]) % p[1] == p[2]
        if k == "len_mod":
            return lambda w: len(w) % p[0] == p[1]
        if k == "nth":
            return lambda w: len(w) >= p[0] and w[p[0] - 1] == p[1]
        if k == "nth_from_end":
            return lambda w: len(w) >= p[0] and w[-p[0]] == p[1]
        fs = [x.predicate() for x in self.parts]
        if k == "or":
            return lambda w: any(f(w) for f in fs)
        if k == "and":
            return lambda w: all(f(w) for f in fs)
        raise ValueError(k)

    # ------------------------------------------------------------------ regular expression
    def regex(self) -> tuple:
        k, p, S = self.kind, self.params, _sigma(self.alphabet)
        any_ = rx.star(S)
        if k == "contains":
            return rx.cat(any_, rx.word(p[0]), any_)
        if k == "starts":
            return rx.cat(rx.word(p[0]), any_)
        if k == "ends":
            return rx.cat(any_, rx.word(p[0]))
        if k == "count_mod":
            c, m, r = p
            others = [a for a in self.alphabet if a != c]
            N = rx.star(rx.alt(*(rx.sym(a) for a in others))) if others else rx.EPS
            block = rx.cat(rx.sym(c), N) if others else rx.sym(c)
            parts = [N] if others else []
            parts += [block] * r
            parts.append(rx.star(rx.cat(*([block] * m))))
            return rx.cat(*parts)
        if k == "len_mod":
            m, r = p
            parts = [S] * r + [rx.star(rx.cat(*([S] * m)))]
            return rx.cat(*parts)
        if k == "nth":
            n, a = p
            return rx.cat(*([S] * (n - 1)), rx.sym(a), any_)
        if k == "nth_from_end":
            n, a = p
            return rx.cat(any_, rx.sym(a), *([S] * (n - 1)))
        if k == "or":
            return rx.alt(*(x.regex() for x in self.parts))
        raise ValueError(f"no regular expression construction for {k}")

    def has_regex(self) -> bool:
        return self.kind != "and" and all(x.has_regex() for x in self.parts)

    # ------------------------------------------------------------------ deterministic automaton (independent)
    def dfa(self) -> DFA:
        k, p, al = self.kind, self.params, self.alphabet
        if k in ("contains", "ends"):
            u = p[0]
            m = len(u)

            def nxt(i: int, a: str) -> int:
                if k == "contains" and i == m:
                    return m
                s = u[:i] + a
                for L in range(min(len(s), m), -1, -1):
                    if s.endswith(u[:L]):
                        return L
                return 0
            delta = {(f"s{i}", a): f"s{nxt(i, a)}" for i in range(m + 1) for a in al}
            return DFA.make([f"s{i}" for i in range(m + 1)], al, delta, "s0", [f"s{m}"])
        if k == "starts":
            u = p[0]
            m = len(u)
            delta = {}
            for i in range(m):
                for a in al:
                    delta[(f"s{i}", a)] = f"s{i + 1}" if a == u[i] else "dead"
            for a in al:
                delta[(f"s{m}", a)] = f"s{m}"
                delta[("dead", a)] = "dead"
            return DFA.make([*(f"s{i}" for i in range(m + 1)), "dead"], al, delta, "s0", [f"s{m}"])
        if k == "count_mod":
            c, mod, r = p
            delta = {(f"c{i}", a): f"c{(i + (a == c)) % mod}" for i in range(mod) for a in al}
            return DFA.make([f"c{i}" for i in range(mod)], al, delta, "c0", [f"c{r}"])
        if k == "len_mod":
            mod, r = p
            delta = {(f"l{i}", a): f"l{(i + 1) % mod}" for i in range(mod) for a in al}
            return DFA.make([f"l{i}" for i in range(mod)], al, delta, "l0", [f"l{r}"])
        if k == "nth":
            n, sym_ = p
            delta = {}
            for i in range(n - 1):
                for a in al:
                    delta[(f"n{i}", a)] = f"n{i + 1}"
            for a in al:
                delta[(f"n{n - 1}", a)] = "acc" if a == sym_ else "rej"
                delta[("acc", a)] = "acc"
                delta[("rej", a)] = "rej"
            return DFA.make([*(f"n{i}" for i in range(n)), "acc", "rej"], al, delta, "n0", ["acc"])
        if k == "nth_from_end":
            n, sym_ = p
            # state = last n symbols seen (padded with '_')
            from itertools import product as _prod
            sts = ["".join(t) for t in _prod(("_", *al), repeat=n)]
            delta = {(s, a): (s + a)[1:] for s in sts for a in al}
            return DFA.make(sts, al, delta, "_" * n, [s for s in sts if s[0] == sym_])
        if k in ("or", "and"):
            ds = [x.dfa() for x in self.parts]
            start = tuple(d.start for d in ds)
            seen, queue, delta = {start}, [start], {}
            while queue:
                s = queue.pop(0)
                for a in al:
                    t = tuple(d.step(q, a) for d, q in zip(ds, s))
                    delta[("|".join(map(str, s)), a)] = "|".join(map(str, t))
                    if t not in seen:
                        seen.add(t)
                        queue.append(t)
            acc = (lambda fs: any(fs)) if k == "or" else (lambda fs: all(fs))
            finals = ["|".join(map(str, s)) for s in seen
                      if acc([q is not None and q in d.finals for d, q in zip(ds, s)])]
            return DFA.make(["|".join(map(str, s)) for s in sorted(seen, key=str)], al, delta,
                            "|".join(map(str, start)), finals)
        raise ValueError(k)

    # ------------------------------------------------------------------ natural NFA (guess the position)
    def nfa(self, prefix: str) -> NFA:
        k, p, al = self.kind, self.params, self.alphabet
        if k in ("contains", "starts", "ends"):
            u = p[0]
            m = len(u)
            st = [f"{prefix}{i}" for i in range(m + 1)]
            delta: dict[tuple[str, str], set[str]] = {}
            for i, a in enumerate(u):
                delta.setdefault((st[i], a), set()).add(st[i + 1])
            if k in ("contains", "ends"):
                for a in al:
                    delta.setdefault((st[0], a), set()).add(st[0])
            if k in ("contains", "starts"):
                for a in al:
                    delta.setdefault((st[m], a), set()).add(st[m])
            return NFA.make(st, al, delta, [st[0]], [st[m]])
        if k == "nth_from_end":
            n, sym_ = p
            st = [f"{prefix}{i}" for i in range(n + 1)]
            delta = {}
            for a in al:
                delta.setdefault((st[0], a), set()).add(st[0])
            delta.setdefault((st[0], sym_), set()).add(st[1])
            for i in range(1, n):
                for a in al:
                    delta.setdefault((st[i], a), set()).add(st[i + 1])
            return NFA.make(st, al, delta, [st[0]], [st[n]])
        if k == "or":
            parts = [x.nfa(f"{prefix}{chr(ord('a') + i)}") for i, x in enumerate(self.parts)]
            states, delta, starts, finals = [], {}, [], []
            for n_ in parts:
                states += list(n_.states)
                for q, a, t in n_.delta:
                    delta.setdefault((q, a), set()).add(t)
                starts += list(n_.starts)
                finals += list(n_.finals)
            return NFA.make(states, al, delta, starts, finals)
        d = self.dfa()
        return NFA.make(d.states, al, {(q, a): {t} for (q, a), t in d.transitions().items()}, [d.start], d.finals)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "params": list(self.params), "alphabet": list(self.alphabet),
                "parts": [x.to_dict() for x in self.parts]}


def atom(kind: str, alphabet: tuple[str, ...], *params) -> LangProp:
    return LangProp(kind, tuple(params), tuple(alphabet))


def any_of(*parts: LangProp) -> LangProp:
    return LangProp("or", (), parts[0].alphabet, tuple(parts))


def all_of(*parts: LangProp) -> LangProp:
    return LangProp("and", (), parts[0].alphabet, tuple(parts))


def from_dict(d: dict) -> LangProp:
    return LangProp(d["kind"], tuple(d["params"]), tuple(d["alphabet"]), tuple(from_dict(x) for x in d["parts"]))
