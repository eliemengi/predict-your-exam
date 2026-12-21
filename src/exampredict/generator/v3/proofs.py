"""Proof-critique bank of generator v3 (grammars_v1.yaml: proof_critique.claims).

A claim has a correct six-step proof and several complete proof *scripts* with 1-2 plausible defects. Steps are
numbered i.-vi. Validity convention (stated in the solutions): a step is 'einzeln betrachtet korrekt' iff its
statement follows from the facts it cites (named hypotheses and earlier steps), taken as given - even if an
earlier step is wrong. Each step carries a predicate over a finite domain; ``checks.proof_problems`` searches the
domain for a counterexample to (cited facts => statement). This is a finite-domain consistency check of the
validity labels, NOT a formal proof check; the natural-language proof text is template level."""
from __future__ import annotations

import itertools
import math
from typing import Any, Callable, Iterator

Env = dict[str, Any]


def _div(x: int, n: int) -> bool:
    return n != 0 and x % n == 0


def _q(x: int, n: int) -> int | None:
    return x // n if _div(x, n) else None


# ------------------------------------------------------------------------------------------- domains
def dom_mod3() -> Iterator[Env]:
    for n in range(2, 7):
        for a, b, c in itertools.product(range(-4, 5), repeat=3):
            yield {"a": a, "b": b, "c": c, "n": n, "k": _q(a - b, n), "l": _q(b - c, n)}


def dom_div(u: int, v: int) -> Callable[[], Iterator[Env]]:
    def gen() -> Iterator[Env]:
        for a in [x for x in range(-5, 6) if x]:
            for b, c in itertools.product(range(-10, 11), repeat=2):
                yield {"a": a, "b": b, "c": c, "u": u, "v": v, "k": _q(b, a), "l": _q(c, a)}
    return gen


def dom_cancel() -> Iterator[Env]:
    for n in range(2, 8):
        for a, b, c in itertools.product(range(-4, 5), repeat=3):
            ci = pow(c, -1, n) if math.gcd(c, n) == 1 else None
            yield {"a": a, "b": b, "c": c, "n": n, "ci": ci}


def dom_unit() -> Iterator[Env]:
    for n in range(2, 11):
        for a, b in itertools.product(range(n), repeat=2):
            ai = pow(a, -1, n) if math.gcd(a, n) == 1 else None
            yield {"a": a, "b": b, "n": n, "ai": ai}


def dom_func() -> Iterator[Env]:
    S = range(3)
    funcs = list(itertools.product(S, repeat=3))
    for f in funcs:
        for g in funcs:
            for x, y in itertools.product(S, repeat=2):
                yield {"f": f, "g": g, "x": x, "y": y}


def _inj(h: tuple[int, ...]) -> bool:
    return len(set(h)) == len(h)


# ------------------------------------------------------------------------------------------- claims
# step: (id, text, cites, predicate)    cites: hypothesis names (H...) or earlier step ids
def _mod_transitive(p: dict[str, int]) -> dict[str, Any]:
    H = {"H1": lambda e: _div(e["a"] - e["b"], e["n"]), "H2": lambda e: _div(e["b"] - e["c"], e["n"])}
    S = {
        "i": (r"Wegen $a \equiv b \pmod{n}$ gilt $n \mid (a - b)$.", ["H1"], lambda e: _div(e["a"] - e["b"], e["n"])),
        "ii": (r"Also gibt es ein $k \in \mathbb{Z}$ mit $a - b = k \cdot n$.", ["i"], lambda e: e["k"] is not None),
        "ii_N": (r"Also gibt es ein $k \in \mathbb{N}$ mit $a - b = k \cdot n$.", ["i"],
                 lambda e: e["k"] is not None and e["k"] >= 0),
        "iii": (r"Ebenso gibt es wegen $b \equiv c \pmod{n}$ ein $l \in \mathbb{Z}$ mit $b - c = l \cdot n$.", ["H2"],
                lambda e: e["l"] is not None),
        "iii_k": (r"Ebenso gilt wegen $b \equiv c \pmod{n}$ auch $b - c = k \cdot n$.", ["H2", "ii"],
                  lambda e: e["k"] is not None and e["b"] - e["c"] == e["k"] * e["n"]),
        "iv": (r"Addition der Gleichungen liefert $a - c = (k + l) \cdot n$.", ["ii", "iii"],
               lambda e: e["k"] is not None and e["l"] is not None and e["a"] - e["c"] == (e["k"] + e["l"]) * e["n"]),
        "iv_minus": (r"Subtraktion der Gleichungen liefert $a - c = (k - l) \cdot n$.", ["ii", "iii"],
                     lambda e: e["k"] is not None and e["l"] is not None
                     and e["a"] - e["c"] == (e["k"] - e["l"]) * e["n"]),
        "iv_2k": (r"Addition der Gleichungen liefert $a - c = 2k \cdot n$.", ["ii", "iii_k"],
                  lambda e: e["k"] is not None and e["a"] - e["c"] == 2 * e["k"] * e["n"]),
        "v": (r"Da $k + l \in \mathbb{Z}$ ist, gilt $n \mid (a - c)$.", ["iv"], lambda e: _div(e["a"] - e["c"], e["n"])),
        "v_minus": (r"Da $k - l \in \mathbb{Z}$ ist, gilt $n \mid (a - c)$.", ["iv_minus"],
                    lambda e: _div(e["a"] - e["c"], e["n"])),
        "v_2k": (r"Da $2k \in \mathbb{Z}$ ist, gilt $n \mid (a - c)$.", ["iv_2k"], lambda e: _div(e["a"] - e["c"], e["n"])),
        "vi": (r"Also gilt $a \equiv c \pmod{n}$.", ["v"], lambda e: _div(e["a"] - e["c"], e["n"])),
    }
    reasons = {"ii_N": r"$a - b$ kann negativ sein (z.\,B. $a = 0$, $b = n$); dann ist $k \notin \mathbb{N}$.",
               "iii_k": r"$k$ ist schon durch $a - b = k \cdot n$ festgelegt; für $b - c$ wird ein neues $l$ benötigt.",
               "iv_minus": r"Die Addition der Gleichungen ergibt $a - c = (k + l) \cdot n$, nicht $(k - l) \cdot n$."}
    return {"claim": (r"Für alle $a, b, c \in \mathbb{Z}$ und $n \in \mathbb{N}$ mit $n \geq 2$ gilt: Aus "
                      r"$a \equiv b \pmod{n}$ und $b \equiv c \pmod{n}$ folgt $a \equiv c \pmod{n}$."),
            "hyp": H, "steps": S, "domain": dom_mod3, "reasons": reasons,
            "correct": ["i", "ii", "iii", "iv", "v", "vi"],
            "scripts": [["i", "ii_N", "iii", "iv_minus", "v_minus", "vi"],
                        ["i", "ii", "iii_k", "iv_2k", "v_2k", "vi"],
                        ["i", "ii_N", "iii_k", "iv_2k", "v_2k", "vi"]],
            "conclusion": lambda e: _div(e["a"] - e["c"], e["n"]), "hyp_all": ["H1", "H2"]}


def _div_linear(p: dict[str, int]) -> dict[str, Any]:
    u, v = p["u"], p["v"]
    H = {"H1": lambda e: _div(e["b"], e["a"]), "H2": lambda e: _div(e["c"], e["a"])}
    ok = lambda e, *ks: all(e[k] is not None for k in ks)  # noqa: E731
    S = {
        "i": (r"Wegen $a \mid b$ gibt es $k \in \mathbb{Z}$ mit $b = k \cdot a$.", ["H1"], lambda e: ok(e, "k")),
        "ii": (r"Wegen $a \mid c$ gibt es $l \in \mathbb{Z}$ mit $c = l \cdot a$.", ["H2"], lambda e: ok(e, "l")),
        "ii_k": (r"Wegen $a \mid c$ gilt ebenso $c = k \cdot a$.", ["H2", "i"],
                 lambda e: ok(e, "k") and e["c"] == e["k"] * e["a"]),
        "iii": (rf"Damit ist ${u} \cdot b = {u} \cdot k \cdot a$.", ["i"], lambda e: ok(e, "k") and u * e["b"] == u * e["k"] * e["a"]),
        "iv": (rf"und ${v} \cdot c = {v} \cdot l \cdot a$.", ["ii"], lambda e: ok(e, "l") and v * e["c"] == v * e["l"] * e["a"]),
        "iv_k": (rf"und ${v} \cdot c = {v} \cdot k \cdot a$.", ["ii_k"], lambda e: ok(e, "k") and v * e["c"] == v * e["k"] * e["a"]),
        "v": (rf"Ausklammern liefert ${u} b - {v} c = ({u} k - {v} l) \cdot a$.", ["iii", "iv"],
              lambda e: ok(e, "k", "l") and u * e["b"] - v * e["c"] == (u * e["k"] - v * e["l"]) * e["a"]),
        "v_sign": (rf"Ausklammern liefert ${u} b - {v} c = ({u} k + {v} l) \cdot a$.", ["iii", "iv"],
                   lambda e: ok(e, "k", "l") and u * e["b"] - v * e["c"] == (u * e["k"] + v * e["l"]) * e["a"]),
        "v_k": (rf"Ausklammern liefert ${u} b - {v} c = ({u - v} \cdot k) \cdot a$.", ["iii", "iv_k"],
                lambda e: ok(e, "k") and u * e["b"] - v * e["c"] == (u - v) * e["k"] * e["a"]),
        "vi": (rf"Da ${u} k - {v} l \in \mathbb{{Z}}$ ist, folgt $a \mid ({u} b - {v} c)$.", ["v"],
               lambda e: _div(u * e["b"] - v * e["c"], e["a"])),
        "vi_sign": (rf"Da ${u} k + {v} l \in \mathbb{{Z}}$ ist, folgt $a \mid ({u} b - {v} c)$.", ["v_sign"],
                    lambda e: _div(u * e["b"] - v * e["c"], e["a"])),
        "vi_N": (rf"Da ${u} k - {v} l \in \mathbb{{N}}$ ist, folgt $a \mid ({u} b - {v} c)$.", ["v"],
                 lambda e: ok(e, "k", "l") and u * e["k"] - v * e["l"] >= 0 and _div(u * e["b"] - v * e["c"], e["a"])),
        "vi_k": (rf"Da ${u - v} k \in \mathbb{{Z}}$ ist, folgt $a \mid ({u} b - {v} c)$.", ["v_k"],
                 lambda e: _div(u * e["b"] - v * e["c"], e["a"])),
    }
    reasons = {"ii_k": r"$k$ ist schon durch $b = k \cdot a$ festgelegt; für $c$ wird ein eigenes $l$ benötigt.",
               "v_sign": rf"Vorzeichenfehler: ${u} k a - {v} l a = ({u} k - {v} l) \cdot a$.",
               "vi_N": rf"${u} k - {v} l$ ist eine ganze Zahl, aber nicht notwendig in $\mathbb{{N}}$ (sie kann negativ sein)."}
    return {"claim": (rf"Für alle $a, b, c \in \mathbb{{Z}}$ mit $a \neq 0$ gilt: Aus $a \mid b$ und $a \mid c$ folgt "
                      rf"$a \mid ({u} \cdot b - {v} \cdot c)$."),
            "hyp": H, "steps": S, "domain": dom_div(u, v), "reasons": reasons,
            "correct": ["i", "ii", "iii", "iv", "v", "vi"],
            "scripts": [["i", "ii_k", "iii", "iv_k", "v_k", "vi_k"],
                        ["i", "ii", "iii", "iv", "v_sign", "vi_sign"],
                        ["i", "ii", "iii", "iv", "v", "vi_N"]],
            "conclusion": lambda e: _div(u * e["b"] - v * e["c"], e["a"]), "hyp_all": ["H1", "H2"]}


def _mod_cancel(p: dict[str, int]) -> dict[str, Any]:
    H = {"H1": lambda e: math.gcd(e["c"], e["n"]) == 1, "H2": lambda e: _div(e["a"] * e["c"] - e["b"] * e["c"], e["n"])}
    has = lambda e: e["ci"] is not None  # noqa: E731
    S = {
        "i": (r"Nach Voraussetzung gilt $n \mid (a \cdot c - b \cdot c)$.", ["H2"],
              lambda e: _div(e["a"] * e["c"] - e["b"] * e["c"], e["n"])),
        "ii": (r"Wegen $\mathrm{ggT}(c, n) = 1$ gibt es $c' \in \mathbb{Z}$ mit $c \cdot c' \equiv 1 \pmod{n}$.", ["H1"],
               lambda e: has(e) and _div(e["c"] * e["ci"] - 1, e["n"])),
        "ii_one": (r"Wegen $\mathrm{ggT}(c, n) = 1$ gilt $c \equiv 1 \pmod{n}$.", ["H1"], lambda e: _div(e["c"] - 1, e["n"])),
        "iii": (r"Multiplikation mit $c'$ liefert $n \mid (a \cdot c \cdot c' - b \cdot c \cdot c')$.", ["i", "ii"],
                lambda e: has(e) and _div((e["a"] - e["b"]) * e["c"] * e["ci"], e["n"])),
        "iii_one": (r"Damit gilt $a \cdot c \equiv a \pmod{n}$ und $b \cdot c \equiv b \pmod{n}$.", ["ii_one"],
                    lambda e: _div(e["a"] * e["c"] - e["a"], e["n"]) and _div(e["b"] * e["c"] - e["b"], e["n"])),
        "iv": (r"Mit ii. gilt $a \cdot c \cdot c' \equiv a \pmod{n}$ und $b \cdot c \cdot c' \equiv b \pmod{n}$.", ["ii"],
               lambda e: has(e) and _div(e["a"] * e["c"] * e["ci"] - e["a"], e["n"])
               and _div(e["b"] * e["c"] * e["ci"] - e["b"], e["n"])),
        "iv_eq": (r"Mit ii. gilt $a \cdot c \cdot c' = a$ und $b \cdot c \cdot c' = b$.", ["ii"],
                  lambda e: has(e) and e["a"] * e["c"] * e["ci"] == e["a"] and e["b"] * e["c"] * e["ci"] == e["b"]),
        "iv_one": (r"Aus i. und iii. folgt $n \mid (a - b)$.", ["i", "iii_one"], lambda e: _div(e["a"] - e["b"], e["n"])),
        "v": (r"Aus iii. und iv. folgt $n \mid (a - b)$.", ["iii", "iv"], lambda e: _div(e["a"] - e["b"], e["n"])),
        "v_eq": (r"Aus iii. und iv. folgt $n \mid (a - b)$.", ["iii", "iv_eq"], lambda e: _div(e["a"] - e["b"], e["n"])),
        "vi": (r"Also gilt $a \equiv b \pmod{n}$.", ["v"], lambda e: _div(e["a"] - e["b"], e["n"])),
        "vi_one": (r"Also gilt $a \equiv b \pmod{n}$.", ["iv_one"], lambda e: _div(e["a"] - e["b"], e["n"])),
        "vi_eq": (r"Also gilt $a \equiv b \pmod{n}$.", ["v_eq"], lambda e: _div(e["a"] - e["b"], e["n"])),
        "v_one": (r"Somit ist $a \equiv b \pmod{n}$ gezeigt, falls $c \equiv 1$.", ["iv_one"],
                  lambda e: _div(e["a"] - e["b"], e["n"])),
    }
    reasons = {"ii_one": r"Aus $\mathrm{ggT}(c, n) = 1$ folgt nur die Existenz eines Inversen, nicht $c \equiv 1$ "
                         r"(z.\,B. $c = 2$, $n = 3$).",
               "iv_eq": r"$c \cdot c' \equiv 1$ gilt nur modulo $n$; die Gleichheit $c \cdot c' = 1$ ist im Allgemeinen "
                        r"falsch (z.\,B. $c = c' = 2$, $n = 3$)."}
    return {"claim": (r"Für alle $a, b, c \in \mathbb{Z}$ und $n \in \mathbb{N}$, $n \geq 2$, mit "
                      r"$\mathrm{ggT}(c, n) = 1$ gilt: Aus $a \cdot c \equiv b \cdot c \pmod{n}$ folgt "
                      r"$a \equiv b \pmod{n}$."),
            "hyp": H, "steps": S, "domain": dom_cancel, "reasons": reasons,
            "correct": ["i", "ii", "iii", "iv", "v", "vi"],
            "scripts": [["i", "ii", "iii", "iv_eq", "v_eq", "vi_eq"],
                        ["i", "ii_one", "iii_one", "iv_one", "v_one", "vi_one"]],
            "conclusion": lambda e: _div(e["a"] - e["b"], e["n"]), "hyp_all": ["H1", "H2"]}


def _mod_unit(p: dict[str, int]) -> dict[str, Any]:
    H = {"H1": lambda e: e["ai"] is not None, "H2": lambda e: (e["a"] * e["b"]) % e["n"] == 0}
    has = lambda e: e["ai"] is not None  # noqa: E731
    n_ = lambda e: e["n"]  # noqa: E731
    S = {
        "i": (r"Sei $[b] \in \mathbb{Z}_n$ mit $[a] \odot [b] = [0]$.", ["H2"], lambda e: (e["a"] * e["b"]) % n_(e) == 0),
        "ii": (r"Da $[a]$ invertierbar ist, gibt es $[a'] \in \mathbb{Z}_n$ mit $[a'] \odot [a] = [1]$.", ["H1"],
               lambda e: has(e) and (e["ai"] * e["a"]) % n_(e) == 1 % n_(e)),
        "iii": (r"Multiplikation von i. mit $[a']$ liefert $[a'] \odot ([a] \odot [b]) = [a'] \odot [0] = [0]$.",
                ["i", "ii"], lambda e: has(e) and (e["ai"] * e["a"] * e["b"]) % n_(e) == 0),
        "iii_bad": (r"Multiplikation von i. mit $[a']$ liefert $[a'] \odot ([a] \odot [b]) = [a'] \odot [0] = [a']$.",
                    ["i", "ii"], lambda e: has(e) and (e["ai"] * e["a"] * e["b"] - e["ai"]) % n_(e) == 0),
        "iv": (r"Nach dem Assoziativgesetz ist $[a'] \odot ([a] \odot [b]) = ([a'] \odot [a]) \odot [b]$.", ["ii"],
               lambda e: has(e)),
        "v": (r"Mit ii. ist $([a'] \odot [a]) \odot [b] = [1] \odot [b] = [b]$.", ["ii"],
              lambda e: has(e) and (e["ai"] * e["a"] * e["b"] - e["b"]) % n_(e) == 0),
        "vi": (r"Aus iii., iv. und v. folgt $[b] = [0]$.", ["iii", "iv", "v"], lambda e: e["b"] % n_(e) == 0),
        "vi_bad": (r"Aus iii., iv. und v. folgt $[b] = [a']$.", ["iii_bad", "iv", "v"],
                   lambda e: has(e) and (e["b"] - e["ai"]) % n_(e) == 0),
        "vi_bad2": (r"Aus iii., iv. und v. folgt $[a] = [0]$.", ["iii", "iv", "v"], lambda e: e["a"] % n_(e) == 0),
        "vi_bad2b": (r"Aus iii., iv. und v. folgt $[a] = [0]$.", ["iii", "iv", "v"], lambda e: e["a"] % n_(e) == 0),
    }
    reasons = {"iii_bad": r"$[a'] \odot [0] = [0]$, nicht $[a']$ (Multiplikation mit der Null).",
               "vi_bad2": r"Aus iii.-v. folgt eine Aussage über $[b]$, nicht $[a] = [0]$.",
               "vi_bad2b": r"Aus iii.-v. folgt eine Aussage über $[b]$, nicht $[a] = [0]$."}
    return {"claim": (r"Sei $n \geq 2$ und $[a] \in \mathbb{Z}_n$ invertierbar. Dann ist $[a]$ kein Nullteiler, "
                      r"d.\,h. aus $[a] \odot [b] = [0]$ folgt $[b] = [0]$."),
            "hyp": H, "steps": S, "domain": dom_unit, "reasons": reasons,
            "correct": ["i", "ii", "iii", "iv", "v", "vi"],
            "scripts": [["i", "ii", "iii_bad", "iv", "v", "vi_bad"],
                        ["i", "ii", "iii", "iv", "v", "vi_bad2"],
                        ["i", "ii", "iii_bad", "iv", "v", "vi_bad2b"]],
            "conclusion": lambda e: e["b"] % e["n"] == 0, "hyp_all": ["H1", "H2"]}


def _func_comp(p: dict[str, int]) -> dict[str, Any]:
    H = {"Hf": lambda e: _inj(e["f"]), "Hg": lambda e: _inj(e["g"]),
         "Hxy": lambda e: e["g"][e["f"][e["x"]]] == e["g"][e["f"][e["y"]]]}
    gf = lambda e, x: e["g"][e["f"][x]]  # noqa: E731
    S = {
        "i": (r"Seien $x, y \in A$ mit $(g \circ f)(x) = (g \circ f)(y)$.", ["Hxy"],
              lambda e: gf(e, e["x"]) == gf(e, e["y"])),
        "ii": (r"Nach Definition der Komposition gilt $g(f(x)) = g(f(y))$.", ["i"],
               lambda e: e["g"][e["f"][e["x"]]] == e["g"][e["f"][e["y"]]]),
        "ii_order": (r"Nach Definition der Komposition gilt $f(g(x)) = f(g(y))$.", ["i"],
                     lambda e: e["f"][e["g"][e["x"]]] == e["f"][e["g"][e["y"]]]),
        "iii": (r"Da $g$ injektiv ist, folgt $f(x) = f(y)$.", ["ii", "Hg"], lambda e: e["f"][e["x"]] == e["f"][e["y"]]),
        "iii_f": (r"Da $f$ injektiv ist, folgt $f(x) = f(y)$.", ["ii", "Hf"], lambda e: e["f"][e["x"]] == e["f"][e["y"]]),
        "iii_order": (r"Da $f$ injektiv ist, folgt $g(x) = g(y)$.", ["ii_order", "Hf"],
                      lambda e: e["g"][e["x"]] == e["g"][e["y"]]),
        "iv": (r"Da $f$ injektiv ist, folgt $x = y$.", ["iii", "Hf"], lambda e: e["x"] == e["y"]),
        "iv_g": (r"Da $g$ injektiv ist, folgt $x = y$.", ["iii", "Hg"], lambda e: e["x"] == e["y"]),
        "iv_order": (r"Da $g$ injektiv ist, folgt $x = y$.", ["iii_order", "Hg"], lambda e: e["x"] == e["y"]),
        "v": (r"Aus $(g \circ f)(x) = (g \circ f)(y)$ folgt also stets $x = y$.", ["i", "iv"], lambda e: e["x"] == e["y"]),
        "v_g": (r"Aus $(g \circ f)(x) = (g \circ f)(y)$ folgt also stets $x = y$.", ["i", "iv_g"], lambda e: e["x"] == e["y"]),
        "v_order": (r"Aus $(g \circ f)(x) = (g \circ f)(y)$ folgt also stets $x = y$.", ["i", "iv_order"],
                    lambda e: e["x"] == e["y"]),
        "vi": (r"Damit ist $g \circ f$ injektiv.", ["v"], lambda e: True),
    }
    reasons = {"ii_order": r"$(g \circ f)(x) = g(f(x))$: zuerst $f$, dann $g$ (Verkettung von rechts nach links).",
               "iii_f": r"Aus $g(f(x)) = g(f(y))$ folgt $f(x) = f(y)$ wegen der Injektivität von $g$, nicht von $f$.",
               "iv_g": r"Aus $f(x) = f(y)$ folgt $x = y$ wegen der Injektivität von $f$, nicht von $g$."}
    return {"claim": (r"Seien $f\colon A \to B$ und $g\colon B \to C$ injektiv. Dann ist $g \circ f\colon A \to C$ "
                      r"injektiv."),
            "hyp": H, "steps": S, "domain": dom_func, "reasons": reasons,
            "correct": ["i", "ii", "iii", "iv", "v", "vi"],
            "scripts": [["i", "ii", "iii_f", "iv_g", "v_g", "vi"],
                        ["i", "ii_order", "iii_order", "iv_order", "v_order", "vi"],
                        ["i", "ii", "iii", "iv_g", "v_g", "vi"]],
            "conclusion": lambda e: e["x"] == e["y"], "hyp_all": ["Hf", "Hg", "Hxy"]}


CLAIMS: dict[str, Callable[[dict[str, int]], dict[str, Any]]] = {
    "mod_transitive": _mod_transitive, "div_linear_combination": _div_linear, "mod_cancel_unit": _mod_cancel,
    "mod_unit_not_zero_divisor": _mod_unit, "func_comp_injective": _func_comp,
}
# the 'v' step of a script is labelled by the base id of the step (text identical where the defect is upstream)
BASE = lambda sid: sid.split("_")[0]  # noqa: E731


def params_for(claim: str, rng: Any) -> dict[str, int]:
    if claim == "div_linear_combination":
        u, v = rng.sample([2, 3, 4, 5], 2)
        return {"u": u, "v": v}
    return {}


def build(claim: str, rng: Any) -> dict[str, Any]:
    p = params_for(claim, rng)
    spec = CLAIMS[claim](p)
    script = rng.choice(spec["scripts"])
    steps = []
    for i, sid in enumerate(script):
        text, cites, _ = spec["steps"][sid]
        steps.append({"id": sid, "text": text, "cites": cites, "valid": sid not in spec["reasons"],
                      "reason": spec["reasons"].get(sid)})
    return {"claim_id": claim, "params": p, "claim": spec["claim"], "script": script, "steps": steps,
            "correct": spec["correct"]}
