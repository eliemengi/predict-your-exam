"""Common parts of the independent checkers: a check list, reading helpers and exhaustive minimality.

The checkers read the statement, the printed tables, formulas and drawings, solve the task with another algorithm and compare
the result with the printed solution. They import nothing from the constructing modules (guarded by a test)."""
from __future__ import annotations

import functools
import itertools
import re
from typing import Any, Callable, Iterable

from exampredict.capabilities.digital import reader as R
from exampredict.capabilities.tasks import Part, TaskInstance, check_rubric, validation_record


class Checks:
    """Collects results. A statement that cannot be read is a failed check, never a pass."""

    def __init__(self, ti: TaskInstance) -> None:
        self.ti, self.items = ti, []
        self.text = ti.intro + "\n" + ti.figure
        for p in ti.parts:
            self.ok(f"rubric {p.label}", not check_rubric(p))

    def ok(self, name: str, cond: Any, detail: str = "") -> None:
        self.items.append({"check": name, "ok": bool(cond), **({"detail": detail} if detail and not cond else {})})

    def eq(self, name: str, got: Any, want: Any) -> None:
        self.ok(name, got == want, f"{str(got)[:80]} != {str(want)[:80]}")

    def part(self, method: str) -> Part:
        hit = [p for p in self.ti.parts if p.method == method]
        if len(hit) != 1:
            raise R.ReadError(f"{len(hit)} parts with the method {method}")
        return hit[0]


def checker(fn: Callable[[Checks], None], level: str = "exact") -> Callable[[TaskInstance], dict[str, Any]]:
    @functools.wraps(fn)
    def run(ti: TaskInstance) -> dict[str, Any]:
        c = Checks(ti)
        try:
            fn(c)
            for p in ti.parts:
                equations(c, p)
        except (R.ReadError, ValueError, KeyError, IndexError, StopIteration, TypeError, AttributeError, ZeroDivisionError) as e:
            c.ok("readable", False, f"{type(e).__name__}: {e}")
        return validation_record(level, c.items)
    return run


_NUM = re.compile(r"\(?((?:[0-9A-V]|\\[,;]|\\ )+)(?:\{,\}((?:[0-9A-V])*)(?:\\overline\{([0-9A-V]+)\})?)?\)?_(?:\{(\d+)\}|(\d))|(\d+)(?:\{,\}(\d+))?")


def arithmetic(tex: str) -> Any:
    """Exact value of a printed numerical term (positional numbers with a base, products, powers, absolute values, sums,
    quotients), or ``None`` if the term contains anything else."""
    from fractions import Fraction

    s, env = tex, []

    def put(v: Fraction) -> str:
        env.append(v)
        return f"@{len(env) - 1}@"

    def num(m: re.Match[str]) -> str:
        if m[6]:
            return put(Fraction(int(m[6])) + (Fraction(int(m[7]), 10 ** len(m[7])) if m[7] else 0))
        b, whole, pre, per = int(m[4] or m[5]), re.sub(r"\\[,; ]|\s", "", m[1]), m[2] or "", m[3] or ""
        v = Fraction(int(whole, b)) + (Fraction(int(pre, b), b ** len(pre)) if pre else 0)
        return put(v + (Fraction(int(per, b), (b ** len(per) - 1) * b ** len(pre)) if per else 0))
    try:
        s = _NUM.sub(num, s)
    except ValueError:                                              # a digit that the base does not have
        return "invalid"
    s = re.sub(r"\^\{([^{}]*)\}", r"^(\1)", s).replace(r"\cdot", "*").replace(":", "/")
    s = re.sub(r"\|([^|]*)\|", r"abs(\1)", s)
    if re.sub(r"@\d+@|abs|[-+*/^()\s]", "", s) or not env:
        return None
    toks, i = re.findall(r"@\d+@|abs|[-+*/^()]", s), 0

    def peek() -> str:
        return toks[i] if i < len(toks) else ""

    def total() -> Fraction:
        nonlocal i
        v = product()
        while peek() in ("+", "-") and peek():
            op = toks[i]
            i += 1
            w = product()
            v = v + w if op == "+" else v - w
        return v

    def product() -> Fraction:
        nonlocal i
        v = power()
        while peek() in ("*", "/") and peek():
            op = toks[i]
            i += 1
            w = power()
            v = v * w if op == "*" else v / w
        return v

    def power() -> Fraction:
        nonlocal i
        t = peek()
        i += 1
        if t == "-":
            return -power()
        if t == "abs":
            v = abs(power())
        elif t == "(":
            v = total()
            i += 1
        else:
            v = env[int(t.strip("@"))]
        if peek() == "^":
            i += 1
            v = v ** int(power())
        return v
    try:
        v = total()
    except (ValueError, IndexError, ZeroDivisionError):
        return None
    return v if i == len(toks) else None


def equations(c: Checks, p: Part) -> None:
    """Every printed equation between numbers holds, and so does every equation between Boolean constants."""
    for m in math(p.solution):
        sides = [arithmetic(x) for x in re.split(r"(?<![<>])=", m.replace(r"\;", ""))]
        known = [x for x in sides if x is not None]
        if len(known) > 1 and "rightarrow" not in m and ":" not in m:       # a colon is a division with remainder, checked as a step
            c.ok("equation between numbers", len(set(known)) == 1, m)
        if h := re.fullmatch(r"(-?\d+) \\equiv (\d+) \\pmod\{(\d+)\}", m):
            c.ok("congruence", (int(h[1]) - int(h[2])) % int(h[3]) == 0 <= int(h[2]) < int(h[3]), m)
        if h := re.fullmatch(r"([01] \\(?:oplus|leftrightarrow) [01]) = ([01])", m):
            c.ok("constant term", R.truth(R.formula(h[1]), {}) == int(h[2]), m)


def find(rx: str, text: str, flags: int = 0) -> re.Match[str]:
    ms = list(re.finditer(rx, text, flags))
    if len(ms) != 1:
        raise R.ReadError(f"{len(ms)} matches for {rx[:50]!r}")
    return ms[0]


def plain(t: str) -> str:
    """Printed name without subscript marks."""
    return re.sub(r"[_{}$\s]", "", t)


def names(sig: str) -> list[str]:
    return [plain(x) for x in sig.split(",")]


def grid(n: int) -> list[tuple[int, ...]]:
    return list(itertools.product((0, 1), repeat=n))


def bits(t: str) -> str:
    return re.sub(r"\\[,;]|\s|\$", "", t)


def number(t: str) -> Any:
    from fractions import Fraction
    return Fraction(t.replace("{,}", ".").replace(" ", "").strip("$"))


def terms(e: tuple, outer: str) -> list[dict[str, int]]:
    """Normal form as list of literal maps; ``outer`` is ``or`` for a DNF. Raises if the term has another shape."""
    inner = {"or": "and", "and": "or"}[outer]
    out = []
    for t in (e[1:] if e[0] == outer else [e]):
        lits: dict[str, int] = {}
        for x in (t[1:] if t[0] == inner else [t]):
            pos, y = (1, x) if x[0] == "var" else (0, x[1]) if x[0] == "not" else (None, x)
            if pos is None or y[0] != "var" or y[1] in lits:
                raise R.ReadError("not a normal form")
            lits[y[1]] = pos
        out.append(lits)
    return out


def cost(ts: list[dict[str, int]]) -> tuple[int, int]:
    return len(ts), sum(map(len, ts))


@functools.lru_cache(maxsize=512)
def optimum(n: int, must: frozenset, may: frozenset) -> tuple[int, int, int]:
    """(terms, literals, number of optimal covers) over all 3^n cubes, by recursion on an uncovered point; no prime implicants."""
    cubes = []
    for c in itertools.product((0, 1, 2), repeat=n):
        pts = frozenset(r for r in grid(n) if all(a == 2 or a == b for a, b in zip(c, r)))
        if pts <= must | may and pts & must:
            cubes.append((pts & must, sum(a != 2 for a in c), c))

    @functools.lru_cache(maxsize=None)
    def best(rest: frozenset) -> tuple[tuple[int, int], frozenset]:
        if not rest:
            return (0, 0), frozenset([frozenset()])
        point = min(rest, key=lambda r: sum(r in p for p, _, _ in cubes))
        top: tuple[int, int] | None = None
        sols: set[frozenset] = set()
        for pts, lits, c in cubes:
            if point in pts:
                (a, b), sub = best(rest - pts)
                k = (a + 1, b + lits)
                if top is None or k < top:
                    top, sols = k, set()
                if k == top:
                    sols |= {s | {c} for s in sub}
        assert top is not None
        return top, frozenset(sols)
    (a, b), sols = best(must)
    return a, b, len(sols)


def normal_form(c: Checks, name: str, tex: str, ns: list[str], tab: dict[tuple[int, ...], int | None], val: int, minimal: bool = True) -> int:
    """A printed DNF (``val`` 1) or KNF (``val`` 0) realises the table and is minimal. Returns the number of optimal covers."""
    e = R.formula(tex)
    ts = terms(e, "or" if val else "and")
    c.ok(f"{name}: names", set().union(*ts) <= set(ns))
    c.ok(f"{name}: function", all(v is None or R.truth(e, dict(zip(ns, r))) == v for r, v in tab.items()))
    if not minimal:
        return 0
    must = frozenset(r for r, v in tab.items() if v == val)
    a, b, m = optimum(len(ns), must, frozenset(r for r, v in tab.items() if v is None))
    c.eq(f"{name}: minimal", cost(ts), (a, b))
    return m


def truth_rows(tex: str, ns: list[str]) -> dict[str, dict[tuple[int, ...], int | None]]:
    """Columns of the only printed truth table by heading."""
    ts = [t for t in R.tables(tex) if [plain(x) for x in t[0][:len(ns)]] == ns]
    if len(ts) != 1:
        raise R.ReadError(f"{len(ts)} truth tables")
    head, body = ts[0][0], ts[0][1:]
    if [tuple(int(x) for x in r[:len(ns)]) for r in body] != grid(len(ns)):
        raise R.ReadError("rows of the truth table")
    return {h: {g: None if r[len(ns) + i] == "-" else int(r[len(ns) + i]) for g, r in zip(grid(len(ns)), body)} for i, h in enumerate(head[len(ns):])}


def pictures(tex: str) -> list[str]:
    return re.findall(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", tex, flags=re.S)


def map_table(tex: str, ns: list[str]) -> dict[tuple[int, ...], int | None]:
    got, cells = R.kv_map(tex)
    if set(got) != set(ns):
        raise R.ReadError(f"map over {got}")
    pos = [got.index(v) for v in ns]
    return {tuple(k[i] for i in pos): None if v == "-" else int(v) for k, v in cells.items()}


def subst(e: tuple, op: tuple[int, ...]) -> Callable[[dict[str, int]], int]:
    """Evaluation of a term with a user operator ``("op", x, y)`` given by its table."""
    def ev(x: tuple, env: dict[str, int]) -> int:
        if x[0] == "op":
            return op[2 * ev(x[1], env) + ev(x[2], env)]
        if x[0] in ("var", "const"):
            return R.truth(x, env)
        return R.truth((x[0], *(("const", ev(y, env)) for y in x[1:])), env)
    return lambda env: ev(e, env)


def math(tex: str) -> list[str]:
    return re.findall(r"\$([^$]+)\$", tex)


def assignments(tex: str) -> dict[str, int]:
    return {plain(a): int(b) for a, b in re.findall(r"\$([a-zA-Z](?:_\{?\d+\}?)?) = ([01])\$", tex)}


def cubes_of(ts: Iterable[dict[str, int]]) -> set[frozenset]:
    return {frozenset(t.items()) for t in ts}
