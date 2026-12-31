"""Independent checks of memory cells, sequential circuits, automata, counters and shift registers.

Signals are decided slot by slot from the last active moment (no forward simulation); circuits are simulated from the netlist of
the drawing; graphs are read back from the picture."""
from __future__ import annotations

import itertools
import re
from typing import Any

from exampredict.capabilities.digital import reader as R
from exampredict.capabilities.digital.verify import Checks, checker, find, grid, normal_form, pictures, plain
from exampredict.capabilities.render_fa import edges_from_tikz, label_problems

UNIT, HEIGHT = 0.42, 0.42                          # grid of the printed timing diagrams


def _symbols(tex: str) -> dict[str, dict[str, Any]]:
    """Output lane -> pins with their signals, edge mark and clock negation, all from the drawing."""
    p = R.picture(tex)
    out = {}
    lanes = [(y, plain(t)) for k, _, y, t in p.texts if k == "sig"]
    for x0, y0, x1, y1 in p.boxes:
        name = [n for y, n in lanes if y0 < y < y1]
        pins = {t: y for k, x, y, t in p.texts if k == "pin" and x0 < x < x1 and y0 < y < y1}
        src = {t: next(plain(s) for k, x, y2, s in p.texts if k == "inp" and x < x0 and abs(y2 - y) < 0.02) for t, y in pins.items()}
        if len(name) != 1 or src.pop("C1") != "clk":
            raise R.ReadError("symbol without a lane or clock")
        out[name[0]] = {"pins": src, "edge": any(abs(x - x0) < 0.02 and y0 < y < y1 for x, y in p.edges), "neg": any(x < x0 and y0 < y < y1 for x, y in p.rings)}
    return out


def _value(kind: str, a: list[int], b: list[int], when: list[bool], edge: bool, i: int) -> int:
    """Output in slot ``i`` from the last deciding moment; before it the output is 0."""
    flips = 0
    for j in range(i, -1, -1):
        if not when[j] or edge and j == 0:
            continue
        s = j - 1 if edge else j
        u, v = a[s], b[s]
        if kind == "D":
            return u ^ flips
        if kind == "T" or (kind == "JK" and u and v):
            flips ^= u
        elif u or v:                                               # set or reset
            return u ^ flips
    return flips


def flipflop_timing(c: Checks) -> None:
    fig, p, q = pictures(c.ti.figure)[0], c.part("flipflop_identify"), c.part("flipflop_timing")
    sol = pictures(q.solution)[0]
    given, full = R.waves(fig, UNIT, HEIGHT), R.waves(sol, UNIT, HEIGHT)
    sym = _symbols(fig)
    c.eq("symbols repeated", _symbols(sol), sym)
    c.ok("given signals repeated", all(full[k] == v for k, v in given.items()) and set(full) == set(given) | set(sym))
    c.ok("the student's lanes are empty", not set(sym) & set(given))
    clk = given["clk"]
    n = len(clk)
    edges = [i for i in range(1, n) if clk[i] != clk[i - 1]]
    c.ok("inputs are stable at the clock edges", all(v[i] == v[i - 1] for k, v in given.items() if k != "clk" for i in edges))
    rows = {plain(r[0]): r[1:] for r in R.tables(p.solution)[0][1:]}
    word = {(True, False): "taktflankengesteuert (positive Flanke)", (True, True): "taktflankengesteuert (negative Flanke)",
            (False, False): "taktzustandsgesteuert (transparent bei $clk = 1$)", (False, True): "taktzustandsgesteuert (transparent bei $clk = 0$)"}
    for name, s in sym.items():
        kind = {("1D",): "D", ("1T",): "T", ("1J", "1K"): "JK", ("1S", "1R"): "RS"}[tuple(s["pins"])]
        c.eq(f"type of {name}", rows[name], [kind, word[s["edge"], s["neg"]]])
        on = [x ^ int(s["neg"]) for x in clk]
        when = [bool(on[i]) and (not s["edge"] or i > 0 and not on[i - 1]) for i in range(n)]
        xs = [full[v] for v in s["pins"].values()]
        if kind == "RS":
            c.ok("no forbidden input", all(not (a and b) for a, b in zip(*xs)))
        c.ok("no free-running loop", s["edge"] or kind in ("D", "RS"))
        c.eq(f"signal {name}", full[name], [_value(kind, xs[0], xs[-1], when, s["edge"], i) for i in range(n)])


def _rows(tex: str, n: int) -> tuple[list[str], dict[tuple[int, ...], list[int | None]]]:
    """Heading and rows of the table whose first ``n`` columns count in binary."""
    for t in R.tables(tex):
        body = t[1:]
        if len(body) == 2 ** n and [tuple(r[:n]) for r in body] == [tuple(map(str, g)) for g in grid(n)]:
            return t[0], {g: [None if x == "-" else int(x) for x in r[n:]] for g, r in zip(grid(n), body)}
    raise R.ReadError("no complete table")


def _step(net: dict[str, Any], env: dict[str, int], state: dict[int, int]) -> tuple[dict[int, int], dict[str, int]]:
    """Next state of all cells and the outputs."""
    val = R.settle(net, env, state)
    nxt = {}
    for i, cell in enumerate(net["cells"]):
        pin = next(p for p in cell["pins"] if p != "C1")
        if not cell["edge"] or cell["pins"]["C1"] != ("clk", False):
            raise R.ReadError("cell without a rising clock edge")
        s, r = cell["pins"][pin]
        v = val[s] ^ int(r)
        nxt[i] = {"1D": v, "1T": state[i] ^ v}[pin]
    return nxt, {k: val[s] for k, s in net["outputs"].items()}


def _net(tex: str) -> tuple[dict[str, Any], str]:
    net = R.netlist(tex)
    kinds = {next(p for p in c["pins"] if p != "C1")[1] for c in net["cells"]}
    if len(kinds) != 1:
        raise R.ReadError("cells of different types")
    net["inputs"] = [v for v in net["inputs"] if v != "clk"]
    return net, kinds.pop()


def _excitation(c: Checks, tex: str, net: dict[str, Any], head: str, names: dict[int, str]) -> None:
    """Printed terms at the cell inputs against the drawing, for all states and inputs."""
    forms = {plain(a): R.formula(b) for a, b in re.findall(rf"\$({head}(?:_\{{\d\}})?) = ([^$]+)\$", tex)}
    c.eq("number of terms", len(forms), len(net["cells"]))
    good = True
    for st in itertools.product((0, 1), repeat=len(names)):
        for r in grid(len(net["inputs"])):
            env = dict(zip(net["inputs"], r))
            val = R.settle(net, env, dict(enumerate(st)))
            for i, cell in enumerate(net["cells"]):
                s, neg = cell["pins"][f"1{head}"]
                f = forms[head + names[i][1:]]
                good &= R.truth(f, env | {names[k]: v for k, v in enumerate(st)}) == val[s] ^ int(neg)
    c.ok("terms realise the drawing", good)


FUNCTION = {(0, 1): "halten", (0, 0): "löschen", (1, 1): "setzen", (1, 0): "invertieren"}


def _operations(tex: str) -> dict[tuple[int, int], str]:
    t = next(t for t in R.tables(tex) if t[0][-1] == "Funktion")
    return {(int(a), int(b)): w for a, b, w in t[1:]}


def flipflop_analysis(c: Checks) -> None:
    net, kind = _net(pictures(c.ti.figure)[0])
    _excitation(c, c.part("excitation_read").solution, net, kind, {0: "q"})
    head, rows = _rows(c.part("characteristic_table").solution, 3)
    c.eq("heading", (head[:3], head[-1]), (["x", "y", "q^t"], "q^{t+1}"))
    real = {}
    for x, y, q in grid(3):
        real[x, y, q] = _step(net, {"x": x, "y": y}, {0: q})[0][0]
        c.ok("row", rows[x, y, q][-1] == real[x, y, q] and (len(rows[x, y, q]) == 1 or rows[x, y, q][0] == real[x, y, q] ^ q))
    c.eq("functions", _operations(c.part("cell_function").solution), {(x, y): FUNCTION[real[x, y, 0], real[x, y, 1]] for x, y in grid(2)})


def flipflop_conversion(c: Checks) -> None:
    kind = find(r"aus einem (D|T|JK)-Flipflop und Logikgattern", c.ti.intro)[1]
    ops = _operations(c.ti.intro)
    back = {w: k for k, w in FUNCTION.items()}
    want = {(x, y, q): back[ops[x, y]][q] for x, y, q in grid(3)}
    p, q_ = c.part("excitation_table").solution, c.part("excitation_equation").solution
    head, rows = _rows(p, 3)
    pins = head[4:]
    c.eq("columns", pins, list(kind))
    c.eq("next state", {r: v[0] for r, v in rows.items()}, want)
    react = {"D": lambda q, v: v[0], "T": lambda q, v: q ^ v[0], "JK": lambda q, v: {(0, 0): q, (0, 1): 0, (1, 0): 1, (1, 1): 1 - q}[v]}[kind]
    for r, v in rows.items():
        # a printed value must be necessary, a dash must be irrelevant
        good = {u for u in itertools.product((0, 1), repeat=len(pins)) if react(r[2], u) == want[r]}
        c.eq("excitation row", {u for u in itertools.product((0, 1), repeat=len(pins)) if all(a is None or a == b for a, b in zip(v[1:], u))}, good)
    forms = {}
    for i, h in enumerate(pins):
        m = find(rf"\${h} = ([^$]+)\$(?: \(eine von (\d+) gleich kurzen Lösungen\))?", q_)
        k = normal_form(c, f"input {h}", m[1], ["x", "y", "q"], {r: v[1 + i] for r, v in rows.items()}, 1)
        c.eq("number of minimal forms", int(m[2] or 1), k)
        forms[h] = R.formula(m[1])
    c.ok("behaviour with the printed terms", all(react(r[2], tuple(R.truth(forms[h], dict(zip(["x", "y", "q"], r))) for h in pins)) == v for r, v in want.items()))
    if kind != "JK":
        net, drawn = _net(pictures(q_)[0])
        c.eq("cell of the drawing", drawn, kind)
        c.ok("drawn circuit", all(_step(net, {"x": x, "y": y}, {0: q})[0][0] == v for (x, y, q), v in want.items()))


def _graph(tex: str) -> tuple[dict[str, dict[str, tuple[str, str]]], str]:
    """(state -> input -> (next state, output), start state) from a picture with legible labels."""
    if label_problems(tex):
        raise R.ReadError("the graph is not legible")
    g = edges_from_tikz(tex)
    nm = {k: plain(v["label"]) for k, v in g["nodes"].items()}
    out: dict[str, dict[str, tuple[str, str]]] = {v: {} for v in nm.values()}
    for s, lab, t in g["edges"]:
        x, y = lab.split("/")
        if x in out[nm[s]]:
            raise R.ReadError("nondeterministic graph")
        out[nm[s]][x] = (nm[t], y)
    start = [nm[k] for k, v in g["nodes"].items() if v["initial"]]
    if len(start) != 1 or any(set(v) != {"0", "1"} for v in out.values()):
        raise R.ReadError("incomplete graph")
    return out, start[0]


def sequential_analysis(c: Checks) -> None:
    net, kind = _net(pictures(c.ti.figure)[0])
    nm = {i: cell["name"] for i, cell in enumerate(net["cells"])}
    c.eq("cells", set(nm.values()), {"q1", "q0"})
    at = {v: k for k, v in nm.items()}
    s = c.part("state_functions").solution
    _excitation(c, s, net, kind, nm)
    y = R.formula(find(r"\$y = ([^$]+)\$", s)[1])
    head, rows = _rows(c.part("transition_table").solution, 3)
    c.eq("heading", head, ["q_1^t", "q_0^t", "x", "q_1^{t+1}", "q_0^{t+1}", "y"])
    good, out = True, {}
    for (a, b, x), v in rows.items():
        nxt, o = _step(net, {"x": x}, {at["q1"]: a, at["q0"]: b})
        good &= v == [nxt[at["q1"]], nxt[at["q0"]], o["y"]] and R.truth(y, {"q1": a, "q0": b, "x": x}) == o["y"]
        out[a, b, x] = o["y"]
    c.ok("transition table", good)
    g, start = _graph(pictures(c.part("state_graph").solution)[0])
    c.eq("start", start, "00")
    c.eq("graph", g, {f"{a}{b}": {str(x): (f"{rows[a, b, x][0]}{rows[a, b, x][1]}", str(rows[a, b, x][2])) for x in (0, 1)} for a, b in grid(2)})
    moore = all(out[a, b, 0] == out[a, b, 1] for a, b in grid(2))
    c.ok("Moore or Mealy", c.part("moore_mealy").solution.endswith(f"um einen {'Moore' if moore else 'Mealy'}-Automaten."))


def state_synthesis(c: Checks) -> None:
    g, start = _graph(pictures(c.ti.figure)[0])
    head, rows = _rows(c.part("transition_table").solution, 3)
    c.eq("start", start, "z0")
    want = {}
    for a, b, x in grid(3):
        t, y = g[f"z{2 * a + b}"][str(x)]
        want[a, b, x] = [int(t[1:]) >> 1, int(t[1:]) & 1, int(y)]
    c.eq("table", rows, want)
    s = c.part("state_equations").solution
    for i, h in enumerate(("d_{1}", "d_{0}", "y")):
        m = find(rf"\${re.escape(h)} = ([^$]+)\$(?: \(eine von (\d+) gleich kurzen Lösungen\))?", s)
        c.eq("number of minimal forms", int(m[2] or 1), normal_form(c, f"function {plain(h)}", m[1], ["q1", "q0", "x"], {r: v[i] for r, v in want.items()}, 1))


def automaton_io(c: Checks) -> None:
    g, s = _graph(pictures(c.ti.figure)[0])
    p, q = c.part("automaton_output"), c.part("automaton_reach")
    w = find(r"Eingabewort \$w = ([01]+)\$", p.prompt)[1]
    path, out = [s], ""
    for x in w:
        t, o = g[path[-1]][x]
        path.append(t)
        out += o
    m = find(r"Zustände: \$([^$]+)\$\. Ausgabewort: \$([01]+)\$", p.solution)
    c.eq("states", [plain(x) for x in m[1].split()], path)
    c.eq("output", m[2], out)
    goal = plain(find(r"in den Zustand \$([^$]+)\$ bringt", q.prompt)[1])

    def end(u: str) -> str:
        z = s
        for x in u:
            z = g[z][x][0]
        return z
    k = next(k for k in range(6) if any(end("".join(u)) == goal for u in itertools.product("01", repeat=k)))
    m = find(r"Zum Beispiel \$([01]+)\$ \(Länge (\d+)\)", q.solution)
    c.ok("shortest word", end(m[1]) == goal and len(m[1]) == int(m[2]) == k)


def counter_design(c: Checks) -> None:
    kind = find(r"Mit drei (D|T)-Flipflops", c.ti.intro)[1]
    seq = [int(x) for x in find(r"in der Reihenfolge \$([^$]+)\$", c.ti.intro)[1].split(r"\rightarrow")]
    c.ok("a cycle", seq[0] == seq[-1] and len(set(seq)) == len(seq) - 1 and set(seq) <= set(range(8)))
    c.ok("free states are named", ("treten nicht auf" in c.ti.intro) == (len(set(seq)) < 8))
    nxt = {tuple(int(b) for b in format(a, "03b")): tuple(int(b) for b in format(b, "03b")) for a, b in zip(seq, seq[1:])}
    p, q = c.part("counter_table").solution, c.part("counter_equations").solution
    head, rows = _rows(p, 3)
    for r, v in rows.items():
        c.ok("table row", v[:3] == (list(nxt[r]) if r in nxt else [None] * 3) and (kind == "D" or v[3:] == ([a ^ b for a, b in zip(r, nxt[r])] if r in nxt else [None] * 3)))
    forms = []
    for i in (2, 1, 0):
        m = find(rf"\${kind.lower()}_\{{{i}\}} = ([^$]+)\$(?: \(eine von (\d+) gleich kurzen Lösungen\))?", q)
        tab = {r: None if r not in nxt else nxt[r][2 - i] ^ (r[2 - i] if kind == "T" else 0) for r in grid(3)}
        c.eq("number of minimal forms", int(m[2] or 1), normal_form(c, f"input {i}", m[1], ["q2", "q1", "q0"], tab, 1))
        forms.append(R.formula(m[1]))
    s, run = tuple(int(b) for b in format(seq[0], "03b")), [seq[0]]
    for _ in seq[1:]:                                              # the printed terms count as demanded
        env = dict(zip(["q2", "q1", "q0"], s))
        v = [R.truth(f, env) for f in forms]
        s = tuple(a ^ b for a, b in zip(s, v)) if kind == "T" else tuple(v)
        run.append(int("".join(map(str, s)), 2))
    c.eq("run of the counter", run, seq)


def counter_analysis(c: Checks) -> None:
    net, kind = _net(pictures(c.ti.figure)[0])
    nm = {i: cell["name"] for i, cell in enumerate(net["cells"])}
    n = len(nm)
    c.ok("no inputs", not net["inputs"] and set(nm.values()) == {f"q{i}" for i in range(n)})
    _excitation(c, c.part("state_functions").solution, net, kind, nm)
    head, rows = _rows(c.part("counter_table").solution, n)
    c.eq("heading", head, [f"q_{i}^t" for i in reversed(range(n))] + [f"q_{i}^{{t+1}}" for i in reversed(range(n))])
    at = {int(v[1:]): k for k, v in nm.items()}

    def step(s: int) -> int:
        nxt, _ = _step(net, {}, {at[i]: s >> i & 1 for i in range(n)})
        return sum(nxt[at[i]] << i for i in range(n))
    c.ok("table", all(int("".join(map(str, v)), 2) == step(int("".join(map(str, r)), 2)) for r, v in rows.items()))
    q = c.part("counter_sequence")
    s = int(find(r"\)_2 = (\d)\$", q.prompt)[1])
    m = find(r"^\$([^$]+)\$\. Die Periode umfasst (\d) Zustände", q.solution)
    run = [int(x) for x in m[1].split(r"\rightarrow")]
    want = [s]
    while len(set(want)) == len(want):
        want.append(step(want[-1]))
    c.eq("sequence", run, want)
    c.eq("period", int(m[2]), len(want) - 1 - want.index(want[-1]))


def shift_register(c: Checks) -> None:
    net, kind = _net(pictures(c.ti.figure)[0])
    nm = {i: int(cell["name"][1:]) for i, cell in enumerate(net["cells"])}
    n = len(nm)
    c.ok("shift chain", kind == "D" and all(cell["pins"]["1D"] == (("q", next(k for k, v in nm.items() if v == nm[i] - 1)), False) for i, cell in enumerate(net["cells"]) if nm[i] > 0))
    c.ok("one feedback gate", len(net["gates"]) == 1 and net["gates"][0]["type"] in ("xor", "eqv"))
    at = {v: k for k, v in nm.items()}

    def step(s: tuple[int, ...]) -> tuple[int, ...]:
        nxt, _ = _step(net, {}, {at[i]: s[i] for i in range(n)})
        return tuple(nxt[at[i]] for i in range(n))
    p, q = c.part("shift_sequence"), c.part("shift_fixed_point")
    s = tuple(int(x) for x in find(r"= \(([01, ]+)\)\$", p.prompt)[1].split(","))
    rows = [tuple(map(int, r[1:])) for r in R.tables(p.solution)[0][1:]]
    want = [s, step(s)]
    while want[-1] != s:
        want.append(step(want[-1]))
        if len(want) > 2 ** n + 1:
            raise R.ReadError("the start state never returns")
    c.eq("states", rows, want)
    c.eq("clock numbers", [int(r[0]) for r in R.tables(p.solution)[0][1:]], list(range(len(want))))
    c.eq("period", int(find(r"Die Periode umfasst (\d+) Takte", p.solution)[1]), len(want) - 1)
    m = find(r"q_0\^\{t\+1\} = q_(\d) (\\\w+) q_(\d)\$", p.solution)
    f = R.formula(rf"a {m[2]} b")
    c.ok("feedback term", all(step(r)[0] == R.truth(f, {"a": r[int(m[1])], "b": r[int(m[3])]}) for r in grid(n)))
    fix = [r for r in grid(n) if step(r) == r]
    c.eq("fixed point", [tuple(int(x) for x in find(r"Bei \$\(([01, ]+)\)\$", q.solution)[1].split(","))], fix)


CHECK = {k: checker(f) for k, f in dict(flipflop_timing=flipflop_timing, flipflop_analysis=flipflop_analysis, flipflop_conversion=flipflop_conversion, sequential_analysis=sequential_analysis,
                                        state_synthesis=state_synthesis, automaton_io=automaton_io, counter_design=counter_design, counter_analysis=counter_analysis,
                                        shift_register=shift_register).items()}
