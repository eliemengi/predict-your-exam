"""Independent checks of circuits: the netlist is recovered from the drawing and simulated for every input."""
from __future__ import annotations

import re
from typing import Any

from exampredict.capabilities.digital import reader as R
from exampredict.capabilities.digital.check_boolean import _form, _many, _tab
from exampredict.capabilities.digital.verify import Checks, assignments, checker, find, grid, map_table, names, normal_form, pictures, plain, terms, truth_rows


def _net(tex: str) -> tuple[dict[str, Any], list[str], dict[tuple[int, ...], int], str]:
    """(netlist, sorted inputs, table of the only output, its name)"""
    net = R.netlist(tex)
    if len(net["outputs"]) != 1 or net["cells"]:
        raise R.ReadError("one output expected")
    out = next(iter(net["outputs"]))
    if out in net["inputs"]:
        raise R.ReadError("input and output have the same name")
    ns = sorted(net["inputs"])
    return net, ns, dict(zip(grid(len(ns)), R.output_table(net, ns, out))), out


def _count(e: tuple) -> dict[str, int]:
    """Number of operators by kind, as the gates of a drawing without shared parts."""
    out: dict[str, int] = {}
    if e[0] not in ("var", "const"):
        if e[0] != "not":
            out[e[0]] = 1
        for x in e[1:]:
            for k, v in _count(x).items():
                out[k] = out.get(k, 0) + v
    return out


def _read_term(c: Checks, method: str, tex: str) -> tuple[list[str], dict[tuple[int, ...], int]]:
    net, ns, tab, out = _net(tex)
    f = R.formula(find(rf"\${out} = ([^$]+)\$", c.part(method).solution)[1])
    c.eq("term realises the drawing", _tab(f, ns), tab)
    kinds: dict[str, int] = {}
    for g in net["gates"]:
        kinds[g["type"]] = kinds.get(g["type"], 0) + 1
    want = _count(f)
    c.ok("term has the structure of the drawing", set(kinds) == set(want) and all(kinds[k] <= want[k] for k in kinds), f"{kinds} {want}")
    return ns, tab


def circuit_analysis(c: Checks) -> None:
    ns, tab = _read_term(c, "circuit_formula", pictures(c.ti.figure)[0])
    c.eq("truth table", truth_rows(c.part("circuit_table").solution, ns)["f"], tab)
    s = c.part("circuit_simplify").solution
    c.eq("map", map_table(pictures(s)[0], ns), tab)
    _many(c, s, normal_form(c, "form", _form(s), ns, tab, 1))


def _predicate(t: str, ns: list[str]) -> Any:
    """Meaning of one printed condition as a function of the assignment ``{name: bit}``."""
    def num(tex: str, env: dict[str, int]) -> int:
        v = 0
        for x in tex.split(r"\,"):
            v = v * 2 + env[plain(x)]
        return v
    if m := re.fullmatch(r"(mindestens|genau) (\d) der Eingänge den Wert 1 ha(?:t|ben)", t):
        return lambda env: (list(env.values()).count(1) >= int(m[2])) if m[1] == "mindestens" else list(env.values()).count(1) == int(m[2])
    if m := re.fullmatch(r"die Binärzahl \$\((.+?)\)_2\$ (größer|kleiner) als (\d+) ist", t):
        return lambda env: num(m[1], env) > int(m[3]) if m[2] == "größer" else num(m[1], env) < int(m[3])
    if m := re.fullmatch(r"die Binärzahl \$\((.+?)\)_2\$ eine Primzahl ist", t):
        return lambda env: sum(num(m[1], env) % d == 0 for d in range(1, num(m[1], env) + 1)) == 2
    if m := re.fullmatch(r"die Binärzahl \$\((.+?)\)_2\$ durch 3 teilbar ist \(auch die Null\)", t):
        return lambda env: num(m[1], env) in range(0, 100, 3)
    if m := re.fullmatch(r"die Zahl \$\((.+?)\)_2\$ größer als die Zahl \$\((.+?)\)_2\$ ist", t):
        return lambda env: num(m[1], env) - num(m[2], env) > 0
    if m := re.fullmatch(r"die Summe der Zahlen \$\((.+?)\)_2\$ und \$\((.+?)\)_2\$ mindestens (\d) beträgt", t):
        return lambda env: num(m[1], env) + num(m[2], env) >= int(m[3])
    if m := re.fullmatch(r"am Eingang \$([^$]+)\$ der Wert ([01]) anliegt", t):
        return lambda env: env[plain(m[1])] == int(m[2])
    raise R.ReadError(f"unknown condition: {t}")


def circuit_design(c: Checks) -> None:
    m = find(r"mit den Eingängen \$([^$]+)\$ soll am Ausgang \$f\$ genau dann den Wert 1 liefern, wenn (.*)\.$", c.ti.intro)
    ns = names(m[1])
    if " und zugleich " in m[2]:
        ps = [_predicate(x, ns) for x in m[2].split(" und zugleich ")]
        tab = {r: int(all(p(dict(zip(ns, r))) for p in ps)) for r in grid(len(ns))}
    else:
        ps = [_predicate(x, ns) for x in m[2].split(" oder wenn ")]
        tab = {r: int(any(p(dict(zip(ns, r))) for p in ps)) for r in grid(len(ns))}
    c.eq("truth table", truth_rows(c.part("design_table").solution, ns)["f"], tab)
    s = c.part("kv_dnf").solution
    c.eq("map", map_table(pictures(s)[0], ns), tab)
    _many(c, s, normal_form(c, "form", _form(s), ns, tab, 1))
    net = R.netlist(pictures(c.part("design_circuit").solution)[0])
    c.eq("drawn circuit", dict(zip(grid(len(ns)), R.output_table(net, ns, "f"))), tab)
    c.ok("only AND and OR", {g["type"] for g in net["gates"]} <= {"and", "or"} and not any(g["neg"] for g in net["gates"]))


def circuit_equivalence(c: Checks) -> None:
    pics, s = pictures(c.ti.figure), c.part("circuit_equivalence").solution
    (_, n1, t1, o1), (_, n2, t2, o2) = _net(pics[0]), _net(pics[1])
    c.eq("inputs", n1, n2)
    c.eq("outputs", (o1, o2), ("u", "v"))
    for o, t in ((o1, t1), (o2, t2)):
        c.eq(f"term {o}", _tab(R.formula(find(rf"\${o} = ([^$]+)\$", s)[1]), n1), t)
        c.eq(f"column {o}", truth_rows(s, n1)[o], t)
    c.ok("decision", s.endswith("Die Schaltnetze sind äquivalent." if t1 == t2 else "Die Schaltnetze sind nicht äquivalent."))
    if t1 != t2:
        a = assignments(s)
        r = tuple(a[v] for v in n1)
        c.ok("witness", t1[r] != t2[r])


def network_rewrite(c: Checks) -> None:
    ns, tab = _read_term(c, "circuit_formula", pictures(c.ti.figure)[0])
    p = c.part("network_rewrite")
    word = find(r"das nur (NAND|NOR)-Gatter enthält", p.prompt)[1]
    net = R.netlist(pictures(p.solution)[0])
    c.eq("drawn circuit", dict(zip(grid(len(ns)), R.output_table(net, ns, "f"))), tab)
    c.ok("only the allowed gate", all(g["neg"] and g["type"] == {"NAND": "and", "NOR": "or"}[word] for g in net["gates"]))
    c.eq("term", _tab(R.formula(_form(p.solution)), ns), tab)


def mux_function(c: Checks) -> None:
    p, q = c.part("mux_realise"), c.part("mux_formula")
    m = find(r"die Funktion \$f\(([^)]*)\)(?: = ([^$]+))?\$", p.prompt)
    ns = names(m[1])
    if m[2]:
        tab = _tab(R.formula(m[2]), ns)
    else:
        one = {int(x) for x in find(r"mit den Nummern ([\d, ]+) den Wert 1", p.prompt)[1].split(",")}
        c.eq("order", [plain(x) for x in find(r"Binärzahl \$\((.*?)\)_2\$", p.prompt)[1].split(r"\,")], ns)
        tab = {r: int(int("".join(map(str, r)), 2) in one) for r in grid(len(ns))}
    size = int(find(r"mit einem (\d+):1-Multiplexer", p.prompt)[1])
    sel = names(find(r"in dieser Reihenfolge \$([^$]+)\$", p.prompt)[1])
    allowed = {x.strip() for x in find(r"stehen (.*?) zur Verfügung", p.prompt)[1].replace(" und ", ", ").replace("$", "").split(",")}
    pic = R.picture(pictures(p.solution)[0])
    pins = {t: y for k, _, y, t in pic.texts if k == "pin"}
    at = {next(t for t, y2 in pins.items() if abs(y - y2) < 0.02): t0.strip("$") for k, _, y, t0 in pic.texts if k == "inp"}
    c.ok("symbol", len(pic.boxes) == 1 and set(at) == set(pins) and len(pins) == size + len(sel) and 2 ** len(sel) == size)
    c.eq("selection inputs", [plain(at[f"$s_{{{len(sel) - 1 - i}}}$"]) for i in range(len(sel))], sel)
    data = [at[str(i)] for i in range(size)]
    c.ok("available signals", set(data) <= allowed)
    for r, v in tab.items():
        env = dict(zip(ns, r))
        no = sum(env[s] << (len(sel) - 1 - i) for i, s in enumerate(sel))
        if R.truth(R.formula(data[no]), env) != v:
            c.ok("selected input", False, str(r))
            break
    else:
        c.ok("selected input", True)
    rows = R.tables(p.solution)[0][1:]
    c.eq("table", [r[-1] for r in rows], data)
    c.eq("rows of the table", [tuple(map(int, r[:-3])) for r in rows], grid(len(sel)))
    c.ok("rest functions", all([int(r[-3]), int(r[-2])] == [tab[(*map(int, r[:-3]), b)] for b in (0, 1)] for r in rows))
    k = int(find(r"eines (\d+):1-Multiplexers", q.prompt)[1])
    f = R.formula(find(r"\$y = ([^$]+)\$", q.solution)[1])
    d, s = [f"e{i}" for i in range(k)], [f"s{i}" for i in reversed(range({4: 2, 8: 3}[k]))]
    c.eq("signals", R.names_in(f), {*d, *s})
    good = True
    for u in range(k):
        env = {x: u >> int(x[1:]) & 1 for x in s}
        for e in range(k):                                          # exactly the addressed input reaches the output
            good &= R.truth(f, {**env, **{x: int(x == f"e{e}") for x in d}}) == int(e == u)
        good &= R.truth(f, {**env, **{x: 1 for x in d}}) == 1 and R.truth(f, {**env, **{x: 0 for x in d}}) == 0
    c.ok("multiplexer function", good and all(len(t) == 1 + len(s) for t in terms(f, "or")))


def decoder_pla(c: Checks) -> None:
    ns = names(find(r"Funktionen \$f\(([^)]*)\)\$", c.ti.intro)[1])
    m = find(r"\$f\$: ([\d, ]+); \$g\$: ([\d, ]+)\.", c.ti.intro)
    want = {o: {int(x) for x in m[i].split(",")} for i, o in ((1, "f"), (2, "g"))}
    tab = {o: {r: int(int("".join(map(str, r)), 2) in w) for r in grid(3)} for o, w in want.items()}
    p, q = c.part("decoder_realise").solution, c.part("pla_table")
    for o in "fg":
        e = R.formula(find(rf"\${o} = ([^$]+)\$", p)[1])
        c.ok(f"decoder outputs {o}", e[0] == "or" and all(x[0] == "var" for x in e[1:]) and {int(x[1][1:]) for x in e[1:]} == want[o] and len(e) == len(want[o]) + 1)
        normal_form(c, f"form {o}", find(rf"\${o} = ([^$]+)\$", q.solution)[1], ns, tab[o], 1)
    rows = R.tables(q.solution)[0][1:]
    got = {o: set() for o in "fg"}
    for r in rows:
        cube = {v: int(x) for v, x in zip(ns, r[1:4]) if x != "-"}
        c.eq("row", terms(R.formula(r[0]), "or")[0], cube)
        for o, x in zip("fg", r[4:]):
            if x == "1":
                got[o] |= {g for g in grid(3) if all(g[ns.index(v)] == b for v, b in cube.items())}
    c.ok("programmed functions", all(got[o] == {r for r, v in tab[o].items() if v} for o in "fg"))
    limit = int(find(r"höchstens (\d+) Produkttermen", q.prompt)[1])
    c.eq("number of product terms", len(rows), limit)
    c.ok("shared term", any(r[4:] == ["1", "1"] for r in rows))


def adder_cell(c: Checks) -> None:
    kind = find(r"Ein (Volladdierer|Vollsubtrahierer) hat", c.ti.intro)[1]
    ns = ["x", "y", "u"]
    t = truth_rows(c.part("adder_table").solution, ns)
    if kind == "Volladdierer":
        c.ok("statement", r"x + y + u = d + 2\,w" in c.ti.intro)
        c.ok("table", all(x + y + u == t["d"][x, y, u] + 2 * t["w"][x, y, u] for x, y, u in grid(3)))
    else:
        c.ok("statement", r"x - y - u = d - 2\,w" in c.ti.intro)
        c.ok("table", all(x - y - u == t["d"][x, y, u] - 2 * t["w"][x, y, u] for x, y, u in grid(3)))
    s = c.part("adder_equations").solution
    d = R.formula(find(r"\$d = ([^$]+)\$", s)[1])
    c.ok("function d", _tab(d, ns) == t["d"] and set(_count(d)) == {"xor"})
    c.eq("minimal forms", normal_form(c, "function w", find(r"\$w = ([^$]+)\$", s)[1], ns, t["w"], 1), 1)
    p = c.part("ripple_delay")
    n = int(find(r"werden (\d+) dieser Bausteine", p.prompt)[1])
    t1, t2 = int(find(r"Eingängen und (\d+) ns Laufzeit", p.prompt)[1]), int(find(r"Gatterstufen mit je (\d+) ns", p.prompt)[1])
    c.eq("number of cells", {int(x) for x in re.findall(r"durch alle (\d+) Stellen", p.solution)}, {n})
    ready, digits = 0, []
    for _ in range(n):                                              # arrival times cell by cell
        digits.append(max(0, ready) + t1)
        ready += t2
        ready += t2
    c.eq("carry", int(find(r"letzter Ausgang \$w\$ nach \$[^$]*= (\d+)\$ ns", p.solution)[1]), ready)
    c.eq("digits", int(find(r"alle Ausgänge \$d\$ nach \$(\d+)\$ ns", p.solution)[1]), max(digits))


def _linear(t: str) -> Any:
    """Printed expression in a and b as a function."""
    ts = re.findall(r"([+-]?)\s*([ab]|\d+)", t.strip("$ "))
    if "".join(s + x for s, x in ts) != re.sub(r"[\s$]", "", t):
        raise R.ReadError(f"expression {t}")
    return lambda a, b: sum((-1 if s == "-" else 1) * (a if x == "a" else b if x == "b" else int(x)) for s, x in ts)


def alu_control(c: Checks) -> None:
    n = int(find(r"aus einem (\d+)-Bit-Addierer", c.ti.intro)[1])
    c.ok("circuit in the statement", r"$(a_i \wedge s_4) \oplus s_3$" in c.ti.intro and r"$(b_i \wedge s_2) \oplus s_1$" in c.ti.intro and "Übertragseingang $s_0$" in c.ti.intro)
    p, q = c.part("alu_function"), c.part("alu_control")

    def run(s: list[int], a: int, b: int) -> int:
        out, carry = 0, s[4]
        for i in range(n):                                          # bit by bit through the full adders
            u, v = (a >> i & 1 & s[0]) ^ s[1], (b >> i & 1 & s[2]) ^ s[3]
            t = u + v + carry
            out |= (t & 1) << i
            carry = t >> 1
        return out
    pairs = [(a, b) for a in range(2 ** n) for b in range(2 ** n)] if n == 4 else [(a, b) for a in range(0, 256, 5) for b in range(0, 256, 7)] + [(255, 255), (128, 128)]
    given, done = R.tables(p.prompt)[0][1:], R.tables(p.solution)[0][1:]
    c.eq("given signals", [r[:5] for r in given], [r[:5] for r in done])
    asked, ans = R.tables(q.prompt)[0][1:], R.tables(q.solution)[0][1:]
    c.eq("asked functions", [r[0] for r in asked], [r[0] for r in ans])
    for sig, ex in [(r[:5], r[-1]) for r in done] + [(r[1:], r[0]) for r in ans]:
        f, s = _linear(ex), [int(x) for x in sig]
        # both sides are affine in the operand bits modulo 2^n, so equality on the sample of the 8-bit case is a complete decision
        c.ok(f"function {ex}", all(run(s, a, b) == f(a, b) % 2 ** n for a, b in pairs))
    words = {"a": ("a", 0), "b": ("b", 0), r"\overline{a}": ("a", 1), r"\overline{b}": ("b", 1), "0" * n: (None, 0), "1" * n: (None, 1)}
    c.ok("operand columns", all(words[r[5]] == ("a" if r[0] == "1" else None, int(r[1])) and words[r[6]] == ("b" if r[2] == "1" else None, int(r[3])) for r in done))


_REL = {"größer als": (1,), "kleiner als": (-1,), "mindestens so groß wie": (0, 1), "höchstens so groß wie": (-1, 0)}


def comparator(c: Checks) -> None:
    p, q = c.part("comparator_function"), c.part("comparator_cascade")
    rel = find(r"wenn die Zahl \$\(x_1\\,x_0\)_2\$ (.*?) die Zahl", p.prompt)[1]
    c.eq("relation", find(r"wenn deren Zahl (.*?) die andere ist", q.prompt)[1], rel)

    def holds(x: int, y: int) -> int:
        return int((x > y) - (x < y) in _REL[rel])
    ns = ["x1", "x0", "y1", "y0"]
    tab = {r: holds(2 * r[0] + r[1], 2 * r[2] + r[3]) for r in grid(4)}
    val = int("disjunktive" in p.prompt)
    c.eq("map", map_table(pictures(p.solution)[0], ns), tab)
    _many(c, p.solution, normal_form(c, "form", _form(p.solution), ns, tab, val))
    cell = truth_rows(q.solution, ["x", "y", "r"])["r'"]
    m = normal_form(c, "cell", find(r"\$r' = ([^$]+)\$", q.solution)[1], ["x", "y", "r"], cell, 1)
    _many(c, q.solution, m)
    start = int(find(r"Am Anfang gilt \$r = ([01])\$", q.solution)[1])
    good = True
    for x in range(16):
        for y in range(16):                                        # the chain of cells compares 4-bit numbers; longer chains by induction
            r = start
            for i in range(4):
                r = cell[x >> i & 1, y >> i & 1, r]
            good &= r == holds(x, y)
    c.ok("cascade", good)


CHECK = {k: checker(f) for k, f in dict(circuit_analysis=circuit_analysis, circuit_design=circuit_design, circuit_equivalence=circuit_equivalence, network_rewrite=network_rewrite,
                                        mux_function=mux_function, decoder_pla=decoder_pla, adder_cell=adder_cell, alu_control=alu_control, comparator=comparator).items()}
