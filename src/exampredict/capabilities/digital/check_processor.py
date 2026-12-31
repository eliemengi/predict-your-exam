"""Independent processor simulator: instructions are read from the printed program and executed by a table of functions."""
from __future__ import annotations

import re
from typing import Any, Callable

from exampredict.capabilities.digital import reader as R
from exampredict.capabilities.digital.verify import Checks, checker, find, grid

_INS = re.compile(r"\\texttt\{([A-Z]{3}) (\\#|\()?(\d+)\)?\}")


def _ins(t: str) -> tuple[str, int]:
    """``LDA#``, ``LDA()``, ``JMP`` … and the operand."""
    m = _INS.fullmatch(t.strip())
    if not m:
        raise R.ReadError(f"instruction {t}")
    return m[1] + {"\\#": "#", "(": "()", None: ""}[m[2]], int(m[3])


class Machine:
    """State: accumulator as four bits (or None), memory, program counter, carry."""

    def __init__(self, mem: dict[int, int | None]) -> None:
        self.a: int | None = None
        self.mem, self.pc, self.c = dict(mem), 0, 0

    def _add(self, v: int | None, carry: int) -> None:
        if v is None or self.a is None:
            raise R.ReadError("calculation with an unknown value")
        s = self.a + v + carry
        self.a, self.c = s & 15, s >> 4

    def step(self, ins: tuple[str, int]) -> bool:
        """Executes one instruction; False when it jumps to its own line."""
        op, n = ins
        at = self.pc
        self.pc += 1

        def branch(flag: bool) -> None:
            if flag:
                self.pc = at + n
        do: dict[str, Callable[[], Any]] = {
            "LDA#": lambda: setattr(self, "a", n), "LDA()": lambda: setattr(self, "a", self.mem.get(n)), "STA()": lambda: self.mem.__setitem__(n, self.a),
            "ADD#": lambda: self._add(n, 0), "ADD()": lambda: self._add(self.mem.get(n), 0),
            "SUB#": lambda: self._add(~n & 15, 1), "SUB()": lambda: self._add(None if self.mem.get(n) is None else ~self.mem[n] & 15, 1),   # type: ignore[operator]
            "JMP": lambda: setattr(self, "pc", n), "BRZ#": lambda: branch(self.a == 0), "BRN#": lambda: branch(bool(self.a & 8)), "BRC#": lambda: branch(bool(self.c))}   # type: ignore[operator]
        if op not in do:
            raise R.ReadError(f"unknown instruction {op}")
        do[op]()
        return self.pc != at


def _program(tex: str) -> list[tuple[str, int]]:
    rows = [t for t in R.tables(tex) if t[0] == ["Zeile", "Befehl"]][0][1:]
    if [r[0] for r in rows] != [str(i) for i in range(len(rows))]:
        raise R.ReadError("line numbers")
    return [_ins(r[1]) for r in rows]


def _execute(prog: list[tuple[str, int]], mem: dict[int, int | None], limit: int = 400) -> tuple[Machine, list[tuple[int, tuple[str, int], dict, int | None]]]:
    m, log = Machine(mem), []
    for _ in range(limit):
        at = m.pc
        go = m.step(prog[at])
        log.append((at, prog[at], dict(m.mem), m.a))
        if not go:
            return m, log
    raise R.ReadError("the program does not stop")


_FUN: list[tuple[str, Callable[..., int]]] = [
    (r"a \\cdot b \\bmod 16", lambda a, b: a * b % 16), (r"b \\cdot \(b \+ 1\) / 2 \\bmod 16", lambda a, b: sum(range(b + 1)) % 16),
    (r"a \\cdot 2\^b \\bmod 16", lambda a, b: (a << b) % 16), (r"\\min\(a, b\)", lambda a, b: min(a, b)), (r"\\max\(a, b\)", lambda a, b: max(a, b)),
    (r"\\lfloor a / (\d+) \\rfloor", lambda a, b, k: a // k), (r"a \\bmod (\d+)", lambda a, b, k: a % k), (r"(\d+) \\cdot a \+ (\d+) \\bmod 16", lambda a, b, k, c: (k * a + c) % 16)]


def cpu_trace(c: Checks) -> None:
    prog = _program(c.ti.figure)
    p, q, r = c.part("cpu_trace"), c.part("cpu_function"), c.part("cpu_substitute")
    c.ok("stop rule", "Sprung auf die eigene Zeile beendet das Programm" in c.ti.intro)
    mem = {int(a): int(b) for a, b in re.findall(r"\$\((\d+)\) = (\d+)\$", find(r"Zu Beginn gilt (.*?); alle", p.prompt)[1])}
    _, log = _execute(prog, dict(mem))
    t = R.tables(p.solution)[0]
    cells = [int(x.strip("()")) for x in t[0][2:-1]]
    c.eq("columns are the used cells", cells, sorted({n for op, n in prog if op.endswith("()")}))

    def cell(v: int | None) -> str:
        return "?" if v is None else str(v)
    c.eq("start row", t[1], ["", "Start", *(cell(mem.get(n)) for n in cells), "?"])
    c.eq("trace", [[int(x[0]), _ins(x[1]), x[2:]] for x in t[2:]], [[at, i, [cell(m.get(n)) for n in cells] + [cell(a)]] for at, i, m, a in log])
    m = find(r"\$\((\d+)\) = ([^$]+)\$", q.solution)
    goal = int(m[1])
    c.ok("asked cell", rf"Zelle $({goal})$" in q.prompt)
    names = {v: int(n) for n, v in re.findall(r"\$\((\d+)\) = ([ab])\$", q.prompt)}
    fn, ks = next((f, [int(x) for x in h.groups()]) for rx, f in _FUN if (h := re.fullmatch(rx, m[2].strip())))
    top = 8 if r"\leq 7" in q.prompt else 16
    good = True
    for a in range(top if "a" in names else 1):                    # every pair of start values in the stated range
        for b in range(top if "b" in names else 1):
            end, _ = _execute(prog, {names[v]: x for v, x in (("a", a), ("b", b)) if v in names})
            good &= end.mem[goal] == fn(a, b, *ks)
    c.ok("function for all start values", good)
    old, new = _ins(find(r"lässt sich (\\texttt\{[^}]*\}) ersetzen", r.prompt)[1]), _ins(find(r"Durch (\\texttt\{[^}]*\}),", r.solution)[1])
    ok = old[0] == "SUB#" and new[0] == "ADD#"
    for a in range(16):
        u, v = Machine({}), Machine({})
        u.a = v.a = a
        u.step(old)
        v.step(new)
        ok &= u.a == v.a
    c.ok("substitute", ok)


def cpu_flags(c: Checks) -> None:
    p, q = c.part("cpu_flags"), c.part("cpu_jumps")
    given, done = R.tables(p.prompt)[0][1:], R.tables(p.solution)[0][1:]
    c.eq("rows", [r[:3] for r in given], [r[:3] for r in done])
    state = {}
    for r in done:
        m = Machine({})
        m.a = int(r[1])
        m.step(_ins(r[2]))
        c.eq(f"row {r[0]}", [int(x) for x in r[3:]], [m.a, int(m.a == 0), m.c, m.a >> 3])
        state[int(r[0])] = m
    asked = re.findall(r"([xyz])\) nach Nr\. (\d) in Zeile (\d+) der Befehl (\\texttt\{[^}]*\})", q.prompt)
    said = re.findall(r"([xyz])\) \$([ZCN]) = ([01])\$: (Sprung nach Zeile \$(\d+) \+ (\d+) = (\d+)\$|kein Sprung, weiter in Zeile (\d+))\.", q.solution)
    c.eq("answers", [a[0] for a in asked], [s[0] for s in said])
    for a, s in zip(asked, said):
        m, ins = state[int(a[1])], _ins(a[3])
        m.pc = int(a[2])
        m.step(ins)
        flag = {"Z": int(m.a == 0), "C": m.c, "N": m.a >> 3}[s[1]]     # type: ignore[operator]
        c.ok(f"jump {a[0]}", s[1] == ins[0][2] and flag == int(s[2]) and int(s[6] or s[7]) == m.pc and bool(s[6]) == bool(flag) and (not s[6] or int(s[4]) + int(s[5]) == int(s[6])))


def cpu_control(c: Checks) -> None:
    p, q = c.part("cpu_control"), c.part("cpu_control_logic")
    given, done = R.tables(p.prompt)[0][1:], R.tables(p.solution)[0][1:]
    c.eq("rows", [r[:5] for r in given], [r[:5] for r in done])
    for r in done:
        pc, (op, n) = int(r[0]), _ins(r[1])
        z, cy, neg = (int(x) for x in r[2:5])
        c.ok("possible flags", not (z and neg))
        m = Machine({})
        m.pc, m.c, m.a = pc, cy, 0 if z else 8 if neg else 1
        if op[:3] in ("JMP", "BRZ", "BRC", "BRN"):
            m.step((op, n))
            nxt = m.pc
        else:
            nxt = pc + 1
        c.eq("next line", int(r[8]), nxt)
        s1, s0 = int(r[6]), int(r[7])
        c.ok("selected counter value", (s1 or not s0) and {(0, 0): pc + 1, (1, 0): pc + n, (1, 1): n}[s1, s0] == nxt and s0 == int(op == "JMP"))
        c.eq("operand selection", r[5], {"#": "1", "()": "0"}[op[3:]] if op[:3] in ("LDA", "ADD", "SUB") else "-")
    m = find(r"\$s_1 = ([^$]+)\$ und \$s_0 = ([^$]+)\$", q.solution)
    f1, f0 = R.formula(m[1]), R.formula(m[2])
    good = True
    for v in grid(7):
        env = dict(zip("juvwzcn", v))
        if env["j"] + env["u"] + env["v"] + env["w"] <= 1:          # at most one instruction is decoded
            jump = env["j"] or env["u"] and env["z"] or env["v"] and env["c"] or env["w"] and env["n"]
            good &= R.truth(f1, env) == int(bool(jump)) and R.truth(f0, env) == env["j"]
    c.ok("control functions", good)


CHECK = {k: checker(f) for k, f in dict(cpu_trace=cpu_trace, cpu_flags=cpu_flags, cpu_control=cpu_control).items()}
