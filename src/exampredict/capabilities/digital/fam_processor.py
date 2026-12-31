"""Small accumulator processor: program traces, functions of programs, flags, jumps and control signals (constructing side)."""
from __future__ import annotations

import random
from typing import Any

from exampredict.capabilities.digital.base import attempt, block, part, scale, tab, task
from exampredict.capabilities.tasks import Notation, TaskInstance

Program = list[tuple[str, str, int]]                 # (operation, mode "#" | "()" | "", operand)

MACHINE = (r"Ein einfacher Prozessor hat einen 4-Bit-Akkumulator $A$, einen Befehlszähler und einen Datenspeicher; $(n)$ bezeichnet den Inhalt der Speicherzelle $n$. Alle Rechnungen erfolgen "
           r"modulo 16. Ein Programm beginnt in Zeile 0. Befehle: \texttt{LDA \#n} ($A := n$), \texttt{LDA (n)} ($A := (n)$), \texttt{STA (n)} ($(n) := A$), \texttt{ADD \#n}, \texttt{ADD (n)}, "
           r"\texttt{SUB \#n}, \texttt{SUB (n)} (Addition zu bzw. Subtraktion von $A$), \texttt{JMP n} (Sprung in die Zeile $n$) sowie \texttt{BRZ \#n}, \texttt{BRC \#n}, \texttt{BRN \#n}: Falls das "
           r"Statusbit $Z$ ($A = 0$), $C$ (Übertrag der letzten Addition) bzw. $N$ (höchstes Bit von $A$) gesetzt ist, wird $n$ zur Nummer der Zeile des Sprungbefehls addiert, sonst folgt die nächste "
           r"Zeile. ")
STOP = r"Ein Sprung auf die eigene Zeile beendet das Programm. "


def show(op: str, mode: str, n: int) -> str:
    return rf"\texttt{{{op} {rf'\#{n}' if mode == '#' else f'({n})' if mode == '()' else n}}}"


def run(prog: Program, mem: dict[int, int], limit: int = 200) -> list[tuple[int, tuple[str, str, int], dict[int, int], int | None]] | None:
    """Rows (line, instruction, memory afterwards, accumulator afterwards); ends with the jump to itself."""
    mem, a, pc, out = dict(mem), None, 0, []
    while len(out) < limit:
        op, mode, n = prog[pc]
        v = n if mode == "#" else mem.get(n) if mode == "()" else n
        nxt = pc + 1
        if op == "LDA":
            a = v
        elif op == "STA":
            mem[n] = a                                             # type: ignore[assignment]
        elif op == "ADD":
            a = (a + v) % 16                                       # type: ignore[operator]
        elif op == "SUB":
            a = (a - v) % 16                                       # type: ignore[operator]
        elif op == "JMP":
            nxt = n
        elif op == "BRZ" and a == 0 or op == "BRN" and a >= 8:     # type: ignore[operator]
            nxt = pc + n
        out.append((pc, prog[pc], dict(mem), a))
        if nxt == pc:
            return out
        pc = nxt
    return None


def _programs(rng: random.Random) -> tuple[Program, dict[int, int], str, str]:
    """(program, start values, domain text, function text). x and y are input cells, z the result cell."""
    x, y, z = rng.sample((13, 14, 15), 3)
    ax, ay = f"$({x}) = a$", f"$({y}) = b$"
    L, S, A, M, J, Z, N = "LDA", "STA", "ADD", "SUB", "JMP", "BRZ", "BRN"
    kind = rng.choice(("mul", "sum", "shift", "max", "div", "mod", "scale"))
    if kind == "mul":
        p = [(L, "#", 0), (S, "()", z), (L, "()", y), (Z, "#", 6), (M, "#", 1), (S, "()", y), (L, "()", z), (A, "()", x), (J, "", 1), (J, "", 9)]
        return p, {x: rng.randint(2, 9), y: rng.randint(1, 2)}, f"{ax} und {ay}", rf"$({z}) = a \cdot b \bmod 16$"
    if kind == "sum":
        c = rng.randint(1, 2)
        p = [(L, "#", 0), (S, "()", z), (L, "()", y), (Z, "#", 7), (A, "()", z), (S, "()", z), (L, "()", y), (M, "#", 1), (S, "()", y), (J, "", 3), (J, "", 10)]
        return p, {y: c + 1}, f"{ay}", rf"$({z}) = b \cdot (b + 1) / 2 \bmod 16$"
    if kind == "shift":
        p = [(L, "()", x), (S, "()", z), (L, "()", y), (Z, "#", 7), (M, "#", 1), (S, "()", y), (L, "()", z), (A, "()", z), (J, "", 1), (J, "", 9), (J, "", 10)]
        return p, {x: rng.randint(1, 7), y: rng.randint(1, 2)}, f"{ax} und {ay}", rf"$({z}) = a \cdot 2^b \bmod 16$"
    if kind == "max":
        low = rng.random() < 0.5
        u, v = (x, y) if not low else (y, x)
        p = [(L, "()", x), (M, "()", y), (N, "#", 3), (L, "()", u), (J, "", 6), (L, "()", v), (S, "()", z), (J, "", 7)]
        a, b = rng.sample(range(1, 8), 2)
        return p, {x: a, y: b}, f"{ax} und {ay} mit $0 \\leq a, b \\leq 7$", rf"$({z}) = \{'min' if low else 'max'}(a, b)$"
    if kind in ("div", "mod"):
        k = rng.randint(2, 4)
        p = [(L, "#", 0), (S, "()", z), (L, "()", x), (M, "#", k), (N, "#", 6), (S, "()", x), (L, "()", z), (A, "#", 1), (J, "", 1), (J, "", 9), (J, "", 10)]
        return p, {x: rng.randint(k, min(7, 2 * k + 1))}, f"{ax} mit $0 \\leq a \\leq 7$", \
            rf"$({z}) = \lfloor a / {k} \rfloor$" if kind == "div" else rf"$({x}) = a \bmod {k}$"
    k, c = rng.randint(2, 3), rng.randint(1, 5)
    p = [(L, "#", k), (S, "()", y), (L, "#", c), (A, "()", x), (S, "()", z), (L, "()", y), (M, "#", 1), (S, "()", y), (Z, "#", 3), (L, "()", z), (J, "", 3), (J, "", 11)]
    return p, {x: rng.randint(1, 9)}, f"{ax}", rf"$({z}) = {k} \cdot a + {c} \bmod 16$"


def cpu_trace(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 6, "b": 2, "c": 1}, spec.get("points"))

    def make() -> Any:
        prog, mem, dom, fun = _programs(rng)
        used = {n for op, m, n in prog if m == "()"}
        rows = run(prog, mem)
        assert rows is not None
        return (prog, mem, dom, fun, sorted(used), rows) if 7 <= len(rows) <= 26 and program_key(prog, mem) not in avoid else None
    prog, mem, dom, fun, used, rows = attempt(300, make, "program")
    text = tab(["Zeile", "Befehl"], [[f"${i}$", show(*q)] for i, q in enumerate(prog)], "cl")
    begin = ", ".join(f"$({n}) = {v}$" for n, v in sorted(mem.items()))
    head = ["Zeile", "Befehl", *(f"$({n})$" for n in used), "$A$"]

    def cell(v: int | None) -> str:
        return "?" if v is None else f"${v}$"
    first = ["", "Start", *(cell(mem.get(n)) for n in used), "?"]
    body = [first] + [[f"${pc}$", show(*q), *(cell(m.get(n)) for n in used), cell(a)] for pc, q, m, a in rows]
    a = part("a", p["a"], rf"Zu Beginn gilt {begin}; alle übrigen Inhalte sind unbekannt (?). Führen Sie das Programm aus. Geben Sie für jeden ausgeführten Befehl die Programmzeile, den Befehl und die Inhalte der "
             rf"Speicherzellen {', '.join(f'$({n})$' for n in used)} und des Akkumulators nach der Ausführung an.", block(r"\small " + tab(head, body, "cl|" + "c" * (len(used) + 1))) +
             "Das Programm endet mit dem Sprung auf die eigene Zeile.", [("Reihenfolge der Befehle", 3), ("Inhalte", 3)], min(10.0, 1.5 + 0.45 * len(rows)), "cpu_trace")
    b = part("b", p["b"], rf"Vor dem Start gilt {dom}. Welche Funktion berechnet das Programm? Geben Sie den Inhalt der Zelle ${fun.split('=')[0].strip(' $')}$ am Ende in Abhängigkeit von den Anfangswerten an.",
             rf"Am Ende gilt {fun}.", [("Funktion", 2)], 2.5, "cpu_function")
    n = next((n for op, m, n in prog if op == "SUB" and m == "#"), None) or rng.randint(1, 7)
    c = part("c", p["c"], rf"Durch welchen Additionsbefehl lässt sich {show('SUB', '#', n)} ersetzen, wenn nur der Inhalt des Akkumulators zählt?", rf"Durch {show('ADD', '#', 16 - n)}, denn $-{n} \equiv {16 - n} \pmod{{16}}$.",
             [("Befehl", 1)], 1.5, "cpu_substitute")
    return task("cpu_trace", "Programmausführung", MACHINE + STOP + "Gegeben ist das folgende Programm.", [a, b, c], {"program": [list(q) for q in prog], "memory": {str(k): v for k, v in mem.items()}}, block(text))


def program_key(prog: Program, mem: dict[int, int]) -> tuple:
    """Program with its start values up to the names of the memory cells."""
    seen: dict[int, int] = {}
    listing = tuple((op, m, seen.setdefault(n, len(seen)) if m == "()" else n) for op, m, n in prog)
    return "program", listing, tuple(sorted((seen[n], v) for n, v in mem.items() if n in seen))


def cpu_flags(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 4, "b": 3}, spec.get("points"))
    k = max(3, min(5, p["a"]))

    def make() -> Any:
        rows = []
        for _ in range(k):
            a, n = rng.randint(1, 15), rng.randint(1, 15)
            if rng.random() < 0.3:
                n = 16 - a
            s = (a + n) % 16
            rows.append((a, n, s, int(s == 0), int(a + n > 15), int(s >= 8)))
        f = {r[3:] for r in rows}
        return rows if len(f) >= 3 and any(r[3] for r in rows) and any(r[5] and r[4] for r in rows) and len({r[:2] for r in rows}) == k else None
    rows = attempt(1000, make, "additions")
    jumps, flag = [], {"BRZ": 3, "BRC": 4, "BRN": 5}
    ops = ["BRZ", "BRC", "BRN"]
    rng.shuffle(ops)
    m = max(2, min(3, p["b"]))
    for i in range(m):
        r = rng.randrange(k)
        jumps.append((r, rng.randint(2, 9), ops[i], rng.randint(2, 6)))
    A = part("a", p["a"], "Bestimmen Sie für jede Zeile den neuen Inhalt des Akkumulators und die Statusbits." + block(tab(["Nr.", "$A$ vorher", "Befehl", "$A$ nachher", "$Z$", "$C$", "$N$"],
             [[f"${i}$", f"${r[0]}$", show("ADD", "#", r[1]), *[r"\hspace*{0.8cm}"] * 4] for i, r in enumerate(rows, 1)], "ccl|cccc")), block(tab(["Nr.", "$A$ vorher", "Befehl", "$A$ nachher", "$Z$", "$C$", "$N$"],
             [[f"${i}$", f"${r[0]}$", show("ADD", "#", r[1]), *(f"${v}$" for v in r[2:])] for i, r in enumerate(rows, 1)], "ccl|cccc")), [("je Rechnung", 1.0)] * k, 1.0, "cpu_flags")
    ask = "; ".join(rf"{'xyz'[i]}) nach Nr. {r + 1} in Zeile {pc} der Befehl {show(op, '#', n)}" for i, (r, pc, op, n) in enumerate(jumps))
    ans = " ".join(rf"{'xyz'[i]}) ${op[2]} = {rows[r][flag[op]]}$: " + (rf"Sprung nach Zeile ${pc} + {n} = {pc + n}$." if rows[r][flag[op]] else rf"kein Sprung, weiter in Zeile {pc + 1}.") for i, (r, pc, op, n) in enumerate(jumps))
    B = part("b", p["b"], rf"Unmittelbar nach einer der Rechnungen aus Teil a) folgt ein Sprungbefehl: {ask}. Welche Zeile wird jeweils als nächste ausgeführt? Begründen Sie Ihre Antworten.", ans,
             [("je Sprung", 1.0)] * m, 3.0, "cpu_jumps", "a")
    return task("cpu_flags", "Statusbits und Sprünge", MACHINE, [A, B], {"rows": [list(r[:2]) for r in rows], "jumps": [list(j) for j in jumps]})


def cpu_control(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 5, "b": 2}, spec.get("points"))
    k = max(3, min(6, p["a"]))
    arith = [(op, m) for op in ("LDA", "ADD", "SUB") for m in ("#", "()")]

    def make() -> Any:
        rows = []
        for i in range(k):
            pc, n = rng.randint(1, 8), rng.randint(2, 7)
            z, c, neg = rng.choice(((1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (0, 0, 0)))
            if i == 0:
                op, m = "JMP", ""
            elif i <= k // 2:
                op, m = rng.choice(("BRZ", "BRC", "BRN")), "#"
            else:
                op, m = rng.choice(arith)
            taken = {"BRZ": z, "BRC": c, "BRN": neg}.get(op, 0)
            s1, s0 = int(op == "JMP" or bool(taken)), int(op == "JMP")
            nxt = n if op == "JMP" else pc + n if taken else pc + 1
            rows.append((pc, op, m, n, z, c, neg, {"#": 1, "()": 0}[m] if op in ("LDA", "ADD", "SUB") else None, s1, s0, nxt))
        t = [r[8] for r in rows if r[1].startswith("BR")]
        return rows if len({r[1:3] for r in rows}) == k and 0 < sum(t) + (k <= 3) and (sum(t) < len(t) or k <= 3) and len({r[7] for r in rows}) >= 2 else None
    rows = attempt(2000, make, "instructions")
    rng.shuffle(rows)
    intro = MACHINE + (r"Zwei Bausteine werden durch Signale gesteuert: $m_1$ wählt den Wert, der zum Rechenwerk gelangt ($m_1 = 1$: der Operand $n$ selbst, $m_1 = 0$: der Inhalt der Speicherzelle $n$); $s_1$ und $s_0$ "
                       r"wählen den nächsten Wert des Befehlszählers ($s_1 = 0$: nächste Zeile; $s_1 = 1$, $s_0 = 0$: Nummer der Zeile plus $n$; $s_1 = 1$, $s_0 = 1$: $n$). Bei $s_1 = 0$ ist stets $s_0 = 0$.")
    head = ["Zeile", "Befehl", "$Z$", "$C$", "$N$", "$m_1$", "$s_1$", "$s_0$", "nächste Zeile"]
    given = [[f"${r[0]}$", show(r[1], r[2], r[3]), *(f"${v}$" for v in r[4:7])] for r in rows]
    a = part("a", p["a"], r"Ergänzen Sie die Steuersignale und die Nummer der nächsten Zeile. Tragen Sie bei $m_1$ einen Strich ein, wenn der Wert keine Rolle spielt." +
             block(tab(head, [[*g, *[r"\hspace*{0.5cm}"] * 4] for g in given], "cl|ccc|ccc|c")), block(tab(head, [[*g, "$-$" if r[7] is None else f"${r[7]}$", f"${r[8]}$", f"${r[9]}$", f"${r[10]}$"]
                                                                                                                   for g, r in zip(given, rows)], "cl|ccc|ccc|c")), [("je Befehl", 1.0)] * k, 1.0, "cpu_control")
    names = r"$j$, $u$, $v$, $w$ (1 bei den Befehlen \texttt{JMP}, \texttt{BRZ}, \texttt{BRC}, \texttt{BRN})"
    b = part("b", p["b"], rf"Der Befehlsdecoder liefert die Signale {names}; dazu kommen die Statusbits $z$, $c$, $n$. Geben Sie $s_1$ und $s_0$ als boolesche Funktionen an.",
             r"$s_1 = j \vee u\,z \vee v\,c \vee w\,n$ und $s_0 = j$: Bei einem bedingten Sprung entscheidet das zugehörige Statusbit.", [("Funktion $s_1$", 1.5), ("Funktion $s_0$", 0.5)], 2.5, "cpu_control_logic")
    return task("cpu_control", "Steuersignale", intro, [a, b], {"rows": [list(r[:7]) for r in rows]})


BUILD = {f.__name__: f for f in (cpu_trace, cpu_flags, cpu_control)}
