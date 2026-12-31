"""Number systems, integer formats and floating point numbers (constructing side)."""
from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

from exampredict.capabilities.digital.base import attempt, block, dec, part, scale, tab, task
from exampredict.capabilities.tasks import Notation, TaskInstance

DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUV"


def digits(n: int, base: int, width: int = 1) -> str:
    out = ""
    while n:
        n, r = divmod(n, base)
        out = DIGITS[r] + out
    return out.rjust(width, "0")


def group(bits: str, k: int = 4) -> str:
    """Bits in groups from the right, separated by thin spaces."""
    lead = len(bits) % k
    return r"\,".join(([bits[:lead]] if lead else []) + [bits[i:i + k] for i in range(lead, len(bits), k)])


def number_table(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    pts = scale({"a": 6}, spec.get("points"))["a"]
    n = 3 if pts <= 4 else 4 if pts <= 8 else 5
    vals = rng.sample(range(70, 1000), n)
    bases = [10, 2, 8, 16]
    given = [bases[i % 4] for i in range(n)]
    rng.shuffle(given)

    def cell(v: int, b: int) -> str:
        return f"${group(digits(v, b)) if b == 2 else digits(v, b)}$"
    head = ["Dezimal", "Binär", "Oktal", "Hexadezimal"]
    sol = tab(head, [[cell(v, b) for b in bases] for v in vals], "rrrr")
    qu = tab(head, [[cell(v, b) if b == g else r"\hspace*{2.2cm}" for b in bases] for v, g in zip(vals, given)], "rrrr")
    return task("number_table", "Zahlensysteme", "Jede Zeile der Tabelle zeigt eine natürliche Zahl in vier Zahlensystemen.", [part("a", pts, r"Vervollständigen Sie die folgende Tabelle:" + block(qu),
                "Die fehlenden Einträge:" + block(sol) + r"Zwischen Binär-, Oktal- und Hexadezimalsystem genügt das Zusammenfassen von drei bzw. vier Bits.",
                [("je Zeile richtige Umrechnung", 1.0)] * n, 4.0, "number_table")], {"rows": [{"value": v, "given": g} for v, g in zip(vals, given)]})


def number_base(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 4, "b": 2}, spec.get("points"))

    def make() -> Any:
        base = rng.choice((3, 5, 6, 7, 9, 11, 12))
        whole, tenth = rng.randint(base * base // 2 + 3, base * base * 3), rng.choice((1, 2, 3, 4, 6, 7, 8, 9))
        frac, seen, ds = Fraction(tenth, 10), [], []
        while frac and frac not in seen and len(seen) < 7:
            seen.append(frac)
            d, frac = divmod(frac * base, 1)
            ds.append(int(d))
        if frac and frac not in seen or len(ds) < 2:
            return None
        cut = seen.index(frac) if frac else len(ds)
        return base, whole, tenth, seen, ds, cut
    base, whole, tenth, seen, ds, cut = attempt(200, make, "number with a short period")
    x = whole + Fraction(tenth, 10)
    lines, n = [], whole
    while n:
        lines.append([f"${n} : {base} = {n // base}$", rf"Rest ${n % base}$"])
        n //= base
    mult = [[rf"${dec(f)} \cdot {base} = {dec(f * base)}$" if _finite(f) else "", f"Ziffer ${DIGITS[d]}$"] for f, d in zip(seen, ds)]
    pre, per = "".join(DIGITS[d] for d in ds[:cut]), "".join(DIGITS[d] for d in ds[cut:])
    res = f"{digits(whole, base)}{{,}}{pre}" + (rf"\overline{{{per}}}" if per else "")
    k = rng.choice((2, 3, 5))
    m = rng.randint(3, 4) if k < 5 else rng.randint(2, 3)
    y = rng.randrange(2 ** (k * m - 1), 2 ** (k * m))
    bits = digits(y, 2)
    hint = "" if 2 ** k <= 16 else r" Als Ziffern größer als 9 dienen die Buchstaben A, B, C, \dots"
    a = part("a", p["a"], rf"Konvertieren Sie die Dezimalzahl ${dec(x)}$ in das Zahlensystem zur Basis {base}. Wenden Sie für den Vorkomma- und den "
             r"Nachkommaanteil jeweils das passende Verfahren an; der Rechenweg muss erkennbar sein.",
             r"Vorkommaanteil durch fortgesetzte Division, Nachkommaanteil durch fortgesetzte Multiplikation:" +
             block(tab(["Division", ""], lines, "ll") + r"\qquad " + tab(["Multiplikation", ""], mult, "ll")) +
             ("Danach wiederholt sich ein Nachkommaanteil. " if per else "") + rf"Ergebnis: ${dec(x)} = ({res})_{{{base}}}$.",
             [("Vorkommaanteil", 1.5), ("Nachkommaanteil", 1.5), ("Ergebnis mit Periode", 1)], 5.0, "number_base")
    b = part("b", p["b"], rf"Übersetzen Sie die Binärzahl $({group(bits)})_2$ ohne Umweg über das Dezimalsystem in das Zahlensystem zur Basis ${2 ** k}$ "
             rf"und begründen Sie Ihr Vorgehen.{hint}",
             rf"Wegen $2^{{{k}}} = {2 ** k}$ entspricht jede Gruppe von {k} Bits (von rechts gebildet) genau einer Ziffer: "
             rf"$({group(bits, k)})_2 = ({digits(y, 2 ** k)})_{{{2 ** k}}}$.", [("Gruppenbildung mit Begründung", 1), ("Ergebnis", 1)], 2.5, "number_grouping")
    return task("number_base", "Zahlensysteme", "Zahlen werden zwischen verschiedenen Stellenwertsystemen umgerechnet.", [a, b], {"num": x.numerator, "den": x.denominator, "base": base, "bits": bits, "k": k})


def _finite(f: Fraction) -> bool:
    d = f.denominator
    for q in (2, 5):
        while d % q == 0:
            d //= q
    return d == 1


def _signed(v: int, n: int) -> list[str]:
    """Patterns of v as sign-magnitude, one's and two's complement; a dash when it cannot be represented."""
    top = 2 ** (n - 1)
    mag = digits(abs(v), 2, n) if abs(v) < top else None
    ones = None if mag is None else mag if v >= 0 else "".join("10"[int(c)] for c in mag)
    sign = None if mag is None else mag if v >= 0 else "1" + mag[1:]
    twos = digits(v % (2 ** n), 2, n) if -top <= v < top else None
    return ["--" if s is None else f"${s}$" for s in (sign, ones, twos)]


def signed_table(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 2, "b": 4}, spec.get("points"))
    n = rng.choice((5, 6))
    top = 2 ** (n - 1)
    lo, hi = -rng.choice((top // 2, top // 4, top // 2 + rng.randint(1, 3))), rng.choice((top // 2 - 1, top // 2, top // 4))
    bits = [next(k for k in range(2, 12) if hi < 2 ** (k - 1) and -lo < 2 ** (k - 1))] * 2 + \
        [next(k for k in range(2, 12) if hi < 2 ** (k - 1) and -lo <= 2 ** (k - 1))]
    vals = [-rng.randint(3, top - 2), rng.randint(3, top - 2), rng.choice((-top, -1)), -rng.randint(3, top - 2)][: 3 if p["b"] <= 4 else 4]
    vals = list(dict.fromkeys(vals))
    head = ["Dezimal", "Vorzeichenbit", "Einerkomplement", "Zweierkomplement"]
    a = part("a", p["a"], rf"Wie viele Bits werden in jeder der drei Darstellungen mindestens benötigt, um alle ganzen Zahlen von ${lo}$ bis ${hi}$ darzustellen?",
             "Mit $n$ Bits reichen Vorzeichenbitdarstellung und Einerkomplement von $-(2^{n-1}-1)$ bis $2^{n-1}-1$, das Zweierkomplement von $-2^{n-1}$ bis "
             "$2^{n-1}-1$." + block(tab(head[1:], [[f"${b}$" for b in bits]])), [("Zahlenbereiche", 1), ("Bitbreiten", 1)], 2.5, "value_range")
    b = part("b", p["b"], rf"Stellen Sie die folgenden Zahlen mit {n} Bits dar. Tragen Sie einen Strich ein, wenn die Zahl nicht darstellbar ist." +
             block(tab(head, [[f"${v}$", *[r"\hspace*{2cm}"] * 3] for v in vals])), "Die Bitmuster:" + block(tab(head, [[f"${v}$", *_signed(v, n)] for v in vals])),
             [("je Zeile", 1.0)] * len(vals), 3.5, "signed_table")
    return task("signed_table", "Darstellung ganzer Zahlen", r"Betrachtet werden die Vorzeichenbitdarstellung, das Einerkomplement und das Zweierkomplement.", [a, b],
                {"bits": n, "lo": lo, "hi": hi, "values": vals})


def complement_addition(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    pts = scale({"a": 6}, spec.get("points"))["a"]
    n, k = rng.choice((5, 6, 8)), 2 if pts <= 4 else 3
    top = 2 ** (n - 1)

    def pair(over: bool) -> tuple[int, int]:
        while True:
            x, y = rng.randint(-top + 1, top - 1), rng.randint(-top + 1, top - 1)
            if x * y != 0 and (not -top <= x + y < top) == over and (over or x * y < 0 or rng.random() < 0.3):
                return x, y
    flags = [True, False] + [rng.random() < 0.5] * (k - 2)
    rng.shuffle(flags)
    pairs = [pair(f) for f in flags]
    rows = []
    for x, y in pairs:
        s = (x + y) % 2 ** n
        rows.append([f"${x} {'+' if y >= 0 else '-'} {abs(y)}$", f"${digits(x % 2 ** n, 2, n)}$", f"${digits(y % 2 ** n, 2, n)}$", f"${digits(s, 2, n)}$",
                     "nein" if -top <= x + y < top else "ja", f"${s - 2 ** n if s >= top else s}$"])
    head = ["Rechnung", "1. Summand", "2. Summand", "Summe", "Überlauf", "Wert der Summe"]
    calc = ", ".join(r[0] for r in rows)
    return task("complement_addition", "Rechnen im Zweierkomplement", "Ganze Zahlen werden als Bitmuster fester Länge gespeichert und addiert.", [part("a", pts,
                rf"Führen Sie die Rechnungen {calc} im Zweierkomplement mit {n} Bits durch. Geben Sie die Bitmuster der Summanden und der Summe an und entscheiden "
                r"Sie jeweils, ob ein Überlauf entsteht.", "Eine Subtraktion ist die Addition der negierten Zahl; der Übertrag aus der höchsten Stelle entfällt." +
                block(tab(head, rows)) + rf"Ein Überlauf liegt genau dann vor, wenn beide Summanden das gleiche und die Summe das andere Vorzeichen hat; "
                rf"darstellbar sind die Zahlen von ${-top}$ bis ${top - 1}$.", [("je Rechnung Bitmuster, Summe, Überlauf", 1.0)] * k, 6.0, "complement_addition")],
                {"bits": n, "pairs": [list(q) for q in pairs]})


def _ieee(rng: random.Random) -> tuple[int, int, int]:
    """(sign, exponent field, fraction field) of a short single-precision number."""
    e = rng.randint(-3, 7)
    k = rng.randint(3, 6)
    return rng.randint(0, 1), e + 127, (rng.randrange(1, 2 ** k, 2)) << (23 - k)


def _ieee_value(s: int, c: int, f: int) -> Fraction:
    v = (1 + Fraction(f, 2 ** 23)) * (Fraction(2) ** (c - 127))
    return -v if s else v


IEEE = (r"Im Format IEEE 754 mit einfacher Genauigkeit folgen auf das Vorzeichenbit 8 Bits Charakteristik ($C = E + 127$) und 23 Bits Mantisse; die führende 1 der "
        r"normalisierten Mantisse wird nicht gespeichert.")


def ieee_decode(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    pts = scale({"a": 6}, spec.get("points"))["a"]

    def make() -> Any:
        s, c, f = _ieee(rng)
        w = s << 31 | c << 23 | f
        return None if ("ieee", w) in avoid else (s, c, f, w)
    s, c, f, w = attempt(100, make, "word")
    bits, m = digits(w, 2, 32), digits(f, 2, 23).rstrip("0")
    v = _ieee_value(s, c, f)
    hx = digits(w, 16, 8)
    return task("ieee_decode", "Gleitkommazahlen", IEEE, [part("a", pts, rf"Im Arbeitsspeicher steht das 32-Bit-Wort \texttt{{{' '.join(hx[i:i + 2] for i in range(0, 8, 2))}}} "
                r"(hexadezimal). Welche Dezimalzahl stellt es in diesem Format dar? Der Rechenweg muss erkennbar sein.",
                rf"Binär: ${bits[0]}\;{group(bits[1:9])}\;{bits[9:]}$." + block(tab(["Vorzeichen", "Charakteristik", "Exponent", "Mantisse"],
                [[f"${s}$", f"${c}$", f"${c - 127}$", f"$1{{,}}{m}_2$"]])) + rf"Wert: $(-1)^{{{s}}} \cdot 1{{,}}{m}_2 \cdot 2^{{{c - 127}}} = {dec(v)}$.",
                [("Bitfelder", 2), ("Exponent", 1.5), ("Mantisse", 1.5), ("Ergebnis", 1)], 5.0, "ieee_decode")], {"word": w})


def ieee_encode(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 6, "b": 2}, spec.get("points"))

    def make() -> Any:
        s, c, f = _ieee(rng)
        w = s << 31 | c << 23 | f
        v = _ieee_value(s, c, f)
        return None if ("ieee", w) in avoid or abs(v) < 2 else (s, c, f, w, v)
    s, c, f, w, v = attempt(200, make, "number")
    bits, e = digits(w, 2, 32), c - 127
    a = abs(v)
    whole, fr = a.numerator // a.denominator, a - a.numerator // a.denominator
    fb = ""
    while fr:
        d, fr = divmod(fr * 2, 1)
        fb += str(int(d))
    fixed = digits(whole, 2) + (f"{{,}}{fb}" if fb else "")
    pa = part("a", p["a"], rf"Stellen Sie die Dezimalzahl ${dec(v)}$ in diesem Format dar. Geben Sie das vollständige Bitmuster an; die Herleitung muss erkennbar sein.",
              rf"Binär: ${dec(a)} = {fixed}_2 = 1{{,}}{digits(f, 2, 23).rstrip('0')}_2 \cdot 2^{{{e}}}$. Charakteristik: ${e} + 127 = {c} = {digits(c, 2, 8)}_2$, Vorzeichenbit ${s}$." +
              block(tab(["Vorzeichen", "Charakteristik", "Mantisse"], [[f"${s}$", f"${bits[1:9]}$", f"${bits[9:]}$"]])),
              [("Umwandlung ins Binärsystem", 2), ("Normalisierung", 1), ("Charakteristik", 1.5), ("Bitmuster", 1.5)], 5.0, "ieee_encode")
    pb = part("b", p["b"], "Geben Sie das Bitmuster aus Teil a) hexadezimal an.", rf"Vier Bits ergeben eine Hexadezimalziffer: \texttt{{{digits(w, 16, 8)}}}.",
              [("Hexadezimalziffern", 1)], 1.5, "number_grouping", "a")
    return task("ieee_encode", "Gleitkommazahlen", IEEE, [pa, pb], {"num": v.numerator, "den": v.denominator})


def float_format(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = scale({"a": 2, "b": 3, "c": 3}, spec.get("points"))
    ce, cm = rng.choice(((3, 4), (4, 3), (4, 4), (4, 5), (3, 5)))
    bias = 2 ** (ce - 1) - rng.choice((0, 1))

    def val(s: int, c: int, m: int) -> Fraction:
        return Fraction(0) if c == 0 else (-1) ** s * (1 + Fraction(m, 2 ** cm)) * Fraction(2) ** (c - bias)
    s1, c1, m1 = rng.randint(0, 1), rng.randrange(1, 2 ** ce), rng.randrange(1, 2 ** cm)

    def pick() -> Any:
        s, c, m = rng.randint(0, 1), rng.randrange(bias, 2 ** ce), rng.randrange(1, 2 ** cm)
        return None if (c, m) == (c1, m1) else (s, c, m)
    s2, c2, m2 = attempt(60, pick, "second number")

    def pat(s: int, c: int, m: int) -> str:
        return rf"{s}\;{digits(c, 2, ce)}\;{digits(m, 2, cm)}"
    x = val(s2, c2, m2)
    big, small = val(0, 2 ** ce - 1, 2 ** cm - 1), val(0, 1, 0)
    intro = (rf"Ein Gleitkommaformat besteht aus einem Vorzeichenbit $V$, {ce} Bits Charakteristik $C$ und {cm} Bits Mantisse $M$ (in dieser Reihenfolge). Für $C > 0$ "
             rf"hat ein Bitmuster den Wert $(-1)^V \cdot 1{{,}}M \cdot 2^{{C - {bias}}}$; für $C = 0$ stellt es unabhängig von den übrigen Bits die Zahl 0 dar.")
    a = part("a", p["a"], rf"Welche Dezimalzahl stellt das Bitmuster ${pat(s1, c1, m1)}$ dar?",
             rf"$C = {c1}$, also $(-1)^{{{s1}}} \cdot 1{{,}}{digits(m1, 2, cm)}_2 \cdot 2^{{{c1 - bias}}} = {dec(val(s1, c1, m1))}$.", [("Charakteristik und Exponent", 1), ("Wert", 1)], 2.0,
             "float_decode")
    b = part("b", p["b"], "Geben Sie die größte und die kleinste positive darstellbare Zahl jeweils als Bitmuster und als Dezimalzahl an.",
             "Größte Zahl: alle Bits von Charakteristik und Mantisse gesetzt; kleinste positive Zahl: $C = 1$ und $M = 0$." +
             block(tab(["", "Bitmuster", "Wert"], [["größte", f"${pat(0, 2 ** ce - 1, 2 ** cm - 1)}$", f"${dec(big)}$"],
                                                    ["kleinste positive", f"${pat(0, 1, 0)}$", f"${dec(small)}$"]], "lcr")),
             [("größte Zahl", 1.5), ("kleinste positive Zahl", 1.5)], 3.0, "float_range")
    c = part("c", p["c"], rf"Stellen Sie die Zahl ${dec(x)}$ in diesem Format dar.", rf"$|{dec(x)}| = 1{{,}}{digits(m2, 2, cm)}_2 \cdot 2^{{{c2 - bias}}}$, also "
             rf"$C = {c2 - bias} + {bias} = {c2}$. Bitmuster: ${pat(s2, c2, m2)}$.", [("Normalisierung", 1), ("Charakteristik", 1), ("Bitmuster", 1)], 3.0, "float_encode")
    return task("float_format", "Gleitkommazahlen", intro, [a, b, c], {"ce": ce, "cm": cm, "bias": bias, "pattern": [s1, c1, m1], "num": x.numerator, "den": x.denominator})


def float_add(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    pts = scale({"a": 6}, spec.get("points"))["a"]
    ce, cm = rng.choice(((3, 4), (4, 4), (4, 5), (3, 5)))
    bias = 2 ** (ce - 1) - 1

    def make() -> Any:
        c1 = rng.randrange(bias - 1, 2 ** ce - 1)
        c2 = c1 - rng.randint(1, 3)
        m1, m2 = rng.randrange(1, 2 ** cm), rng.randrange(1, 2 ** cm)
        if c2 < 1:
            return None
        u, v = (2 ** cm + m1) << 3, (2 ** cm + m2) << 3 >> (c1 - c2)
        if ((2 ** cm + m2) << 3) % 2 ** (c1 - c2):
            return None
        s, c = u + v, c1
        up = s >= 2 ** (cm + 4)
        if up:
            s, c = Fraction(s, 2), c1 + 1
        m = Fraction(s, 8) - 2 ** cm
        return (c1, m1, c2, m2, c, int(m), up) if m.denominator == 1 and c < 2 ** ce else None
    c1, m1, c2, m2, c, m, up = attempt(4000, make, "pair of numbers")

    def pat(e: int, x: int) -> str:
        return rf"0\;{digits(e, 2, ce)}\;{digits(x, 2, cm)}"

    def val(e: int, x: int) -> Fraction:
        return (1 + Fraction(x, 2 ** cm)) * Fraction(2) ** (e - bias)
    k = c1 - c2
    low = digits(2 ** cm + m2, 2)
    shifted = "0{,}" + "0" * (k - 1) + low
    total = (Fraction(2 ** cm + m1, 2 ** cm) + Fraction(2 ** cm + m2, 2 ** (cm + k)))
    raw = digits(int(total * 2 ** (cm + k)), 2)
    raw = f"{raw[:-(cm + k)]}{{,}}{raw[-(cm + k):]}"
    first = (pat(c1, m1), pat(c2, m2)) if rng.random() < 0.5 else (pat(c2, m2), pat(c1, m1))
    intro = (rf"Ein Gleitkommaformat besteht aus einem Vorzeichenbit $V$, {ce} Bits Charakteristik $C$ und {cm} Bits Mantisse $M$ (in dieser Reihenfolge). Für $C > 0$ "
             rf"hat ein Bitmuster den Wert $(-1)^V \cdot 1{{,}}M \cdot 2^{{C - {bias}}}$.")
    norm = rf"Normalisieren: Das Komma rückt eine Stelle nach links, der Exponent steigt auf ${c - bias}$. " if up else "Die Summe ist bereits normalisiert. "
    return task("float_add", "Addition von Gleitkommazahlen", intro, [part("a", pts, rf"Addieren Sie die Zahlen mit den Bitmustern ${first[0]}$ und ${first[1]}$, ohne sie in das Dezimalsystem umzurechnen. Der Rechenweg muss "
                r"erkennbar sein; geben Sie das Bitmuster der Summe an.", rf"Größere Zahl: $1{{,}}{digits(m1, 2, cm)}_2 \cdot 2^{{{c1 - bias}}}$. Kleinere Zahl: $1{{,}}{digits(m2, 2, cm)}_2 \cdot 2^{{{c2 - bias}}} = "
                rf"{shifted}_2 \cdot 2^{{{c1 - bias}}}$. Summe der Mantissen: ${raw}_2$. {norm}Bitmuster der Summe: ${pat(c, m)}$. Probe: ${dec(val(c1, m1))} + {dec(val(c2, m2))} = {dec(val(c, m))}$.",
                [("Exponenten angleichen", 2), ("Mantissen addieren", 2), ("Normalisieren und Bitmuster", 2)], 6.0, "float_add")], {"ce": ce, "cm": cm, "bias": bias, "x": [c1, m1], "y": [c2, m2]})


BUILD = {f.__name__: f for f in (number_table, number_base, signed_table, complement_addition, ieee_decode, ieee_encode, float_format, float_add)}
