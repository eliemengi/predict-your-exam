"""Task families for context-free languages: CYK, normal form, grammar design, pushdown automata (empty stack), ambiguity
and the pumping lemma for context-free languages. Same contract as the other families: ``build`` constructs an instance
with claimed solutions, ``check`` validates the stored semantic objects with the independent algorithms of ``cfg_verify``.

Levels: *exact* where a decision procedure settles the claim; *bounded* where the language of a grammar or automaton is
compared with its description for every word up to a stated length (equivalence is undecidable); *template_certified*
for the proof family."""
from __future__ import annotations

import itertools
import random
from collections.abc import Callable
from typing import Any

from exampredict.capabilities import cfg as C
from exampredict.capabilities import cfg_verify as CV
from exampredict.capabilities.fa import words
from exampredict.capabilities.fam_automata import _scale, _split_rubric
from exampredict.capabilities.tasks import GenerationError, Notation, Part, TaskInstance, check_rubric, validation_record

VERSION = "1"
BOUND = 9
VARS = ("S", "A", "B", "C")


# --------------------------------------------------------------------------- helpers
def words_fingerprint(member: Callable[[str], bool], alphabet: tuple[str, ...], bound: int = 6) -> set:
    """Set of words up to ``bound`` modulo renaming of the alphabet and reversal (cosmetic variants are no novelty)."""
    ws = [w for w in words(alphabet, bound, 1) if member(w)]              # the empty word is a cosmetic difference
    out = set()
    for perm in itertools.permutations(range(len(alphabet))):
        ren = {a: str(perm[i]) for i, a in enumerate(alphabet)}
        ys = ["".join(ren[c] for c in w) for w in ws]
        out |= {("words", len(alphabet), bound, tuple(sorted(ys))), ("words", len(alphabet), bound, tuple(sorted(y[::-1] for y in ys)))}
    return out


def grammar_fingerprint(g: C.CFG) -> set:
    lang = CV.language(g, 6)[g.start]
    return words_fingerprint(lambda w: w in lang, g.terminals)


def _new(member: Callable[[str], bool], alphabet: tuple[str, ...], avoid: set) -> bool:
    return not (words_fingerprint(member, alphabet) & avoid)


def _rubrics(ti: TaskInstance) -> list[dict[str, Any]]:
    out = []
    for p in ti.parts:
        rb = check_rubric(p)
        out.append({"check": f"rubric part {p.label}", "ok": not rb, "problems": rb})
    return out


def _ok(name: str, probs: list[str], **kw: Any) -> dict[str, Any]:
    return {"check": name, "ok": not probs, "problems": probs, **kw}


def _part(label: str, pts: int, prompt: str, sol: str, rub: list[tuple[str, float]], cm: float, method: str,
          dep: list[str] | None = None) -> Part:
    return Part(label, pts, prompt, sol, _split_rubric(pts, rub), cm, method, depends_on=dep or [])


def random_cnf(rng: random.Random, terminals: tuple[str, ...], n_vars: int = 3) -> C.CFG:
    vs = VARS[:n_vars]
    rules: set[C.Rule] = {(v, (rng.choice(terminals),)) for v in vs[1:]}
    if rng.random() < 0.3:
        rules.add(("S", (rng.choice(terminals),)))
    for v in vs:
        for _ in range(2 if v == "S" else rng.choice((1, 1, 2))):
            rules.add((v, (rng.choice(vs), rng.choice(vs))))
    return C.CFG(vs, terminals, "S", tuple(sorted(rules, key=lambda r: (vs.index(r[0]), -len(r[1]), r[1]))))


def _useful(g: C.CFG) -> bool:
    lang = CV.language(g, 5)
    if any(not lang[v] for v in g.variables):
        return False
    reach = {g.start}
    for _ in g.variables:
        reach |= {x for a, r in g.rules if a in reach for x in r if x in g.variables}
    return reach == set(g.variables)


def _good_table(t: dict[tuple[int, int], frozenset[str]], n: int) -> bool:
    upper = [t[i, d] for (i, d) in t if d > 0]
    empty = sum(not c for c in upper)
    return 1 <= empty <= len(upper) // 2 and len({c for c in upper if c}) >= 3 and max(len(c) for c in upper) <= 3


# =========================================================================== CYK (with or without automaton)
def _cyk_grammar(rng: random.Random, nt: Notation, avoid: set, want: tuple[bool, ...], length: tuple[int, ...]
                 ) -> tuple[C.CFG, list[str]]:
    ter = tuple(rng.choice((nt.alphabet_letters, nt.alphabet_binary)))
    for _ in range(4000):
        g = random_cnf(rng, ter, rng.choice((3, 3, 4)))
        if not _useful(g):
            continue
        picks: list[str] = []
        for w_in in want:
            cand = ["".join(rng.choice(ter) for _ in range(rng.choice(length))) for _ in range(40)]
            for w in cand:
                if w in picks or len(set(w)) < 2:
                    continue
                t = C.cyk(g, w)
                if ("S" in t[1, len(w) - 1]) == w_in and _good_table(t, len(w)):
                    picks.append(w)
                    break
            else:
                break
        if len(picks) == len(want) and _new(lambda w, s=CV.language(g, 6)["S"]: w in s, ter, avoid):
            return g, picks
    raise GenerationError("no grammar for the CYK task")


def _cyk_solution(g: C.CFG, w: str) -> str:
    t = C.cyk(g, w)
    n, yes = len(w), "S" in t[1, len(w) - 1]
    return (r"Tabelle der Mengen $T_i^{d}$ (Variablen, aus denen $x_i\ldots x_{i+d}$ ableitbar ist):\par\smallskip " +
            C.cyk_table_tex(t, w, g.variables) + rf"\par\smallskip Die Startvariable $S$ liegt " +
            ("" if yes else r"\emph{nicht} ") + rf"in $T_1^{{{n - 1}}}$, also ist ${w} " + (r"\in" if yes else r"\notin") + " L(G)$.")


_CYK_PROMPT = (r"Entscheiden Sie mit dem CYK-Algorithmus, ob das Wort ${w}$ in $L(G)$ liegt. Geben Sie die vollständige "
               r"Tabelle und Ihre Schlussfolgerung an.")


def build_cyk(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    g, ws = _cyk_grammar(rng, nt, avoid, tuple(rng.sample((True, False), 2)), (4, 5))
    pts = _scale({"a": 5, "b": 5}, spec.get("points"))
    parts = [_part(x, pts[x], _CYK_PROMPT.replace("{w}", w), _cyk_solution(g, w),
                   [("Zeile $d=0$ korrekt", 1), ("weitere Zeilen korrekt", 3), ("Schluss aus dem Startsymbol", 1)], 5.0, "cyk_table")
             for x, w in zip("ab", ws)]
    sem = {"grammar": g.to_dict(), "words": ws, "tables": [_table_dict(C.cyk(g, w)) for w in ws]}
    return TaskInstance("cyk_table", VERSION, "CYK-Algorithmus", "Gegeben sei die kontextfreie Grammatik " + C.grammar_tex(g), parts, sem)


def _table_dict(t: dict[tuple[int, int], frozenset[str]]) -> list[list[Any]]:
    return [[i, d, sorted(c)] for (i, d), c in sorted(t.items())]


def _table_problems(g: C.CFG, w: str, table: list[list[Any]], text: str) -> list[str]:
    sp, n = CV.spans(g, w), len(w)
    got = {(i, d): set(c) for i, d, c in table}
    bad = [f"cell {k}" for k in {(i, d) for d in range(n) for i in range(1, n - d + 1)} | set(got)
           if got.get(k) != sp.get((k[0] - 1, k[0] + k[1]))]
    yes = g.start in sp[0, n]
    if (r"\notin L(G)" in text) == yes or C.cyk_table_tex({k: frozenset(v) for k, v in got.items()}, w, g.variables) not in text:
        bad.append("solution text does not show the table or the wrong conclusion")
    return bad


def check_cyk(ti: TaskInstance) -> dict:
    s = ti.semantic
    g = C.from_dict(s["grammar"])
    ch = [_ok("grammar shown, in normal form", [] if g.is_cnf() and C.grammar_tex(g) in ti.intro else ["statement"])]
    ch += [_ok(f"CYK table of word {k + 1} against span fixed point", _table_problems(g, w, t, p.solution) +
               ([] if f"${w}$" in p.prompt else ["word"])) for k, (w, t, p) in enumerate(zip(s["words"], s["tables"], ti.parts))]
    return validation_record("exact", ch + _rubrics(ti))


def _derivation_tex(forms: list[tuple[str, ...]]) -> str:
    fs = [C.form_tex(f) for f in forms]
    lines = [r" \Rightarrow ".join(fs[i:i + 6]) for i in range(0, len(fs), 6)]
    return r"\begin{align*} & " + r"\\ & \Rightarrow ".join(lines) + r" \end{align*}"


_PDA_PROMPT = (r"Leiten Sie aus $G$ einen (nichtdeterministischen) Kellerautomaten $M$ her, der mit leerem Keller akzeptiert "
               r"und für den $N(M) = L(G)$ gilt.")
_RUN_PROMPT = (r"Dokumentieren Sie eine erfolgreiche Folge von Konfigurationsübergängen, mit der $M$ das Wort ${w}$ akzeptiert.")
_DER_PROMPT = r"Geben Sie für das Wort ${w}$ eine Linksableitung mit Ihrer Grammatik an."


def _pda_solution(g: C.CFG, m: C.PDA) -> str:
    return (r"Ein Zustand genügt: $M = (\{z\}, \Sigma, V \cup \Sigma, \delta, z, S)$ mit dem Startsymbol als unterstem Kellerzeichen. "
            r"Zu jeder Regel $A \to \alpha$ gehört ein $\varepsilon$-Übergang, der $A$ durch $\alpha$ ersetzt, zu jedem $a \in \Sigma$ ein "
            r"lesender Übergang, der $a$ vom Keller entfernt (oberstes Kellerzeichen links):" + C.delta_tex(m))


def build_cyk_pda(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    for _ in range(60):
        g, (w,) = _cyk_grammar(rng, nt, avoid, (True,), (4, 5))
        m = C.one_state_pda(g)
        forms, run = C.leftmost(g, w), C.accepting_run(m, w)
        if forms and run:
            break
    else:
        raise GenerationError("no accepting run")
    pts = _scale({"a": 5, "b": 2, "c": 5, "d": 4}, spec.get("points"))
    parts = [_part("a", pts["a"], _CYK_PROMPT.replace("{w}", w), _cyk_solution(g, w),
                   [("Zeile $d=0$ korrekt", 1), ("weitere Zeilen korrekt", 3), ("Schluss aus dem Startsymbol", 1)], 5.0, "cyk_table"),
             _part("b", pts["b"], r"Geben Sie eine Linksableitung für ${w}$ in $G$ an.".replace("{w}", w), _derivation_tex(forms),
                   [("jeder Schritt wendet eine Regel auf die linke Variable an", 1)], 2.5, "leftmost_derivation"),
             _part("c", pts["c"], _PDA_PROMPT, _pda_solution(g, m),
                   [("Startsituation und Kelleralphabet", 1), (r"$\varepsilon$-Übergänge zu allen Regeln", 3), ("lesende Übergänge", 1)],
                   5.0, "pda_construct"),
             _part("d", pts["d"], _RUN_PROMPT.replace("{w}", w), r"Die Folge entspricht der Linksableitung:" + C.run_tex(run),
                   [("Startkonfiguration und leerer Keller am Ende", 1), ("Übergänge korrekt", 3)], 5.0, "pda_configurations", ["c"])]
    sem = {"grammar": g.to_dict(), "words": [w], "tables": [_table_dict(C.cyk(g, w))], "derivation": [list(f) for f in forms],
           "pda": m.to_dict(), "run": [[q, r, list(s)] for q, r, s in run]}
    return TaskInstance("cyk_pda", VERSION, "CYK-Algorithmus und Kellerautomat",
                        "Gegeben sei die kontextfreie Grammatik " + C.grammar_tex(g), parts, sem)


def _run_checks(g: C.CFG, s: dict[str, Any], ti: TaskInstance, w: str, der: str, pda: str, conf: str) -> list[dict[str, Any]]:
    m, sol = C.pda_from_dict(s["pda"]), {p.label: p.solution for p in ti.parts}
    forms, run = [tuple(f) for f in s["derivation"]], s["run"]
    r2 = [(q, r, tuple(st)) for q, r, st in run]
    return [_ok("leftmost derivation", CV.leftmost_problems(g, forms, w) + ([] if _derivation_tex(forms) in sol[der] else ["text"])),
            _ok("one-state automaton matches the rules", CV.grammar_pda_problems(g, m) + ([] if C.delta_tex(m) in sol[pda] else ["text"])),
            _ok("accepting run", CV.run_problems(m, run, w) + ([] if C.run_tex(r2) in sol[conf] else ["text"]))]


def check_cyk_pda(ti: TaskInstance) -> dict:
    s = ti.semantic
    g, w = C.from_dict(s["grammar"]), s["words"][0]
    ch = [_ok("grammar shown, in normal form", [] if g.is_cnf() and C.grammar_tex(g) in ti.intro else ["statement"]),
          _ok("CYK table against span fixed point", _table_problems(g, w, s["tables"][0], ti.parts[0].solution)),
          *_run_checks(g, s, ti, w, "b", "c", "d")]
    return validation_record("exact", ch + _rubrics(ti))


# =========================================================================== normal form
def build_cnf(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    ter = tuple(nt.alphabet_letters)
    a, b = ter
    for _ in range(3000):
        rules = {("S", tuple(rng.choice(([a, "S", b], [a, "A", b], ["A", "S", b], [a, "B", "A"], [b, "S", "A"]))))}
        rules.add(("S", tuple(rng.choice((["A"], ["B"], ["A", "B"], [a, "B"])))))
        rules.add(("A", tuple(rng.choice(([a, "A"], ["A", b], [b, "B", a], ["B"])))))
        rules.add(("A", tuple(rng.choice(([a], [b], [a, b])))))
        rules.add(("B", tuple(rng.choice(([b, "B"], [b, "A"], ["B", a], [b, "B", "B"])))))
        rules.add(("B", tuple(rng.choice(([b], [a], [b, a])))))
        g = C.CFG(("S", "A", "B"), ter, "S", tuple(sorted(rules, key=lambda r: ("SAB".index(r[0]), -len(r[1]), r[1]))))
        units = sum(len(r) == 1 and r[0] in g.variables for _, r in g.rules)
        if units not in (1, 2) or max(len(r) for _, r in g.rules) < 3 or not _useful(g):
            continue
        try:
            st = C.to_cnf(g)
        except C.GrammarError:
            continue
        n_new = len(st["cnf"].variables) - 3
        lang = CV.language(g, 6)["S"]
        if n_new <= 5 and len(st["cnf"].rules) <= 16 and 4 <= len(lang) and _new(lambda w: w in lang, ter, avoid):
            break
    else:
        raise GenerationError("no grammar for the normal form")
    pts = _scale({"a": 8}, spec.get("points"))
    sol = (r"(1) Kettenregeln ersetzen (jede Kette $A \to B$ durch die Regeln von $B$):\[" + C.rules_tex(st["no_units"]) +
           r"\](2) In Regeln der Länge $\geq 2$ jedes Terminal $x$ durch eine neue Variable $X_x$ mit $X_x \to x$ ersetzen:\[" +
           _wrap(C.rules_tex(st["terminals"])) + r"\](3) Regeln mit mehr als zwei Variablen mit neuen Variablen aufteilen:\[" +
           _wrap(C.rules_tex(st["cnf"])) + r"\]Alle Regeln haben jetzt die Form $A \to BC$ oder $A \to a$.")
    part = _part("a", pts["a"], r"Überführen Sie $G$ in eine äquivalente Grammatik in Chomsky-Normalform. Geben Sie die Zwischenschritte an.",
                 sol, [("Kettenregeln korrekt entfernt", 3), ("Terminale in langen Regeln ersetzt", 2), ("lange Regeln aufgeteilt", 3)],
                 9.0, "cnf_convert")
    return TaskInstance("cfg_to_cnf", VERSION, "Chomsky-Normalform", "Gegeben sei die kontextfreie Grammatik " + C.grammar_tex(g),
                        [part], {"grammar": g.to_dict(), "cnf": st["cnf"].to_dict()})


def _wrap(tex: str, per: int = 4) -> str:
    rows = tex.split(r",\quad ")
    if len(rows) <= per:
        return tex
    return r"\begin{gathered}" + r",\\ ".join(r",\quad ".join(rows[i:i + per]) for i in range(0, len(rows), per)) + r"\end{gathered}"


def check_cnf(ti: TaskInstance) -> dict:
    g, c = C.from_dict(ti.semantic["grammar"]), C.from_dict(ti.semantic["cnf"])
    x, y = CV.language(g, 8)["S"], CV.language(c, 8)["S"]
    ch = [_ok("grammar shown", [] if C.grammar_tex(g) in ti.intro else ["statement"]),
          _ok("normal form; unfolding the new variables returns the rules without chains", CV.cnf_problems(g, c)),
          _ok("same words up to length 8", [] if x == y else [f"{sorted(x ^ y)[:3]}"], level="bounded"),
          _ok("solution shows the normal form", [] if _wrap(C.rules_tex(c)) in ti.parts[0].solution else ["text"])]
    return validation_record("exact", ch + _rubrics(ti))


# =========================================================================== language templates
def _blocks(w: str, letters: str) -> list[int] | None:
    """Block lengths of w = l1^* l2^* … (None if the letters are out of order)."""
    i, out = 0, []
    for c in letters:
        j = i
        while j < len(w) and w[j] == c:
            j += 1
        out.append(j - i)
        i = j
    return out if i == len(w) else None


def _swap(w: str, a: str, b: str) -> str:
    return w.translate(str.maketrans({a: b, b: a}))


def language_spec(kind: str, k: int, m: int, letters: tuple[str, ...]) -> dict[str, Any]:
    """tex description, member predicate, grammar and example word of one template language."""
    a, b = letters[0], letters[1]
    c = letters[2] if len(letters) > 2 else ""
    e = (lambda n: "" if n == 1 else str(n))
    pw = (lambda x, t: x if t == "1" else f"{x}^{{{t}}}")
    if kind == "power":            # a^n b^(kn+m), n >= 1
        tex = rf"\{{ {a}^n {pw(b, e(k) + 'n' + (f'+{m}' if m else ''))} \mid n \in \mathbb{{N}}, n \geq 1 \}}"
        rules = [("S", a + "S" + b * k), ("S", a + b * (k + m))]
        return dict(tex=tex, ab=(a, b), rules=rules, word=a * 2 + b * (2 * k + m),
                    member=lambda w: (x := _blocks(w, a + b)) is not None and x[0] >= 1 and x[1] == k * x[0] + m)
    if kind == "less":             # a^i b^j with j >= k*i + m, i >= 1
        tex = rf"\{{ {a}^i {b}^j \mid i \geq 1,\ j \geq {e(k)}i{f'+{m}' if m else ''} \}}"
        rules = [("S", a + "S" + b * k), ("S", "S" + b), ("S", a + b * (k + m))]
        rules = [("S", a + "S" + b * k), ("S", a + b * k + "T" if m == 1 else a + b * (k + m - 1) + "T"), ("T", b + "T"), ("T", b)]
        return dict(tex=tex, ab=(a, b), rules=rules, word=a * 2 + b * (2 * k + m + 1),
                    member=lambda w: (x := _blocks(w, a + b)) is not None and x[0] >= 1 and x[1] >= k * x[0] + m)
    if kind == "sum_outer":        # a^i b^j c^(k i + m j)
        tex = rf"\{{ {a}^i {b}^j {c}^{{{e(k)}i+{e(m)}j}} \mid i, j \geq 1 \}}"
        rules = [("S", a + "S" + c * k), ("S", a + "T" + c * k), ("T", b + "T" + c * m), ("T", b + c * m)]
        return dict(tex=tex, ab=(a, b, c), rules=rules, word=a + b * 2 + c * (k + 2 * m),
                    member=lambda w: (x := _blocks(w, a + b + c)) is not None and x[0] >= 1 and x[1] >= 1 and x[2] == k * x[0] + m * x[1])
    if kind == "sum_middle":       # a^i b^(k i + m j) c^j
        tex = rf"\{{ {a}^i {b}^{{{e(k)}i+{e(m)}j}} {c}^j \mid i, j \geq 1 \}}"
        rules = [("S", "AC"), ("A", a + "A" + b * k), ("A", a + b * k), ("C", b * m + "C" + c), ("C", b * m + c)]
        return dict(tex=tex, ab=(a, b, c), rules=rules, word=a + b * (k + m) + c,
                    member=lambda w: (x := _blocks(w, a + b + c)) is not None and x[0] >= 1 and x[2] >= 1 and x[1] == k * x[0] + m * x[2])
    if kind == "middle":           # a^n c^j b^(k n), j >= m
        tex = rf"\{{ {a}^n {c}^j {pw(b, e(k) + 'n')} \mid n \geq 1,\ j \geq {m} \}}"
        rules = [("S", a + "S" + b * k), ("S", a + "C" + b * k), ("C", c + "C"), ("C", c * m)]
        return dict(tex=tex, ab=(a, b, c), rules=rules, word=a * 2 + c * m + b * (2 * k),
                    member=lambda w: (x := _blocks(w, a + c + b)) is not None and x[0] >= 1 and x[1] >= m and x[2] == k * x[0])
    if kind == "mirror":           # u c^m h(u)^R, h swaps the letters; |u| >= 1
        tex = (rf"\{{ u\,{pw(c, str(m))}\,\overline{{u}}^R \mid u \in \{{{a},{b}\}}^+ \}}")
        rules = [("S", a + "S" + b), ("S", b + "S" + a), ("S", a + c * m + b), ("S", b + c * m + a)]
        return dict(tex=tex, ab=(a, b, c), rules=rules, word=a + a + b + c * m + a + b + b,
                    member=lambda w: (h := (len(w) - m) // 2) >= 1 and len(w) == 2 * h + m and w[h:h + m] == c * m
                    and not set(w[:h] + w[h + m:]) & {c} and w[h + m:] == _swap(w[:h], a, b)[::-1])
    raise ValueError(kind)


KINDS: dict[str, list[tuple[int, int]]] = {
    "power": [(k, m) for k in (1, 2, 3) for m in (0, 1, 2)], "less": [(k, m) for k in (1, 2) for m in (1, 2)],
    "sum_outer": [(1, 1), (1, 2), (2, 1)], "sum_middle": [(1, 1), (1, 2), (2, 1)],
    "middle": [(k, m) for k in (1, 2, 3) for m in (1, 2)], "mirror": [(1, 1), (1, 2)]}


def _pick(rng: random.Random, nt: Notation, avoid: set, kinds: tuple[str, ...]) -> dict[str, Any]:
    pool = [(kd, k, m) for kd in kinds for k, m in KINDS[kd]]
    rng.shuffle(pool)
    letters = (*nt.alphabet_letters, next(x for x in "cde" if x not in nt.alphabet_letters))
    for kd, k, m in pool:
        s = language_spec(kd, k, m, letters)
        if _new(s["member"], s["ab"], avoid):
            return {"kind": kd, "k": k, "m": m, "letters": list(letters)}
    raise GenerationError("every template language is already used")


def _spec(p: dict[str, Any]) -> tuple[dict[str, Any], C.CFG]:
    s = language_spec(p["kind"], p["k"], p["m"], tuple(p["letters"]))
    return s, C.make(s["rules"], s["ab"])


def _lang_intro(s: dict[str, Any], kind: str) -> str:
    extra = ""
    if kind == "mirror":
        a, b = s["ab"][:2]
        extra = (rf" Dabei entsteht $\overline{{u}}$ aus $u$, indem jedes ${a}$ durch ${b}$ und jedes ${b}$ durch ${a}$ ersetzt wird, und "
                 r"$x^R$ ist das gespiegelte Wort $x$.")
    return rf"Betrachten Sie über dem Alphabet $\Sigma := \{{{', '.join(s['ab'])}\}}$ die Sprache \[L := {s['tex']}.\]" + extra


def _grammar_solution(g: C.CFG) -> str:
    vs = ", ".join(g.variables)
    return (rf"Zum Beispiel $G = (\{{{vs}\}}, \Sigma, P, S)$ mit \[{C.rules_tex(g)}.\] Jede Regelanwendung erzeugt die zusammengehörigen "
            r"Symbole gleichzeitig; dadurch bleibt die geforderte Beziehung erhalten, und alle Wörter aus $L$ sind erreichbar.")


def _bounded(g: C.CFG, s: dict[str, Any]) -> dict[str, Any]:
    bound = BOUND if len(g.terminals) == 2 else 8
    ok, cx, n = CV.compare(g, s["member"], bound)
    return _ok(f"grammar and description agree on all {n} words up to length {bound}", [] if ok else [f"differs at {cx!r}"], level="bounded")


def build_design(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = _pick(rng, nt, avoid, tuple(KINDS))
    s, g = _spec(p)
    w, m = s["word"], None
    m = C.one_state_pda(g)
    forms, run = C.leftmost(g, w), C.accepting_run(m, w)
    if not forms or not run:
        raise GenerationError("no derivation for the example word")
    pts = _scale({"a": 5, "b": 2, "c": 4, "d": 4}, spec.get("points"))
    parts = [_part("a", pts["a"], r"Geben Sie eine kontextfreie Grammatik $G$ mit $L(G) = L$ an.", _grammar_solution(g),
                   [("erzeugt nur Wörter aus $L$", 2), ("erzeugt alle Wörter aus $L$", 2), ("kontextfreie Form", 1)], 5.0, "cfg_design"),
             _part("b", pts["b"], _DER_PROMPT.replace("{w}", w), "Mit der Grammatik aus a):" + _derivation_tex(forms),
                   [("jeder Schritt wendet eine Regel auf die linke Variable an", 1)], 2.5, "leftmost_derivation", ["a"]),
             _part("c", pts["c"], _PDA_PROMPT, _pda_solution(g, m),
                   [("Startsituation und Kelleralphabet", 1), (r"$\varepsilon$-Übergänge zu allen Regeln", 2), ("lesende Übergänge", 1)],
                   5.0, "pda_construct", ["a"]),
             _part("d", pts["d"], _RUN_PROMPT.replace("{w}", w), "Mit dem Automaten aus c):" + C.run_tex(run),
                   [("Startkonfiguration und leerer Keller am Ende", 1), ("Übergänge korrekt", 3)], 5.0, "pda_configurations", ["c"])]
    sem = {"language": p, "grammar": g.to_dict(), "word": w, "derivation": [list(f) for f in forms], "pda": m.to_dict(),
           "run": [[q, r, list(st)] for q, r, st in run]}
    return TaskInstance("cfg_design_pda", VERSION, "Kontextfreie Grammatik und Kellerautomat", _lang_intro(s, p["kind"]), parts, sem)


def check_design(ti: TaskInstance) -> dict:
    sem = ti.semantic
    s, _ = _spec(sem["language"])
    g, w = C.from_dict(sem["grammar"]), sem["word"]
    ch = [_ok("language shown, example word is a member", [] if s["tex"] in ti.intro and s["member"](w) and
              all(w in p.prompt for p in (ti.parts[1], ti.parts[3])) else ["statement"]), _bounded(g, s),
          _ok("solution shows the grammar", [] if C.rules_tex(g) in ti.parts[0].solution else ["text"]),
          *_run_checks(g, sem, ti, w, "b", "c", "d")]
    rec = validation_record("bounded", ch + _rubrics(ti))
    rec["limitations"] = "The grammar is compared with the description for all words up to the stated length only."
    return rec


# =========================================================================== deterministic pushdown automaton
def _dpda(p: dict[str, Any]) -> C.PDA:
    a, b, c = p["letters"]
    k, m = p["k"], p["m"]
    d: list[tuple[str, str, str, str, tuple[str, ...]]] = []
    if p["kind"] == "power":       # k symbols per a; m further b are kept below
        d += [("z0", a, "#", "z1", ("A",) * (k + m)), ("z1", a, "A", "z1", ("A",) * (k + 1)), ("z1", b, "A", "z2", ()),
              ("z2", b, "A", "z2", ())]
        return C.PDA(("z0", "z1", "z2"), (a, b), ("A", "#"), tuple(d), "z0", "#")
    if p["kind"] == "middle":
        d += [("z0", a, "#", "z1", ("A",) * k), ("z1", a, "A", "z1", ("A",) * (k + 1))]
        qs = ["z1", *[f"z{i + 2}" for i in range(m)]]
        d += [(q, c, "A", t, ("A",)) for q, t in zip(qs, qs[1:])] + [(qs[-1], c, "A", qs[-1], ("A",))]
        end = f"z{m + 2}"
        d += [(qs[-1], b, "A", end, ()), (end, b, "A", end, ())]
        return C.PDA(("z0", *qs, end), (a, b, c), ("A", "#"), tuple(d), "z0", "#")
    d += [("z0", a, "#", "z1", ("A",)), ("z0", b, "#", "z1", ("B",))]
    d += [("z1", x, y, "z1", (s, y)) for x, s in ((a, "A"), (b, "B")) for y in ("A", "B")]
    qs = ["z1", *[f"z{i + 2}" for i in range(m)]]
    d += [(q, c, y, t, (y,)) for q, t in zip(qs, qs[1:]) for y in ("A", "B")]
    d += [(qs[-1], b, "A", qs[-1], ()), (qs[-1], a, "B", qs[-1], ())]
    return C.PDA(("z0", *qs), (a, b, c), ("A", "B", "#"), tuple(d), "z0", "#")


_DPDA_IDEA = {"power": "Für jedes ${a}$ wird die passende Anzahl Zeichen $A$ gekellert{fix}, jedes "
                       "${b}$ entfernt ein $A$; nach dem ersten ${b}$ ist kein ${a}$ mehr erlaubt.",
              "middle": "Für jedes ${a}$ werden so viele $A$ gekellert, wie später ${b}$ folgen müssen; die ${c}$ lassen den Keller "
                        "unverändert und werden nur in den Zuständen gezählt; jedes ${b}$ entfernt ein $A$.",
              "mirror": "Bis zum ersten ${c}$ wird für ${a}$ ein $A$ und für ${b}$ ein $B$ gekellert. Danach muss bei oberstem $A$ ein ${b}$ und bei "
                        "oberstem $B$ ein ${a}$ gelesen werden; das Zeichen wird entfernt."}


def _idea(p: dict[str, Any]) -> str:
    t = _DPDA_IDEA[p["kind"]].replace("{fix}", " (beim ersten ${a}$ zusätzlich der feste Anteil)" if p["m"] else "")
    for n, x in zip("abc", p["letters"]):
        t = t.replace("{" + n + "}", x)
    return t


def build_dpda(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    p = _pick(rng, nt, avoid, ("power", "middle", "mirror"))
    s, _ = _spec(p)
    m = _dpda(p)
    run = C.accepting_run(m, s["word"])
    if run is None:
        raise GenerationError("no accepting run")
    pts = _scale({"a": 8, "b": 3}, spec.get("points"))
    zs = ", ".join(C._state(q) for q in m.states)
    gam = ", ".join(r"\#" if x == "#" else x for x in m.stack)
    parts = [_part("a", pts["a"], r"Geben Sie einen \emph{deterministischen} Kellerautomaten $M$ an, der mit leerem Keller akzeptiert und "
                   r"$N(M) = L$ erfüllt. Erläutern Sie kurz die Arbeitsweise.",
                   _idea(p) + rf" $M = (\{{{zs}\}}, \Sigma, \{{{gam}\}}, \delta, z_0, \#)$ mit (oberstes Kellerzeichen links)" + C.delta_tex(m) +
                   r"Zu jeder Kombination aus Zustand, Eingabezeichen und oberstem Kellerzeichen gibt es höchstens einen Übergang und "
                   r"keine $\varepsilon$-Übergänge; $M$ ist also deterministisch.",
                   [("Kellern der ersten Hälfte", 3), ("Zustandswechsel und Abbau des Kellers", 3), ("deterministisch, leerer Keller am Ende", 2)],
                   9.0, "dpda_construct"),
             _part("b", pts["b"], _RUN_PROMPT.replace("{w}", s["word"]), C.run_tex(run),
                   [("Startkonfiguration und leerer Keller am Ende", 1), ("Übergänge korrekt", 2)], 4.0, "pda_configurations", ["a"])]
    sem = {"language": p, "pda": m.to_dict(), "word": s["word"], "run": [[q, r, list(st)] for q, r, st in run]}
    return TaskInstance("dpda_design", VERSION, "Deterministischer Kellerautomat", _lang_intro(s, p["kind"]), parts, sem)


def check_dpda(ti: TaskInstance) -> dict:
    sem = ti.semantic
    s, _ = _spec(sem["language"])
    m, w = C.pda_from_dict(sem["pda"]), sem["word"]
    bound = BOUND if len(s["ab"]) == 2 else 8
    bad = next((x for x in words(s["ab"], bound) if CV.accepts(m, x, slack=2 * bound) != bool(s["member"](x))), None)
    r2 = [(q, r, tuple(st)) for q, r, st in sem["run"]]
    ch = [_ok("language and word shown", [] if s["tex"] in ti.intro and w in ti.parts[1].prompt and s["member"](w) else ["statement"]),
          _ok("deterministic", [str(x) for x in CV.conflicts(m)]),
          _ok(f"automaton and description agree on all words up to length {bound}", [] if bad is None else [f"differs at {bad!r}"], level="bounded"),
          _ok("accepting run", CV.run_problems(m, sem["run"], w)),
          _ok("solution shows automaton and run", [] if C.delta_tex(m) in ti.parts[0].solution and C.run_tex(r2) in ti.parts[1].solution else ["text"])]
    rec = validation_record("bounded", ch + _rubrics(ti))
    rec["limitations"] = "The automaton is compared with the description for all words up to the stated length only."
    return rec


# =========================================================================== ambiguity
def build_ambiguity(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    ter = tuple(nt.alphabet_letters)
    for _ in range(3000):
        rules = [("S", tuple(rng.choice(("SS", "aS", "Sb", "aSb", "SA", "AS", "bSa", "ASb", "Sa", "bS")))) for _ in range(2)]
        rules += [("S", tuple(rng.choice(("a", "b", "ab", "A")))), ("A", tuple(rng.choice(("a", "ab", "b", "aA", "bA"))))]
        rules += [("A", tuple(rng.choice(("a", "b"))))]
        rs = {(v, tuple({"a": ter[0], "b": ter[1]}.get(x, x) for x in r)) for v, r in rules}
        g = C.CFG(("S", "A"), ter, "S", tuple(sorted(rs, key=lambda r: ("SA".index(r[0]), -len(r[1]), r[1]))))
        if len(g.of("S")) < 3 or any(r == ("S",) for _, r in g.rules) or not _useful(g):
            continue
        hit = next(((w, ds) for w in sorted(CV.language(g, 5)["S"], key=lambda w: (len(w), w)) if len(w) >= 3
                    and len(ds := _all_leftmost(g, w, 2)) == 2), None)
        lang = CV.language(g, 6)["S"]
        if hit and max(map(len, hit[1])) <= 7 and _new(lambda w: w in lang, ter, avoid):
            break
    else:
        raise GenerationError("no ambiguous grammar")
    w, ds = hit
    pts = _scale({"a": 5}, spec.get("points"))
    part = _part("a", pts["a"], r"Zeigen Sie, dass $G$ mehrdeutig ist, indem Sie ein geeignetes Wort mit zwei verschiedenen Linksableitungen angeben.",
                 rf"Das Wort ${w}$ hat zwei verschiedene Linksableitungen (und damit zwei verschiedene Syntaxbäume):" + _derivation_tex(ds[0]) +
                 r"und" + _derivation_tex(ds[1]) + r"Also ist $G$ mehrdeutig.",
                 [("geeignetes Wort", 1), ("zwei korrekte, verschiedene Linksableitungen", 3), ("Schluss", 1)], 6.0, "cfg_ambiguity")
    return TaskInstance("cfg_ambiguity", VERSION, "Mehrdeutige Grammatik", "Gegeben sei die kontextfreie Grammatik " + C.grammar_tex(g), [part],
                        {"grammar": g.to_dict(), "word": w, "derivations": [[list(f) for f in d] for d in ds]})


def _all_leftmost(g: C.CFG, w: str, limit: int) -> list[list[tuple[str, ...]]]:
    vs, out = set(g.variables), []

    def go(path: list[tuple[str, ...]]) -> None:
        f = path[-1]
        k = next((i for i, x in enumerate(f) if x in vs), None)
        if len(out) >= limit or len(f) > len(w) or "".join(f[:k]) != w[:k if k is not None else len(f)]:
            return
        if k is None:
            if "".join(f) == w:
                out.append(path)
            return
        for r in g.of(f[k]):
            n = f[:k] + r + f[k + 1:]
            if n not in path:
                go([*path, n])
    go([(g.start,)])
    return out


def check_ambiguity(ti: TaskInstance) -> dict:
    s = ti.semantic
    g = C.from_dict(s["grammar"])
    ds = [[tuple(f) for f in d] for d in s["derivations"]]
    ch = [_ok("grammar shown", [] if C.grammar_tex(g) in ti.intro else ["statement"]),
          *[_ok(f"leftmost derivation {i + 1}", CV.leftmost_problems(g, d, s["word"])) for i, d in enumerate(ds)],
          _ok("the derivations differ", [] if len(ds) == 2 and ds[0] != ds[1] else ["equal"]),
          _ok("solution shows both", [] if all(_derivation_tex(d) in ti.parts[0].solution for d in ds) else ["text"])]
    return validation_record("exact", ch + _rubrics(ti))


# =========================================================================== pumping lemma for context-free languages
def _triple(p: dict[str, Any]) -> tuple[str, Callable[[str], bool], str]:
    """{x^{α n + s} y^{β n + t} z^{γ n + u} | n >= 1}: text, predicate and the witness for the pumping constant n."""
    (x, y, z), co = p["letters"], p["coeff"]

    def ex(k: int, s: int, v: str = "n") -> str:
        return f"{'' if k == 1 else k}{v}" + (f"+{s}" if s else "")
    tex = r"\{ " + " ".join(f"{q}^{{{ex(*c)}}}" for q, c in zip((x, y, z), co)) + r" \mid n \geq 1 \}"

    def member(w: str) -> bool:
        b = _blocks(w, x + y + z)
        return b is not None and any(all(b[i] == k * n + s for i, (k, s) in enumerate(co)) for n in range(1, len(w) + 1))
    return tex, member, " ".join(f"{q}^{{{ex(*c)}}}" for q, c in zip((x, y, z), co))


def build_pumping_cf(rng: random.Random, spec: dict[str, Any], nt: Notation, avoid: set) -> TaskInstance:
    letters = [*nt.alphabet_letters, next(x for x in "cde" if x not in nt.alphabet_letters)]
    for _ in range(300):
        co = [(rng.choice((1, 1, 2, 3)), rng.choice((0, 0, 0, 1, 2))) for _ in range(3)]
        p = {"letters": letters, "coeff": [list(c) for c in co]}
        tex, member, wit = _triple(p)
        if sum(k for k, _ in co) <= 5 and co != [(1, 0)] * 3 and ("triple", _triple_key(p)) not in avoid:
            break
    else:
        raise GenerationError("no language for the pumping lemma")
    x, y, z = letters
    total = spec.get("points") or 10
    sol = (r"\begin{enumerate}[label=(\arabic*),leftmargin=*]"
           r"\item Angenommen, $L$ ist kontextfrei. Dann gibt es nach dem Pumping-Lemma für kontextfreie Sprachen ein $n \geq 1$, so dass sich "
           r"jedes $w \in L$ mit $|w| \geq n$ zerlegen lässt als $w = uvxyz$ mit $|vy| \geq 1$, $|vxy| \leq n$ und $uv^ixy^iz \in L$ für alle $i \geq 0$."
           rf"\item Wähle $w := {wit}$. Dann ist $w \in L$ und $|w| \geq n$; jeder der drei Blöcke hat mindestens $n$ Symbole."
           rf"\item Sei $w = uvxyz$ eine \emph{{beliebige}} solche Zerlegung. Wegen $|vxy| \leq n$ kann $vxy$ nicht zugleich ein ${x}$ und ein ${z}$ "
           rf"enthalten, denn dazwischen liegen alle ${y}$. In $vy$ fehlt also mindestens eines der Symbole ${x}$, ${z}$."
           rf"\item Pumpe mit $i = 2$. Die Anzahl des fehlenden Symbols (${x}$ oder ${z}$) ändert sich nicht. In $L$ legt aber schon die Anzahl eines "
           r"einzigen Symbols den Wert von $n$ und damit die Anzahlen der beiden anderen Symbole fest. Wegen $|vy| \geq 1$ ist $uv^2xy^2z$ "
           r"länger als $w$, d.h.\ mindestens ein anderes Symbol kommt häufiger vor. Also ist $uv^2xy^2z \notin L$."
           r"\item Das ist für jede Zerlegung ein Widerspruch zum Pumping-Lemma. Also ist $L$ nicht kontextfrei.\end{enumerate}")
    part = _part("a", total, r"Zeigen Sie mit dem Pumping-Lemma für kontextfreie Sprachen, dass $L$ nicht kontextfrei ist.", sol,
                 [("Annahme und Pumping-Lemma korrekt", 2), ("geeignetes Wort", 2), ("alle Zerlegungen betrachtet", 3), ("Pumpen und Widerspruch", 3)],
                 max(9.0, total * 0.9), "pumping_lemma_cf")
    return TaskInstance("pumping_cf", VERSION, "Pumping-Lemma für kontextfreie Sprachen",
                        rf"Sei $\Sigma := \{{{x}, {y}, {z}\}}$ und \[L := {tex}.\]", [part], {"triple": p})


def _triple_key(p: dict[str, Any]) -> tuple:
    c = [tuple(x) for x in p["coeff"]]
    return tuple(min(c, c[::-1]))


def triple_fails(p: dict[str, Any], n: int) -> list[str]:
    """Every split of the witness for the constant ``n``; returns splits that survive i = 2 (none expected)."""
    _, member, _ = _triple(p)
    w = "".join(q * (k * n + s) for q, (k, s) in zip(p["letters"], p["coeff"]))
    if not member(w) or len(w) < n:
        return ["witness"]
    out = []
    for i in range(len(w)):
        for j in range(i + 1, min(i + n, len(w)) + 1):
            for a in range(i, j + 1):
                for b in range(a, j + 1):
                    if (a > i or b < j) and member(w[:i] + w[i:a] * 2 + w[a:b] + w[b:j] * 2 + w[j:]):
                        out.append(f"{i},{a},{b},{j}")
    return out


def check_pumping_cf(ti: TaskInstance) -> dict:
    p = ti.semantic["triple"]
    tex, member, wit = _triple(p)
    co = p["coeff"]
    ch = [_ok("language and witness shown", [] if tex in ti.intro and f"w := {wit}" in ti.parts[0].solution else ["statement"]),
          _ok("each count determines the parameter; every block has at least n symbols (all factors >= 1, offsets >= 0)",
              [] if len(co) == 3 and all(k >= 1 and s >= 0 for k, s in co) and len(set(p["letters"])) == 3 else ["coefficients"]),
          *[_ok(f"every split for n = {n}", triple_fails(p, n)[:3], level="bounded") for n in (1, 2, 3, 4)]]
    rec = validation_record("template_certified", ch + _rubrics(ti))
    rec["limitations"] = "Fixed proof template; the conditions it uses are certified and cross-checked for n <= 4."
    return rec


# --------------------------------------------------------------------------- originality
def fingerprints(family: str, sem: dict[str, Any]) -> set:
    if family in ("cyk_table", "cyk_pda", "cfg_to_cnf", "cfg_ambiguity"):
        return grammar_fingerprint(C.from_dict(sem["grammar"]))
    if family in ("cfg_design_pda", "dpda_design"):
        s, _ = _spec(sem["language"])
        return words_fingerprint(s["member"], s["ab"])
    if family == "pumping_cf":
        return {("triple", _triple_key(sem["triple"]))}
    raise KeyError(family)
