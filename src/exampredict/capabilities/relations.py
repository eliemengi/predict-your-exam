"""Finite sets and relations (sets.finite_structures).

Generator side: Python set fixpoints. Checker side: boolean matrices with Warshall's algorithm and
explicit quantifier scans. Elements are small integers so they render plainly."""
from __future__ import annotations

from itertools import combinations
from typing import Iterable

Pair = tuple[int, int]


# --------------------------------------------------------------------------- generator side
def properties(A: list[int], R: set[Pair]) -> dict[str, bool]:
    return {"reflexive": all((a, a) in R for a in A),
            "symmetric": all((b, a) in R for (a, b) in R),
            "transitive": all((a, d) in R for (a, b) in R for (c, d) in R if b == c),
            "antisymmetric": all(a == b for (a, b) in R if (b, a) in R)}


def property_witnesses(A: list[int], R: set[Pair]) -> dict[str, list]:
    """Counterexamples (sorted, first few) for the properties that fail."""
    out: dict[str, list] = {}
    out["reflexive"] = [a for a in A if (a, a) not in R]
    out["symmetric"] = sorted((a, b) for (a, b) in R if (b, a) not in R)
    out["transitive"] = sorted({(a, b, d) for (a, b) in R for (c, d) in R if b == c and (a, d) not in R})
    out["antisymmetric"] = sorted((a, b) for (a, b) in R if a < b and (b, a) in R)
    return out


def equivalence_closure(A: list[int], R: set[Pair]) -> set[Pair]:
    """Smallest equivalence relation containing R (reflexive, symmetric, transitive closure) by fixpoint."""
    S = set(R) | {(a, a) for a in A}
    while True:
        new = S | {(b, a) for (a, b) in S} | {(a, d) for (a, b) in S for (c, d) in S if b == c}
        if new == S:
            return S
        S = new


def sym_trans_closure(R: set[Pair]) -> set[Pair]:
    S = set(R)
    while True:
        new = S | {(b, a) for (a, b) in S} | {(a, d) for (a, b) in S for (c, d) in S if b == c}
        if new == S:
            return S
        S = new


def classes(A: list[int], E: set[Pair]) -> list[list[int]]:
    out: list[list[int]] = []
    for a in A:
        if not any(a in c for c in out):
            out.append(sorted(b for b in A if (a, b) in E))
    return out


def power_set(S: Iterable[int]) -> list[list[int]]:
    s = sorted(S)
    return [list(c) for k in range(len(s) + 1) for c in combinations(s, k)]


# --------------------------------------------------------------------------- checker side (matrices)
def _matrix(A: list[int], R: Iterable[Pair]) -> list[list[bool]]:
    idx = {a: i for i, a in enumerate(A)}
    M = [[False] * len(A) for _ in A]
    for a, b in R:
        M[idx[a]][idx[b]] = True
    return M


def check_properties(A: list[int], R: Iterable[Pair]) -> dict[str, bool]:
    M = _matrix(A, R)
    n = len(A)
    return {"reflexive": all(M[i][i] for i in range(n)),
            "symmetric": all(M[i][j] == M[j][i] for i in range(n) for j in range(n)),
            "transitive": all(not (M[i][j] and M[j][k]) or M[i][k] for i in range(n) for j in range(n)
                              for k in range(n)),
            "antisymmetric": all(not (M[i][j] and M[j][i]) or i == j for i in range(n) for j in range(n))}


def check_equivalence_closure(A: list[int], R: Iterable[Pair], claimed: Iterable[Pair]) -> list[str]:
    """Warshall on the symmetric-reflexive hull; the claim must equal the result and be an equivalence."""
    n = len(A)
    M = _matrix(A, R)
    for i in range(n):
        M[i][i] = True
        for j in range(n):
            if M[i][j]:
                M[j][i] = True
    for k in range(n):
        for i in range(n):
            if M[i][k]:
                for j in range(n):
                    if M[k][j]:
                        M[i][j] = True
    C = _matrix(A, claimed)
    probs = []
    if M != C:
        probs.append("claimed closure differs from the Warshall closure")
    p = check_properties(A, claimed)
    if not (p["reflexive"] and p["symmetric"] and p["transitive"]):
        probs.append("claimed closure is not an equivalence relation")
    if not set(R) <= set(claimed):
        probs.append("claimed closure does not contain R")
    return probs


def check_minimal_sym_trans(R: Iterable[Pair], claimed: Iterable[Pair], universe: list[int]) -> list[str]:
    """Claimed symmetric+transitive closure: contains R, is symmetric and transitive, and removing any added
    pair breaks closure (minimality), checked by matrix scans."""
    R, C = set(R), set(claimed)
    probs = []
    if not R <= C:
        probs.append("does not contain R")
    p = check_properties(universe, C)
    if not (p["symmetric"] and p["transitive"]):
        probs.append("not symmetric and transitive")
    for x in sorted(C - R):
        smaller = C - {x}
        q = check_properties(universe, smaller)
        if q["symmetric"] and q["transitive"]:
            probs.append(f"pair {x} is not needed")
    return probs


def check_power_set(S: Iterable[int], claimed: Iterable[Iterable[int]]) -> list[str]:
    s = sorted(S)
    claimed_sets = [frozenset(c) for c in claimed]
    probs = []
    if len(set(claimed_sets)) != len(claimed_sets):
        probs.append("duplicate subsets")
    expect = {frozenset(x for i, x in enumerate(s) if mask >> i & 1) for mask in range(1 << len(s))}
    if set(claimed_sets) != expect:
        probs.append("power set wrong")
    return probs
