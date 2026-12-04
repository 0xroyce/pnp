"""Hybrid non-resolution solver: GF(2) parity RREF + Cutting-Planes AMO/Hall + JW-DPLL.

Combines two orthogonal polynomial proof systems before falling back to DPLL:
  1. GF(2) Gaussian elimination over extracted CNF parity constraints (crushes xor3)
  2. Cutting-Planes AMO clique packing + Hall matching bound (crushes permuted PHP)
  3. Equivalence-reduced, AMO-propagating Jeroslow-Wang DPLL on the residual formula.

Isolates random threshold 3-SAT (`rand3`) as the regime where neither GF(2) linear
structure nor integer cardinality symmetries exist.
"""
import pathlib
import sys
import time

_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from algorithms.a01_xor_dpll import _extract_xors, _rref_gf2
from algorithms.a02_card_cp import solve as _card_solve

NAME = "a03_hybrid_cp_xor"


def solve(clauses, nvars, timeout_s=1.0, **kw):
    t0 = time.perf_counter()
    for cl in clauses:
        if not cl:
            return "unsat", None

    # Stage 1: GF(2) parity extraction & RREF
    xor_rows, covered = _extract_xors(clauses)
    if xor_rows:
        ok, pivots = _rref_gf2(xor_rows, nvars)
        if not ok:
            return "unsat", None
        residual = [cl for i, cl in enumerate(clauses) if i not in covered]
        if not residual:
            assign = {v: 0 for v in range(1, nvars + 1)}
            for pv, row in pivots:
                val = row & 1
                for u in range(1, nvars + 1):
                    if u != pv and ((row >> u) & 1) and assign[u]:
                        val ^= 1
                assign[pv] = val
            return "sat", [v if assign[v] else -v for v in range(1, nvars + 1)]

    # Stage 2: Cutting-Planes AMO/Hall bound + AMO-propagating DPLL
    rem = max(0.01, timeout_s - (time.perf_counter() - t0))
    return _card_solve(clauses, nvars, timeout_s=rem, **kw)
