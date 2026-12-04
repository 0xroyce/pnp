#!/usr/bin/env python3
"""E02 — Exact structural complexity, exhaustively.

For n=4, compute the minimum-over-variable-orders OBDD size for *every* boolean
function (all 65536 of them). No sampling, no solver, no heuristics: this is an
exact structural measure on a complete finite space.

What it shows: how complexity is distributed over functions, and how much of it
is an artifact of the variable order (i.e. how much "structure" is findable).

Usage: python e02_obdd.py '{"n": 4, "sample": 0}'   (sample 0 = all functions)
"""
import itertools
import json
import statistics
import sys

NAME = "e02_obdd"
DESC = ("Exact minimum-OBDD size for all n=4 boolean functions. Complete finite "
        "space, zero sampling error. Measures the distribution of structural hardness.")
DEFAULTS = {"n": 4, "sample": 0, "seed": 1}


def reorder(table, n, order):
    """Relabel so that bit position k of the index is variable order[k]."""
    out = 0
    for a in range(1 << n):
        if (table >> a) & 1:
            i = 0
            for k, v in enumerate(order):
                i |= ((a >> v) & 1) << (n - 1 - k)
            out |= 1 << i
    return out


def obdd_size(table, n, order):
    """Exact number of internal nodes in the reduced OBDD for `order`.

    table: int bitmask of length 2^n, bit i = f(assignment i). Nodes are
    identified by (level, residual subfunction) — the canonical reduced form.
    """
    table = reorder(table, n, order)
    seen = set()

    def rec(t, k):
        if k == 0:
            return
        full = (1 << (1 << k)) - 1
        if t == 0 or t == full:
            return
        key = (k, t)
        if key in seen:
            return
        seen.add(key)
        half = 1 << (k - 1)
        rec(t & ((1 << half) - 1), k - 1)
        rec(t >> half, k - 1)

    rec(table, n)
    return len(seen)


def best_worst(table, n):
    sizes = [obdd_size(table, n, o) for o in itertools.permutations(range(n))]
    return min(sizes), max(sizes), statistics.mean(sizes)


def main(params):
    p = {**DEFAULTS, **params}
    n = p["n"]
    total = 1 << (1 << n)
    idxs = range(total)
    if p["sample"]:
        import random
        idxs = random.Random(p["seed"]).sample(range(total), p["sample"])

    hist, hardest, spreads = {}, [], []
    best_sizes = []
    for f in idxs:
        lo, hi, mean = best_worst(f, n)
        best_sizes.append(lo)
        hist[lo] = hist.get(lo, 0) + 1
        spreads.append(hi - lo)
        hardest.append((lo, f))

    hardest.sort(reverse=True)
    parity = sum((bin(i).count("1") % 2) << i for i in range(1 << n))

    return {
        "params": p,
        "n": n,
        "functions_examined": len(best_sizes),
        "space_size": total,
        "hist_best_size": dict(sorted(hist.items())),
        "max_best_size": max(best_sizes),
        "mean_best_size": round(statistics.mean(best_sizes), 3),
        "frac_at_max": round(best_sizes.count(max(best_sizes)) / len(best_sizes), 4),
        "order_sensitivity": {
            "mean_spread": round(statistics.mean(spreads), 3),
            "max_spread": max(spreads),
            "frac_order_matters": round(sum(1 for s in spreads if s > 0) / len(spreads), 3),
        },
        "parity": {"table": parity, "obdd_size": obdd_size(parity, n, tuple(range(n)))},
        "hardest_table_masks": [f for _, f in hardest[:10]],
        "summary": {
            "interpretation": "OBDD size 1 = trivial; max = hardest in this model",
            "note": "order_sensitivity >> 0 means structure is often findable by reordering",
        },
    }


if __name__ == "__main__":
    params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    print(json.dumps(main(params)))
