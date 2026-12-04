#!/usr/bin/env python3
"""E03 — Hard instances are structured, not random.

Pigeonhole principle PHP(m+1, m) is exponentially hard for resolution — a real
lower bound, unlike anything we have for general circuits. Random 3-SAT at the
same variable count is easy. Measuring both side by side makes the contrast
visible: the hardness in "NP-hard" comes from structure, not from size.

Usage: python e03_pigeonhole.py '{"m_list": [3,4,5,6]}'
"""
import json
import statistics
import sys
import time

import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from core.sat import solve_clauses

NAME = "e03_pigeonhole"
DESC = ("PHP(m+1,m) vs random 3-SAT at matched variable count. Shows that the "
        "hardness of NP-hard instances is structural, not a function of size alone.")
DEFAULTS = {"m_list": [4, 5, 6, 7], "trials": 5, "seed": 3}


def php_clauses(m):
    """m+1 pigeons, m holes. var(p,h) = p*m + h + 1."""
    def v(p, h):
        return p * m + h + 1

    cl = []
    for p in range(m + 1):
        cl.append([v(p, h) for h in range(m)])
    for h in range(m):
        for p in range(m + 1):
            for q in range(p + 1, m + 1):
                cl.append([-v(p, h), -v(q, h)])
    return cl


def rand3(n, m, rng):
    return [[int(x) if rng.random() < 0.5 else -int(x)
             for x in rng.sample(range(1, n + 1), 3)] for _ in range(m)]


def measure(clauses):
    t0 = time.perf_counter()
    sat, conf = solve_clauses(clauses)
    return sat, (time.perf_counter() - t0) * 1e3, conf


def main(params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(p["seed"])
    py_rng = __import__("random").Random(p["seed"])

    series = []
    for m in p["m_list"]:
        n = (m + 1) * m
        rows = []
        for _ in range(p["trials"]):
            sat, ms, conf = measure(php_clauses(m))
            rows.append((ms, conf))
        php_ms = statistics.median(r[0] for r in rows)

        # control: random 3-SAT with the same number of variables, at threshold
        ctl = []
        for _ in range(p["trials"]):
            sat, ms, conf = measure(rand3(n, round(4.267 * n), py_rng))
            ctl.append(ms)
        series.append({
            "m": m, "n_vars": n, "clauses": len(php_clauses(m)),
            "php_ms": round(php_ms, 3),
            "php_conflicts_p50": int(statistics.median(r[1] for r in rows if r[1] is not None))
            if any(r[1] is not None for r in rows) else None,
            "rand3_ms": round(statistics.median(ctl), 3),
            "ratio_php_over_rand3": round(php_ms / max(statistics.median(ctl), 1e-4), 1),
        })

    # growth rate of PHP cost (requires at least 2 distinct m values)
    ms = np.array([max(s["php_ms"], 1e-4) for s in series])
    mvals = np.array([s["m"] for s in series], dtype=float)
    grow = float(np.polyfit(mvals, np.log(ms), 1)[0]) if len(set(mvals)) >= 2 else None

    return {
        "params": p,
        "series": series,
        "php_log_growth_per_m": None if grow is None else round(grow, 3),
        "summary": {
            "growth": (f"e^{grow:.2f} per pigeon, i.e. ~{2.718 ** grow:.1f}x per step"
                       if grow is not None else "single m value (need >=2 to fit growth)"),
            "contrast": "PHP hard by resolution lower bound; rand3 at threshold is easy",
        },
    }


if __name__ == "__main__":
    params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    print(json.dumps(main(params)))
