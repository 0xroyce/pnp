#!/usr/bin/env python3
"""E09 — Track the threshold instead of pinning it.

Random 3-SAT's satisfiability threshold drifts with n: r_c(n) ~ 4.267 + c*n^(-2/3).
So at a fixed ratio of 4.26, a small instance sits comfortably below its own
threshold (easy, SAT) while a large one sits right on it (hard). Measuring cost
against n at fixed r therefore mixes "n grew" with "we walked into the hard band",
which inflates the apparent exponent.

This experiment bisects for the empirical 50% point at each n, measures conflicts
there, and reports the same n at fixed r=4.26 for comparison. If the two slopes
differ, the confound was real.

Usage: python e09_threshold_track.py '{"sizes": [40, 60, 80], "trials": 10}'
"""
import json
import pathlib
import random
import statistics
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from core.sat import solve_clauses

NAME = "e09_threshold_track"
DESC = ("Bisect the finite-size SAT threshold r_c(n), then measure CDCL conflicts there "
        "vs at fixed r=4.26. Separates 'n grew' from 'moved into the hard band'.")
DEFAULTS = {
    "sizes": [40, 60, 80, 120],
    "probes": 20,
    "bisect_steps": 7,
    "trials": 10,
    "seed": 5,
}


def rand3(n, ratio, rng):
    m = max(1, round(ratio * n))
    return [[int(v) if rng.random() < 0.5 else -int(v)
             for v in rng.sample(range(1, n + 1), 3)] for _ in range(m)]


def sat_rate(n, ratio, probes, rng):
    k = 0
    for _ in range(probes):
        sat, _ = solve_clauses(rand3(n, ratio, rng))
        k += int(sat)
    return k / probes


def conflicts_at(n, ratio, trials, rng):
    cs = []
    for _ in range(trials):
        _, c = solve_clauses(rand3(n, ratio, rng))
        cs.append(int(c or 0))
    return statistics.median(cs), max(cs)


def main(params):
    p = {**DEFAULTS, **params}
    rng = random.Random(p["seed"])
    rows = []
    for n in p["sizes"]:
        lo, hi = 3.4, 5.6
        for _ in range(p["bisect_steps"]):
            mid = (lo + hi) / 2
            if sat_rate(n, mid, p["probes"], rng) >= 0.5:
                lo = mid
            else:
                hi = mid
        r_star = round((lo + hi) / 2, 3)
        p_at = round(sat_rate(n, r_star, p["probes"], rng), 2)
        c_star, mx_star = conflicts_at(n, r_star, p["trials"], rng)
        c_fix, mx_fix = conflicts_at(n, 4.26, p["trials"], rng)
        rows.append({
            "n": n, "r_star": r_star, "p_sat_at_star": p_at,
            "p50_at_star": int(c_star), "max_at_star": int(mx_star),
            "p50_at_fixed": int(c_fix), "max_at_fixed": int(mx_fix),
            "ratio_fixed_over_star": round(c_fix / max(c_star, 1), 3),
        })

    def slopes(key):
        out = []
        for a, b in zip(rows, rows[1:]):
            ya, yb = max(a[key], 1), max(b[key], 1)
            out.append(round((np.log(yb) - np.log(ya)) /
                             (np.log(b["n"]) - np.log(a["n"])), 2))
        return out

    s_star, s_fix = slopes("p50_at_star"), slopes("p50_at_fixed")
    return {
        "params": p,
        "rows": rows,
        "local_slope_at_star": s_star,
        "local_slope_at_fixed": s_fix,
        "drift_star": round(s_star[-1] - s_star[0], 2) if len(s_star) > 1 else None,
        "drift_fixed": round(s_fix[-1] - s_fix[0], 2) if len(s_fix) > 1 else None,
        "summary": {
            "r_star_move": f"{rows[0]['r_star']} -> {rows[-1]['r_star']}",
            "read": ("if drift_star << drift_fixed, the fixed-ratio exponent was inflated "
                     "by threshold drift; a slope that still climbs at r_star is the real signal"),
        },
    }


if __name__ == "__main__":
    params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    print(json.dumps(main(params)))
