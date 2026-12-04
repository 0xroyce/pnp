#!/usr/bin/env python3
"""E01 — Where does hardness live?

Random 3-SAT. Two measurements:
  (a) the satisfiability curve vs clause ratio m/n (the phase transition)
  (b) solver cost vs n at the threshold, as median and 90th percentile

Hypothesis under test: hardness is not spread uniformly over instances. Most
instances are easy for DPLL; a thin band near m/n ~ 4.267 is where the cost lives.

Usage: python e01_sat_threshold.py '{"scan_ns": [30,50,70]}'
"""
import json
import statistics
import sys
import time

import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from core.sat import solve_clauses

NAME = "e01_sat_threshold"
DESC = ("Random 3-SAT: satisfiability curve vs clause ratio, and DPLL cost vs n. "
        "Tests whether hardness is concentrated in a narrow band.")
DEFAULTS = {
    "ratio_lo": 3.0, "ratio_hi": 6.0, "ratio_steps": 13,
    "curve_n": 50, "curve_trials": 40,
    "scan_ns": [20, 40, 60, 80, 100], "scan_trials": 25,
    "seed": 7,
}


def gen(n, m, rng):
    clauses = []
    for _ in range(m):
        vs = rng.sample(range(1, n + 1), 3)
        clauses.append([int(v) if rng.random() < 0.5 else -int(v) for v in vs])
    return clauses


def measure(clauses):
    t0 = time.perf_counter()
    sat, conflicts = solve_clauses(clauses)
    return sat, (time.perf_counter() - t0) * 1e3, conflicts


def main(params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(p["seed"])
    py_rng = __import__("random").Random(p["seed"])

    # (a) satisfiability curve
    curve = []
    for i in range(p["ratio_steps"]):
        r = p["ratio_lo"] + (p["ratio_hi"] - p["ratio_lo"]) * i / max(1, p["ratio_steps"] - 1)
        n = p["curve_n"]
        m = max(1, round(r * n))
        sat = sum(measure(gen(n, m, py_rng))[0] for _ in range(p["curve_trials"]))
        curve.append({"ratio": round(r, 3), "p_sat": round(sat / p["curve_trials"], 3)})

    # (b) cost vs n at the threshold
    scans = []
    for n in p["scan_ns"]:
        m = max(1, round(4.267 * n))
        times, decs, sat_count = [], [], 0
        for _ in range(p["scan_trials"]):
            sat, ms, dec = measure(gen(n, m, py_rng))
            times.append(ms)
            sat_count += int(sat)
            if dec is not None:
                decs.append(dec)
        scans.append({
            "n": n,
            "p_sat": round(sat_count / p["scan_trials"], 3),
            "ms_p50": round(statistics.median(times), 4),
            "ms_p90": round(sorted(times)[int(0.9 * len(times)) - 1], 4),
            "dec_p50": int(statistics.median(decs)) if decs else None,
            "hard_frac_over_10x_median": round(
                sum(1 for t in times if t > 10 * statistics.median(times)) / len(times), 3),
        })

    # log-log slope of the p90 tail: is the worst case growing superlinearly?
    ns = np.array([s["n"] for s in scans], dtype=float)
    t90 = np.array([max(s["ms_p90"], 1e-4) for s in scans])
    t50 = np.array([max(s["ms_p50"], 1e-4) for s in scans])
    slope90 = float(np.polyfit(np.log(ns), np.log(t90), 1)[0])
    slope50 = float(np.polyfit(np.log(ns), np.log(t50), 1)[0])

    return {
        "params": p,
        "sat_curve": curve,
        "scaling": scans,
        "slope_p50": round(slope50, 3),
        "slope_p90": round(slope90, 3),
        "summary": {
            "threshold_p_sat": [c for c in curve if 0.1 < c["p_sat"] < 0.9],
            "p50_exponent": round(slope50, 3),
            "p90_exponent": round(slope90, 3),
            "note": "exponent ~1 means linear-ish in practice; >2 suggests real blowup",
        },
    }


if __name__ == "__main__":
    params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    print(json.dumps(main(params)))
