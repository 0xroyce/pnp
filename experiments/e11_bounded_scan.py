#!/usr/bin/env python3
"""E11 — Bounded scan: no instance may hold the run hostage.

e10 hit heavy-tail instances and ran for hours on a handful of them. Here every
solve gets a wall-clock budget via Glucose's interrupt; an instance that misses
it is recorded as censored, not as an infinite wait. Per size it reports the
median (uncensored), the censoring fraction, and progress on stderr so a long run
is observable.

Censoring is not free: if more than ~20% of a size is censored, its median is a
*lower bound*. The `usable` flag says whether to trust the point.

Usage: python e11_bounded_scan.py '{"sizes":[120,160,200,240,280,320],"trials":16,"budget_s":20}'
"""
import json
import pathlib
import random
import statistics
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from core.sat import HAVE_PYSAT, solve_clauses

NAME = "e11_bounded_scan"
DESC = ("Threshold-relative conflict scaling with a per-instance wall-clock budget and "
        "explicit censoring. Bounded runtime; reports survival per size.")
DEFAULTS = {
    "sizes": [120, 160, 200, 240, 280, 320],
    "c": 2.0,
    "delta": 0.0,
    "trials": 16,
    "budget_s": 20.0,
    "seed": 3,
}


def rand3(n, ratio, rng):
    m = max(1, round(ratio * n))
    return [[int(v) if rng.random() < 0.5 else -int(v)
             for v in rng.sample(range(1, n + 1), 3)] for _ in range(m)]


def bounded(clauses, budget_s):
    """-> (status, conflicts, censored, secs). Status None means budget hit."""
    if not HAVE_PYSAT:
        sat, conf = solve_clauses(clauses)
        return ("sat" if sat else "unsat"), int(conf or 0), False, 0.0
    from pysat.solvers import Glucose3
    s = Glucose3(bootstrap_with=clauses)
    timer = threading.Timer(budget_s, s.interrupt)
    timer.start()
    t0 = time.perf_counter()
    try:
        res = s.solve_limited(expect_interrupt=True)
    finally:
        timer.cancel()
    secs = time.perf_counter() - t0
    conf = int(s.accum_stats().get("conflicts", 0))
    s.delete()
    if res is None:
        return None, conf, True, secs
    return ("sat" if res else "unsat"), conf, False, secs


def main(params):
    p = {**DEFAULTS, **params}
    rng = random.Random(p["seed"])
    rows = []

    for n in p["sizes"]:
        r = 4.267 + p["c"] * n ** (-2 / 3) - p["delta"]
        got, cens_confs, cens, secs = [], [], 0, []
        n_sat = n_unsat = 0
        for i in range(p["trials"]):
            status, conf, censored, dt = bounded(rand3(n, r, rng), p["budget_s"])
            secs.append(dt)
            if censored:
                cens += 1
                cens_confs.append(conf)
            else:
                got.append(conf)
                if status == "sat":
                    n_sat += 1
                else:
                    n_unsat += 1
            tag = "CENSORED" if censored else f"{status}"
            val = f" >={conf} conf" if censored and conf else ("" if censored else f" {conf} conf")
            print(f"  n={n} r={r:.3f} [{i + 1}/{p['trials']}] {tag}{val} {dt:.2f}s",
                  file=sys.stderr)
        frac = cens / p["trials"]
        # Right-censored order-statistic median across ALL trials (uncensored + censored):
        # Every censored run exceeded budget_s, so its true conflict count exceeds the
        # uncensored observations (at least max(got + [min(cens_confs)])).
        u = sorted(got)
        total = p["trials"]
        k1, k2 = (total - 1) // 2, total // 2
        usable = (k2 < len(u))
        if usable:
            med = int((u[k1] + u[k2]) // 2)
            med_lb = med
        elif k1 < len(u):
            # Exactly 50% censored (even trials): k1 is uncensored, k2 is censored
            c_floor = max([u[-1]] + ([min(cens_confs)] if cens_confs else []))
            med = None
            med_lb = int((u[k1] + c_floor) // 2)
        else:
            med = None
            med_lb = min(cens_confs) if cens_confs else (u[-1] if u else None)
        rows.append({
            "n": n, "r": round(r, 3), "trials": p["trials"],
            "censored": cens, "censored_frac": round(frac, 2),
            "sat": n_sat, "unsat": n_unsat,
            "p50": med, "usable": usable,
            "p50_lower_bound": med_lb,
            "max_uncensored": max(u) if u else None,
            "median_secs": round(statistics.median(secs), 2),
        })

    usable = [r for r in rows if r["usable"] and r["p50"] and r["p50"] > 0]
    slopes = []
    for a, b in zip(usable, usable[1:]):
        if a["n"] == b["n"]:
            continue
        slopes.append({"from": a["n"], "to": b["n"],
                       "slope": round(float(np.log(b["p50"] / a["p50"]) /
                                            np.log(b["n"] / a["n"])), 2)})
    exp_rate = None
    if len( {r["n"] for r in usable} ) >= 2:
        xs = np.array([r["n"] for r in usable], dtype=float)
        ys = np.log(np.array([r["p50"] for r in usable], dtype=float))
        exp_rate = round(float(np.polyfit(xs, ys, 1)[0]), 5)

    return {
        "params": p,
        "rows": rows,
        "local_slopes": slopes,
        "slope_span": [min(s["slope"] for s in slopes),
                       max(s["slope"] for s in slopes)] if slopes else None,
        "exp_rate_per_n": exp_rate,
        "summary": {
            "usable_points": len(usable),
            "exp_base": round(float(np.exp(exp_rate)), 4) if exp_rate is not None else None,
            "read": ("censored_frac >= 0.5 => p50 is censored (p50_lower_bound reported); "
                     "slopes and exp_rate_per_n are computed across usable sizes"),
        },
    }


if __name__ == "__main__":
    params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    print(json.dumps(main(params)))
