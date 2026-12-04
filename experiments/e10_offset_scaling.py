#!/usr/bin/env python3
"""E10 — Constant distance from the threshold, with error bars on the slope.

e09 showed the fixed-ratio exponent was mostly threshold drift (drift 6.73 at
r=4.26 vs 0.66 at r_c(n)). But bisecting r_c(n) with a noisy oracle adds its own
noise: r_star came out non-monotone. This instead uses the scaling form

    r(n) = 4.267 + c * n^(-2/3) - delta

so every point sits at the same *relative* distance below threshold, and reports
a bootstrap CI on each local slope. The question is whether consecutive slope
CIs overlap a constant. If they do, the exponent has converged.

Usage: python e10_offset_scaling.py '{"sizes":[40,60,80,120,160,200],"trials":16}'
"""
import json
import pathlib
import random
import statistics
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from core.sat import solve_clauses

NAME = "e10_offset_scaling"
DESC = ("Conflicts at constant offset below the finite-size SAT threshold, with "
        "bootstrap CIs on every local slope. Tests whether the exponent converges.")
DEFAULTS = {
    "sizes": [40, 60, 80, 120, 160, 200],
    "c": 2.0,
    "deltas": [0.05, 0.12],
    "trials": 16,
    "boot": 300,
    "seed": 3,
}


def rand3(n, ratio, rng):
    m = max(1, round(ratio * n))
    return [[int(v) if rng.random() < 0.5 else -int(v)
             for v in rng.sample(range(1, n + 1), 3)] for _ in range(m)]


def ci(vals, lo=5, hi=95):
    return [round(float(np.percentile(vals, lo)), 2), round(float(np.percentile(vals, hi)), 2)]


def main(params):
    p = {**DEFAULTS, **params}
    rng = random.Random(p["seed"])
    out = {"params": p, "curves": {}}

    for delta in p["deltas"]:
        pts, raw = [], {}
        for n in p["sizes"]:
            r = 4.267 + p["c"] * n ** (-2 / 3) - delta
            cs = []
            for _ in range(p["trials"]):
                _, k = solve_clauses(rand3(n, r, rng))
                cs.append(max(int(k or 0), 1))
            raw[n] = cs
            pts.append({"n": n, "r": round(r, 3), "p50": int(statistics.median(cs)),
                        "ci": ci([statistics.median([rng.choice(cs) for _ in cs])
                                  for _ in range(p["boot"])])})

        def med(n, rng):
            return statistics.median([rng.choice(raw[n]) for _ in raw[n]])

        slopes = []
        for a, b in zip(pts, pts[1:]):
            reps = []
            for _ in range(p["boot"]):
                ma, mb = med(a["n"], rng), med(b["n"], rng)
                if ma > 0:
                    reps.append(float(np.log(mb / ma) / np.log(b["n"] / a["n"])))
            slopes.append({"from": a["n"], "to": b["n"],
                           "slope": round(float(np.log(b["p50"] / a["p50"]) /
                                                np.log(b["n"] / a["n"])), 2),
                           "ci": ci(reps)})

        xs = np.array([pt["n"] for pt in pts], dtype=float)
        ys = np.array([pt["p50"] for pt in pts], dtype=float)
        out["curves"][f"delta={delta}"] = {
            "points": pts, "local_slopes": slopes,
            "pooled_exponent": round(float(np.polyfit(np.log(xs), np.log(ys), 1)[0]), 2),
            "slope_span": [min(s["slope"] for s in slopes), max(s["slope"] for s in slopes)],
        }

    out["summary"] = {
        "read": ("overlapping slope CIs across the range => exponent converged; "
                 "monotone slope climb => still superpolynomial at this scale"),
        "span_decades": round(float(np.log10(p["sizes"][-1] / p["sizes"][0])), 2),
    }
    return out


if __name__ == "__main__":
    params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    print(json.dumps(main(params)))
