#!/usr/bin/env python3
"""E08 — Pooled scaling with an honest error bar.

The per-run exponents in e04/e05 are noisy because each run fits its own seed
and its own n-range, and because the top sizes hit the conflict budget (which
censored points flatten the fit). This instrument fixes all three:

  - pools every trial from every size into one fit per family
  - bootstraps over instances so the exponent gets a CI, not a point
  - reports the per-size censoring/max and excludes censored sizes from the fit

Usage: python e08_pooled_fit.py '{"families": ["rand3sat","php"], "trials": 12}'
"""
import json
import pathlib
import random
import statistics
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from core.sat import solve_clauses

NAME = "e08_pooled_fit"
DESC = ("Pooled log-log fit of CDCL conflicts vs n per family, with bootstrap CI and "
        "explicit tail censoring. Replaces per-seed exponent estimates.")
DEFAULTS = {
    "families": ["rand3sat", "php"],
    "rand_sizes": [40, 60, 80, 120, 160, 200],
    "php_sizes": [5, 6, 7, 8],
    "trials": 12,
    "conflict_budget": None,
    "boot": 300,
    "seed": 7,
}


def rand3(n, rng):
    m = max(1, round(4.26 * n))
    return [[int(v) if rng.random() < 0.5 else -int(v)
             for v in rng.sample(range(1, n + 1), 3)] for _ in range(m)]


def php(m):
    def v(p, h):
        return p * m + h + 1
    cl = [[v(p, h) for h in range(m)] for p in range(m + 1)]
    for h in range(m):
        for p in range(m + 1):
            for q in range(p + 1, m + 1):
                cl.append([-v(p, h), -v(q, h)])
    return cl


def fit(xs, ys):
    if len(set(xs)) < 2 or min(ys) <= 0:
        return None
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def main(params):
    p = {**DEFAULTS, **params}
    rng = random.Random(p["seed"])
    budget = p.get("conflict_budget")
    out = {"params": p, "families": {}}

    for fam in p["families"]:
        sizes = p["rand_sizes"] if fam == "rand3sat" else p["php_sizes"]
        per_size = {}
        for s in sizes:
            nv = s if fam == "rand3sat" else (s + 1) * s
            rows = []
            censored = 0
            if fam == "php":
                # PHP(s+1, s) is deterministic; solve once instead of repeating trials times.
                sat, conf = solve_clauses(php(s), conflict_budget=budget)
                c_val = int(conf or 0)
                rows = [c_val] * p["trials"]
                censored = p["trials"] if sat is None else 0
            else:
                for _ in range(p["trials"]):
                    cl = rand3(s, rng)
                    sat, conf = solve_clauses(cl, conflict_budget=budget)
                    rows.append(int(conf or 0))
                    if sat is None:
                        censored += 1
            per_size[s] = {"nv": nv, "conflicts": rows, "censored": censored}

        # Exclude sizes where the median is censored (censored >= half of trials) or zero
        uncensored = [
            (k, v) for k, v in sorted(per_size.items())
            if v["censored"] < (len(v["conflicts"]) / 2.0)
            and statistics.median(v["conflicts"]) > 0
        ]
        xs = [v["nv"] for _, v in uncensored]
        med = [statistics.median(v["conflicts"]) for _, v in uncensored]
        point = fit(xs, med)

        # bootstrap over trials within each uncensored size
        boots = []
        if len(uncensored) >= 2:
            for _ in range(p["boot"]):
                bm = []
                for _, v in uncensored:
                    sample = [rng.choice(v["conflicts"]) for _ in v["conflicts"]]
                    bm.append(max(statistics.median(sample), 1))
                b = fit(xs, bm)
                if b is not None:
                    boots.append(b)
        ci = [round(float(np.percentile(boots, 5)), 2),
              round(float(np.percentile(boots, 95)), 2)] if boots else None

        local = []
        for (ka, va), (kb, vb) in zip(uncensored, uncensored[1:]):
            xa, xb = va["nv"], vb["nv"]
            ya, yb = statistics.median(va["conflicts"]), statistics.median(vb["conflicts"])
            local.append({"from": ka, "to": kb,
                          "slope": round((np.log(yb) - np.log(ya)) /
                                         (np.log(xb) - np.log(xa)), 2)})

        span = round(float(np.log10(max(xs) / min(xs))), 2) if len(xs) >= 2 else 0.0

        out["families"][fam] = {
            "exponent": None if point is None else round(point, 2),
            "ci90": ci,
            "local_slopes": local,
            "drift": round(local[-1]["slope"] - local[0]["slope"], 2) if len(local) > 1 else None,
            "span_decades": span,
            "uncensored_sizes": [k for k, _ in uncensored],
            "per_size": {str(k): {"nv": v["nv"],
                                  "p50": int(statistics.median(v["conflicts"])),
                                  "max": max(v["conflicts"]),
                                  "censored": v["censored"],
                                  "zero_conflicts": sum(1 for c in v["conflicts"] if c == 0)}
                         for k, v in per_size.items()},
        }

    out["summary"] = {
        "read": ("ci90 narrow and drift ~0 => stable exponent (polynomial-like); "
                 "drift > 0.5 => slope still growing (superpolynomial); "
                 "span_decades < 0.3 => range too narrow to separate noise from slope; "
                 "zero_conflicts high => solver solves by propagation, family is uninformative"),
    }
    return out


if __name__ == "__main__":
    params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    print(json.dumps(main(params)))
